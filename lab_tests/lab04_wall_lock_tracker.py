"""Lab 4: Zero-Jitter 3D Wall, Column & Ground Lock Tracker + Interactive Plane Editor.

Combines Lab 3's one-shot 3D angled wall/ground placement AND a manual
4-corner Column/Wall Plane Cage (with magnetic LSD edge/intersection snap)
into an industry-grade "Detect Once -> Track Forever" pipeline:
  - Always-on Forward-Backward Pyramidal LK catch-up + 8-DOF USAC_MAGSAC homography
  - Stationary deadband (< 0.35 px) holding prev_gray fixed for zero-shimmer stillness
  - High-FPS One-Euro Filter applied to the 4 projected poster corners
  - Multi-Angle Keyframe Bank (up to 4 keyframes per anchor) + sub-pixel ECC polish on relock
  - Interactive 3D plane editor: drag poster body to move in 3D, drag corner handles to
    resize in 3D, [S] snap orientation to any clicked LSD edge, [M] mark 4-corner column cage,
    [/] rotate in-plane on walls & grounds, I/J/K/L fine 3D nudge
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from lab00_camera_check import estimate_intrinsics, parse_source
from lab01_depth_anything_v2 import DEFAULT_MODEL_PATH, DepthAnythingV2ONNX
from lab02_3d_plane_normal import (
    _detect_line_segments,
    classify_surface,
    disparity_to_pseudo_depth,
    fit_plane_ransac,
    refine_plane_with_edges,
)
from lab03_3d_quad_projection import (
    _DEFAULT_POSTER,
    _OneEuroFilter,
    _load_poster,
    build_surface_basis,
    project_3d_quad,
)


def normalize_homography(h_mat: np.ndarray | None) -> np.ndarray | None:
    """Normalize a 3x3 homography by H[2, 2], returning None if degenerate."""
    if h_mat is None or not np.all(np.isfinite(h_mat)):
        return None
    denom = float(h_mat[2, 2])
    if abs(denom) < 1e-8:
        return None
    out = (h_mat / denom).astype(np.float64)
    return out if np.all(np.isfinite(out)) else None


def is_valid_homography(
    h_mat: np.ndarray | None,
    width: int,
    height: int,
    min_area_ratio: float = 0.12,
    max_area_ratio: float = 6.0,
) -> bool:
    """Verify H maps the frame rectangle to a convex, non-mirrored, reasonably sized quad."""
    h_norm = normalize_homography(h_mat)
    if h_norm is None:
        return False
    corners = np.array(
        [[[0.0, 0.0]], [[float(width), 0.0]], [[float(width), float(height)]], [[0.0, float(height)]]],
        dtype=np.float32,
    )
    mapped = cv2.perspectiveTransform(corners, h_norm).reshape(4, 2)
    if not np.all(np.isfinite(mapped)):
        return False
    if not cv2.isContourConvex(np.round(mapped).astype(np.int32)):
        return False
    x = mapped[:, 0]
    y = mapped[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    frame_area = float(max(width * height, 1))
    return (min_area_ratio * frame_area) <= signed_area <= (max_area_ratio * frame_area)


def blend_homographies(
    h_curr: np.ndarray,
    h_target: np.ndarray,
    width: int,
    height: int,
    alpha: float = 0.25,
) -> np.ndarray | None:
    """Smoothly blend two homographies in 4-corner image space to avoid projective tearing."""
    src = np.array(
        [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
        dtype=np.float32,
    )
    src_3d = src.reshape(-1, 1, 2)
    dst_curr = cv2.perspectiveTransform(src_3d, h_curr).reshape(4, 2)
    dst_targ = cv2.perspectiveTransform(src_3d, h_target).reshape(4, 2)
    if not (np.all(np.isfinite(dst_curr)) and np.all(np.isfinite(dst_targ))):
        return None
    blended = ((1.0 - alpha) * dst_curr + alpha * dst_targ).astype(np.float32)
    h_out = cv2.getPerspectiveTransform(src, blended)
    return normalize_homography(h_out)


def order_quad_clockwise(pts_4x2: np.ndarray) -> np.ndarray:
    """Order 4 arbitrary 2D points clockwise as [TL, TR, BR, BL]."""
    pts = np.asarray(pts_4x2, dtype=np.float32).reshape(4, 2)
    center = np.mean(pts, axis=0)
    # In image coords (+x right, +y down), increasing atan2(y - cy, x - cx) goes clockwise.
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -tl_idx, axis=0).astype(np.float32)


def compute_lsd_snap_targets(
    bgr_frame: np.ndarray,
    min_len: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect LSD segments (>= min_len) and extract endpoints + near-orthogonal intersections."""
    h, w = bgr_frame.shape[:2]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    raw = _detect_line_segments(gray)
    if len(raw) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    lengths = np.hypot(raw[:, 2] - raw[:, 0], raw[:, 3] - raw[:, 1])
    segs = raw[lengths >= min_len].astype(np.float32)
    if len(segs) == 0:
        return segs, np.empty((0, 2), dtype=np.float32)

    # Keep longest segments capped so pairwise intersection check stays instantaneous.
    if len(segs) > 60:
        order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
        segs = segs[order[:60]]

    pts: list[list[float]] = []
    for x1, y1, x2, y2 in segs:
        pts.append([float(x1), float(y1)])
        pts.append([float(x2), float(y2)])

    # Add pairwise intersections of near-orthogonal segments within frame bounds.
    dirs = segs[:, 2:4] - segs[:, 0:2]
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    u_dirs = dirs / norms
    for i in range(len(segs)):
        x1, y1, x2, y2 = segs[i]
        a1 = y2 - y1
        b1 = x1 - x2
        c1 = a1 * x1 + b1 * y1
        for j in range(i + 1, len(segs)):
            if abs(float(np.dot(u_dirs[i], u_dirs[j]))) > 0.65:
                continue
            x3, y3, x4, y4 = segs[j]
            a2 = y4 - y3
            b2 = x3 - x4
            c2 = a2 * x3 + b2 * y3
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-4:
                continue
            ix = (b2 * c1 - b1 * c2) / det
            iy = (a1 * c2 - a2 * c1) / det
            if 0.0 <= ix < float(w) and 0.0 <= iy < float(h):
                # Only keep intersections reasonably close to both segments.
                d1 = min(math.hypot(ix - x1, iy - y1), math.hypot(ix - x2, iy - y2))
                d2 = min(math.hypot(ix - x3, iy - y3), math.hypot(ix - x4, iy - y4))
                if d1 < 80.0 and d2 < 80.0:
                    pts.append([float(ix), float(iy)])

    return segs, np.array(pts, dtype=np.float32)


def _point_to_segment_proj(px: float, py: float, seg: np.ndarray) -> tuple[float, float, float]:
    """Return (dist, proj_x, proj_y) from point (px, py) to segment [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-6:
        return math.hypot(px - x1, py - y1), x1, y1
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    qx, qy = x1 + t * dx, y1 + t * dy
    return math.hypot(px - qx, py - qy), qx, qy


def snap_point_to_targets(
    xy: tuple[int, int],
    snap_points: np.ndarray,
    segments: np.ndarray,
    snap_radius: float = 14.0,
) -> tuple[tuple[int, int], bool]:
    """Magnetically snap xy to nearest LSD endpoint/intersection or segment."""
    px, py = float(xy[0]), float(xy[1])
    if len(snap_points) > 0:
        dists = np.hypot(snap_points[:, 0] - px, snap_points[:, 1] - py)
        best_i = int(np.argmin(dists))
        if float(dists[best_i]) <= snap_radius:
            return (int(round(snap_points[best_i, 0])), int(round(snap_points[best_i, 1]))), True

    if len(segments) > 0:
        best_d = snap_radius * 0.65
        best_q: tuple[int, int] | None = None
        for seg in segments:
            d, qx, qy = _point_to_segment_proj(px, py, seg)
            if d <= best_d:
                best_d = d
                best_q = (int(round(qx)), int(round(qy)))
        if best_q is not None:
            return best_q, True

    return (int(round(px)), int(round(py))), False


def find_nearest_segment(
    xy: tuple[int, int], segments: np.ndarray, max_dist: float = 18.0
) -> np.ndarray | None:
    """Return the LSD segment closest to xy within max_dist, or None."""
    if len(segments) == 0:
        return None
    px, py = float(xy[0]), float(xy[1])
    best_d = max_dist
    best_seg: np.ndarray | None = None
    for seg in segments:
        d, _, _ = _point_to_segment_proj(px, py, seg)
        if d <= best_d:
            best_d = d
            best_seg = seg
    return best_seg


def estimate_cage_aspect_ratio(
    depth_z: np.ndarray, k_mat: np.ndarray, cage_pts_full: np.ndarray
) -> float:
    """Estimate physical W/H ratio of a 4-corner cage using unprojected 3D corner distances."""
    h, w = depth_z.shape[:2]
    k_inv = np.linalg.inv(k_mat)
    pts_3d: list[np.ndarray] = []
    for x, y in cage_pts_full:
        ix = int(np.clip(round(float(x)), 0, w - 1))
        iy = int(np.clip(round(float(y)), 0, h - 1))
        y0, y1 = max(0, iy - 4), min(h, iy + 5)
        x0, x1 = max(0, ix - 4), min(w, ix + 5)
        z_val = float(np.median(depth_z[y0:y1, x0:x1]))
        ray = k_inv @ np.array([float(x), float(y), 1.0], dtype=np.float64)
        pts_3d.append(ray * z_val)

    w_top = float(np.linalg.norm(pts_3d[1] - pts_3d[0]))
    w_bot = float(np.linalg.norm(pts_3d[2] - pts_3d[3]))
    h_right = float(np.linalg.norm(pts_3d[2] - pts_3d[1]))
    h_left = float(np.linalg.norm(pts_3d[3] - pts_3d[0]))
    aspect = (w_top + w_bot) / max(h_left + h_right, 1e-5)
    return float(np.clip(aspect, 0.25, 4.0))


def refine_homography_ecc(
    ref_gray: np.ndarray,
    live_gray: np.ndarray,
    h_init: np.ndarray,
    max_w: int = 320,
    max_iters: int = 18,
) -> np.ndarray | None:
    """Sub-pixel ECC homography polish around h_init (ref -> live) with divergence guard."""
    th, tw = ref_gray.shape[:2]
    scale = min(1.0, max_w / float(max(tw, 1)))
    ew = max(96, int(round(tw * scale)))
    eh = max(72, int(round(th * scale)))
    sx = ew / float(max(tw, 1))
    sy = eh / float(max(th, 1))

    s_mat = np.diag([sx, sy, 1.0])
    s_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    h_small_init = normalize_homography(s_mat @ h_init @ s_inv)
    if h_small_init is None:
        return None

    ref_s = cv2.resize(ref_gray, (ew, eh), interpolation=cv2.INTER_AREA)
    live_s = cv2.resize(live_gray, (ew, eh), interpolation=cv2.INTER_AREA)
    warp = h_small_init.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-4)

    try:
        _, warp_refined = cv2.findTransformECC(
            ref_s,
            live_s,
            warp,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            None,
            3,
        )
    except cv2.error:
        return None

    h_refined = normalize_homography(s_inv @ warp_refined.astype(np.float64) @ s_mat)
    if not is_valid_homography(h_refined, tw, th):
        return None

    # Guard against ECC drifting onto wrong background patterns.
    corners = np.array(
        [[[0.0, 0.0]], [[float(tw), 0.0]], [[float(tw), float(th)]], [[0.0, float(th)]]],
        dtype=np.float32,
    )
    c_init = cv2.perspectiveTransform(corners, h_init).reshape(4, 2)
    c_ref = cv2.perspectiveTransform(corners, h_refined).reshape(4, 2)
    if float(np.mean(np.linalg.norm(c_init - c_ref, axis=1))) > 18.0:
        return None
    return h_refined


def grid_balance_keypoints(
    kp_list: list[cv2.KeyPoint],
    des_arr: np.ndarray | None,
    width: int,
    height: int,
    cols: int = 8,
    rows: int = 5,
    max_per_cell: int = 30,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Keep strongest keypoints spread evenly across the image grid."""
    if not kp_list or des_arr is None or len(kp_list) <= max_per_cell * 2:
        return kp_list, des_arr
    cell_w = max(width / float(cols), 1.0)
    cell_h = max(height / float(rows), 1.0)
    order = np.argsort([-kp.response for kp in kp_list])
    counts = np.zeros((rows, cols), dtype=np.int32)
    kept: list[int] = []
    for idx in order:
        x, y = kp_list[idx].pt
        c = min(cols - 1, max(0, int(x / cell_w)))
        r = min(rows - 1, max(0, int(y / cell_h)))
        if counts[r, c] < max_per_cell:
            counts[r, c] += 1
            kept.append(int(idx))
    return [kp_list[i] for i in kept], des_arr[kept]


def compute_coplanar_mask(
    depth_z: np.ndarray,
    k_mat: np.ndarray,
    plane: dict[str, object],
    track_w: int,
    track_h: int,
    dist_thresh: float = 0.12,
) -> np.ndarray:
    """Build a 0/255 mask in tracking resolution marking pixels on the clicked 3D plane."""
    h, w = depth_z.shape[:2]
    z_small = cv2.resize(depth_z, (track_w, track_h), interpolation=cv2.INTER_NEAREST).astype(np.float64)
    sx = track_w / float(max(w, 1))
    sy = track_h / float(max(h, 1))
    k_track = k_mat.copy()
    k_track[0, :] *= sx
    k_track[1, :] *= sy
    k_inv = np.linalg.inv(k_track)

    us, vs = np.meshgrid(np.arange(track_w, dtype=np.float64), np.arange(track_h, dtype=np.float64))
    pix = np.vstack([us.ravel(), vs.ravel(), np.ones(track_w * track_h, dtype=np.float64)])
    pts_3d = (k_inv @ pix).T * z_small.ravel()[:, None]

    n: np.ndarray = plane["normal"]  # type: ignore[assignment]
    d: float = float(plane["d"])  # type: ignore[arg-type]
    dists = np.abs(pts_3d @ n + d).reshape(track_h, track_w)
    mask = (dists < dist_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return cv2.dilate(mask, kernel, iterations=1)


def quad_screen_overlap(quad: np.ndarray, width: int, height: int) -> float:
    """Fraction of the quad's bounding box overlapping the screen."""
    x_min, y_min = np.min(quad, axis=0)
    x_max, y_max = np.max(quad, axis=0)
    bw = max(float(x_max - x_min), 1.0)
    bh = max(float(y_max - y_min), 1.0)
    ix1 = max(0.0, float(x_min))
    iy1 = max(0.0, float(y_min))
    ix2 = min(float(width), float(x_max))
    iy2 = min(float(height), float(y_max))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return ((ix2 - ix1) * (iy2 - iy1)) / (bw * bh)


def warp_poster_with_opacity(
    frame: np.ndarray,
    poster_bgr: np.ndarray,
    dst_quad: np.ndarray,
    opacity: float = 1.0,
    draw_border: bool = False,
    border_color: tuple[int, int, int] = (0, 255, 180),
) -> np.ndarray:
    """Warp poster_bgr onto dst_quad with soft 1-px edge feathering and opacity fade."""
    if opacity <= 0.01:
        return frame
    fh, fw = frame.shape[:2]
    ph, pw = poster_bgr.shape[:2]
    src_quad = np.array(
        [[0.0, 0.0], [pw - 1.0, 0.0], [pw - 1.0, ph - 1.0], [0.0, ph - 1.0]],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_quad, dst_quad.astype(np.float32))
    warped_poster = cv2.warpPerspective(
        poster_bgr,
        h_mat,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    src_mask = np.full((ph, pw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(
        src_mask,
        h_mat,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    alpha = (cv2.GaussianBlur(warped_mask, (3, 3), 0).astype(np.float32) / 255.0) * float(
        np.clip(opacity, 0.0, 1.0)
    )
    alpha_3 = alpha[:, :, None]
    out = frame.astype(np.float32) * (1.0 - alpha_3) + warped_poster.astype(np.float32) * alpha_3
    res = np.clip(out, 0, 255).astype(np.uint8)
    if draw_border:
        cv2.polylines(res, [np.round(dst_quad).astype(np.int32)], True, border_color, 2, cv2.LINE_AA)
    return res


@dataclass
class AnchorKeyframe:
    """A SIFT keyframe snapshot storing its transform relative to Keyframe #0."""

    kp: list[cv2.KeyPoint]
    des: np.ndarray | None
    h_ref_to_kf: np.ndarray
    frame_corners_sig: np.ndarray


@dataclass
class WallAnchor:
    """A 3D-aligned poster anchored to an isotropic plane-UV coordinate system."""

    anchor_id: int
    surface_type: str
    edge_mode: str
    h_plane_to_ref: np.ndarray
    poster_aspect: float
    full_w: int
    full_h: int
    track_w: int
    track_h: int
    ref_gray_track: np.ndarray
    keyframes: list[AnchorKeyframe]
    uv_center: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0], dtype=np.float64))
    uv_width: float = 1.0
    uv_yaw_deg: float = 0.0
    cage_corners_ref_track: np.ndarray | None = None
    quad_ref_track: np.ndarray = field(default_factory=lambda: np.zeros((4, 2), dtype=np.float32))
    h_current: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    is_tracking: bool = True
    consecutive_misses: int = 0
    last_inliers: int = 0
    opacity: float = 0.25
    corner_filter: _OneEuroFilter = field(default_factory=lambda: _OneEuroFilter(min_cutoff=0.9, beta=0.025))
    last_filtered_quad: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.recompute_quad_ref()

    def recompute_quad_ref(self) -> None:
        """Project current (uv_center, uv_width, uv_yaw_deg) through h_plane_to_ref."""
        hw = 0.5 * self.uv_width
        hh = 0.5 * (self.uv_width / max(self.poster_aspect, 1e-4))
        local = np.array(
            [[-hw, +hh], [+hw, +hh], [+hw, -hh], [-hw, -hh]],
            dtype=np.float64,
        )
        rad = math.radians(self.uv_yaw_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
        uv_corners = (local @ rot.T) + self.uv_center[None, :]
        quad_t = cv2.perspectiveTransform(
            uv_corners.astype(np.float32).reshape(-1, 1, 2), self.h_plane_to_ref
        ).reshape(4, 2)
        if np.all(np.isfinite(quad_t)):
            self.quad_ref_track = quad_t.astype(np.float32)
        self.corner_filter.reset()
        self.last_filtered_quad = None

    def screen_to_plane_uv(self, x_full: float, y_full: float, fw: int, fh: int) -> np.ndarray | None:
        """Inverse-project a full-res screen pixel onto the anchor's isotropic UV plane with horizon guard."""
        tx = x_full * (self.track_w / float(max(fw, 1)))
        ty = y_full * (self.track_h / float(max(fh, 1)))
        h_plane_to_live = normalize_homography(self.h_current @ self.h_plane_to_ref)
        if h_plane_to_live is None:
            return None
        try:
            h_inv = np.linalg.inv(h_plane_to_live)
        except np.linalg.LinAlgError:
            return None
        vec = h_inv @ np.array([tx, ty, 1.0], dtype=np.float64)
        if not np.all(np.isfinite(vec)) or vec[2] <= 0.10:
            return None
        u = float(vec[0] / vec[2])
        v = float(vec[1] / vec[2])
        if abs(u) > 3.5 or abs(v) > 3.5:
            return None
        return np.array([u, v], dtype=np.float64)


class WallLockTracker:
    """Detect-once / Cage-mark 3D placement + 30-60 FPS tracking + Multi-Keyframe ECC relock."""

    def __init__(
        self,
        depth_model: DepthAnythingV2ONNX,
        track_max_w: int = 640,
        deadband_px: float = 0.35,
    ) -> None:
        self.depth_model = depth_model
        self.track_max_w = int(track_max_w)
        self.deadband_px = float(deadband_px)

        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        # Separate SIFT instances for main thread vs worker thread (thread-safe).
        self._main_sift = cv2.SIFT_create(nfeatures=900)
        self._worker_sift = cv2.SIFT_create(nfeatures=900)
        self._worker_bf = cv2.BFMatcher(cv2.NORM_L2)

        self.anchors: list[WallAnchor] = []
        self._next_id = 1
        self.track_w = 0
        self.track_h = 0

        self.prev_gray_track: np.ndarray | None = None
        self.lk_pts: np.ndarray | None = None
        self.last_lk_vis_pts: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.is_still = False

        self._lock = threading.Lock()
        self._bg_busy = False
        self._bg_invalidated = False
        self._h_since_bg = np.eye(3, dtype=np.float64)
        self._pending_updates: dict[int, tuple[np.ndarray | None, int]] | None = None

        self.frame_idx = 0
        self._prev_t = time.perf_counter()

    def _to_track_gray(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        fh, fw = frame.shape[:2]
        if self.track_w == 0:
            scale = min(1.0, self.track_max_w / float(max(fw, 1)))
            self.track_w = max(160, int(round(fw * scale)))
            self.track_h = max(120, int(round(fh * scale)))
        small = cv2.resize(frame, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return self.clahe.apply(gray), fw, fh

    def _frame_corners_sig(self, h_mat: np.ndarray) -> np.ndarray:
        corners = np.array(
            [[[0.0, 0.0]], [[float(self.track_w), 0.0]], [[float(self.track_w), float(self.track_h)]], [[0.0, float(self.track_h)]]],
            dtype=np.float32,
        )
        return cv2.perspectiveTransform(corners, h_mat).reshape(4, 2)

    def _extract_ref_keyframe(
        self, gray_track: np.ndarray, priority_mask: np.ndarray | None
    ) -> AnchorKeyframe:
        kp_mask, des_mask = (
            self._main_sift.detectAndCompute(gray_track, priority_mask)
            if priority_mask is not None
            else (None, None)
        )
        if des_mask is not None and kp_mask is not None and len(kp_mask) >= 25:
            kp_ref, des_ref = grid_balance_keypoints(kp_mask, des_mask, self.track_w, self.track_h)
        else:
            kp_full, des_full = self._main_sift.detectAndCompute(gray_track, None)
            kp_ref, des_ref = grid_balance_keypoints(kp_full, des_full, self.track_w, self.track_h)
        eye = np.eye(3, dtype=np.float64)
        return AnchorKeyframe(
            kp=kp_ref,
            des=des_ref,
            h_ref_to_kf=eye,
            frame_corners_sig=self._frame_corners_sig(eye),
        )

    def add_anchor(
        self,
        frame: np.ndarray,
        click_xy: tuple[int, int],
        poster_aspect: float,
        edge_snap: bool = True,
        patch_radius: int = 45,
    ) -> WallAnchor:
        """One-shot 3D wall/ground detection on click -> creates a locked WallAnchor."""
        gray_track, fw, fh = self._to_track_gray(frame)
        k_mat = estimate_intrinsics(fw, fh)
        disp = self.depth_model.predict(frame)
        depth_z = disparity_to_pseudo_depth(disp)
        plane = fit_plane_ransac(depth_z, k_mat, click_xy, patch_radius=patch_radius)
        surf, _ = classify_surface(plane["normal"])  # type: ignore[arg-type]

        if edge_snap:
            plane = refine_plane_with_edges(frame, k_mat, plane, surf, click_xy)
            g_up: np.ndarray = plane["g_up"]  # type: ignore[assignment]
            edge_mode = str(plane.get("edge_mode", "DEPTH ONLY"))
        else:
            g_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            edge_mode = "DEPTH ONLY"

        p0: np.ndarray = plane["p0"]  # type: ignore[assignment]
        normal: np.ndarray = plane["normal"]  # type: ignore[assignment]
        u_axis, v_axis = build_surface_basis(normal, surf, g_up, yaw_deg=0.0)
        unit_3d = float(np.linalg.norm(p0)) * 0.24
        unit_quad_full = project_3d_quad(p0, u_axis, v_axis, k_mat, unit_3d, unit_3d)
        if unit_quad_full is None:
            cx, cy = float(click_xy[0]), float(click_xy[1])
            unit_quad_full = np.array(
                [[cx - 60, cy - 60], [cx + 60, cy - 60], [cx + 60, cy + 60], [cx - 60, cy + 60]],
                dtype=np.float32,
            )

        sx = self.track_w / float(max(fw, 1))
        sy = self.track_h / float(max(fh, 1))
        unit_quad_track = unit_quad_full.copy()
        unit_quad_track[:, 0] *= sx
        unit_quad_track[:, 1] *= sy

        unit_uv = np.array([[-0.5, +0.5], [+0.5, +0.5], [+0.5, -0.5], [-0.5, -0.5]], dtype=np.float32)
        h_plane_to_ref = normalize_homography(cv2.getPerspectiveTransform(unit_uv, unit_quad_track))
        assert h_plane_to_ref is not None

        coplanar_mask = compute_coplanar_mask(depth_z, k_mat, plane, self.track_w, self.track_h)
        kf0 = self._extract_ref_keyframe(gray_track, coplanar_mask)

        anchor = WallAnchor(
            anchor_id=self._next_id,
            surface_type=surf,
            edge_mode=edge_mode,
            h_plane_to_ref=h_plane_to_ref,
            poster_aspect=poster_aspect,
            full_w=fw,
            full_h=fh,
            track_w=self.track_w,
            track_h=self.track_h,
            ref_gray_track=gray_track.copy(),
            keyframes=[kf0],
            uv_width=1.0,
        )
        self._next_id += 1
        self.anchors.append(anchor)
        self.prev_gray_track = gray_track.copy()
        self.lk_pts = self._detect_lk_features(gray_track)
        return anchor

    def add_cage_anchor(
        self,
        frame: np.ndarray,
        four_pts_full: np.ndarray,
        poster_aspect: float,
    ) -> WallAnchor | None:
        """Create an anchor from 4 user-marked column/wall corners with aspect preservation."""
        ordered = order_quad_clockwise(four_pts_full)
        if not cv2.isContourConvex(np.round(ordered).astype(np.int32)):
            return None

        gray_track, fw, fh = self._to_track_gray(frame)
        k_mat = estimate_intrinsics(fw, fh)
        disp = self.depth_model.predict(frame)
        depth_z = disparity_to_pseudo_depth(disp)
        cage_aspect = estimate_cage_aspect_ratio(depth_z, k_mat, ordered)

        sx = self.track_w / float(max(fw, 1))
        sy = self.track_h / float(max(fh, 1))
        cage_track = ordered.copy()
        cage_track[:, 0] *= sx
        cage_track[:, 1] *= sy

        hw_cage = 0.5 * cage_aspect
        cage_uv = np.array(
            [[-hw_cage, +0.5], [+hw_cage, +0.5], [+hw_cage, -0.5], [-hw_cage, -0.5]],
            dtype=np.float32,
        )
        h_plane_to_ref = normalize_homography(cv2.getPerspectiveTransform(cage_uv, cage_track))
        if h_plane_to_ref is None:
            return None

        # Fit poster cleanly inside the marked column/wall cage while keeping true poster aspect.
        init_width = float(min(0.82 * cage_aspect, 0.82 * poster_aspect))

        # Prioritize SIFT features inside a padded polygon around the marked column/wall.
        roi_mask = np.zeros((self.track_h, self.track_w), dtype=np.uint8)
        cv2.fillConvexPoly(roi_mask, np.round(cage_track).astype(np.int32), 255)
        pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        roi_mask = cv2.dilate(roi_mask, pad_k, iterations=1)
        kf0 = self._extract_ref_keyframe(gray_track, roi_mask)

        anchor = WallAnchor(
            anchor_id=self._next_id,
            surface_type="CAGE",
            edge_mode=f"4-CORNER CAGE (aspect={cage_aspect:.2f})",
            h_plane_to_ref=h_plane_to_ref,
            poster_aspect=poster_aspect,
            full_w=fw,
            full_h=fh,
            track_w=self.track_w,
            track_h=self.track_h,
            ref_gray_track=gray_track.copy(),
            keyframes=[kf0],
            uv_width=init_width,
            cage_corners_ref_track=cage_track,
        )
        self._next_id += 1
        self.anchors.append(anchor)
        self.prev_gray_track = gray_track.copy()
        self.lk_pts = self._detect_lk_features(gray_track)
        return anchor

    def undo_last(self) -> None:
        if self.anchors:
            self.anchors.pop()

    def clear_all(self) -> None:
        with self._lock:
            self._bg_invalidated = True
            self._pending_updates = None
        self.anchors.clear()

    def adjust_size(self, mult: float, anchor: WallAnchor | None = None) -> None:
        targets = [anchor] if anchor is not None else self.anchors
        for anc in targets:
            anc.uv_width = float(np.clip(anc.uv_width * mult, 0.15, 4.0))
            anc.recompute_quad_ref()

    def adjust_yaw(self, delta_deg: float, anchor: WallAnchor | None = None) -> None:
        targets = [anchor] if anchor is not None else self.anchors
        for anc in targets:
            anc.uv_yaw_deg = (anc.uv_yaw_deg + delta_deg) % 360.0
            anc.recompute_quad_ref()

    def move_anchor_uv(self, anchor: WallAnchor, delta_u: float, delta_v: float) -> None:
        anchor.uv_center[0] = float(np.clip(anchor.uv_center[0] + delta_u, -3.0, 3.0))
        anchor.uv_center[1] = float(np.clip(anchor.uv_center[1] + delta_v, -3.0, 3.0))
        anchor.recompute_quad_ref()

    def resize_anchor_to_uv(self, anchor: WallAnchor, uv_pt: np.ndarray) -> None:
        """Resize anchor uniformly (preserving poster aspect) so its corner reaches uv_pt."""
        rel = uv_pt - anchor.uv_center
        rad = math.radians(-anchor.uv_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        du = abs(float(rel[0]) * c - float(rel[1]) * s)
        dv = abs(float(rel[0]) * s + float(rel[1]) * c)
        new_w = 2.0 * max(du, dv * anchor.poster_aspect)
        anchor.uv_width = float(np.clip(new_w, 0.15, 4.0))
        anchor.recompute_quad_ref()

    def snap_anchor_to_line(self, anchor: WallAnchor, seg_full: np.ndarray, fw: int, fh: int) -> bool:
        """Align anchor's nearest edge (horizontal or vertical) parallel to a clicked LSD line."""
        uv1 = anchor.screen_to_plane_uv(float(seg_full[0]), float(seg_full[1]), fw, fh)
        uv2 = anchor.screen_to_plane_uv(float(seg_full[2]), float(seg_full[3]), fw, fh)
        if uv1 is None or uv2 is None:
            return False
        du, dv = float(uv2[0] - uv1[0]), float(uv2[1] - uv1[1])
        if math.hypot(du, dv) < 1e-4:
            return False
        line_deg = math.degrees(math.atan2(dv, du))
        # Pick the nearest 90-degree multiple relative to the poster's current yaw.
        best_yaw = min(
            [line_deg + 90.0 * k for k in range(-4, 5)],
            key=lambda cand: abs(((cand - anchor.uv_yaw_deg + 180.0) % 360.0) - 180.0),
        )
        anchor.uv_yaw_deg = best_yaw % 360.0
        anchor.recompute_quad_ref()
        return True

    @staticmethod
    def hit_test(
        x_full: float,
        y_full: float,
        visible_list: list[tuple[WallAnchor, np.ndarray, float]],
        handle_radius: float = 16.0,
    ) -> tuple[WallAnchor | None, str, int]:
        """Hit-test corner handles first, then poster interior (topmost poster first)."""
        for anc, quad, _ in reversed(visible_list):
            dists = np.hypot(quad[:, 0] - x_full, quad[:, 1] - y_full)
            ci = int(np.argmin(dists))
            if float(dists[ci]) <= handle_radius:
                return anc, "corner", ci
            if cv2.pointPolygonTest(quad.astype(np.float32), (x_full, y_full), False) >= 0:
                return anc, "body", -1
        return None, "none", -1

    @staticmethod
    def _detect_lk_features(gray_track: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(
            gray_track,
            maxCorners=350,
            qualityLevel=0.008,
            minDistance=10,
            blockSize=7,
        )

    def _step_optical_flow(
        self, gray_track: np.ndarray
    ) -> tuple[np.ndarray | None, bool, bool, int]:
        """Track frame-to-frame 8-DOF homography with a stationary deadband."""
        if self.prev_gray_track is None:
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track)
            return np.eye(3, dtype=np.float64), True, True, 0

        if self.lk_pts is None or len(self.lk_pts) < 30:
            self.lk_pts = self._detect_lk_features(self.prev_gray_track)
            if self.lk_pts is None or len(self.lk_pts) < 10:
                self.prev_gray_track = gray_track.copy()
                self.lk_pts = self._detect_lk_features(gray_track)
                return None, False, False, 0

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        pts_next, st_f, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray_track, gray_track, self.lk_pts, None, **lk_params
        )
        if pts_next is None:
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = None
            return None, False, False, 0

        pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
            gray_track, self.prev_gray_track, pts_next, None, **lk_params
        )
        if pts_back is None:
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = None
            return None, False, False, 0

        fb_err = np.linalg.norm((self.lk_pts - pts_back).reshape(-1, 2), axis=1)
        next_xy = pts_next.reshape(-1, 2)
        in_bounds = (
            (next_xy[:, 0] >= 0.0)
            & (next_xy[:, 0] < self.track_w)
            & (next_xy[:, 1] >= 0.0)
            & (next_xy[:, 1] < self.track_h)
        )
        valid = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.2) & in_bounds
        idx = np.where(valid)[0]
        if len(idx) < 12:
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track)
            return None, False, False, 0

        good_prev = self.lk_pts[idx].reshape(-1, 2)
        good_next = next_xy[idx]
        self.last_lk_vis_pts = good_next.copy()

        # Stationary deadband: do NOT advance prev_gray_track while still so slow pans accumulate cleanly.
        median_shift = float(np.median(np.linalg.norm(good_next - good_prev, axis=1)))
        if median_shift < self.deadband_px:
            return np.eye(3, dtype=np.float64), True, True, len(idx)

        h_delta, mask_h = cv2.findHomography(good_prev, good_next, cv2.USAC_MAGSAC, 2.5)
        if h_delta is None or mask_h is None or not is_valid_homography(
            h_delta, self.track_w, self.track_h, min_area_ratio=0.35, max_area_ratio=2.8
        ):
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track)
            return None, False, False, 0

        mb = mask_h.ravel() == 1
        inl = int(np.count_nonzero(mb))
        if inl < 10:
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track)
            return None, False, False, 0

        kept = good_next[mb].reshape(-1, 1, 2)
        if len(kept) < 90:
            fresh = self._detect_lk_features(gray_track)
            if fresh is not None and len(fresh) >= 12:
                kept = fresh
        self.lk_pts = kept
        self.prev_gray_track = gray_track.copy()
        return normalize_homography(h_delta), True, False, inl

    def _match_anchors_worker(
        self, gray_track: np.ndarray, anchors_snap: list[WallAnchor]
    ) -> dict[int, tuple[np.ndarray | None, int]]:
        results: dict[int, tuple[np.ndarray | None, int]] = {}
        kp_live, des_live = self._worker_sift.detectAndCompute(gray_track, None)
        kp_live, des_live = grid_balance_keypoints(kp_live, des_live, self.track_w, self.track_h)
        if des_live is None or len(kp_live) < 10:
            for anc in anchors_snap:
                results[anc.anchor_id] = (None, 0)
            return results

        for anc in anchors_snap:
            best_h: np.ndarray | None = None
            best_inl = 0
            for kf in anc.keyframes:
                if kf.des is None or len(kf.kp) < 10:
                    continue
                matches = self._worker_bf.knnMatch(kf.des, des_live, k=2)
                good = [
                    m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.74 * n.distance
                ]
                if len(good) < 12:
                    continue
                pts_kf = np.float32([kf.kp[m.queryIdx].pt for m in good])
                pts_live = np.float32([kp_live[m.trainIdx].pt for m in good])
                h_kf_to_live, mask_h = cv2.findHomography(pts_kf, pts_live, cv2.USAC_MAGSAC, 4.0)
                if h_kf_to_live is None or mask_h is None:
                    continue
                inl = int(np.count_nonzero(mask_h.ravel() == 1))
                if inl >= 12 and inl > best_inl:
                    h_ref_to_live = normalize_homography(h_kf_to_live @ kf.h_ref_to_kf)
                    if is_valid_homography(h_ref_to_live, self.track_w, self.track_h):
                        best_h = h_ref_to_live
                        best_inl = inl

            if best_h is not None:
                # Sub-pixel ECC polish against Reference Keyframe #0 to remove lever-arm offset.
                h_ecc = refine_homography_ecc(anc.ref_gray_track, gray_track, best_h)
                results[anc.anchor_id] = (h_ecc if h_ecc is not None else best_h, best_inl)
            else:
                results[anc.anchor_id] = (None, 0)
        return results

    def _launch_bg_relocalizer(self, gray_copy: np.ndarray) -> None:
        with self._lock:
            if self._bg_busy or not self.anchors:
                return
            self._bg_busy = True
            self._bg_invalidated = False
            self._h_since_bg = np.eye(3, dtype=np.float64)
            snap = list(self.anchors)

        def _worker() -> None:
            try:
                res = self._match_anchors_worker(gray_copy, snap)
                with self._lock:
                    if not self._bg_invalidated:
                        self._pending_updates = res
            finally:
                with self._lock:
                    self._bg_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_reloc_updates(
        self, updates: dict[int, tuple[np.ndarray | None, int]], h_catchup: np.ndarray
    ) -> None:
        for anc in self.anchors:
            if anc.anchor_id not in updates:
                continue
            h_reloc, inliers = updates[anc.anchor_id]
            if h_reloc is None:
                anc.consecutive_misses += 1
                if anc.is_tracking and anc.consecutive_misses >= 4:
                    anc.is_tracking = False
                continue

            h_synced = normalize_homography(h_catchup @ h_reloc)
            if h_synced is None or not is_valid_homography(h_synced, self.track_w, self.track_h):
                continue

            anc.last_inliers = inliers
            anc.consecutive_misses = 0

            if not anc.is_tracking:
                anc.h_current = h_synced
                anc.is_tracking = True
                anc.corner_filter.reset()
                anc.last_filtered_quad = None
                continue

            q_pts = anc.quad_ref_track.reshape(-1, 1, 2)
            q_curr = cv2.perspectiveTransform(q_pts, anc.h_current).reshape(4, 2)
            q_sync = cv2.perspectiveTransform(q_pts, h_synced).reshape(4, 2)
            mean_diff = float(np.mean(np.linalg.norm(q_curr - q_sync, axis=1)))
            if mean_diff < 0.4 or mean_diff > 150.0:
                continue
            blended = blend_homographies(anc.h_current, h_synced, self.track_w, self.track_h, alpha=0.30)
            if blended is not None:
                anc.h_current = blended

    def _maybe_capture_keyframe(self, gray_track: np.ndarray, anc: WallAnchor) -> None:
        """Store an extra keyframe (up to 4) when camera orbits significantly from existing views."""
        if not anc.is_tracking or anc.last_inliers < 20 or len(anc.keyframes) >= 4:
            return
        cur_sig = self._frame_corners_sig(anc.h_current)
        min_dist = min(
            float(np.mean(np.linalg.norm(cur_sig - kf.frame_corners_sig, axis=1)))
            for kf in anc.keyframes
        )
        if min_dist < 0.18 * float(self.track_w):
            return
        kp_live, des_live = self._main_sift.detectAndCompute(gray_track, None)
        kp_live, des_live = grid_balance_keypoints(kp_live, des_live, self.track_w, self.track_h)
        if des_live is None or len(kp_live) < 20:
            return
        anc.keyframes.append(
            AnchorKeyframe(
                kp=kp_live,
                des=des_live,
                h_ref_to_kf=anc.h_current.copy(),
                frame_corners_sig=cur_sig,
            )
        )

    def update(
        self,
        frame: np.ndarray,
        dt: float | None = None,
        sync_reloc: bool = False,
    ) -> list[tuple[WallAnchor, np.ndarray, float]]:
        """Process a frame and return visible [(WallAnchor, full_res_quad_4x2, opacity), ...]."""
        now = time.perf_counter()
        if dt is None:
            dt = max(now - self._prev_t, 1e-3)
        self._prev_t = now

        gray_track, fw, fh = self._to_track_gray(frame)
        self.frame_idx += 1

        if not self.anchors:
            self.prev_gray_track = gray_track.copy()
            self.is_still = False
            return []

        any_tracking = any(anc.is_tracking for anc in self.anchors)
        with self._lock:
            bg_busy_now = self._bg_busy

        # Always step optical flow while tracking OR while background relocalizer is in-flight!
        if any_tracking or bg_busy_now:
            h_delta, flow_ok, is_still, _ = self._step_optical_flow(gray_track)
            self.is_still = is_still if any_tracking else False
            if flow_ok and h_delta is not None:
                if not is_still:
                    for anc in self.anchors:
                        if anc.is_tracking:
                            h_next = normalize_homography(h_delta @ anc.h_current)
                            if h_next is not None:
                                anc.h_current = h_next
                    with self._lock:
                        if self._bg_busy:
                            h_cat = normalize_homography(h_delta @ self._h_since_bg)
                            if h_cat is not None:
                                self._h_since_bg = h_cat
            else:
                for anc in self.anchors:
                    anc.is_tracking = False
                with self._lock:
                    if self._bg_busy:
                        self._bg_invalidated = True
        else:
            self.is_still = False
            self.prev_gray_track = gray_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track)

        # Apply finished background SIFT + ECC relocalization updates.
        pending: dict[int, tuple[np.ndarray | None, int]] | None = None
        h_catchup = np.eye(3, dtype=np.float64)
        with self._lock:
            if self._pending_updates is not None:
                pending = self._pending_updates
                h_catchup = self._h_since_bg.copy()
                self._pending_updates = None
        if pending is not None:
            self._apply_reloc_updates(pending, h_catchup)

        # Schedule relocalization + multi-angle keyframe capture.
        if sync_reloc:
            sync_res = self._match_anchors_worker(gray_track, list(self.anchors))
            self._apply_reloc_updates(sync_res, np.eye(3, dtype=np.float64))
        else:
            period = 2 if not any_tracking else 6
            if self.frame_idx % period == 0:
                self._launch_bg_relocalizer(gray_track.copy())
            if self.frame_idx % 10 == 0 and not self.is_still:
                for anc in self.anchors:
                    self._maybe_capture_keyframe(gray_track, anc)

        # Project quads, gate confidence, and fade opacity smoothly over ~150 ms.
        sx_full = fw / float(max(self.track_w, 1))
        sy_full = fh / float(max(self.track_h, 1))
        fade_step = float(dt) / 0.15
        visible: list[tuple[WallAnchor, np.ndarray, float]] = []

        for anc in self.anchors:
            quad_valid = False
            raw_quad_full: np.ndarray | None = None
            if anc.is_tracking:
                mapped_t = cv2.perspectiveTransform(
                    anc.quad_ref_track.reshape(-1, 1, 2), anc.h_current
                ).reshape(4, 2)
                if np.all(np.isfinite(mapped_t)) and cv2.isContourConvex(np.round(mapped_t).astype(np.int32)):
                    raw_quad_full = mapped_t.copy()
                    raw_quad_full[:, 0] *= sx_full
                    raw_quad_full[:, 1] *= sy_full
                    if quad_screen_overlap(raw_quad_full, fw, fh) >= 0.04:
                        quad_valid = True

            if quad_valid and raw_quad_full is not None:
                anc.opacity = min(1.0, anc.opacity + fade_step)
                if self.is_still and anc.last_filtered_quad is not None:
                    smooth_quad = anc.last_filtered_quad
                else:
                    smooth_quad = anc.corner_filter(raw_quad_full)
                    anc.last_filtered_quad = smooth_quad
                visible.append((anc, smooth_quad, anc.opacity))
            else:
                anc.opacity = max(0.0, anc.opacity - fade_step)
                if anc.opacity > 0.01 and anc.last_filtered_quad is not None:
                    visible.append((anc, anc.last_filtered_quad, anc.opacity))
                else:
                    anc.corner_filter.reset()
                    anc.last_filtered_quad = None

        return visible


def run_self_test(model: DepthAnythingV2ONNX) -> int:
    """Deterministic 6-check verification of deadband, 8-DOF pan, relock+ECC, cage, and UV editing."""
    print("[SELF-TEST] Building textured synthetic room scene...")
    poster_path = _DEFAULT_POSTER.parent / "sample_poster.png"
    base = cv2.resize(_load_poster(poster_path), (640, 480))

    rng = np.random.default_rng(7)
    noise = rng.integers(-18, 19, size=base.shape, dtype=np.int16)
    scene0 = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for x in range(40, 620, 60):
        cv2.line(scene0, (x, 20), (x, 460), (220, 220, 220), 2)
    for y in range(40, 460, 60):
        cv2.line(scene0, (20, y), (620, y), (200, 200, 200), 2)
    cv2.rectangle(scene0, (50, 50), (590, 430), (30, 200, 255), 3)

    tracker = WallLockTracker(model, deadband_px=0.35)
    anchor = tracker.add_anchor(scene0, (320, 240), poster_aspect=1.5, edge_snap=True)
    ref_quad_full = anchor.quad_ref_track.copy()
    ref_quad_full[:, 0] *= scene0.shape[1] / float(tracker.track_w)
    ref_quad_full[:, 1] *= scene0.shape[0] / float(tracker.track_h)

    # 1. Stationary Deadband Test
    quads_still: list[np.ndarray] = []
    for k in range(5):
        shift = 0.08 if k % 2 == 0 else -0.08
        m_sub = np.float32([[1.0, 0.0, shift], [0.0, 1.0, shift * 0.5]])
        frame_still = cv2.warpAffine(scene0, m_sub, (640, 480), borderMode=cv2.BORDER_REFLECT)
        vis = tracker.update(frame_still, dt=0.033, sync_reloc=False)
        assert len(vis) == 1, "Expected 1 visible poster in stationary test"
        quads_still.append(vis[0][1].copy())
    max_jitter = max(float(np.max(np.abs(q - quads_still[0]))) for q in quads_still[1:])
    print(f"[PASS 1/6] Stationary Deadband: max corner jitter = {max_jitter:.4f} px (< 0.05 px)")
    assert max_jitter < 0.05, f"Deadband failed: max_jitter={max_jitter}"

    # 2. Oblique Pan + Perspective Tracking Test
    src_pts = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])
    err_pan = 0.0
    for step in range(1, 11):
        t = step / 10.0
        dst_pts = np.float32(
            [
                [35 * t, 12 * t],
                [640 - 15 * t, 28 * t],
                [640 - 10 * t, 480 - 20 * t],
                [30 * t, 480 - 8 * t],
            ]
        )
        h_gt = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(scene0, h_gt, (640, 480), borderMode=cv2.BORDER_REFLECT)
        vis = tracker.update(warped, dt=0.033, sync_reloc=False)
        assert len(vis) == 1, f"Tracking lost on step {step}"
        expected_quad = cv2.perspectiveTransform(ref_quad_full.reshape(-1, 1, 2), h_gt).reshape(4, 2)
        err_pan = float(np.mean(np.linalg.norm(vis[0][1] - expected_quad, axis=1)))
    print(f"[PASS 2/6] 8-DOF Perspective Pan Tracking: mean corner error = {err_pan:.2f} px (< 6.0 px)")
    assert err_pan < 6.0, f"Perspective tracking error too high: {err_pan}"

    # 3. Look-Away Auto-Hide Test
    blank = np.full((480, 640, 3), 25, dtype=np.uint8)
    vis_away: list[tuple[WallAnchor, np.ndarray, float]] = []
    for _ in range(8):
        vis_away = tracker.update(blank, dt=0.033, sync_reloc=True)
    print(f"[PASS 3/6] Look-Away Auto-Hide: visible anchors = {len(vis_away)} (expected 0)")
    assert len(vis_away) == 0, f"Expected 0 visible anchors on blank look-away, got {len(vis_away)}"

    # 4. Look-Back Auto-Relocalize + Sub-Pixel ECC Polish Test
    dst_back = np.float32([[24, 14], [625, 22], [630, 466], [18, 470]])
    h_back = cv2.getPerspectiveTransform(src_pts, dst_back)
    scene_back = cv2.warpPerspective(scene0, h_back, (640, 480), borderMode=cv2.BORDER_REFLECT)
    vis_back = tracker.update(scene_back, dt=0.033, sync_reloc=True)
    assert len(vis_back) == 1, "Failed to relocalize when looking back at wall"
    expected_back = cv2.perspectiveTransform(ref_quad_full.reshape(-1, 1, 2), h_back).reshape(4, 2)
    err_back = float(np.mean(np.linalg.norm(vis_back[0][1] - expected_back, axis=1)))
    print(f"[PASS 4/6] Look-Back Relocalization + ECC Polish: mean corner error = {err_back:.2f} px (< 3.0 px)")
    assert err_back < 3.0, f"Relocalization error too high: {err_back}"

    # 5. 4-Corner Column Cage Test (intentionally shuffled click order)
    tracker.clear_all()
    shuffled_cage = np.array([[360, 400], [220, 80], [220, 420], [360, 110]], dtype=np.float32)
    cage_anc = tracker.add_cage_anchor(scene0, shuffled_cage, poster_aspect=1.6)
    assert cage_anc is not None, "Expected valid 4-corner cage anchor"
    vis_cage = tracker.update(scene0, dt=0.033, sync_reloc=False)
    assert len(vis_cage) == 1, "Expected 1 visible cage poster"
    cage_quad = vis_cage[0][1]
    assert cv2.isContourConvex(np.round(cage_quad).astype(np.int32)), "Cage poster quad must be convex"
    print(f"[PASS 5/6] 4-Corner Column Cage: clockwise sort & aspect fit OK ({cage_anc.edge_mode})")

    # 6. Interactive 3D UV Move, Resize & Horizon Guard Test
    q_before = cage_anc.quad_ref_track.copy()
    tracker.move_anchor_uv(cage_anc, 0.15, -0.10)
    tracker.resize_anchor_to_uv(cage_anc, cage_anc.uv_center + np.array([0.55, 0.35]))
    q_after = cage_anc.quad_ref_track.copy()
    shift_uv = float(np.mean(np.linalg.norm(q_after - q_before, axis=1)))
    assert shift_uv > 5.0, "Expected 3D UV move/resize to update poster quad"
    assert cv2.isContourConvex(np.round(q_after).astype(np.int32)), "Edited quad must stay convex"
    # Verify horizon guard rejects points above vanishing line (synthetic extreme tilt)
    uv_ok = cage_anc.screen_to_plane_uv(290.0, 250.0, 640, 480)
    assert uv_ok is not None, "Valid point inside cage should map to UV"
    h_tilt_test = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -0.01, 1.0]], dtype=np.float64)
    cage_anc.h_current = h_tilt_test
    assert cage_anc.screen_to_plane_uv(320.0, 400.0, 640, 480) is None, "Horizon guard should reject negative w"
    print(f"[PASS 6/6] 3D UV Move/Resize & Horizon Guard: quad shifted {shift_uv:.1f} px, horizon guarded")

    print("[SELF-TEST] ALL 6 CHECKS PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 4: Zero-Jitter 3D Wall/Column/Ground Lock + Editor")
    parser.add_argument("--source", default="0", help="Camera index (0, 1 for Phone Link) or stream URL")
    parser.add_argument("--poster", type=Path, default=_DEFAULT_POSTER, help="Poster image path")
    parser.add_argument("--input-size", type=int, default=392, help="Depth model size used once on click")
    parser.add_argument("--deadband", type=float, default=0.35, help="Stationary LK pixel deadband")
    parser.add_argument("--patch-radius", type=int, default=45, help="Patch radius for RANSAC plane fit")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="ONNX model path")
    parser.add_argument("--self-test", action="store_true", help="Run automated 6-check verification")
    args = parser.parse_args()

    model = DepthAnythingV2ONNX(model_path=args.model, input_size=args.input_size)
    if args.self_test:
        return run_self_test(model)

    poster_bgr = _load_poster(args.poster)
    poster_aspect = poster_bgr.shape[1] / float(max(poster_bgr.shape[0], 1))
    tracker = WallLockTracker(model, deadband_px=args.deadband)

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source: {args.source}")
        return 1

    window_name = "Lab 4 - 3D Wall/Column Lock & Interactive Editor"
    state: dict[str, object] = {
        "mode": "NORMAL",  # NORMAL | MARK_CAGE | SNAP_LINE
        "frozen": False,
        "frozen_frame": None,
        "edge_snap": True,
        "show_debug": True,
        "selected_id": None,
        "drag_mode": "none",  # none | body | corner
        "drag_uv_prev": None,
        "mouse_xy": (0, 0),
        "cage_pts": [],
        "lsd_segs": np.empty((0, 4), dtype=np.float32),
        "lsd_pts": np.empty((0, 2), dtype=np.float32),
        "pending_click": None,
        "latest_visible": [],
        "frame_wh": (640, 480),
    }

    def _get_selected() -> WallAnchor | None:
        sid = state["selected_id"]
        for a in tracker.anchors:
            if a.anchor_id == sid:
                return a
        return tracker.anchors[-1] if tracker.anchors else None

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        state["mouse_xy"] = (x, y)
        mode = str(state["mode"])
        fw, fh = state["frame_wh"]  # type: ignore[misc]

        if mode == "MARK_CAGE":
            if event == cv2.EVENT_LBUTTONDOWN:
                snapped, _ = snap_point_to_targets(
                    (x, y), state["lsd_pts"], state["lsd_segs"]  # type: ignore[arg-type]
                )
                pts: list[tuple[int, int]] = state["cage_pts"]  # type: ignore[assignment]
                pts.append(snapped)
                if len(pts) == 4:
                    cage_frame = state["frozen_frame"]  # type: ignore[assignment]
                    anc = tracker.add_cage_anchor(
                        cage_frame, np.array(pts, dtype=np.float32), poster_aspect
                    )
                    pts.clear()
                    state["mode"] = "NORMAL"
                    state["frozen"] = False
                    if anc is not None:
                        state["selected_id"] = anc.anchor_id
                        print(f"[CAGE LOCK #{anc.anchor_id}] {anc.edge_mode}")
                    else:
                        print("[WARNING] Degenerate 4-corner cage ignored (must be convex).")
            return

        if mode == "SNAP_LINE":
            if event == cv2.EVENT_LBUTTONDOWN:
                anc = _get_selected()
                seg = find_nearest_segment((x, y), state["lsd_segs"])  # type: ignore[arg-type]
                if anc is not None and seg is not None:
                    if tracker.snap_anchor_to_line(anc, seg, fw, fh):
                        print(f"[SNAP #{anc.anchor_id}] yaw={anc.uv_yaw_deg:.1f} deg")
                state["mode"] = "NORMAL"
            return

        # NORMAL mode: drag corner handle, drag body, or 1-click new anchor.
        if event == cv2.EVENT_LBUTTONDOWN:
            vis_list: list[tuple[WallAnchor, np.ndarray, float]] = state["latest_visible"]  # type: ignore[assignment]
            hit_anc, hit_type, _ = tracker.hit_test(float(x), float(y), vis_list)
            if hit_anc is not None:
                state["selected_id"] = hit_anc.anchor_id
                uv = hit_anc.screen_to_plane_uv(float(x), float(y), fw, fh)
                if uv is not None:
                    state["drag_mode"] = hit_type
                    state["drag_uv_prev"] = uv
                    return
            state["pending_click"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            dmode = str(state["drag_mode"])
            if dmode != "none":
                anc = _get_selected()
                if anc is not None:
                    uv = anc.screen_to_plane_uv(float(x), float(y), fw, fh)
                    if uv is not None:
                        if dmode == "body" and state["drag_uv_prev"] is not None:
                            delta = uv - state["drag_uv_prev"]  # type: ignore[operator]
                            tracker.move_anchor_uv(anc, float(delta[0]), float(delta[1]))
                            state["drag_uv_prev"] = uv
                        elif dmode == "corner":
                            tracker.resize_anchor_to_uv(anc, uv)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag_mode"] = "none"
            state["drag_uv_prev"] = None

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _on_mouse)

    prev_t = time.perf_counter()
    fps_ema = 0.0

    while True:
        if not state["frozen"]:
            ok, live = cap.read()
            if not ok or live is None:
                break
            frame = live
        else:
            frame = state["frozen_frame"]  # type: ignore[assignment]

        h, w = frame.shape[:2]
        state["frame_wh"] = (w, h)

        now = time.perf_counter()
        dt = max(now - prev_t, 1e-4)
        prev_t = now
        fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 / dt)

        if state["pending_click"] is not None and state["mode"] == "NORMAL":
            click_xy = state["pending_click"]
            state["pending_click"] = None
            anc = tracker.add_anchor(
                frame,
                click_xy,  # type: ignore[arg-type]
                poster_aspect,
                edge_snap=bool(state["edge_snap"]),
                patch_radius=args.patch_radius,
            )
            state["selected_id"] = anc.anchor_id
            print(f"[LOCK #{anc.anchor_id}] {anc.surface_type} | {anc.edge_mode}")

        visible = tracker.update(frame, dt=dt) if not state["frozen"] else tracker.update(frame, dt=0.033)
        state["latest_visible"] = visible
        sel_anc = _get_selected()

        vis = frame.copy()
        for anc, quad, opacity in visible:
            is_sel = sel_anc is not None and anc.anchor_id == sel_anc.anchor_id
            bcol = (0, 255, 255) if is_sel else (0, 220, 140)
            vis = warp_poster_with_opacity(
                vis,
                poster_bgr,
                quad,
                opacity=opacity,
                draw_border=bool(state["show_debug"]) or is_sel,
                border_color=bcol,
            )
            if is_sel:
                for c_pt in quad:
                    cv2.circle(vis, (int(round(c_pt[0])), int(round(c_pt[1]))), 6, (0, 255, 255), -1)
                    cv2.circle(vis, (int(round(c_pt[0])), int(round(c_pt[1]))), 7, (20, 20, 20), 1)
            if state["show_debug"] and anc.cage_corners_ref_track is not None:
                cage_live = cv2.perspectiveTransform(
                    anc.cage_corners_ref_track.reshape(-1, 1, 2), anc.h_current
                ).reshape(4, 2)
                cage_live[:, 0] *= w / float(max(tracker.track_w, 1))
                cage_live[:, 1] *= h / float(max(tracker.track_h, 1))
                cv2.polylines(vis, [np.round(cage_live).astype(np.int32)], True, (255, 220, 0), 1, cv2.LINE_AA)

        mode = str(state["mode"])
        if mode in ("MARK_CAGE", "SNAP_LINE"):
            segs: np.ndarray = state["lsd_segs"]  # type: ignore[assignment]
            for sx1, sy1, sx2, sy2 in segs:
                cv2.line(vis, (int(sx1), int(sy1)), (int(sx2), int(sy2)), (180, 120, 40), 1, cv2.LINE_AA)
            mx, my = state["mouse_xy"]  # type: ignore[misc]
            if mode == "MARK_CAGE":
                for px, py in state["lsd_pts"]:  # type: ignore[attr-defined]
                    cv2.circle(vis, (int(px), int(py)), 2, (255, 220, 0), -1)
                snapped, did_snap = snap_point_to_targets(
                    (mx, my), state["lsd_pts"], segs  # type: ignore[arg-type]
                )
                cv2.circle(vis, snapped, 10, (0, 255, 255) if did_snap else (180, 180, 180), 2)
                pts: list[tuple[int, int]] = state["cage_pts"]  # type: ignore[assignment]
                for i, pt in enumerate(pts):
                    cv2.circle(vis, pt, 6, (0, 255, 0), -1)
                    if i > 0:
                        cv2.line(vis, pts[i - 1], pt, (0, 255, 0), 2, cv2.LINE_AA)
                if pts:
                    cv2.line(vis, pts[-1], snapped, (0, 255, 255), 1, cv2.LINE_AA)
            else:
                near_seg = find_nearest_segment((mx, my), segs)
                if near_seg is not None:
                    cv2.line(
                        vis,
                        (int(near_seg[0]), int(near_seg[1])),
                        (int(near_seg[2]), int(near_seg[3])),
                        (0, 255, 255),
                        3,
                        cv2.LINE_AA,
                    )
        elif state["show_debug"] and tracker.anchors:
            sx = w / float(max(tracker.track_w, 1))
            sy = h / float(max(tracker.track_h, 1))
            for pt in tracker.last_lk_vis_pts[::2]:
                cv2.circle(vis, (int(pt[0] * sx), int(pt[1] * sy)), 2, (255, 220, 0), -1)

        cv2.rectangle(vis, (0, 0), (w, 56), (14, 14, 14), -1)
        still_tag = "STILL" if tracker.is_still else "TRACKING"
        kf_count = len(sel_anc.keyframes) if sel_anc is not None else 0
        status_col = (0, 255, 255) if mode != "NORMAL" else ((0, 255, 140) if visible else (0, 180, 255))
        cv2.putText(
            vis,
            f"Lab 4 [{mode}] | {len(visible)}/{len(tracker.anchors)} Locked | {still_tag} | KFs:{kf_count} | FPS:{fps_ema:.0f}",
            (12, 24),
            cv2.FONT_HERSHEY_DUPLEX,
            0.52,
            status_col,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            "Drag=Move/Resize | [M]=4-Corner Cage | [S]=SnapLine | [I/J/K/L]=Nudge | [[/]]=Yaw | [SPACE]=Freeze | [Q]=Quit",
            (12, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key == 27:  # ESC cancels active edit mode first, or quits if in NORMAL.
            if state["mode"] != "NORMAL":
                state["mode"] = "NORMAL"
                state["cage_pts"] = []
                state["frozen"] = False
            else:
                break
        elif key == ord(" "):
            if state["mode"] == "NORMAL":
                state["frozen"] = not state["frozen"]
                if state["frozen"]:
                    state["frozen_frame"] = frame.copy()
        elif key in (ord("m"), ord("M")):
            state["mode"] = "MARK_CAGE"
            state["frozen"] = True
            state["frozen_frame"] = frame.copy()
            state["cage_pts"] = []
            segs, snap_pts = compute_lsd_snap_targets(frame)
            state["lsd_segs"] = segs
            state["lsd_pts"] = snap_pts
        elif key in (ord("s"), ord("S")):
            if sel_anc is not None:
                state["mode"] = "SNAP_LINE"
                segs, snap_pts = compute_lsd_snap_targets(frame)
                state["lsd_segs"] = segs
                state["lsd_pts"] = snap_pts
        elif key in (ord("d"), ord("D")):
            state["show_debug"] = not state["show_debug"]
        elif key in (ord("e"), ord("E")):
            state["edge_snap"] = not state["edge_snap"]
        elif key in (ord("+"), ord("=")):
            tracker.adjust_size(1.12, sel_anc)
        elif key in (ord("-"), ord("_")):
            tracker.adjust_size(0.89, sel_anc)
        elif key == ord("["):
            tracker.adjust_yaw(-5.0, sel_anc)
        elif key == ord("]"):
            tracker.adjust_yaw(5.0, sel_anc)
        elif key in (ord("i"), ord("I")) and sel_anc is not None:
            tracker.move_anchor_uv(sel_anc, 0.0, 0.06)
        elif key in (ord("k"), ord("K")) and sel_anc is not None:
            tracker.move_anchor_uv(sel_anc, 0.0, -0.06)
        elif key in (ord("j"), ord("J")) and sel_anc is not None:
            tracker.move_anchor_uv(sel_anc, -0.06, 0.0)
        elif key in (ord("l"), ord("L")) and sel_anc is not None:
            tracker.move_anchor_uv(sel_anc, 0.06, 0.0)
        elif key in (ord("u"), ord("U")):
            tracker.undo_last()
        elif key in (ord("c"), ord("C")):
            tracker.clear_all()
            state["selected_id"] = None

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
