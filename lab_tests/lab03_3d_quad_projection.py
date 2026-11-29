"""Lab 3: Room "Up" Vector (LSD) + Unified 3D Wall/Ground Quad Projection.

Combines Depth Anything V2 plane normals (Lab 2) with LSD vertical-line
gravity refinement to build an orthonormal 3D surface basis (u, v, n) for
BOTH angled walls (plumb hanging posters) and grounds/floors (flat decals).
Projects 4 metric 3D corners back through K and warps a real poster image.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from lab00_camera_check import estimate_intrinsics, parse_source
from lab01_depth_anything_v2 import DEFAULT_MODEL_PATH, DepthAnythingV2ONNX
from lab02_3d_plane_normal import (
    _draw_parallel_plane_grid,
    classify_surface,
    disparity_to_pseudo_depth,
    fit_plane_ransac,
    refine_plane_with_edges,
)

_DEFAULT_POSTER = (
    _LAB_DIR.parent / "Virtual_Ad_Visualizer_using_mobile_app" / "assets" / "ad_sponsor1.png"
)


def _rodrigues_rotate(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate vector vec around unit axis by angle_rad."""
    if abs(angle_rad) < 1e-9:
        return vec
    k = axis / max(float(np.linalg.norm(axis)), 1e-8)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return vec * cos_a + np.cross(k, vec) * sin_a + k * float(np.dot(k, vec)) * (1.0 - cos_a)


def build_surface_basis(
    normal: np.ndarray,
    surface_type: str,
    g_up: np.ndarray,
    yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal (u, v) axes lying in the 3D surface plane."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-8)
    if surface_type == "GROUND":
        z_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_proj = z_cam - float(np.dot(z_cam, n)) * n
        if float(np.linalg.norm(v_proj)) < 1e-5:
            v_proj = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        v = v_proj / max(float(np.linalg.norm(v_proj)), 1e-8)
        u = np.cross(v, n)
        u /= max(float(np.linalg.norm(u)), 1e-8)
        if u[0] < 0.0:
            u = -u
        v = np.cross(n, u)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        if abs(yaw_deg) > 1e-4:
            rad = math.radians(yaw_deg)
            u = _rodrigues_rotate(u, n, rad)
            v = _rodrigues_rotate(v, n, rad)
        return u, v

    # WALL / tilted vertical surface: u is horizontal along wall, v is vertical up along wall.
    u = np.cross(n, g_up)
    if float(np.linalg.norm(u)) < 1e-5:
        u = np.cross(n, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    u /= max(float(np.linalg.norm(u)), 1e-8)
    if u[0] < 0.0:
        u = -u
    v = np.cross(u, n)
    v /= max(float(np.linalg.norm(v)), 1e-8)
    if v[1] > 0.0:
        v = -v
    return u, v


def project_3d_quad(
    p0: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    k_mat: np.ndarray,
    width_3d: float,
    height_3d: float,
) -> np.ndarray | None:
    """Project 4 metric 3D poster corners (TL, TR, BR, BL) to 2D pixel coordinates."""
    hw = 0.5 * width_3d
    hh = 0.5 * height_3d
    corners_3d = [
        p0 - hw * u_axis + hh * v_axis,  # TL
        p0 + hw * u_axis + hh * v_axis,  # TR
        p0 + hw * u_axis - hh * v_axis,  # BR
        p0 - hw * u_axis - hh * v_axis,  # BL
    ]
    pts_2d: list[list[float]] = []
    for c3 in corners_3d:
        if c3[2] <= 0.05:
            return None
        proj = k_mat @ c3
        pts_2d.append([float(proj[0] / proj[2]), float(proj[1] / proj[2])])
    return np.array(pts_2d, dtype=np.float32)


def warp_poster_onto_frame(
    frame: np.ndarray,
    poster_bgr: np.ndarray,
    dst_quad: np.ndarray,
) -> np.ndarray:
    """Warp poster_bgr onto dst_quad (TL, TR, BR, BL) with soft 1-px edge feathering."""
    fh, fw = frame.shape[:2]
    ph, pw = poster_bgr.shape[:2]
    src_quad = np.array(
        [[0.0, 0.0], [pw - 1.0, 0.0], [pw - 1.0, ph - 1.0], [0.0, ph - 1.0]],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)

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
    alpha = cv2.GaussianBlur(warped_mask, (3, 3), 0).astype(np.float32) / 255.0
    alpha_3 = alpha[:, :, None]

    out = frame.astype(np.float32) * (1.0 - alpha_3) + warped_poster.astype(np.float32) * alpha_3
    res = np.clip(out, 0, 255).astype(np.uint8)
    cv2.polylines(res, [dst_quad.astype(np.int32)], True, (0, 255, 180), 2, cv2.LINE_AA)
    return res


def _load_poster(poster_path: Path) -> np.ndarray:
    if poster_path.exists():
        img = cv2.imread(str(poster_path))
        if img is not None:
            return img
    # Fallback generated banner if asset is missing.
    banner = np.full((360, 640, 3), (35, 35, 180), dtype=np.uint8)
    cv2.rectangle(banner, (14, 14), (626, 346), (245, 245, 245), 6)
    cv2.putText(banner, "3D WALL / GROUND AD", (60, 195), cv2.FONT_HERSHEY_DUPLEX, 1.35, (255, 255, 255), 3)
    return banner


def _draw_debug_overlay(
    vis: np.ndarray,
    k_mat: np.ndarray,
    plane: dict[str, object],
    surface_type: str,
    g_up: np.ndarray,
    click_xy: tuple[int, int],
) -> None:
    """Draw Lab 2's RANSAC patch, 3D cyan grid, LSD lines, normal arrow, and color legend."""
    h, w = vis.shape[:2]

    # Green RANSAC inlier patch box + tint
    x0, y0, x1, y1 = plane["patch_box"]  # type: ignore[misc]
    mask = plane["inlier_mask_patch"]  # type: ignore[assignment]
    roi = vis[y0:y1, x0:x1]
    green_tint = np.zeros_like(roi)
    green_tint[:, :] = (0, 220, 60)
    blended = cv2.addWeighted(roi, 0.72, green_tint, 0.28, 0.0)
    roi[mask] = blended[mask]
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 60), 1)

    for px1, py1, px2, py2 in plane.get("all_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (px1, py1), (px2, py2), (180, 120, 40), 1, cv2.LINE_AA)
    for px1, py1, px2, py2 in plane.get("vert_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (px1, py1), (px2, py2), (255, 0, 220), 1, cv2.LINE_AA)
    for px1, py1, px2, py2 in plane.get("wall_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (px1, py1), (px2, py2), (0, 255, 255), 2, cv2.LINE_AA)

    normal: np.ndarray = plane["normal"]  # type: ignore[assignment]
    p0: np.ndarray = plane["p0"]  # type: ignore[assignment]
    _draw_parallel_plane_grid(vis, k_mat, p0, normal, surface_type, g_up=g_up)

    arrow_len = float(np.linalg.norm(p0)) * 0.28
    p_tip = p0 + normal * arrow_len
    proj0 = k_mat @ p0
    proj1 = k_mat @ p_tip
    pt0 = (int(round(proj0[0] / max(proj0[2], 1e-5))), int(round(proj0[1] / max(proj0[2], 1e-5))))
    pt1 = (int(round(proj1[0] / max(proj1[2], 1e-5))), int(round(proj1[1] / max(proj1[2], 1e-5))))
    cv2.circle(vis, click_xy, 5, (0, 255, 255), -1)
    cv2.arrowedLine(vis, pt0, pt1, (0, 120, 255), 3, cv2.LINE_AA, tipLength=0.22)

    cv2.rectangle(vis, (0, h - 26), (w, h), (14, 14, 14), -1)
    cv2.putText(
        vis,
        "Lines: Blue=All LSD | Magenta=Vertical | Yellow=Wall-Snapped | Cyan=3D Grid | Orange=Normal",
        (12, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )


class _OneEuroFilter:
    """Adaptive low-pass filter that eliminates micro-jitter when still without lagging motion."""

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float | None = None

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def __call__(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        now = time.perf_counter() if t is None else t
        x_f = x.astype(np.float64, copy=True)
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x_f
            self.dx_prev = np.zeros_like(x_f)
            self.t_prev = now
            return x.copy()

        dt = max(now - self.t_prev, 1e-4)
        self.t_prev = now
        dx = (x_f - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev  # type: ignore[operator]
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x_f + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat.astype(x.dtype)


def _render_click_poster(
    frame: np.ndarray,
    model: DepthAnythingV2ONNX,
    poster_bgr: np.ndarray,
    click_xy: tuple[int, int],
    scale_mult: float,
    yaw_deg: float,
    patch_radius: int,
    edge_snap: bool = True,
    show_debug: bool = True,
    quad_filter: _OneEuroFilter | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    h, w = frame.shape[:2]
    k_mat = estimate_intrinsics(w, h)
    disp = model.predict(frame)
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

    normal: np.ndarray = plane["normal"]  # type: ignore[assignment]
    p0: np.ndarray = plane["p0"]  # type: ignore[assignment]
    u_axis, v_axis = build_surface_basis(normal, surf, g_up, yaw_deg=yaw_deg)

    aspect = poster_bgr.shape[1] / float(max(poster_bgr.shape[0], 1))
    # Scale physical width proportional to camera distance so poster has consistent screen size.
    width_3d = float(np.linalg.norm(p0)) * 0.24 * scale_mult
    height_3d = width_3d / max(aspect, 1e-4)

    quad = project_3d_quad(p0, u_axis, v_axis, k_mat, width_3d, height_3d)
    if quad is None:
        return frame.copy(), {"surface": surf, "edge_mode": edge_mode, "quad": None}
    if quad_filter is not None:
        quad = quad_filter(quad)

    out = warp_poster_onto_frame(frame, poster_bgr, quad)
    if show_debug:
        _draw_debug_overlay(out, k_mat, plane, surf, g_up, click_xy)

    cv2.rectangle(out, (0, 0), (w, 60), (14, 14, 14), -1)
    cv2.putText(
        out,
        f"Lab 3: {surf} 3D Quad | {edge_mode} | Scale={scale_mult:.2f} | Yaw={yaw_deg:.0f} deg",
        (12, 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.52,
        (0, 255, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "Click=Place [SPACE]=Freeze [E]=EdgeSnap [D]=DebugLines [+/-]=Size [[/]]=Yaw [C]=Clear [Q]=Quit",
        (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return out, {"surface": surf, "edge_mode": edge_mode, "quad": quad, "normal": normal}


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 3: Unified 3D wall/ground quad projection")
    parser.add_argument("--source", default="0", help="Camera index or stream URL")
    parser.add_argument("--poster", type=Path, default=_DEFAULT_POSTER, help="Poster image path")
    parser.add_argument("--image", type=Path, default=None, help="Optional single image path")
    parser.add_argument("--click", type=str, default=None, help="Click coordinates 'x,y' for image mode")
    parser.add_argument("--save-out", type=Path, default=None, help="Optional output path for image mode")
    parser.add_argument("--no-gui", action="store_true", help="Headless execution (requires --image)")
    parser.add_argument("--patch-radius", type=int, default=45, help="Patch radius in pixels for RANSAC")
    parser.add_argument("--input-size", type=int, default=518, help="Depth model input size (e.g. 280, 392, 518)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="ONNX model path")
    args = parser.parse_args()

    poster_bgr = _load_poster(args.poster)
    model = DepthAnythingV2ONNX(model_path=args.model, input_size=args.input_size)

    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            print(f"[ERROR] Could not read image: {args.image}")
            return 1
        h, w = bgr.shape[:2]
        if args.click:
            parts = args.click.split(",")
            click_xy = (int(parts[0].strip()), int(parts[1].strip()))
        else:
            click_xy = (w // 2, h // 2)
        out, info = _render_click_poster(
            bgr,
            model,
            poster_bgr,
            click_xy,
            1.0,
            0.0,
            args.patch_radius,
            edge_snap=True,
            show_debug=True,
        )
        print(
            f"[INFO] Surface={info['surface']} | {info['edge_mode']} | "
            f"Quad={None if info['quad'] is None else info['quad'].round(1).tolist()}"
        )
        if args.save_out is not None:
            args.save_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_out), out)
            print(f"[INFO] Saved visualization to {args.save_out}")
        if not args.no_gui:
            cv2.imshow("Lab 3 - 3D Wall/Ground Quad Projection", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    if args.no_gui:
        print("[ERROR] --no-gui requires --image.")
        return 1

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source: {args.source}")
        return 1

    window_name = "Lab 3 - 3D Wall/Ground Quad Projection"
    quad_filter = _OneEuroFilter(min_cutoff=0.8, beta=0.02)
    state: dict[str, object] = {
        "frozen": False,
        "frozen_frame": None,
        "click": None,
        "scale": 1.0,
        "yaw": 0.0,
        "edge_snap": True,
        "show_debug": True,
        "cached_render": None,
    }

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)
            state["cached_render"] = None
            quad_filter.reset()

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _on_mouse)

    while True:
        if not state["frozen"]:
            ok, live = cap.read()
            if not ok or live is None:
                break
            frame = live
        else:
            frame = state["frozen_frame"]  # type: ignore[assignment]

        if state["click"] is not None:
            if not state["frozen"] or state["cached_render"] is None:
                rendered, _ = _render_click_poster(
                    frame,
                    model,
                    poster_bgr,
                    state["click"],  # type: ignore[arg-type]
                    float(state["scale"]),  # type: ignore[arg-type]
                    float(state["yaw"]),  # type: ignore[arg-type]
                    args.patch_radius,
                    edge_snap=bool(state["edge_snap"]),
                    show_debug=bool(state["show_debug"]),
                    quad_filter=None if state["frozen"] else quad_filter,
                )
                state["cached_render"] = rendered
            vis = state["cached_render"]  # type: ignore[assignment]
        else:
            vis = frame.copy()
            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 40), (14, 14, 14), -1)
            cv2.putText(
                vis,
                "Lab 3: Left-Click an angled wall or floor/ground to project 3D poster | [SPACE]=Freeze | [Q]=Quit",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.imshow(window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord(" "):
            state["frozen"] = not state["frozen"]
            if state["frozen"]:
                state["frozen_frame"] = frame.copy()
                state["cached_render"] = None
        elif key in (ord("c"), ord("C")):
            state["click"] = None
            state["cached_render"] = None
            quad_filter.reset()
        elif key in (ord("+"), ord("=")):
            state["scale"] = min(3.0, float(state["scale"]) * 1.12)  # type: ignore[arg-type]
            state["cached_render"] = None
            quad_filter.reset()
        elif key in (ord("-"), ord("_")):
            state["scale"] = max(0.25, float(state["scale"]) * 0.89)  # type: ignore[arg-type]
            state["cached_render"] = None
            quad_filter.reset()
        elif key == ord("["):
            state["yaw"] = float(state["yaw"]) - 10.0  # type: ignore[arg-type]
            state["cached_render"] = None
            quad_filter.reset()
        elif key == ord("]"):
            state["yaw"] = float(state["yaw"]) + 10.0  # type: ignore[arg-type]
            state["cached_render"] = None
            quad_filter.reset()
        elif key in (ord("e"), ord("E")):
            state["edge_snap"] = not state["edge_snap"]
            state["cached_render"] = None
        elif key in (ord("d"), ord("D")):
            state["show_debug"] = not state["show_debug"]
            state["cached_render"] = None

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
