"""Lab 2: 1-Click 3D Wall / Ground Plane Fitting & Surface Normal Estimation.

Click anywhere on an angled wall or floor/ground. Unprojects a local patch
of Depth Anything V2 pseudo-depth into 3D points via approximate intrinsics K,
runs 3D RANSAC plane fitting (n . P + d = 0), refines with SVD on inliers,
and classifies the surface as WALL or GROUND.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from lab00_camera_check import estimate_intrinsics, parse_source
from lab01_depth_anything_v2 import DEFAULT_MODEL_PATH, DepthAnythingV2ONNX


def disparity_to_pseudo_depth(disp: np.ndarray) -> np.ndarray:
    """Convert relative inverse depth (disparity) to positive pseudo-depth Z."""
    p2, p98 = np.percentile(disp, [2.0, 98.0])
    scale = max(float(p98 - p2), 1e-6)
    disp_norm = (disp.astype(np.float64) - float(p2)) / scale
    # Keep disparity strictly positive so Z = 1 / (disp_norm + offset) never blows up.
    return 1.0 / (np.clip(disp_norm, 0.05, 1.5) + 0.25)


def fit_plane_ransac(
    depth_z: np.ndarray,
    k_mat: np.ndarray,
    click_xy: tuple[int, int],
    patch_radius: int = 45,
    iters: int = 200,
    dist_thresh: float = 0.03,
) -> dict[str, object]:
    """Fit a 3D plane n . P + d = 0 around click_xy using RANSAC + SVD refinement."""
    h, w = depth_z.shape[:2]
    cx, cy = int(np.clip(click_xy[0], 0, w - 1)), int(np.clip(click_xy[1], 0, h - 1))

    x0 = max(0, cx - patch_radius)
    x1 = min(w, cx + patch_radius + 1)
    y0 = max(0, cy - patch_radius)
    y1 = min(h, cy + patch_radius + 1)

    us, vs = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    zs = depth_z[y0:y1, x0:x1].astype(np.float64)

    # Subsample slightly if patch is large so RANSAC stays instantaneous (<5 ms).
    u_flat = us.ravel()
    v_flat = vs.ravel()
    z_flat = zs.ravel()

    k_inv = np.linalg.inv(k_mat)
    pix_hom = np.vstack([u_flat, v_flat, np.ones_like(u_flat)])
    rays = (k_inv @ pix_hom).T
    pts_3d = rays * z_flat[:, None]

    if len(pts_3d) < 12:
        raise ValueError("Patch too small for 3D plane fitting.")

    rng = np.random.default_rng(42)
    best_inliers = np.zeros(len(pts_3d), dtype=bool)
    best_count = 0

    for _ in range(iters):
        idx = rng.choice(len(pts_3d), size=3, replace=False)
        p0, p1, p2 = pts_3d[idx[0]], pts_3d[idx[1]], pts_3d[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = float(np.linalg.norm(n))
        if norm_n < 1e-8:
            continue
        n /= norm_n
        d = -float(np.dot(n, p0))
        dists = np.abs(pts_3d @ n + d)
        inliers = dists < dist_thresh
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_count < 6:
        best_inliers = np.ones(len(pts_3d), dtype=bool)

    inlier_pts = pts_3d[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n_refined = vh[-1]
    n_refined = n_refined / max(float(np.linalg.norm(n_refined)), 1e-8)

    # Orient normal toward the camera (opposite the view ray from camera origin to click point).
    click_ray = k_inv @ np.array([float(cx), float(cy), 1.0], dtype=np.float64)
    click_ray /= max(float(np.linalg.norm(click_ray)), 1e-8)
    if float(np.dot(n_refined, click_ray)) > 0.0:
        n_refined = -n_refined

    d_refined = -float(np.dot(n_refined, centroid))

    # Intersect the click ray with the fitted plane for a clean anchor P_0 on the plane.
    denom = float(np.dot(n_refined, click_ray))
    if abs(denom) > 1e-6:
        t_hit = -d_refined / denom
        p0_anchor = click_ray * max(t_hit, 0.2)
    else:
        p0_anchor = click_ray * float(depth_z[cy, cx])

    inlier_mask_patch = best_inliers.reshape((y1 - y0, x1 - x0))
    return {
        "normal": n_refined,
        "p0": p0_anchor,
        "d": d_refined,
        "inlier_mask_patch": inlier_mask_patch,
        "patch_box": (x0, y0, x1, y1),
        "inlier_ratio": float(np.mean(best_inliers)),
    }


def classify_surface(
    normal: np.ndarray,
    g_up: np.ndarray | None = None,
    ground_thresh: float = 0.85,
) -> tuple[str, float]:
    """Classify a 3D plane normal as GROUND or WALL using alignment with gravity-up."""
    if g_up is None:
        g_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    g_unit = g_up / max(float(np.linalg.norm(g_up)), 1e-8)
    abs_dot = abs(float(np.dot(normal, g_unit)))
    surface_type = "GROUND" if abs_dot >= ground_thresh else "WALL"
    return surface_type, abs_dot


def _detect_line_segments(gray: np.ndarray) -> np.ndarray:
    """Detect 2D line segments using LSD with a HoughLinesP fallback."""
    if hasattr(cv2, "createLineSegmentDetector"):
        lsd = cv2.createLineSegmentDetector(0)
        lines, _, _, _ = lsd.detect(gray)
        if lines is not None and len(lines) > 0:
            return lines.reshape(-1, 4)

    edges = cv2.Canny(gray, 50, 150)
    hough = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=50, minLineLength=40, maxLineGap=10)
    if hough is None or len(hough) == 0:
        return np.empty((0, 4), dtype=np.float32)
    return hough.reshape(-1, 4).astype(np.float32)


def refine_plane_with_edges(
    bgr_frame: np.ndarray,
    k_mat: np.ndarray,
    plane: dict[str, object],
    surface_type: str,
    click_xy: tuple[int, int],
) -> dict[str, object]:
    """Layer LSD architectural edges/corners onto Depth Anything V2's 3D plane."""
    h, w = bgr_frame.shape[:2]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    segs = _detect_line_segments(gray)
    k_inv = np.linalg.inv(k_mat)

    n_depth: np.ndarray = plane["normal"]  # type: ignore[assignment]
    g_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    vert_segs: list[tuple[int, int, int, int]] = []
    wall_segs: list[tuple[int, int, int, int]] = []

    if len(segs) == 0:
        out = dict(plane)
        out.update({"g_up": g_up, "vert_segs": vert_segs, "wall_segs": wall_segs, "edge_mode": "DEPTH ONLY"})
        return out

    min_len = 0.06 * float(min(h, w))
    vert_planes: list[np.ndarray] = []
    non_vert: list[tuple[float, float, float, float, float]] = []

    for x1, y1, x2, y2 in segs:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang_vert = math.degrees(math.atan2(abs(dx), max(abs(dy), 1e-6)))
        if ang_vert <= 20.0:
            r1 = k_inv @ np.array([float(x1), float(y1), 1.0], dtype=np.float64)
            r2 = k_inv @ np.array([float(x2), float(y2), 1.0], dtype=np.float64)
            pn = np.cross(r1, r2)
            pn_norm = float(np.linalg.norm(pn))
            if pn_norm > 1e-8:
                vert_planes.append((pn / pn_norm) * length)
                vert_segs.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
        elif ang_vert >= 28.0:
            non_vert.append((float(x1), float(y1), float(x2), float(y2), length))

    has_vert = False
    if len(vert_planes) >= 2:
        _, _, vh = np.linalg.svd(np.vstack(vert_planes), full_matrices=False)
        vp_dir = vh[-1] / max(float(np.linalg.norm(vh[-1])), 1e-8)
        if vp_dir[1] > 0.0:
            vp_dir = -vp_dir
        if abs(float(vp_dir[1])) >= 0.70:
            g_up = vp_dir
            has_vert = True

    n_refined = n_depth.copy()
    edge_mode = "DEPTH + VERT" if has_vert else "DEPTH ONLY"

    if surface_type == "WALL" and len(non_vert) > 0:
        u_depth = np.cross(n_depth, g_up)
        if float(np.linalg.norm(u_depth)) > 1e-5:
            u_depth /= float(np.linalg.norm(u_depth))
            if u_depth[0] < 0.0:
                u_depth = -u_depth

            cx, _ = click_xy
            u_accum = np.zeros(3, dtype=np.float64)
            total_w = 0.0
            for x1, y1, x2, y2, length in non_vert:
                mid_x = 0.5 * (x1 + x2)
                if abs(mid_x - cx) > 0.38 * w:
                    continue
                r1 = k_inv @ np.array([x1, y1, 1.0], dtype=np.float64)
                r2 = k_inv @ np.array([x2, y2, 1.0], dtype=np.float64)
                m = np.cross(r1, r2)
                m_norm = float(np.linalg.norm(m))
                if m_norm < 1e-8:
                    continue
                m /= m_norm
                # Horizontal 3D direction of this edge assuming it lies on a vertical wall:
                d_3d = np.cross(m, g_up)
                d_norm = float(np.linalg.norm(d_3d))
                if d_norm < 1e-6:
                    continue
                d_3d /= d_norm
                if float(np.dot(d_3d, u_depth)) < 0.0:
                    d_3d = -d_3d
                # Gate: only accept edges that agree with Depth Anything V2's wall plane (~< 20 deg off plane).
                if abs(float(np.dot(d_3d, n_depth))) > 0.35:
                    continue
                u_accum += d_3d * length
                total_w += length
                wall_segs.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))

            if total_w > 0.0 and float(np.linalg.norm(u_accum)) > 1e-6:
                u_edge = u_accum / float(np.linalg.norm(u_accum))
                # Blend strongly toward physical wall edges while keeping depth stability.
                u_fused = 0.80 * u_edge + 0.20 * u_depth
                u_fused /= max(float(np.linalg.norm(u_fused)), 1e-8)
                n_cand = np.cross(g_up, u_fused)
                n_cand /= max(float(np.linalg.norm(n_cand)), 1e-8)
                click_ray = k_inv @ np.array([float(click_xy[0]), float(click_xy[1]), 1.0], dtype=np.float64)
                if float(np.dot(n_cand, click_ray)) > 0.0:
                    n_cand = -n_cand
                n_refined = n_cand
                edge_mode = f"DEPTH + EDGES ({len(wall_segs)} wall, {len(vert_segs)} vert)"

    out = dict(plane)
    out["normal"] = n_refined
    out["g_up"] = g_up
    out["all_segs"] = [
        (int(round(s[0])), int(round(s[1])), int(round(s[2])), int(round(s[3])))
        for s in segs
        if math.hypot(float(s[2] - s[0]), float(s[3] - s[1])) >= min_len
    ]
    out["vert_segs"] = vert_segs
    out["wall_segs"] = wall_segs
    out["edge_mode"] = edge_mode
    return out


def _draw_parallel_plane_grid(
    vis: np.ndarray,
    k_mat: np.ndarray,
    p0: np.ndarray,
    normal: np.ndarray,
    surface_type: str,
    g_up: np.ndarray | None = None,
    grid_steps: int = 4,
) -> None:
    """Draw a 3D wireframe grid lying parallel to the detected wall or ground plane."""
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
    else:
        g_vec = g_up if g_up is not None else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        u = np.cross(n, g_vec)
        if float(np.linalg.norm(u)) < 1e-5:
            u = np.cross(n, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        u /= max(float(np.linalg.norm(u)), 1e-8)
        if u[0] < 0.0:
            u = -u
        v = np.cross(u, n)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        if v[1] > 0.0:
            v = -v

    half_size = float(np.linalg.norm(p0)) * 0.24

    def _proj(pt3: np.ndarray) -> tuple[int, int] | None:
        if pt3[2] <= 0.05:
            return None
        p2 = k_mat @ pt3
        return int(round(p2[0] / p2[2])), int(round(p2[1] / p2[2]))

    # Translucent cyan fill on the 3D plane quad
    corners_3d = [
        p0 - half_size * u + half_size * v,
        p0 + half_size * u + half_size * v,
        p0 + half_size * u - half_size * v,
        p0 - half_size * u - half_size * v,
    ]
    corners_2d = [_proj(c) for c in corners_3d]
    if all(c is not None for c in corners_2d):
        poly = np.array(corners_2d, dtype=np.int32)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [poly], (255, 220, 0))
        cv2.addWeighted(overlay, 0.22, vis, 0.78, 0.0, vis)
        cv2.polylines(vis, [poly], True, (255, 230, 0), 2, cv2.LINE_AA)

    # Interior grid lines parallel to u and v
    for i in range(1, grid_steps):
        t = -half_size + (2.0 * half_size * i) / grid_steps
        a1, a2 = _proj(p0 + t * u - half_size * v), _proj(p0 + t * u + half_size * v)
        if a1 is not None and a2 is not None:
            cv2.line(vis, a1, a2, (255, 230, 0), 1, cv2.LINE_AA)
        b1, b2 = _proj(p0 - half_size * u + t * v), _proj(p0 + half_size * u + t * v)
        if b1 is not None and b2 is not None:
            cv2.line(vis, b1, b2, (255, 230, 0), 1, cv2.LINE_AA)


def draw_plane_result(
    frame: np.ndarray,
    k_mat: np.ndarray,
    click_xy: tuple[int, int],
    plane: dict[str, object],
    surface_type: str,
) -> np.ndarray:
    """Visualize plane inliers, parallel 3D grid, 3D surface normal arrow, and tilt readout."""
    vis = frame.copy()
    x0, y0, x1, y1 = plane["patch_box"]  # type: ignore[misc]
    mask = plane["inlier_mask_patch"]  # type: ignore[assignment]
    normal: np.ndarray = plane["normal"]  # type: ignore[assignment]
    p0: np.ndarray = plane["p0"]  # type: ignore[assignment]
    inlier_ratio: float = plane["inlier_ratio"]  # type: ignore[assignment]

    # Tint RANSAC plane inliers green inside the sampled patch.
    roi = vis[y0:y1, x0:x1]
    green_tint = np.zeros_like(roi)
    green_tint[:, :] = (0, 220, 60)
    blended = cv2.addWeighted(roi, 0.65, green_tint, 0.35, 0.0)
    roi[mask] = blended[mask]
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 60), 1)

    # Draw all detected LSD lines faintly, then highlight vertical and wall-snapped edges.
    for x1, y1, x2, y2 in plane.get("all_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (x1, y1), (x2, y2), (180, 120, 40), 1, cv2.LINE_AA)
    for x1, y1, x2, y2 in plane.get("vert_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 220), 1, cv2.LINE_AA)
    for x1, y1, x2, y2 in plane.get("wall_segs", []):  # type: ignore[attr-defined]
        cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)

    # Draw the 3D plane grid lying parallel to the detected wall or ground.
    g_up = plane.get("g_up")  # type: ignore[assignment]
    _draw_parallel_plane_grid(vis, k_mat, p0, normal, surface_type, g_up=g_up)

    # Project P_0 and P_0 + normal * arrow_len into 2D image coordinates.
    arrow_len = float(np.linalg.norm(p0)) * 0.28
    p_tip = p0 + normal * arrow_len
    proj0 = k_mat @ p0
    proj1 = k_mat @ p_tip
    pt0 = (int(round(proj0[0] / max(proj0[2], 1e-5))), int(round(proj0[1] / max(proj0[2], 1e-5))))
    pt1 = (int(round(proj1[0] / max(proj1[2], 1e-5))), int(round(proj1[1] / max(proj1[2], 1e-5))))

    cv2.circle(vis, click_xy, 5, (0, 255, 255), -1)
    cv2.arrowedLine(vis, pt0, pt1, (0, 120, 255), 3, cv2.LINE_AA, tipLength=0.22)

    # Angle between surface normal and camera optical forward vector (0, 0, -1 toward camera).
    cos_tilt = float(np.clip(np.dot(normal, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(cos_tilt))

    edge_mode = str(plane.get("edge_mode", "DEPTH ONLY"))
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 66), (14, 14, 14), -1)
    badge_col = (0, 230, 140) if surface_type == "WALL" else (255, 200, 0)
    cv2.putText(
        vis,
        f"SURFACE: {surface_type} | Tilt: {tilt_deg:.1f} deg | Inliers: {inlier_ratio * 100:.0f}% | {edge_mode}",
        (12, 26),
        cv2.FONT_HERSHEY_DUPLEX,
        0.54,
        badge_col,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Normal n=({normal[0]:+.2f},{normal[1]:+.2f},{normal[2]:+.2f}) | Click=Fit [SPACE]=Freeze [E]=EdgeSnap [Q]=Quit",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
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
    return vis


def _parse_click(raw: str) -> tuple[int, int]:
    parts = raw.split(",")
    if len(parts) != 2:
        raise ValueError(f"Expected x,y for --click, got '{raw}'")
    return int(parts[0].strip()), int(parts[1].strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 2: 1-Click 3D plane & surface normal fitting")
    parser.add_argument("--source", default="0", help="Camera index or stream URL")
    parser.add_argument("--image", type=Path, default=None, help="Optional single image path")
    parser.add_argument("--click", type=str, default=None, help="Click coordinates 'x,y' for image mode")
    parser.add_argument("--save-out", type=Path, default=None, help="Optional output path for visualization")
    parser.add_argument("--no-gui", action="store_true", help="Headless execution (requires --image)")
    parser.add_argument("--patch-radius", type=int, default=45, help="Patch radius in pixels for RANSAC")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="ONNX model path")
    args = parser.parse_args()

    model = DepthAnythingV2ONNX(model_path=args.model)

    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            print(f"[ERROR] Could not read image: {args.image}")
            return 1
        h, w = bgr.shape[:2]
        click_xy = _parse_click(args.click) if args.click else (w // 2, h // 2)
        k_mat = estimate_intrinsics(w, h)
        disp = model.predict(bgr)
        depth_z = disparity_to_pseudo_depth(disp)
        plane = fit_plane_ransac(depth_z, k_mat, click_xy, patch_radius=args.patch_radius)
        surf, abs_dot = classify_surface(plane["normal"])  # type: ignore[arg-type]
        plane = refine_plane_with_edges(bgr, k_mat, plane, surf, click_xy)
        n = plane["normal"]
        print(
            f"[INFO] Click={click_xy} | Surface={surf} (|n.g|={abs_dot:.3f}) | "
            f"n=({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}) | inliers={plane['inlier_ratio']*100:.1f}% | "
            f"mode={plane['edge_mode']}"
        )
        vis = draw_plane_result(bgr, k_mat, click_xy, plane, surf)
        if args.save_out is not None:
            args.save_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_out), vis)
            print(f"[INFO] Saved visualization to {args.save_out}")
        if not args.no_gui:
            cv2.imshow("Lab 2 - 3D Plane & Normal", vis)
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

    window_name = "Lab 2 - 3D Plane & Surface Normal"
    state: dict[str, object] = {
        "frozen": False,
        "frozen_frame": None,
        "last_click": None,
        "last_plane": None,
        "edge_snap": True,
    }

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["last_click"] = (x, y)
            state["last_plane"] = None  # Force recompute on the active frame.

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

        h, w = frame.shape[:2]
        k_mat = estimate_intrinsics(w, h)
        vis = frame.copy()

        click_xy = state["last_click"]
        if click_xy is not None:
            if not state["frozen"] or state["last_plane"] is None:
                disp = model.predict(frame)
                depth_z = disparity_to_pseudo_depth(disp)
                plane = fit_plane_ransac(depth_z, k_mat, click_xy, patch_radius=args.patch_radius)  # type: ignore[arg-type]
                surf, _ = classify_surface(plane["normal"])  # type: ignore[arg-type]
                if state["edge_snap"]:
                    plane = refine_plane_with_edges(frame, k_mat, plane, surf, click_xy)  # type: ignore[arg-type]
                state["last_plane"] = (plane, surf)
            plane, surf = state["last_plane"]  # type: ignore[misc]
            vis = draw_plane_result(frame, k_mat, click_xy, plane, surf)  # type: ignore[arg-type]
        else:
            cv2.rectangle(vis, (0, 0), (w, 40), (14, 14, 14), -1)
            cv2.putText(
                vis,
                "Lab 2: Left-Click any angled wall or floor/ground | [SPACE]=Freeze | [Q]=Quit",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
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
                state["last_plane"] = None
        elif key in (ord("e"), ord("E")):
            state["edge_snap"] = not state["edge_snap"]
            state["last_plane"] = None

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
