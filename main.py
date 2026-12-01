"""
Raptor — Unified Virtual Ad Visualizer (Lab 4 3D Lock Tracker + Broadcast Ad Engine)

Single entry point (`python main.py`) combining:
1. Lab 4 Zero-Jitter 3D Wall, Column & Ground Lock Tracker (`--mode 3d`, default):
   - 1-Click Depth Anything V2 + LSD Edge-Snap 3D plane placement on angled walls & grounds
   - [M] Manual 4-Corner Column/Wall Plane Cage with magnetic LSD edge/intersection snap
   - Interactive 3D plane editor: drag poster body to slide in 3D, drag yellow corner handles
     to resize in 3D, [S] snap orientation parallel to any clicked LSD edge, [I/J/K/L] 3D nudge
   - Always-on LK catch-up + 8-DOF USAC_MAGSAC homography + stationary deadband + One-Euro
     smoothing + Multi-Angle Keyframe Bank (up to 4 keyframes) + sub-pixel ECC relock
2. Broadcast Ad Engine (`src/cricket_ad_engine.py`):
   - Rotating sponsor banners loaded from `assets/` ([N] next ad)
   - CIELAB real-world lighting & shadow integration ([B] toggle)
   - Foreground / person occlusion masking ([O] toggle)
3. Legacy 2D Zero-Rotation Wall Anchor (`--mode 2d`, optional fallback).

Usage:
    python main.py                                  # Interactive DroidCam / webcam menu
    python main.py "http://<PHONE_IP>:4747/video"   # Direct DroidCam Wi-Fi stream
    python main.py 192.168.1.50                     # Shorthand DroidCam Wi-Fi IP
    python main.py 1                                # DroidCam USB client / virtual webcam
    python main.py --source 0 --mode 2d             # Legacy 2D zero-rotation mode
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.cricket_ad_engine import CricketAdEngine

ROOT_DIR = Path(__file__).resolve().parent
LAB_DIR = ROOT_DIR / "lab_tests"
WINDOW_NAME_3D = "Raptor Virtual Ads - 3D Wall/Ground Lock (Lab 4)"
WINDOW_NAME_2D = "Raptor Virtual Ads - Multi-Place Wall Anchor (2D)"


def normalize_camera_source(raw: str) -> int | str:
    """Convert numeric indices, shorthand DroidCam IPs, or stream URLs into a VideoCapture source."""
    val = raw.strip()
    if val.isdigit():
        return int(val)
    if "://" in val or os.path.exists(val):
        return val
    # Shorthand IP like "192.168.1.50" or "192.168.1.50:4747" -> DroidCam video endpoint
    host_part = val.split("/")[0]
    if "." in host_part and all(c.isdigit() or c in ".:" for c in host_part):
        if ":" not in host_part:
            return f"http://{host_part}:4747/video"
        return f"http://{val}/video" if "/" not in val else f"http://{val}"
    return val


def prompt_camera_source() -> int | str:
    """Interactive prompt for connecting DroidCam (Wi-Fi / USB) or a local webcam."""
    print("\nSelect Camera Connection:")
    print("  1. DroidCam Wi-Fi (e.g. http://<PHONE_IP>:4747/video)")
    print("  2. DroidCam USB Client / Laptop Webcam (Device index 0, 1, 2...)")
    choice = input("Enter choice (1 or 2, default is 1): ").strip()

    if choice == "2":
        idx = input("Enter device index (0 = laptop cam, 1 = DroidCam USB, default 1): ").strip()
        return int(idx) if idx.isdigit() else 1

    phone_ip = input("Enter Phone IP from DroidCam app (e.g. 192.168.1.50): ").strip()
    if not phone_ip:
        print("[INFO] No IP entered; falling back to camera index 0.")
        return 0
    if "://" in phone_ip:
        return phone_ip
    if ":" in phone_ip:
        return normalize_camera_source(phone_ip)
    port = input("Enter Port (default 4747): ").strip() or "4747"
    return f"http://{phone_ip}:{port}/video"


def open_camera(source: int | str) -> cv2.VideoCapture | None:
    """Open webcam or DroidCam stream with low-latency buffering."""
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # If DroidCam /video failed, automatically retry /mjpegfeed once.
    if isinstance(source, str) and source.endswith("/video"):
        alt_url = source[: -len("/video")] + "/mjpegfeed"
        print(f"[INFO] Retrying DroidCam fallback endpoint: {alt_url}")
        cap = cv2.VideoCapture(alt_url)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

    print(f"[ERROR] Could not open camera source '{source}'.")
    print("Troubleshooting tips:")
    print("  - Wi-Fi: ensure phone & PC are on the same Wi-Fi and DroidCam app is open.")
    print("  - USB: start DroidCam PC Client first, then try device index 1 or 2.")
    return None


def draw_3d_hud(
    vis: np.ndarray,
    mode: str,
    visible_count: int,
    total_anchors: int,
    is_still: bool,
    kf_count: int,
    fps: float,
    engine: CricketAdEngine,
    edge_snap: bool,
    show_debug: bool,
) -> None:
    """Draw broadcast HUD and keyboard controls bar for the Lab 4 3D tracker."""
    h, w = vis.shape[:2]

    top_bar = vis.copy()
    cv2.rectangle(top_bar, (0, 0), (w, 50), (14, 14, 14), -1)
    cv2.addWeighted(top_bar, 0.74, vis, 0.26, 0.0, vis)

    still_tag = "STILL" if is_still else "TRACK"
    status_col = (
        (0, 255, 255)
        if mode != "NORMAL"
        else ((0, 255, 140) if visible_count > 0 else (0, 180, 255))
    )
    cv2.circle(vis, (18, 25), 7, status_col, -1)
    cv2.putText(
        vis,
        f"RAPTOR 3D [{mode}] | {visible_count}/{total_anchors} Locked | {still_tag} | KFs:{kf_count}",
        (32, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.50,
        status_col,
        1,
        cv2.LINE_AA,
    )

    occ_str = "ON" if engine.occlusion_enabled else "OFF"
    lit_str = "ON" if engine.lighting_match_enabled else "OFF"
    snap_str = "ON" if edge_snap else "OFF"
    ui_str = "EDIT" if show_debug else "CLEAN"
    right_text = f"UI:{ui_str} | SNAP:{snap_str} | LIT:{lit_str} | OCC:{occ_str} | FPS:{fps:.0f}"
    (tw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_DUPLEX, 0.44, 1)
    if w - tw - 14 > 420:
        cv2.putText(
            vis,
            right_text,
            (w - tw - 12, 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.44,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

    bot_bar = vis.copy()
    cv2.rectangle(bot_bar, (0, h - 30), (w, h), (14, 14, 14), -1)
    cv2.addWeighted(bot_bar, 0.70, vis, 0.30, 0.0, vis)
    cv2.putText(
        vis,
        "Click/Drag:Place/Move | [M]:4-Corner Cage | [S]:SnapLine | [I/J/K/L]:Nudge | [[/]]:Yaw | [N]:Ad [O]:Occ [B]:Light [D]:Clean [SPACE]:Freeze [Q]:Quit",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )


def run_lab4_3d_visualizer(
    source: int | str,
    assets_dir: str = "assets",
    model_path: Path | None = None,
    input_size: int = 392,
    deadband: float = 0.35,
    patch_radius: int = 45,
) -> int:
    """Run Lab 4 Zero-Jitter 3D Wall/Column/Ground Lock Tracker with CricketAdEngine."""
    if str(LAB_DIR) not in sys.path:
        sys.path.insert(0, str(LAB_DIR))

    from lab01_depth_anything_v2 import DEFAULT_MODEL_PATH, DepthAnythingV2ONNX
    from lab04_wall_lock_tracker import (
        WallAnchor,
        WallLockTracker,
        compute_lsd_snap_targets,
        find_nearest_segment,
        snap_point_to_targets,
    )

    resolved_model = model_path if model_path is not None else DEFAULT_MODEL_PATH
    print(f"[INFO] Loading Depth Anything V2 ONNX ({resolved_model.name}, size={input_size})...")
    model = DepthAnythingV2ONNX(model_path=resolved_model, input_size=input_size)

    engine = CricketAdEngine(ad_folder=assets_dir, rotation_interval=8.0)
    _, first_ad = engine.get_current_ad()
    poster_aspect = first_ad.shape[1] / float(max(first_ad.shape[0], 1))
    tracker = WallLockTracker(model, deadband_px=deadband)

    cap = open_camera(source)
    if cap is None:
        return 1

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
        for anc in tracker.anchors:
            if anc.anchor_id == sid:
                return anc
        return tracker.anchors[-1] if tracker.anchors else None

    def _on_mouse(event: int, x: int, y: int, flags: int, _param: object) -> None:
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

        # Mouse wheel resize on selected anchor
        if event == cv2.EVENT_MOUSEWHEEL:
            anc = _get_selected()
            if anc is not None:
                tracker.adjust_size(1.08 if flags > 0 else 0.92, anc)
            return

        # Right-click on any visible poster to remove that specific poster
        if event == cv2.EVENT_RBUTTONDOWN:
            vis_list: list[tuple[WallAnchor, np.ndarray, float]] = state["latest_visible"]  # type: ignore[assignment]
            hit_anc, _, _ = tracker.hit_test(float(x), float(y), vis_list)
            if hit_anc is not None:
                tracker.anchors = [a for a in tracker.anchors if a.anchor_id != hit_anc.anchor_id]
                if state["selected_id"] == hit_anc.anchor_id:
                    state["selected_id"] = tracker.anchors[-1].anchor_id if tracker.anchors else None
                print(f"[INFO] Removed anchor #{hit_anc.anchor_id}")
            return

        # NORMAL mode: drag corner handle, drag body, or 1-click new 3D anchor
        if event == cv2.EVENT_LBUTTONDOWN:
            vis_list = state["latest_visible"]  # type: ignore[assignment]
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

    cv2.namedWindow(WINDOW_NAME_3D)
    cv2.setMouseCallback(WINDOW_NAME_3D, _on_mouse)

    print("\n=== RAPTOR 3D VIRTUAL AD VISUALIZER (LAB 4 + BROADCAST ENGINE) ===")
    print(f"[INFO] Loaded {len(engine.ads)} sponsor banner(s) from '{assets_dir}/'")
    print(" -> Left-Click any wall/column/ground to lock a 3D perspective sponsor ad.")
    print(" -> Drag inside an ad to slide it in 3D; drag yellow corner handles (or scroll) to resize.")
    print(" -> Press [M] for 4-Corner Column/Wall Cage (magnetic LSD snap); [S] snap edge to line.")
    print(" -> Right-Click ad (or [U]) to remove; [C] clear all; [D] clean broadcast view.")
    print(" -> [N] Next Ad | [O] Occlusion | [B] Lighting Match | [SPACE] Freeze | [Q/ESC] Quit.\n")

    prev_t = time.perf_counter()
    fps_ema = 0.0

    while True:
        if not state["frozen"]:
            ok, live = cap.read()
            if not ok or live is None:
                print("[WARNING] Camera stream ended or interrupted.")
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
                patch_radius=patch_radius,
            )
            state["selected_id"] = anc.anchor_id
            print(f"[LOCK #{anc.anchor_id}] {anc.surface_type} | {anc.edge_mode}")

        visible = tracker.update(frame, dt=dt) if not state["frozen"] else tracker.update(frame, dt=0.033)
        state["latest_visible"] = visible
        sel_anc = _get_selected()

        # Render all locked 3D quads through CricketAdEngine (rotation + CIELAB lighting + occlusion)
        render_items = [
            (anc.anchor_id, quad, anc.anchor_id - 1, opacity)
            for anc, quad, opacity in visible
        ]
        vis = engine.render_multiple_ads(frame, render_items) if render_items else frame.copy()

        # Editor handles, borders, and optional debug overlays
        show_debug = bool(state["show_debug"])
        if show_debug:
            for anc, quad, _ in visible:
                is_sel = sel_anc is not None and anc.anchor_id == sel_anc.anchor_id
                bcol = (0, 255, 255) if is_sel else (0, 220, 140)
                cv2.polylines(vis, [np.round(quad).astype(np.int32)], True, bcol, 2, cv2.LINE_AA)
                if is_sel:
                    for c_pt in quad:
                        cx_i, cy_i = int(round(c_pt[0])), int(round(c_pt[1]))
                        cv2.circle(vis, (cx_i, cy_i), 6, (0, 255, 255), -1)
                        cv2.circle(vis, (cx_i, cy_i), 7, (20, 20, 20), 1)
                if anc.cage_corners_ref_track is not None:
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
        elif show_debug and tracker.anchors:
            sx = w / float(max(tracker.track_w, 1))
            sy = h / float(max(tracker.track_h, 1))
            for pt in tracker.last_lk_vis_pts[::2]:
                cv2.circle(vis, (int(pt[0] * sx), int(pt[1] * sy)), 2, (255, 220, 0), -1)

        kf_count = len(sel_anc.keyframes) if sel_anc is not None else 0
        draw_3d_hud(
            vis,
            mode=mode,
            visible_count=len(visible),
            total_anchors=len(tracker.anchors),
            is_still=tracker.is_still,
            kf_count=kf_count,
            fps=fps_ema,
            engine=engine,
            edge_snap=bool(state["edge_snap"]),
            show_debug=show_debug,
        )

        cv2.imshow(WINDOW_NAME_3D, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key == 27:  # ESC cancels edit mode first, or quits in NORMAL mode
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
        elif key in (ord("u"), ord("U"), 8):
            tracker.undo_last()
        elif key in (ord("c"), ord("C")):
            tracker.clear_all()
            state["selected_id"] = None
        elif key in (ord("n"), ord("N")):
            engine.next_ad()
            print("[INFO] Rotated sponsor ads.")
        elif key in (ord("o"), ord("O")):
            engine.occlusion_enabled = not engine.occlusion_enabled
            print(f"[INFO] Person Occlusion {'ENABLED' if engine.occlusion_enabled else 'DISABLED'}")
        elif key in (ord("b"), ord("B")):
            engine.lighting_match_enabled = not engine.lighting_match_enabled
            print(f"[INFO] Wall Lighting Match {'ENABLED' if engine.lighting_match_enabled else 'DISABLED'}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")
    return 0


def run_legacy_2d_visualizer(source: int | str, assets_dir: str = "assets") -> int:
    """Optional legacy 2D zero-rotation multi-place wall anchor (`--mode 2d`)."""
    from src.wall_anchor_tracker import WallAnchorTracker

    cap = open_camera(source)
    if cap is None:
        return 1

    engine = CricketAdEngine(ad_folder=assets_dir, rotation_interval=8.0)
    _, first_ad = engine.get_current_ad()
    aspect = first_ad.shape[1] / float(max(first_ad.shape[0], 1))
    tracker = WallAnchorTracker(poster_aspect=aspect)

    cv2.namedWindow(WINDOW_NAME_2D)
    cv2.setMouseCallback(WINDOW_NAME_2D, tracker.mouse_callback)

    prev_time = time.time()
    while True:
        ret, live_frame = cap.read()
        if not ret:
            print("[WARNING] Camera stream ended or interrupted.")
            break

        cur_time = time.time()
        fps = 1.0 / max(cur_time - prev_time, 1e-5)
        prev_time = cur_time

        visible_posters = tracker.update(live_frame)
        display_frame = engine.render_multiple_ads(live_frame, visible_posters)
        tracker.draw_placement_ui(display_frame)

        h, w = display_frame.shape[:2]
        cv2.rectangle(display_frame, (0, 0), (w, 42), (14, 14, 14), -1)
        cv2.putText(
            display_frame,
            f"RAPTOR 2D | {len(visible_posters)}/{tracker.total_spots} Visible | FPS:{fps:.0f} | [P] Cursor [N] Ad [O] Occ [L] Light [C] Clear [Q] Quit",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 160),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WINDOW_NAME_2D, display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("p"), ord("P"), ord(" ")):
            tracker.toggle_placement_mode()
        elif key in (ord("u"), ord("U"), 8):
            tracker.remove_spot_at_point_or_last()
        elif key in (ord("c"), ord("C"), ord("r"), ord("R")):
            tracker.clear_all_anchors()
        elif key in (ord("+"), ord("=")):
            tracker.adjust_poster_size(1.10)
        elif key in (ord("-"), ord("_")):
            tracker.adjust_poster_size(0.91)
        elif key in (ord("n"), ord("N")):
            engine.next_ad()
        elif key in (ord("o"), ord("O")):
            engine.occlusion_enabled = not engine.occlusion_enabled
        elif key in (ord("l"), ord("L")):
            engine.lighting_match_enabled = not engine.lighting_match_enabled

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Raptor Virtual Ad Visualizer (Lab 4 3D Lock Tracker + DroidCam)"
    )
    parser.add_argument(
        "positional_source",
        nargs="?",
        default=None,
        help="Optional DroidCam URL/IP (e.g. 192.168.1.50 or http://192.168.1.50:4747/video) or camera index (0, 1)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (0, 1) or DroidCam stream URL/IP",
    )
    parser.add_argument(
        "--mode",
        choices=("3d", "2d"),
        default="3d",
        help="Tracking engine: '3d' = Lab 4 3D Wall/Ground Lock (default), '2d' = legacy zero-rotation tracker",
    )
    parser.add_argument("--assets", default="assets", help="Folder containing sponsor ad banners")
    parser.add_argument("--input-size", type=int, default=392, help="Depth Anything V2 input resolution (3d mode)")
    parser.add_argument("--deadband", type=float, default=0.35, help="Stationary LK deadband in px (3d mode)")
    parser.add_argument("--patch-radius", type=int, default=45, help="RANSAC plane fit patch radius (3d mode)")
    parser.add_argument("--model", type=Path, default=None, help="Optional path to depth_anything_v2_small.onnx")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_source = args.source if args.source is not None else args.positional_source
    source = normalize_camera_source(raw_source) if raw_source is not None else prompt_camera_source()

    if args.mode == "2d":
        return run_legacy_2d_visualizer(source=source, assets_dir=args.assets)

    return run_lab4_3d_visualizer(
        source=source,
        assets_dir=args.assets,
        model_path=args.model,
        input_size=args.input_size,
        deadband=args.deadband,
        patch_radius=args.patch_radius,
    )


if __name__ == "__main__":
    raise SystemExit(main())
