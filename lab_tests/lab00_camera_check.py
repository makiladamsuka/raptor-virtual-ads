"""Lab 0: Camera Feed & Approximate Pinhole Intrinsics (K) Check.

Verifies your webcam / Phone Link / DroidCam feed, measures live FPS and
resolution, and displays the approximate camera intrinsics matrix K used by
Labs 2 and 3 for 3D plane fitting and perspective projection.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def estimate_intrinsics(width: int, height: int, fov_scale: float = 0.85) -> np.ndarray:
    """Build an approximate 3x3 pinhole intrinsics matrix K."""
    f = fov_scale * float(max(width, height))
    cx = width * 0.5
    cy = height * 0.5
    return np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def parse_source(raw: str) -> int | str:
    """Convert numeric strings like '0' or '1' to integer camera indices."""
    return int(raw) if raw.isdigit() else raw


def draw_overlay(frame: np.ndarray, k_mat: np.ndarray, fps: float, saved_msg: str) -> np.ndarray:
    """Draw resolution, FPS, intrinsics K, and keyboard controls onto a copy of frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), (16, 16, 16), -1)
    cv2.addWeighted(overlay, 0.7, vis, 0.3, 0.0, vis)

    f = k_mat[0, 0]
    cx, cy = k_mat[0, 2], k_mat[1, 2]
    cv2.putText(
        vis,
        f"Lab 0: Camera Check | {w}x{h} | FPS: {fps:.1f}",
        (14, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.62,
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Approx K: fx=fy={f:.1f} px, cx={cx:.1f}, cy={cy:.1f} | [S] Snapshot  [Q/ESC] Quit",
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    if saved_msg:
        cv2.putText(
            vis,
            saved_msg,
            (14, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

    # Center crosshair marks the principal point (cx, cy)
    ix, iy = int(round(cx)), int(round(cy))
    cv2.drawMarker(vis, (ix, iy), (0, 220, 255), cv2.MARKER_CROSS, 22, 1, cv2.LINE_AA)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 0: Camera feed & approximate intrinsics K check")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0, 1 for Phone Link) or stream URL")
    parser.add_argument("--fov-scale", type=float, default=0.85, help="Focal length scale relative to max(W, H)")
    args = parser.parse_args()

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source: {args.source}")
        print("Tips: try --source 0 (laptop cam), --source 1 (Phone Link), or DroidCam URL.")
        return 1

    snap_dir = Path(__file__).parent / "snapshots"
    window_name = "Lab 0 - Camera & Intrinsics K"
    prev_t = time.perf_counter()
    fps_ema = 0.0
    saved_msg = ""
    printed_info = False

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[WARNING] Failed to read frame from camera.")
            break

        now = time.perf_counter()
        dt = max(now - prev_t, 1e-5)
        prev_t = now
        inst_fps = 1.0 / dt
        fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

        h, w = frame.shape[:2]
        k_mat = estimate_intrinsics(w, h, args.fov_scale)
        if not printed_info:
            print(f"[INFO] Stream opened: {w}x{h}")
            print(f"[INFO] Approximate K:\n{k_mat}")
            printed_info = True

        vis = draw_overlay(frame, k_mat, fps_ema, saved_msg)
        cv2.imshow(window_name, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            snap_dir.mkdir(parents=True, exist_ok=True)
            out_path = snap_dir / f"snap_{int(time.time())}.png"
            cv2.imwrite(str(out_path), frame)
            saved_msg = f"Saved: {out_path.name}"
            print(f"[INFO] Saved snapshot to {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
