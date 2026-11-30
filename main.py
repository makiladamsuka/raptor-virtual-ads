"""
Virtual Ad Visualizer - Multi-Place Spatial Wall Anchor (Zero-Rotation Pasted Posters)

Capabilities:
1. Select MULTIPLE Places (1-Click per place):
   - Left-click as many spots as you want on the same wall OR pan to other walls around the room
     and stick posters there too!
   - Right-click on any poster (or press 'U') to remove just that poster; press 'C' to clear all.
2. Stays Stuck to the Wall Across Camera Angles — WITHOUT Rotating or Skewing:
   - Posters track their exact physical (X, Y) wall spots and camera distance across pan, tilt,
     zoom, and side camera angles while staying 100% upright (0.00 deg rotation, 90.00 deg corners).
"""

import sys
import time
import cv2
import numpy as np
from src.wall_anchor_tracker import WallAnchorTracker
from src.cricket_ad_engine import CricketAdEngine

WINDOW_NAME = "Virtual Ad Visualizer - Multi-Place Wall Anchor"


def draw_hud(frame, tracker, visible_count, fps, engine):
    h, w = frame.shape[:2]

    # Top broadcast status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    total = tracker.total_spots
    if total == 0:
        dot_color = (0, 215, 255)
        status_text = "CLICK ANYWHERE ON WALLS TO STICK POSTERS"
    elif visible_count > 0:
        dot_color = (0, 255, 0)
        status_text = f"WALL LOCKED: {visible_count}/{total} POSTER(S) VISIBLE"
    else:
        dot_color = (0, 165, 255)
        status_text = f"SCANNING FOR SAVED WALLS (0/{total} IN VIEW)"

    cv2.circle(frame, (22, 24), 8, dot_color, -1)
    cv2.putText(frame, status_text, (38, 29), cv2.FONT_HERSHEY_DUPLEX, 0.52, dot_color, 1, cv2.LINE_AA)

    mode_str = "PLACE:ON [P]" if tracker.placement_mode else "VIEW ONLY [P]"
    mode_col = (0, 255, 180) if tracker.placement_mode else (190, 190, 190)
    if w >= 820:
        cv2.putText(frame, mode_str, (w - 395, 29), cv2.FONT_HERSHEY_DUPLEX, 0.46, mode_col, 1, cv2.LINE_AA)

    occ_str = "ON" if engine.occlusion_enabled else "OFF"
    cv2.putText(frame, f"OCCLUSION:{occ_str}", (w - 235, 29),
                cv2.FONT_HERSHEY_DUPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS:{fps:.0f}", (w - 82, 29),
                cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)

    # Bottom concise controls bar
    help_bar = frame.copy()
    cv2.rectangle(help_bar, (0, h - 30), (w, h), (12, 12, 12), -1)
    cv2.addWeighted(help_bar, 0.68, frame, 0.32, 0, frame)
    cv2.putText(
        frame,
        "Left-Click: Stick Poster | Right-Click/[U]: Remove | [P]: Hide/Show Cursor | [+/-]: Size | [C]: Clear All | [O]: Occlusion | [Q]: Quit",
        (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (225, 225, 225), 1, cv2.LINE_AA
    )


def run_visualizer(source="0"):
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please verify DroidCam Wi-Fi IP/Port or USB connection.")
        return

    engine = CricketAdEngine(ad_folder="assets", rotation_interval=8.0)
    _, first_ad = engine.get_current_ad()
    aspect = first_ad.shape[1] / float(max(first_ad.shape[0], 1))
    tracker = WallAnchorTracker(poster_aspect=aspect)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tracker.mouse_callback)

    print("\n=== MULTI-PLACE SPATIAL WALL AD VISUALIZER ===")
    print(f"[STATUS] Saved wall places loaded: {tracker.total_spots}")
    print(" -> Left-Click anywhere on a wall to stick a new poster (click as many places as you want!).")
    print(" -> Pan to OTHER walls in your room and Left-Click there to stick posters on multiple walls!")
    print(" -> Right-Click on a poster (or press 'U') to remove it; press 'C' to clear all.")
    print(" -> Press 'P' (or SPACE) to hide/show the green placement cursor for clean broadcast viewing.")
    print(" -> Scroll wheel or [+] / [-] resizes posters; [N] Next Ad; [O] Occlusion; [Q] Quit.\n")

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
        draw_hud(display_frame, tracker, len(visible_posters), fps, engine)

        cv2.imshow(WINDOW_NAME, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('p'), ord('P'), ord(' ')):
            tracker.toggle_placement_mode()
        elif key in (ord('u'), ord('U'), 8):  # 'U' or Backspace
            tracker.remove_spot_at_point_or_last()
        elif key in (ord('c'), ord('C'), ord('r'), ord('R')):
            tracker.clear_all_anchors()
        elif key in (ord('+'), ord('=')):
            tracker.adjust_poster_size(1.10)
        elif key in (ord('-'), ord('_')):
            tracker.adjust_poster_size(0.91)
        elif key in (ord('n'), ord('N')):
            engine.next_ad()
            print("[INFO] Rotated sponsor ads.")
        elif key in (ord('o'), ord('O')):
            engine.occlusion_enabled = not engine.occlusion_enabled
            print(f"[INFO] Person Occlusion {'ENABLED' if engine.occlusion_enabled else 'DISABLED'}")
        elif key in (ord('l'), ord('L')):
            engine.lighting_match_enabled = not engine.lighting_match_enabled
            print(f"[INFO] Wall Lighting Match {'ENABLED' if engine.lighting_match_enabled else 'DISABLED'}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        src = sys.argv[1]
        src = int(src) if src.isdigit() else src
    else:
        print("Select Connection:")
        print("1. DroidCam Wi-Fi (e.g. http://<PHONE_IP>:4747/video)")
        print("2. USB / Laptop Webcam (Index 0, 1...)")
        choice = input("Enter choice (1 or 2, default is 1): ").strip()

        if choice == "2":
            idx = input("Enter device index (default 0): ").strip()
            src = int(idx) if idx.isdigit() else 0
        else:
            phone_ip = input("Enter Phone IP from DroidCam app (e.g. 192.168.1.5): ").strip()
            port = input("Enter Port (default 4747): ").strip() or "4747"
            src = f"http://{phone_ip}:{port}/video"

    run_visualizer(source=src)
