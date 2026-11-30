import cv2
import numpy as np
import json
import os

CONFIG_FILE = "pinned_ad_position.json"

class WallPinner:
    def __init__(self, config_path=CONFIG_FILE):
        """
        Manages pinning the 4 corners of the ad square on the wall.
        Saves the pinned coordinates to disk so the ad stays in that exact position every time.
        """
        self.config_path = config_path
        self.points = []
        self.is_pinned = False
        self.pinned_corners = None
        self.load_pinned_position()

    def load_pinned_position(self):
        """Loads previously pinned corners from file if available."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    data = json.load(f)
                    pts = np.array(data["corners"], dtype=np.float32)
                    if pts.shape == (4, 2):
                        self.pinned_corners = pts
                        self.points = pts.tolist()
                        self.is_pinned = True
                        print(f"[INFO] Loaded saved pinned wall position from {self.config_path}")
            except Exception as e:
                print(f"[WARNING] Could not load saved position: {e}")

    def save_pinned_position(self):
        """Saves current 4 corners to file."""
        if self.pinned_corners is not None:
            data = {"corners": self.pinned_corners.tolist()}
            with open(self.config_path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"[SUCCESS] Wall position pinned and saved to {self.config_path}")

    def reset_pinning(self):
        """Clears pinned position to allow user to re-pin new corners."""
        self.points = []
        self.is_pinned = False
        self.pinned_corners = None
        print("\n[READY] Wall Pinning Reset!")
        print("Click 4 corners on the wall in this order:")
        print("  1. Top-Left")
        print("  2. Top-Right")
        print("  3. Bottom-Right")
        print("  4. Bottom-Left\n")

    def mouse_callback(self, event, x, y, flags, param):
        """Captures mouse clicks on the video window to pin the 4 corners."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.is_pinned and len(self.points) < 4:
                self.points.append([float(x), float(y)])
                print(f"Pinned corner {len(self.points)}/4 at ({x}, {y})")

                if len(self.points) == 4:
                    self.pinned_corners = np.array(self.points, dtype=np.float32)
                    self.is_pinned = True
                    self.save_pinned_position()
                    print("\n[SUCCESS] Position locked! The poster will now show fully in this square every time.\n")

    def draw_pinning_ui(self, frame):
        """Draws visual feedback while clicking corners."""
        pts = self.points
        for i, pt in enumerate(pts):
            pt_int = (int(pt[0]), int(pt[1]))
            cv2.circle(frame, pt_int, 7, (0, 255, 0), -1)
            cv2.circle(frame, pt_int, 10, (255, 255, 255), 2)
            cv2.putText(frame, f"P{i+1}", (pt_int[0] + 12, pt_int[1] - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 2)
            if i > 0:
                prev_int = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                cv2.line(frame, prev_int, pt_int, (0, 255, 255), 2)

        if not self.is_pinned:
            h, w = frame.shape[:2]
            msg = f"CLICK WALL CORNER {len(pts) + 1}/4 (1:TL -> 2:TR -> 3:BR -> 4:BL)"
            # Banner bar
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, h - 55), (w - 10, h - 10), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            cv2.rectangle(frame, (10, h - 55), (w - 10, h - 10), (0, 215, 255), 2)
            cv2.putText(frame, msg, (25, h - 25), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 255), 2)
