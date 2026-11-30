import cv2
import numpy as np

def order_points(pts):
    """
    Orders 4 points as: [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.array(pts, dtype="float32").reshape((4, 2))
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has smallest sum (x + y), bottom-right has largest sum (x + y)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right has smallest diff (y - x), bottom-left has largest diff (y - x)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

class WallDetector:
    def __init__(self, smoothing_alpha=0.35, max_missing_frames=5):
        """
        Automatic real-time wall surface detector.
        - Automatically finds wall planes and smooths corners across frames.
        - Hides poster when no wall is detected.
        """
        self.smoothing_alpha = smoothing_alpha
        self.smoothed_corners = None
        self.missing_frames = 0
        self.max_missing_frames = max_missing_frames

    def detect_wall(self, frame):
        """
        Detects a wall plane in the current camera frame.
        Returns:
            corners: (4, 2) numpy array of [TL, TR, BR, BL] if wall is found, else None.
        """
        h, w = frame.shape[:2]
        frame_area = h * w
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Bilateral filter preserves sharp wall edges while smoothing out noise
        filtered = cv2.bilateralFilter(gray, 7, 50, 50)
        edges = cv2.Canny(filtered, 30, 120)

        # Connect nearby edge segments
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        best_wall = None
        best_score = -1

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Wall surface should occupy between 5% and 80% of view
            if area < (0.05 * frame_area) or area > (0.80 * frame_area):
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

            # Check if it is a 4-sided convex polygon
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(4, 2)
                ordered = order_points(pts)

                tl, tr, br, bl = ordered

                # Check that top edge is strictly above bottom edge
                if (tl[1] >= bl[1]) or (tr[1] >= br[1]):
                    continue

                width_top = np.linalg.norm(tr - tl)
                width_bottom = np.linalg.norm(br - bl)
                height_left = np.linalg.norm(bl - tl)
                height_right = np.linalg.norm(br - tr)

                avg_w = (width_top + width_bottom) / 2.0
                avg_h = (height_left + height_right) / 2.0

                if avg_w < 50 or avg_h < 50:
                    continue

                aspect_ratio = avg_w / avg_h
                # Reasonable aspect ratio for a wall section or frame (0.3 to 3.0)
                if 0.3 <= aspect_ratio <= 3.0:
                    # Score based on prominence (area) and proximity to center
                    center = np.mean(ordered, axis=0)
                    dist_to_center = np.linalg.norm(center - np.array([w / 2.0, h / 2.0]))
                    score = area - (dist_to_center * 100)

                    if score > best_score:
                        best_score = score
                        best_wall = ordered

        # If a candidate wall plane was found, smooth coordinates
        if best_wall is not None:
            self.missing_frames = 0
            if self.smoothed_corners is None:
                self.smoothed_corners = best_wall.copy()
            else:
                self.smoothed_corners = (
                    self.smoothing_alpha * best_wall +
                    (1.0 - self.smoothing_alpha) * self.smoothed_corners
                )
            return self.smoothed_corners
        else:
            # Wall not detected in this frame
            self.missing_frames += 1
            if self.missing_frames > self.max_missing_frames:
                self.smoothed_corners = None
            return self.smoothed_corners  # Hold briefly during rapid frame drops
