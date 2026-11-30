import cv2
import numpy as np

class HomographyWarper:
    def __init__(self, poster_image_path="assets/sample_poster.png", poster_scale=0.5, alpha=1.0):
        """
        Loads poster and handles perspective warping & blending onto detected wall surfaces.
        :param poster_scale: Size of the poster relative to the wall (0.5 = 50% of wall size)
        """
        self.poster = cv2.imread(poster_image_path)
        if self.poster is None:
            raise FileNotFoundError(f"Could not load poster image from {poster_image_path}")
        
        self.poster_scale = poster_scale
        self.alpha = alpha
        self.ph, self.pw = self.poster.shape[:2]
        self.src_pts = np.array([
            [0, 0],
            [self.pw - 1, 0],
            [self.pw - 1, self.ph - 1],
            [0, self.ph - 1]
        ], dtype="float32")

    def get_centered_quad(self, wall_corners, scale=0.5):
        """
        Computes the perspective-correct inner quadrilateral in the center of the wall.
        scale=0.5 means 50% width and 50% height of the wall surface.
        """
        src_unit = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0]
        ], dtype=np.float32)

        H_unit_to_wall = cv2.getPerspectiveTransform(src_unit, wall_corners.astype(np.float32))

        # Margin on each side for centered 50% size (e.g. 0.25 margin on left/right and top/bottom)
        margin = (1.0 - scale) / 2.0
        inner_unit = np.array([
            [margin, margin],
            [1.0 - margin, margin],
            [1.0 - margin, 1.0 - margin],
            [margin, 1.0 - margin]
        ], dtype=np.float32).reshape(-1, 1, 2)

        inner_pts = cv2.perspectiveTransform(inner_unit, H_unit_to_wall).reshape(4, 2)
        return inner_pts

    def draw_wall_highlight(self, frame, wall_corners):
        """
        Highlights the entire detected wall area with a green tint and green border.
        """
        fh, fw = frame.shape[:2]
        wall_pts = wall_corners.astype(np.int32)

        # Create semi-transparent green overlay over the wall space
        green_overlay = frame.copy()
        cv2.fillConvexPoly(green_overlay, wall_pts, (0, 220, 0))
        cv2.addWeighted(green_overlay, 0.20, frame, 0.80, 0, frame)

        # Draw green border around the wall boundary
        cv2.polylines(frame, [wall_pts], isClosed=True, color=(0, 255, 0), thickness=3)

        # Draw corner circles at the 4 wall corners
        for pt in wall_pts:
            cv2.circle(frame, tuple(pt), 6, (0, 255, 0), -1)
            cv2.circle(frame, tuple(pt), 8, (255, 255, 255), 2)

        # Label the wall space
        top_left = wall_pts[0]
        cv2.putText(frame, "WALL SPACE (DETECTED)", (max(10, top_left[0]), max(25, top_left[1] - 10)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 0), 1)

    def overlay_poster_on_wall(self, frame, wall_corners):
        """
        1. Highlights the detected wall in green.
        2. Places the poster in the center of the wall at 50% scale with perspective homography.
        """
        fh, fw = frame.shape[:2]

        # 1. First, highlight the full wall space in green
        self.draw_wall_highlight(frame, wall_corners)

        # 2. Compute inner 50% quad in the middle of the wall
        poster_corners = self.get_centered_quad(wall_corners, scale=self.poster_scale)
        dst_pts = poster_corners.astype(np.float32)

        # 3. Calculate Homography matrix from 2D poster to inner 50% wall quad
        H, _ = cv2.findHomography(self.src_pts, dst_pts)
        if H is None:
            return frame

        # 4. Warp poster to perspective
        warped_poster = cv2.warpPerspective(self.poster, H, (fw, fh))

        # 5. Create mask for the warped poster
        mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
        mask_3ch = cv2.merge([mask, mask, mask]) / 255.0

        # 6. Blend poster into the frame
        inv_mask_3ch = 1.0 - mask_3ch
        result = (frame * inv_mask_3ch + warped_poster * mask_3ch).astype(np.uint8)

        # 7. Add a clean white border around the 50% center poster
        cv2.polylines(result, [dst_pts.astype(np.int32)], isClosed=True, color=(255, 255, 255), thickness=2)

        return result
