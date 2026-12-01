import cv2
import numpy as np
import time
import os


class CricketAdEngine:
    def __init__(self, ad_folder="assets", rotation_interval=8.0):
        """
        Broadcast-grade Multi-Place Virtual Ad Engine (Cricket Match Style).
        Features:
        - Renders MULTIPLE posters simultaneously across the wall
        - ROI-accelerated CIELAB Real-World Lighting & Shadow Matching (Raptor Section 4)
        - Adaptive Foreground / Person Occlusion Masking (Raptor Section 5)
        - Per-spot distinct Sponsor Ads + Synchronized Rotation (Raptor Section 7)
        """
        self.rotation_interval = rotation_interval
        self.last_rotation_time = time.time()
        self.ad_index = 0
        self.occlusion_enabled = False  # Disabled by default so posters are solid & clear
        self.lighting_match_enabled = True

        self.ads = []
        if os.path.exists(ad_folder):
            valid_exts = (".png", ".jpg", ".jpeg")
            files = sorted([f for f in os.listdir(ad_folder) if f.lower().endswith(valid_exts)])
            for f in files:
                img_path = os.path.join(ad_folder, f)
                img = cv2.imread(img_path)
                if img is not None:
                    self.ads.append((f, img))

        if not self.ads:
            fallback = np.zeros((400, 600, 3), dtype=np.uint8)
            cv2.putText(fallback, "CRICKET AD", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 0), 2)
            self.ads.append(("default.png", fallback))

    def _tick_rotation(self):
        if time.time() - self.last_rotation_time > self.rotation_interval:
            self.ad_index = (self.ad_index + 1) % len(self.ads)
            self.last_rotation_time = time.time()

    def get_current_ad(self, ad_offset=0):
        """Returns sponsor ad `(name, bgr_img)` for a given spot offset."""
        self._tick_rotation()
        idx = (self.ad_index + int(ad_offset)) % len(self.ads)
        return self.ads[idx]

    def next_ad(self):
        """Manually rotates all placed wall spots to the next sponsor banner."""
        self.ad_index = (self.ad_index + 1) % len(self.ads)
        self.last_rotation_time = time.time()

    def _composite_single_into(self, clean_source_frame, canvas_frame, dst_corners, ad_offset=0, opacity=1.0):
        """
        Composites one poster onto `canvas_frame`, sampling real wall lighting and person
        occlusion from `clean_source_frame` so adjacent posters never pollute color sampling.
        """
        opacity = float(np.clip(opacity, 0.0, 1.0))
        if opacity <= 0.01:
            return
        fh, fw = clean_source_frame.shape[:2]
        dst_corners = np.asarray(dst_corners, dtype=np.float32).reshape(4, 2)

        pad = 26
        x1 = max(0, int(np.floor(np.min(dst_corners[:, 0]))) - pad)
        y1 = max(0, int(np.floor(np.min(dst_corners[:, 1]))) - pad)
        x2 = min(fw, int(np.ceil(np.max(dst_corners[:, 0]))) + pad)
        y2 = min(fh, int(np.ceil(np.max(dst_corners[:, 1]))) + pad)

        if x2 - x1 < 6 or y2 - y1 < 6:
            return

        roi_w = x2 - x1
        roi_h = y2 - y1
        local_corners = dst_corners - np.array([[x1, y1]], dtype=np.float32)

        _, ad_img = self.get_current_ad(ad_offset=ad_offset)
        ah, aw = ad_img.shape[:2]
        src_pts = np.array([
            [0, 0],
            [aw - 1, 0],
            [aw - 1, ah - 1],
            [0, ah - 1]
        ], dtype=np.float32)

        H, _ = cv2.findHomography(src_pts, local_corners)
        if H is None:
            return

        warped_roi = cv2.warpPerspective(ad_img, H, (roi_w, roi_h), flags=cv2.INTER_LINEAR)
        clean_roi = clean_source_frame[y1:y2, x1:x2]

        ad_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillConvexPoly(ad_mask, np.round(local_corners).astype(np.int32), 255)
        if not np.any(ad_mask):
            return

        # Realistic Wall Lighting & Shadow Matching (CIELAB L* transfer - Brand-Safe clamped)
        if self.lighting_match_enabled:
            frame_lab = cv2.cvtColor(clean_roi, cv2.COLOR_BGR2LAB)
            ad_lab = cv2.cvtColor(warped_roi, cv2.COLOR_BGR2LAB)
            wall_l = frame_lab[:, :, 0].astype(np.float32) / 255.0
            # Clamped 70-100% luminance response so sponsor text stays crisp and readable
            ad_lab[:, :, 0] = np.clip(ad_lab[:, :, 0] * (0.70 + 0.30 * wall_l), 0, 255).astype(np.uint8)
            warped_roi = cv2.cvtColor(ad_lab, cv2.COLOR_LAB2BGR)

        # Person / Foreground Occlusion (hands & people stay IN FRONT of the wall poster)
        final_mask = ad_mask
        if self.occlusion_enabled:
            dilated = cv2.dilate(ad_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23)))
            surrounding_wall = cv2.bitwise_and(dilated, cv2.bitwise_not(ad_mask))
            wall_pixels = clean_roi[surrounding_wall > 0]

            if len(wall_pixels) > 50:
                wall_hsv = cv2.cvtColor(wall_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
                # Verify that surrounding wall is actually uniform (not complex room/stairs/railings)
                h_std = float(np.std(wall_hsv[:, 0]))
                v_std = float(np.std(wall_hsv[:, 2]))
                if h_std < 22.0 and v_std < 32.0:
                    med_hsv = np.median(wall_hsv, axis=0)

                    roi_hsv = cv2.cvtColor(clean_roi, cv2.COLOR_BGR2HSV).astype(np.float32)
                    diff = np.abs(roi_hsv - med_hsv.astype(np.float32))
                    diff[:, :, 0] = np.minimum(diff[:, :, 0], 180.0 - diff[:, :, 0])
                    color_dist = np.sqrt(
                        (1.4 * diff[:, :, 0]) ** 2 +
                        (1.1 * diff[:, :, 1]) ** 2 +
                        (0.6 * diff[:, :, 2]) ** 2
                    )

                    fg_mask = (color_dist > 52.0).astype(np.uint8) * 255
                    fg_inside = cv2.bitwise_and(fg_mask, ad_mask)
                    # Strip thin digital camera watermarks while keeping hands/bodies solid
                    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    fg_inside = cv2.morphologyEx(fg_inside, cv2.MORPH_OPEN, k_open)
                    fg_inside = cv2.morphologyEx(fg_inside, cv2.MORPH_CLOSE, k_close)
                    final_mask = cv2.bitwise_and(ad_mask, cv2.bitwise_not(fg_inside))

        soft_mask = cv2.GaussianBlur(final_mask, (3, 3), 0).astype(np.float32) / 255.0
        alpha_3ch = (soft_mask * opacity)[:, :, None]

        canvas_roi = canvas_frame[y1:y2, x1:x2]
        blended = (
            canvas_roi.astype(np.float32) * (1.0 - alpha_3ch) +
            warped_roi.astype(np.float32) * alpha_3ch
        ).astype(np.uint8)
        canvas_frame[y1:y2, x1:x2] = blended

    def render_cricket_ad(self, frame, tracked_corners, ad_offset=0, opacity=1.0):
        """Renders a single poster onto a copy of `frame`."""
        canvas = frame.copy()
        self._composite_single_into(frame, canvas, tracked_corners, ad_offset=ad_offset, opacity=opacity)
        return canvas

    def render_multiple_ads(self, frame, visible_posters):
        """
        Renders all visible wall posters `[(spot_id, corners_4x2, ad_offset), ...]` in a single pass.
        """
        if not visible_posters:
            return frame

        canvas = frame.copy()
        for item in visible_posters:
            spot_id, corners, ad_offset, opacity = item if len(item) == 4 else (*item, 1.0)
            self._composite_single_into(frame, canvas, corners, ad_offset=ad_offset, opacity=opacity)
        return canvas
