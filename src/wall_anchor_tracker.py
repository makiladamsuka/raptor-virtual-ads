"""
Multi-Place Spatial Wall Anchor & Zero-Rotation Tracking Engine.

Capabilities:
1. Select MULTIPLE Places (1-Click per poster):
   - Place multiple posters side-by-side on the SAME wall, AND/OR pan to DIFFERENT walls
     around the room and place posters there too!
   - Right-click on any poster (or press 'U') to remove a single poster; press 'C' to clear all.
2. Stays Stuck to the Exact Wall Spot Across Camera Angles — WITHOUT Rotating or Skewing:
   - Automatically masks out stationary camera-app watermarks ("using droidcam.app").
   - Uses Grid-Balanced SIFT + CLAHE + Adaptive Wall Transform (`USAC_MAGSAC` Homography for
     wide multi-quadrant landmarks, 0-Rotation 3-DOF RANSAC for localized single-socket views)
     to track the exact 3D wall position `(cx, cy)` and distance scale `s`.
   - Projects every poster with STRICTLY 0.00 deg rotation and 90.00 deg upright corners
     (stabilized via per-spot One-Euro Filter on `[cx, cy, w, h]`), so posters stay flatly
     pasted to the wall without ever rotating crookedly or distorting their angle!
"""

import os
import json
import math
import time
import threading
import cv2
import numpy as np


ANCHOR_DIR = "anchor_data"
MULTI_JSON_NAME = "multi_wall_anchors.json"


def make_box_around_center(cx, cy, box_w, box_h):
    """Creates an upright [TL, TR, BR, BL] float32 rectangle with 0.00 deg rotation."""
    hw = box_w * 0.5
    hh = box_h * 0.5
    return np.array([
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ], dtype=np.float32)


def build_watermark_exclusion_mask(gray_img):
    """
    Excludes stationary camera-app watermarks ("using droidcam.app" and digital text overlays)
    while preserving real room landmarks (sockets, switches, frames, corners, furniture).
    """
    h, w = gray_img.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)

    mask[:4, :] = 0
    mask[-4:, :] = 0
    mask[:, :4] = 0
    mask[:, -4:] = 0

    # DroidCam free-version watermark band
    mask[int(0.62 * h):int(0.74 * h), int(0.06 * w):int(0.56 * w)] = 0

    # Auto-detect bright digital text overlays anywhere else on screen
    k_top = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    tophat = cv2.morphologyEx(gray_img, cv2.MORPH_TOPHAT, k_top)
    bright_text = ((tophat > 42) & (gray_img > 200)).astype(np.uint8) * 255
    if np.any(bright_text):
        k_word = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9))
        text_bars = cv2.dilate(bright_text, k_word, iterations=1)
        mask[text_bars > 0] = 0

    return mask


def grid_balance_keypoints(kp_list, des_arr, width, height, cols=8, rows=5, max_per_cell=35):
    """
    Balances keypoints across a spatial grid so one dense foreground object never drowns out
    subtler wall landmarks (such as a single wall socket or frame corner).
    """
    if not kp_list or des_arr is None or len(kp_list) <= max_per_cell * 2:
        return kp_list, des_arr

    cell_w = max(width / float(cols), 1.0)
    cell_h = max(height / float(rows), 1.0)

    # Sort indices by keypoint response descending (strongest first)
    order = np.argsort([-kp.response for kp in kp_list])
    counts = np.zeros((rows, cols), dtype=np.int32)
    kept_indices = []

    for idx in order:
        x, y = kp_list[idx].pt
        c = min(cols - 1, max(0, int(x / cell_w)))
        r = min(rows - 1, max(0, int(y / cell_h)))
        if counts[r, c] < max_per_cell:
            counts[r, c] += 1
            kept_indices.append(idx)

    kept_kp = [kp_list[i] for i in kept_indices]
    kept_des = des_arr[kept_indices]
    return kept_kp, kept_des


class OneEuroFilter:
    """Adaptive low-pass filter eliminating stationary hand-shake jitter with zero pan lag."""
    def __init__(self, min_cutoff=0.25, beta=0.015, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x, t=None):
        x = np.asarray(x, dtype=np.float32)
        now = time.perf_counter() if t is None else float(t)

        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = now
            return x.copy()

        dt = max(now - self.t_prev, 1e-3)
        self.t_prev = now

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat.copy()


def quad_screen_overlap_ratio(pts, fw, fh):
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    bw = max(x_max - x_min, 1.0)
    bh = max(y_max - y_min, 1.0)
    ix1 = max(0.0, float(x_min))
    iy1 = max(0.0, float(y_min))
    ix2 = min(float(fw), float(x_max))
    iy2 = min(float(fh), float(y_max))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return ((ix2 - ix1) * (iy2 - iy1)) / (bw * bh)


def fit_upright_3dof_ransac(p1, p2, thresh=4.2, iters=450):
    """
    RANSAC solver for pure upright Scale + Translation:
        x2 = s * x1 + tx
        y2 = s * y1 + ty
    Guarantees ZERO rotation (0.00 deg) and ZERO lever-arm swing even when only a single
    small landmark (like one electrical wall socket) is visible!
    """
    p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 2)
    p2 = np.asarray(p2, dtype=np.float32).reshape(-1, 2)
    n = len(p1)
    if n < 4:
        return None, None, 0

    rng = np.random.default_rng(17)
    best_inl = -1
    best_mask = None
    ia = rng.integers(0, n, size=iters)
    ib = rng.integers(0, n, size=iters)

    for k in range(iters):
        i, j = ia[k], ib[k]
        if k < iters // 3 or i == j:
            s = 1.0
        else:
            d1 = float(np.linalg.norm(p1[j] - p1[i]))
            if d1 < 24.0:
                s = 1.0
            else:
                s = float(np.linalg.norm(p2[j] - p2[i]) / d1)
                if not (0.38 <= s <= 2.65):
                    continue

        t = p2[i] - s * p1[i]
        err = np.linalg.norm((s * p1 + t) - p2, axis=1)
        m = err < thresh
        cnt = int(np.count_nonzero(m))
        if cnt > best_inl:
            best_inl = cnt
            best_mask = m

    if best_mask is None or best_inl < 4:
        return None, None, 0

    q1 = p1[best_mask]
    q2 = p2[best_mask]
    c1 = np.mean(q1, axis=0)
    c2 = np.mean(q2, axis=0)
    spread = float(max(np.ptp(q1[:, 0]), np.ptp(q1[:, 1])))
    if spread >= 38.0:
        denom = float(np.sum((q1 - c1) ** 2))
        s_ls = float(np.sum((q1 - c1) * (q2 - c2)) / max(denom, 1e-3))
        s_ls = float(np.clip(s_ls, 0.38, 2.65))
    else:
        s_ls = 1.0

    t_ls = c2 - s_ls * c1
    H = np.array([
        [s_ls, 0.0, float(t_ls[0])],
        [0.0, s_ls, float(t_ls[1])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return H, best_mask, best_inl


def solve_scene_transform(pts_src, pts_dst, tw, th, ransac_thresh=4.2):
    """
    Computes the best 3x3 scene transformation H (src -> dst):
    - Uses 8-DOF USAC_MAGSAC Homography when >=20 inliers span >=25% of both width & height
      (for exact center projection under steep 30+ deg side camera angles).
    - Uses 0-Rotation 3-DOF Scale+Translation RANSAC when landmarks are localized or sparse.
    """
    pts_src = np.asarray(pts_src, dtype=np.float32).reshape(-1, 2)
    pts_dst = np.asarray(pts_dst, dtype=np.float32).reshape(-1, 2)
    if len(pts_src) < 6:
        return None, None, 0

    H_3dof, mask_3, inl_3 = fit_upright_3dof_ransac(pts_src, pts_dst, thresh=ransac_thresh)

    if len(pts_src) >= 20:
        H_hom, mask_h = cv2.findHomography(pts_src, pts_dst, cv2.USAC_MAGSAC, ransac_thresh)
        if H_hom is not None and mask_h is not None and np.all(np.isfinite(H_hom)):
            mb = mask_h.ravel() == 1
            inl_h = int(np.count_nonzero(mb))
            if inl_h >= 20:
                q = pts_src[mb]
                if float(np.ptp(q[:, 0])) / tw >= 0.25 and float(np.ptp(q[:, 1])) / th >= 0.25:
                    # Verify mapped screen quad stays convex and upright (not inverted or rolled >35 deg)
                    scr = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
                    pr = cv2.perspectiveTransform(scr, H_hom).reshape(4, 2)
                    if np.all(np.isfinite(pr)) and cv2.isContourConvex(np.round(pr).astype(np.int32)):
                        # Signed area positive -> not mirrored
                        x, y = pr[:, 0], pr[:, 1]
                        s_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                        if (0.08 * tw * th) <= s_area <= (6.5 * tw * th):
                            return H_hom.astype(np.float64), mb, inl_h

    return H_3dof, mask_3, inl_3


def project_spot_upright(center_track, size_track, H, scale_mult=1.0):
    """
    Projects a poster's anchor center `(cx, cy)` and scale through `H` onto the live wall,
    returning `(cx_live, cy_live, bw_live, bh_live)` with STRICTLY 0.00 deg rotation and
    exact upright rectangular geometry so the poster NEVER rotates or distorts its angle!
    """
    cx, cy = float(center_track[0]), float(center_track[1])
    w0 = float(size_track[0]) * float(scale_mult)
    h0 = float(size_track[1]) * float(scale_mult)
    d = 18.0

    probe = np.array([
        [[cx, cy]],
        [[cx + d, cy]],
        [[cx - d, cy]],
        [[cx, cy + d]],
        [[cx, cy - d]],
    ], dtype=np.float32)

    pr = cv2.perspectiveTransform(probe, H).reshape(5, 2)
    if not np.all(np.isfinite(pr)):
        return None

    c_live = pr[0]
    sx = 0.5 * float(np.linalg.norm(pr[1] - pr[2])) / d
    sy = 0.5 * float(np.linalg.norm(pr[3] - pr[4])) / d
    if not (0.25 <= sx <= 3.5 and 0.25 <= sy <= 3.5):
        return None

    s = float(np.clip(math.sqrt(sx * sy), 0.35, 2.80))
    return np.array([c_live[0], c_live[1], w0 * s, h0 * s], dtype=np.float32)


class PosterSpot:
    """Represents a single pinned poster position inside a WallScene."""
    def __init__(self, spot_id, center_raw, size_raw, ad_offset=0):
        self.spot_id = int(spot_id)
        self.center_raw = np.asarray(center_raw, dtype=np.float32).reshape(2)
        self.size_raw = np.asarray(size_raw, dtype=np.float32).reshape(2)
        self.ad_offset = int(ad_offset)

        # Tracking-resolution coordinates (set by parent WallScene)
        self.center_track = self.center_raw.copy()
        self.size_track = self.size_raw.copy()
        self.filter = OneEuroFilter(min_cutoff=0.25, beta=0.015, d_cutoff=1.0)


class WallScene:
    """
    A Reference Wall snapshot + SIFT landmarks capable of hosting 1 or MORE PosterSpots
    on that wall simultaneously.
    """
    def __init__(self, scene_id, image_filename, ref_frame_raw):
        self.scene_id = int(scene_id)
        self.image_filename = image_filename
        self.ref_frame_raw = ref_frame_raw.copy()
        self.spots = []  # List[PosterSpot]

        # Adapted tracking-res data
        self.ref_bgr_full = None
        self.ref_gray_track = None
        self.ref_mask_track = None
        self.ref_kp = None
        self.ref_des = None
        self.landmark_count = 0

        # Live tracking state
        self.is_tracking = False
        self.H_current = None
        self.consecutive_misses = 0
        self.last_inliers = 0

    def reset_tracking(self):
        self.is_tracking = False
        self.H_current = None
        self.last_inliers = 0
        for sp in self.spots:
            sp.filter.reset()

    def prepare_for_stream(self, stream_h, stream_w, track_h, track_w, clahe, sift):
        rh, rw = self.ref_frame_raw.shape[:2]
        if (rh, rw) != (stream_h, stream_w):
            self.ref_bgr_full = cv2.resize(self.ref_frame_raw, (stream_w, stream_h), interpolation=cv2.INTER_AREA)
        else:
            self.ref_bgr_full = self.ref_frame_raw.copy()

        sx_raw_to_track = track_w / float(rw)
        sy_raw_to_track = track_h / float(rh)
        for sp in self.spots:
            sp.center_track = np.array([
                sp.center_raw[0] * sx_raw_to_track,
                sp.center_raw[1] * sy_raw_to_track,
            ], dtype=np.float32)
            sp.size_track = np.array([
                sp.size_raw[0] * sx_raw_to_track,
                sp.size_raw[1] * sy_raw_to_track,
            ], dtype=np.float32)

        small_bgr = cv2.resize(self.ref_bgr_full, (track_w, track_h), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_mask_track = build_watermark_exclusion_mask(small_gray)
        self.ref_gray_track = clahe.apply(small_gray)

        kp, des = sift.detectAndCompute(self.ref_gray_track, self.ref_mask_track)
        self.ref_kp, self.ref_des = grid_balance_keypoints(kp, des, track_w, track_h)
        self.landmark_count = 0 if self.ref_kp is None else len(self.ref_kp)


class WallAnchorTracker:
    """
    Multi-Place & Multi-Wall Spatial Tracker.
    Lets the user stick posters to MULTIPLE places on the same wall or across different walls,
    automatically showing whichever wall spots are currently in camera view without rotating!
    """
    TRACK_WIDTH = 640

    def __init__(self, anchor_dir=ANCHOR_DIR, poster_aspect=1.5):
        self.anchor_dir = anchor_dir
        self.multi_json_path = os.path.join(anchor_dir, MULTI_JSON_NAME)
        self.legacy_json_path = os.path.join(anchor_dir, "wall_anchor.json")
        self.legacy_img_path = os.path.join(anchor_dir, "reference_wall.png")
        self.poster_aspect = float(poster_aspect)

        self.clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        self.sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.012, edgeThreshold=14)
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        self.scenes = []                    # List[WallScene]
        self.next_scene_id = 1
        self.next_spot_id = 1
        self.poster_scale_factor = 1.0

        # Stream & tracking dimensions
        self.stream_w = 0
        self.stream_h = 0
        self.track_w = self.TRACK_WIDTH
        self.track_h = 360

        # Shared 60-FPS LK optical flow state across frames
        self.prev_gray_track = None
        self.prev_mask_track = None
        self.lk_pts = None
        self.frame_idx = 0

        # Interactive Multi-Placement UI state
        self.placement_mode = True          # When True: green preview follows cursor & Left-Click adds a place!
        self.box_scale_ui = 0.22            # Default poster width = 22% of screen width
        self.latest_live_frame = None
        self.cursor_pos = None
        self.live_preview_landmarks = []
        self.last_visible_spots = []        # Cached [(spot_id, corners_full, ad_offset)] for right-click delete

        # Async SIFT relocalizer worker state
        self._lock = threading.Lock()
        self._bg_busy = False
        self._H_since_bg = np.eye(3, dtype=np.float64)
        self._pending_scene_updates = None  # Dict[scene_id -> (H_found_or_None, inliers)]

        self.load_anchors()

    # ------------------------------------------------------------------
    # Properties & Counts
    # ------------------------------------------------------------------
    @property
    def total_spots(self):
        return sum(len(sc.spots) for sc in self.scenes)

    @property
    def has_anchor(self):
        return self.total_spots > 0

    @property
    def is_tracking(self):
        return any(sc.is_tracking for sc in self.scenes)

    # ------------------------------------------------------------------
    # Persistence (Multi-Scene JSON + Legacy Migration)
    # ------------------------------------------------------------------
    def _ensure_scenes_prepared(self, stream_h, stream_w):
        if (self.stream_h, self.stream_w) == (stream_h, stream_w):
            return
        self.stream_h = stream_h
        self.stream_w = stream_w
        self.track_w = self.TRACK_WIDTH
        self.track_h = max(180, int(round(stream_h * (self.track_w / float(stream_w)))))
        for sc in self.scenes:
            sc.prepare_for_stream(stream_h, stream_w, self.track_h, self.track_w, self.clahe, self.sift)

    def load_anchors(self):
        """Loads multi-place wall anchors (or migrates a single legacy wall_anchor.json)."""
        if os.path.exists(self.multi_json_path):
            try:
                with open(self.multi_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.poster_scale_factor = float(data.get("scale", 1.0))
                self.scenes = []
                max_sc_id = 0
                max_sp_id = 0
                for sc_data in data.get("scenes", []):
                    img_file = sc_data["image_file"]
                    img_path = os.path.join(self.anchor_dir, img_file)
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    sc = WallScene(sc_data["scene_id"], img_file, img)
                    max_sc_id = max(max_sc_id, sc.scene_id)
                    for sp_data in sc_data.get("spots", []):
                        sp = PosterSpot(
                            sp_data["spot_id"],
                            sp_data["center"],
                            sp_data["size"],
                            sp_data.get("ad_offset", sp_data["spot_id"] - 1),
                        )
                        sc.spots.append(sp)
                        max_sp_id = max(max_sp_id, sp.spot_id)
                    if sc.spots:
                        self.scenes.append(sc)

                self.next_scene_id = max_sc_id + 1
                self.next_spot_id = max_sp_id + 1
                if self.scenes:
                    first_img = self.scenes[0].ref_frame_raw
                    self._ensure_scenes_prepared(first_img.shape[0], first_img.shape[1])
                    # Start with placement_mode ON too if user wants, or OFF when already saved?
                    # Keeping placement_mode True makes adding more places immediate with 1 click!
                    print(f"[INFO] Loaded {self.total_spots} saved wall place(s) across {len(self.scenes)} wall view(s).")
                    return
            except Exception as e:
                print(f"[WARNING] Failed to load {self.multi_json_path}: {e}")

        # Migrate legacy single-wall anchor if present
        if os.path.exists(self.legacy_json_path) and os.path.exists(self.legacy_img_path):
            try:
                with open(self.legacy_json_path, "r", encoding="utf-8") as f:
                    leg = json.load(f)
                img = cv2.imread(self.legacy_img_path)
                pts = np.array(leg["corners"], dtype=np.float32).reshape(4, 2)
                if img is not None:
                    center = np.mean(pts, axis=0)
                    w_box = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                    h_box = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                    sc_file = "scene_1.png"
                    os.makedirs(self.anchor_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(self.anchor_dir, sc_file), img)
                    sc = WallScene(1, sc_file, img)
                    sc.spots.append(PosterSpot(1, center, [w_box, h_box], ad_offset=0))
                    self.scenes = [sc]
                    self.next_scene_id = 2
                    self.next_spot_id = 2
                    self._ensure_scenes_prepared(img.shape[0], img.shape[1])
                    self.save_anchors()
                    print("[INFO] Migrated existing wall anchor into Multi-Place format.")
            except Exception as e:
                print(f"[WARNING] Could not migrate legacy anchor: {e}")

    def save_anchors(self):
        os.makedirs(self.anchor_dir, exist_ok=True)
        payload = {
            "scale": self.poster_scale_factor,
            "scenes": [],
        }
        for sc in self.scenes:
            if not sc.spots:
                continue
            payload["scenes"].append({
                "scene_id": sc.scene_id,
                "image_file": sc.image_filename,
                "spots": [
                    {
                        "spot_id": sp.spot_id,
                        "center": sp.center_raw.tolist(),
                        "size": sp.size_raw.tolist(),
                        "ad_offset": sp.ad_offset,
                    }
                    for sp in sc.spots
                ],
            })
        with open(self.multi_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------
    # Adding, Removing, & Resizing Multiple Wall Places
    # ------------------------------------------------------------------
    def add_spot_at_live_point(self, frame, cx_full, cy_full):
        """
        Sticks a new poster at `(cx_full, cy_full)` on the currently viewed wall!
        - If an existing WallScene is actively tracked with strong viewport overlap (>=55%),
          maps the new spot directly into that WallScene so all spots on the same wall move
          in lockstep!
        - Otherwise (new wall or panned to a new area of the room), captures a fresh WallScene!
        """
        fh, fw = frame.shape[:2]
        self._ensure_scenes_prepared(fh, fw)

        box_w_full = fw * self.box_scale_ui
        box_h_full = box_w_full / max(self.poster_aspect, 0.25)

        cx_track = cx_full * (self.track_w / float(fw))
        cy_track = cy_full * (self.track_h / float(fh))
        bw_track = box_w_full * (self.track_w / float(fw))
        bh_track = box_h_full * (self.track_h / float(fh))

        spot_id = self.next_spot_id
        self.next_spot_id += 1
        ad_offset = spot_id - 1

        # Check if we can attach to an already-tracked scene with high overlap
        attached_scene = None
        for sc in self.scenes:
            if sc.is_tracking and sc.H_current is not None:
                scr = np.float32([
                    [0, 0], [self.track_w, 0], [self.track_w, self.track_h], [0, self.track_h]
                ]).reshape(-1, 1, 2)
                pr_scr = cv2.perspectiveTransform(scr, sc.H_current).reshape(4, 2)
                overlap = quad_screen_overlap_ratio(pr_scr, self.track_w, self.track_h)
                if overlap >= 0.55:
                    try:
                        H_inv = np.linalg.inv(sc.H_current)
                        # Map live center + local scale back into scene's reference coordinates
                        mapped = project_spot_upright(
                            [cx_track, cy_track],
                            [bw_track / max(self.poster_scale_factor, 0.1),
                             bh_track / max(self.poster_scale_factor, 0.1)],
                            H_inv,
                            scale_mult=1.0,
                        )
                        if mapped is not None:
                            rh, rw = sc.ref_frame_raw.shape[:2]
                            tx_to_raw = rw / float(self.track_w)
                            ty_to_raw = rh / float(self.track_h)
                            c_raw = [mapped[0] * tx_to_raw, mapped[1] * ty_to_raw]
                            sz_raw = [mapped[2] * tx_to_raw, mapped[3] * ty_to_raw]
                            sp = PosterSpot(spot_id, c_raw, sz_raw, ad_offset=ad_offset)
                            sp.center_track = np.array([mapped[0], mapped[1]], dtype=np.float32)
                            sp.size_track = np.array([mapped[2], mapped[3]], dtype=np.float32)
                            sc.spots.append(sp)
                            attached_scene = sc
                            break
                    except np.linalg.LinAlgError:
                        pass

        if attached_scene is not None:
            self.save_anchors()
            print(f"[ADDED] Poster #{spot_id} stuck to Scene #{attached_scene.scene_id} "
                  f"(Total places: {self.total_spots})!")
            return spot_id

        # Create a brand new WallScene for this wall view!
        sc_id = self.next_scene_id
        self.next_scene_id += 1
        img_file = f"scene_{sc_id}.png"
        os.makedirs(self.anchor_dir, exist_ok=True)
        cv2.imwrite(os.path.join(self.anchor_dir, img_file), frame)

        new_sc = WallScene(sc_id, img_file, frame)
        sp = PosterSpot(
            spot_id,
            [cx_full, cy_full],
            [box_w_full / max(self.poster_scale_factor, 0.1),
             box_h_full / max(self.poster_scale_factor, 0.1)],
            ad_offset=ad_offset,
        )
        new_sc.spots.append(sp)
        new_sc.prepare_for_stream(fh, fw, self.track_h, self.track_w, self.clahe, self.sift)
        new_sc.is_tracking = True
        new_sc.H_current = np.eye(3, dtype=np.float64)
        new_sc.consecutive_misses = 0

        # Ensure LK optical flow is primed on current frame
        small_bgr = cv2.resize(frame, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA)
        small_g = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        m_track = build_watermark_exclusion_mask(small_g)
        g_track = self.clahe.apply(small_g)
        self.prev_gray_track = g_track
        self.prev_mask_track = m_track
        self.lk_pts = self._detect_lk_features(g_track, m_track)

        with self._lock:
            self.scenes.append(new_sc)
        self.save_anchors()
        print(f"[ADDED] Poster #{spot_id} anchored on new Wall Scene #{sc_id} "
              f"({new_sc.landmark_count} landmarks | Total places: {self.total_spots})!")
        return spot_id

    def remove_spot_at_point_or_last(self, x_full=None, y_full=None):
        """Removes the clicked poster (if x_full, y_full hits a visible poster) or the last added poster."""
        target_id = None
        if x_full is not None and y_full is not None and self.last_visible_spots:
            pt = (float(x_full), float(y_full))
            for sp_id, corners, _ in reversed(self.last_visible_spots):
                if cv2.pointPolygonTest(np.round(corners).astype(np.int32), pt, False) >= 0:
                    target_id = sp_id
                    break

        if target_id is None:
            # Remove the highest spot_id (most recently placed)
            all_ids = [sp.spot_id for sc in self.scenes for sp in sc.spots]
            if not all_ids:
                return
            target_id = max(all_ids)

        with self._lock:
            for sc in self.scenes:
                sc.spots = [sp for sp in sc.spots if sp.spot_id != target_id]
            self.scenes = [sc for sc in self.scenes if len(sc.spots) > 0]

        self.save_anchors()
        print(f"[REMOVED] Removed Poster #{target_id} (Remaining places: {self.total_spots}).")

    def clear_all_anchors(self):
        """Removes all saved wall places so user can start fresh."""
        with self._lock:
            self.scenes = []
            self.next_scene_id = 1
            self.next_spot_id = 1
            self.prev_gray_track = None
            self.lk_pts = None
            self._pending_scene_updates = None
            self.last_visible_spots = []
        self.placement_mode = True
        if os.path.exists(self.multi_json_path):
            try:
                os.remove(self.multi_json_path)
            except OSError:
                pass
        print("\n[CLEARED] All wall places cleared! Left-click anywhere on walls to place new posters.\n")

    def adjust_poster_size(self, factor):
        self.box_scale_ui = float(np.clip(self.box_scale_ui * factor, 0.08, 0.60))
        if self.has_anchor:
            self.poster_scale_factor = float(np.clip(self.poster_scale_factor * factor, 0.35, 2.50))
            for sc in self.scenes:
                for sp in sc.spots:
                    sp.filter.reset()
            self.save_anchors()

    def toggle_placement_mode(self):
        self.placement_mode = not self.placement_mode
        state = "ON (Left-Click adds poster)" if self.placement_mode else "OFF (Broadcast View - Double-Click adds)"
        print(f"[MODE] Placement Cursor {state}")

    # ------------------------------------------------------------------
    # Mouse Interaction
    # ------------------------------------------------------------------
    def mouse_callback(self, event, x, y, flags, param):
        self.cursor_pos = (int(x), int(y))

        if event == cv2.EVENT_MOUSEWHEEL:
            self.adjust_poster_size(1.10 if flags > 0 else 0.91)
            return

        if event == cv2.EVENT_LBUTTONDOWN and self.placement_mode:
            if self.latest_live_frame is not None:
                self.add_spot_at_live_point(self.latest_live_frame.copy(), float(x), float(y))

        elif event == cv2.EVENT_LBUTTONDBLCLK and not self.placement_mode:
            if self.latest_live_frame is not None:
                self.add_spot_at_live_point(self.latest_live_frame.copy(), float(x), float(y))

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.remove_spot_at_point_or_last(float(x), float(y))

    # ------------------------------------------------------------------
    # Multi-Scene SIFT Relocalizer (Background Thread)
    # ------------------------------------------------------------------
    def _match_all_scenes(self, gray_track, mask_track, scenes_snapshot):
        results = {}
        kp_live, des_live = self.sift.detectAndCompute(gray_track, mask_track)
        kp_live, des_live = grid_balance_keypoints(kp_live, des_live, self.track_w, self.track_h)

        if des_live is None or kp_live is None or len(kp_live) < 6:
            for sc in scenes_snapshot:
                results[sc.scene_id] = (None, 0)
            return results

        for sc in scenes_snapshot:
            if sc.ref_des is None or sc.ref_kp is None or len(sc.ref_kp) < 6:
                results[sc.scene_id] = (None, 0)
                continue

            raw_matches = self.bf.knnMatch(sc.ref_des, des_live, k=2)
            good = []
            for pair in raw_matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < 0.74 * n.distance:
                        good.append(m)

            if len(good) < 8:
                results[sc.scene_id] = (None, 0)
                continue

            pts_ref = np.float32([sc.ref_kp[m.queryIdx].pt for m in good])
            pts_live = np.float32([kp_live[m.trainIdx].pt for m in good])

            H_found, _, inliers = solve_scene_transform(
                pts_ref, pts_live, self.track_w, self.track_h, ransac_thresh=4.5
            )
            if H_found is not None and inliers >= 8:
                results[sc.scene_id] = (H_found, inliers)
            else:
                results[sc.scene_id] = (None, 0)

        return results

    def _launch_bg_relocalizer(self, gray_copy, mask_copy):
        with self._lock:
            if self._bg_busy or not self.scenes:
                return
            self._bg_busy = True
            self._H_since_bg = np.eye(3, dtype=np.float64)
            scenes_snap = list(self.scenes)

        def _worker():
            try:
                res = self._match_all_scenes(gray_copy, mask_copy, scenes_snap)
                with self._lock:
                    self._pending_scene_updates = res
            finally:
                with self._lock:
                    self._bg_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Shared 60-FPS Watermark-Masked Optical Flow
    # ------------------------------------------------------------------
    def _detect_lk_features(self, gray_track, mask_track):
        return cv2.goodFeaturesToTrack(
            gray_track,
            maxCorners=320,
            qualityLevel=0.018,
            minDistance=12,
            blockSize=7,
            mask=mask_track,
        )

    def _compute_frame_delta(self, gray_track, mask_track):
        """
        Computes frame-to-frame camera motion `H_delta` using Forward-Backward Pyramidal LK
        Optical Flow + upright-safe 3-DOF Scale+Translation RANSAC.
        Guarantees 0.00 deg rotation and zero perspective skew/wobble between adjacent frames.
        """
        if self.prev_gray_track is None:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track, mask_track)
            return np.eye(3, dtype=np.float64), True

        if self.lk_pts is None or len(self.lk_pts) < 35:
            self.lk_pts = self._detect_lk_features(self.prev_gray_track, self.prev_mask_track)
            if self.lk_pts is None or len(self.lk_pts) < 8:
                self.prev_gray_track = gray_track.copy()
                self.prev_mask_track = mask_track.copy()
                return None, False

        lk_params = dict(
            winSize=(23, 23),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        pts_next, st_f, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_track, gray_track, self.lk_pts, None, **lk_params)
        if pts_next is None:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = None
            return None, False

        pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_track, self.prev_gray_track, pts_next, None, **lk_params)
        if pts_back is None:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = None
            return None, False

        fb_err = np.linalg.norm((self.lk_pts - pts_back).reshape(-1, 2), axis=1)
        valid = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5)

        next_xy = pts_next.reshape(-1, 2)
        in_bounds = (
            (next_xy[:, 0] >= 0) & (next_xy[:, 0] < self.track_w) &
            (next_xy[:, 1] >= 0) & (next_xy[:, 1] < self.track_h)
        )
        valid &= in_bounds
        valid_idx = np.where(valid)[0]
        if len(valid_idx) > 0:
            xi = next_xy[valid_idx, 0].astype(np.int32)
            yi = next_xy[valid_idx, 1].astype(np.int32)
            valid_idx = valid_idx[mask_track[yi, xi] > 0]

        if len(valid_idx) < 7:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track, mask_track)
            return None, False

        good_prev = self.lk_pts[valid_idx].reshape(-1, 2)
        good_next = pts_next[valid_idx].reshape(-1, 2)

        # Prioritize 3-DOF (Scale + Translation) for frame-to-frame delta to eliminate
        # perspective wobbling and breathing on thin railing/stair features
        H_delta, inlier_b, inl = fit_upright_3dof_ransac(good_prev, good_next, thresh=2.2)
        if H_delta is None or inl < 6:
            H_delta, inlier_b, inl = solve_scene_transform(
                good_prev, good_next, self.track_w, self.track_h, ransac_thresh=2.5
            )
        if H_delta is None or inl < 6:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track, mask_track)
            return None, False

        kept = good_next[inlier_b].reshape(-1, 1, 2)
        if len(kept) < 90:
            fresh = self._detect_lk_features(gray_track, mask_track)
            if fresh is not None and len(fresh) >= 8:
                kept = fresh
        self.lk_pts = kept
        self.prev_gray_track = gray_track.copy()
        self.prev_mask_track = mask_track.copy()
        return H_delta, True

    # ------------------------------------------------------------------
    # Main Per-Frame Update -> Returns ALL Visible Upright Wall Posters!
    # ------------------------------------------------------------------
    def update(self, frame, sync_reloc=False):
        """
        Processes a live BGR frame.
        Returns:
            visible_posters: List of `(spot_id, upright_corners_4x2, ad_offset)` for every
                             saved wall spot currently visible in the camera view!
        """
        self.latest_live_frame = frame
        fh, fw = frame.shape[:2]
        self.frame_idx += 1

        self._ensure_scenes_prepared(fh, fw)

        small_bgr = cv2.resize(frame, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA)
        small_gray_raw = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        mask_track = build_watermark_exclusion_mask(small_gray_raw)
        gray_track = self.clahe.apply(small_gray_raw)

        # Update landmark preview dots when in placement mode
        if self.placement_mode and (self.frame_idx % 4 == 1 or len(self.live_preview_landmarks) == 0):
            pts = self._detect_lk_features(gray_track, mask_track)
            if pts is not None:
                xy = pts.reshape(-1, 2).copy()
                xy[:, 0] *= fw / float(self.track_w)
                xy[:, 1] *= fh / float(self.track_h)
                self.live_preview_landmarks = xy
            else:
                self.live_preview_landmarks = []

        if not self.scenes:
            self.last_visible_spots = []
            return []

        # 1. Step shared 60-FPS LK optical flow across any currently tracked scenes
        any_tracking = any(sc.is_tracking for sc in self.scenes)
        if any_tracking:
            H_delta, flow_ok = self._compute_frame_delta(gray_track, mask_track)
            if flow_ok and H_delta is not None:
                for sc in self.scenes:
                    if sc.is_tracking and sc.H_current is not None:
                        sc.H_current = H_delta @ sc.H_current
                with self._lock:
                    if self._bg_busy:
                        self._H_since_bg = H_delta @ self._H_since_bg
            else:
                # Sudden whip-pan or covered lens -> drop optical flow cleanly
                for sc in self.scenes:
                    sc.reset_tracking()
        else:
            self.prev_gray_track = gray_track.copy()
            self.prev_mask_track = mask_track.copy()
            self.lk_pts = self._detect_lk_features(gray_track, mask_track)

        # 2. Consume completed background SIFT relocalization / drift-correction
        pending = None
        with self._lock:
            if self._pending_scene_updates is not None:
                pending = self._pending_scene_updates
                H_catchup = self._H_since_bg.copy()
                self._pending_scene_updates = None

        if pending is not None:
            self._apply_scene_updates(pending, H_catchup)

        # 3. Trigger SIFT relocalization
        if sync_reloc:
            sync_res = self._match_all_scenes(gray_track, mask_track, list(self.scenes))
            self._apply_scene_updates(sync_res, np.eye(3, dtype=np.float64))
        else:
            if (not any_tracking) or (self.frame_idx % 5 == 0):
                self._launch_bg_relocalizer(gray_track.copy(), mask_track.copy())

        # 4. Project every visible PosterSpot with STRICTLY 0.00 deg upright orientation!
        sx_full = fw / float(self.track_w)
        sy_full = fh / float(self.track_h)
        visible_posters = []

        for sc in self.scenes:
            if not sc.is_tracking or sc.H_current is None:
                continue

            any_spot_near_view = False
            for sp in sc.spots:
                rect_t = project_spot_upright(
                    sp.center_track, sp.size_track, sc.H_current, scale_mult=self.poster_scale_factor
                )
                if rect_t is None:
                    sp.filter.reset()
                    continue

                cx_f = rect_t[0] * sx_full
                cy_f = rect_t[1] * sy_full
                bw_f = rect_t[2] * sx_full
                bh_f = rect_t[3] * sy_full

                # Check if within extended neighborhood of camera view (keeps scene warm during slight pan)
                if (-fw * 0.6 <= cx_f <= fw * 1.6) and (-fh * 0.6 <= cy_f <= fh * 1.6):
                    any_spot_near_view = True

                raw_box = make_box_around_center(cx_f, cy_f, bw_f, bh_f)
                if quad_screen_overlap_ratio(raw_box, fw, fh) >= 0.06:
                    # Smooth [cx, cy, bw, bh] via One-Euro Filter -> ALWAYS 0.00 deg upright!
                    filt_vec = sp.filter.filter(np.array([cx_f, cy_f, bw_f, bh_f], dtype=np.float32))
                    smooth_box = make_box_around_center(filt_vec[0], filt_vec[1], filt_vec[2], filt_vec[3])
                    visible_posters.append((sp.spot_id, smooth_box, sp.ad_offset))
                else:
                    sp.filter.reset()

            if not any_spot_near_view and sc.consecutive_misses >= 2:
                sc.reset_tracking()

        self.last_visible_spots = visible_posters
        return visible_posters

    def _apply_scene_updates(self, updates_dict, H_catchup):
        for sc in self.scenes:
            if sc.scene_id not in updates_dict:
                continue
            H_reloc, inliers = updates_dict[sc.scene_id]
            if H_reloc is not None:
                H_synced = H_catchup @ H_reloc
                sc.last_inliers = inliers
                sc.consecutive_misses = 0
                if not sc.is_tracking or sc.H_current is None:
                    sc.is_tracking = True
                    for sp in sc.spots:
                        sp.filter.reset()
                    sc.H_current = H_synced
                else:
                    # Smoothly blend SIFT relocalization with active optical flow (82% optical flow, 18% SIFT)
                    # to eliminate the periodic 5-frame twitch / micro-jump
                    sc.H_current = 0.82 * sc.H_current + 0.18 * H_synced
            else:
                sc.consecutive_misses += 1
                if sc.is_tracking and sc.consecutive_misses >= 4:
                    sc.reset_tracking()

    # ------------------------------------------------------------------
    # Multi-Place Interactive Overlay
    # ------------------------------------------------------------------
    def draw_placement_ui(self, frame):
        """Draws the live 1-click placement cursor box and landmark indicator when placement_mode is ON."""
        if not self.placement_mode:
            return

        h, w = frame.shape[:2]

        # Subtle cyan dots on real room landmarks
        for pt in self.live_preview_landmarks:
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 220, 0), -1)

        cx, cy = self.cursor_pos if self.cursor_pos is not None else (w // 2, h // 2)
        bw = w * self.box_scale_ui * self.poster_scale_factor
        bh = bw / max(self.poster_aspect, 0.25)
        q_i = np.round(make_box_around_center(float(cx), float(cy), bw, bh)).astype(np.int32)

        preview = frame.copy()
        cv2.fillConvexPoly(preview, q_i, (0, 200, 80))
        cv2.addWeighted(preview, 0.20, frame, 0.80, 0, frame)
        cv2.polylines(frame, [q_i], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(frame, f"+ PLACE #{self.next_spot_id}", (q_i[0][0] + 6, max(65, q_i[0][1] - 8)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
