# Raptor — Virtual Pitch-Side Advertising for Grassroots Sports

> **SpiritX 2.0** (*"Where Sports Meets Technology"* — Organized by MoraSpirit)

---

## What This Project Is About

**Raptor** is a virtual advertising and local sponsorship platform built for university and community sports livestreams.

It allows sports broadcasters to place virtual sponsor billboards directly onto the playing field or perimeter during a live match—without printing physical banners or buying expensive stadium equipment. Whenever the cameraman naturally points the camera at a chosen spot on the pitch, the scheduled sponsor's billboard appears seamlessly as part of the ground, blending with the natural lighting while players run in front of it.

At the same time, local businesses (like nearby cafés, bookshops, eateries, and tutoring centers) can visit an online dashboard, pick an upcoming match, book an affordable time slot, and have their advertisement automatically displayed during the live stream.

---

## The Current Situation

University and school sports in Sri Lanka—led by initiatives like **MoraSpirit**—command massive attention, covering hundreds of matches a year and reaching over a hundred thousand students, athletes, and alumni. Despite this huge audience, grassroots sports broadcasting faces several major hurdles:

1. **Broadcasts Are Expensive to Run, Yet Hard to Monetize:**
   Covering hundreds of live matches requires cameras, mobile data, equipment, and dedicated volunteer crews. Yet most university matches generate little to no on-ground advertising income.
2. **Physical Banners Are Costly and Wasteful:**
   Printing traditional PVC flex banners for every match is expensive, logistically difficult to transport between grounds, only visible to people physically at the venue, and creates large amounts of single-use plastic waste.
3. **Small Local Businesses Are Locked Out:**
   Full-tournament sponsorships are too expensive for small campus-adjacent shops, leaving them with no easy way to reach thousands of students watching matches online.
4. **Pro TV Virtual Ads Are Out of Reach:**
   The virtual grass ads seen on international cricket and football broadcasts require tens of thousands of dollars in specialized broadcast trucks, custom camera hardware, and dedicated operators—making them completely inaccessible to university media teams.
5. **No Proof of Value for Sponsors:**
   Even when small businesses do sponsor a university event, they rarely receive clear proof of how many people saw their brand or for how long.

---

## What We Are Going to Address

Raptor bridges the gap between grassroots sports media and local businesses by addressing four core needs:

1. **Zero-Waste, Zero-Banner Virtual Ad Placement:**
   Broadcasters simply set up a few camera views on the pitch before the match. During the live game, the cameraman films normally—whenever the camera points toward a configured view, the virtual billboard appears naturally on the field.
2. **Realistic Look Without Distorting Brands:**
   Virtual ads are adjusted to match the match's natural lighting and shadows so they look like part of the ground rather than a fake sticker, while still keeping sponsor logos and colors clear and recognizable.
3. **Affordable Self-Serve Time Slots for Local Shops:**
   Instead of expensive full-event contracts, local businesses can purchase short, budget-friendly time slots (such as 5-minute windows) through a simple self-serve dashboard. Shops without designers can also generate clean, readable billboards in seconds, and broadcasters retain full approval control before anything goes live.
4. **Fair Billing & Verified Proof of Visibility:**
   Rather than charging a shop even if the camera never pointed at their ad spot, Raptor tracks the exact time the billboard was actually visible on screen—giving local sponsors transparent, verifiable proof of their return on investment.

---

## Impact

- **For Broadcasters & Sports Councils (e.g., MoraSpirit):** Turns live university sports coverage from an ongoing expense into a self-funding broadcast model without disrupting how crews already work.
- **For Local Businesses:** Opens up affordable, high-visibility advertising to thousands of students and alumni during live matches.
- **For the Environment:** Eliminates the need for single-use printed PVC flex banners at university and school sporting events.

---

## 🏏 Unified Virtual Ad Visualizer (`main.py`)

`main.py` is now the single unified entry point combining **Lab 4's Zero-Jitter 3D Wall, Column & Ground Lock Tracker** (`lab_tests/lab04_wall_lock_tracker.py`) with the **Broadcast Ad Engine** (`src/cricket_ad_engine.py`) and built-in **DroidCam** connection handling.

### What Happens Now When You Run `python main.py`

1. **Connects to Your Camera (DroidCam or Webcam):**
   - Prompts for your DroidCam Wi-Fi IP or USB/webcam index if no argument is passed (or accepts a shorthand IP like `192.168.1.50`, full URL, or device index directly).
   - Enables low-latency frame buffering (`CAP_PROP_BUFFERSIZE = 1`) and automatically retries DroidCam's `/mjpegfeed` endpoint if `/video` fails.
2. **Loads Depth Anything V2 (ONNX) + Sponsor Playlist (`assets/`):**
   - Loads `lab_tests/models/depth_anything_v2_small.onnx` (auto-downloaded on first run) for one-shot 3D surface estimation.
   - Loads all `.png` / `.jpg` sponsor banners from `assets/` into `CricketAdEngine` for automatic 8-second rotation across anchored spots.
3. **Places Ads in True 3D (Two Placement Workflows):**
   - **1-Click 3D Lock:** Left-click any angled wall, column, or ground/floor. Depth Anything V2 + RANSAC plane fitting + LSD vertical-edge snapping estimates the 3D surface normal and projects the sponsor banner with true perspective foreshortening.
   - **4-Corner Plane Cage (`M`):** Freezes the frame and snaps 4 clicked corners magnetically onto detected LSD lines/intersections—ideal for narrow columns, perimeter boards, or sharp architectural edges.
4. **Tracks Zero-Jitter at 30–60 FPS & Auto-Relocks When You Look Away and Return:**
   - Uses always-on **Forward-Backward Pyramidal Lucas-Kanade Optical Flow** + **8-DOF `USAC_MAGSAC` Homography** + **Stationary Deadband** (`< 0.35 px` for zero shimmer when still) + **One-Euro corner filtering**.
   - Automatically **hides** ads when the camera pans away and smoothly **fades them back in** on relock using a **Multi-Angle Keyframe Bank (up to 4 keyframes per anchor)** + **sub-pixel ECC refinement**.
5. **Interactive 3D Plane Editing + Broadcast Realism:**
   - Drag inside any ad to slide it in 3D along its surface; drag yellow corner handles (or scroll mouse wheel) to resize; press `S` to snap orientation parallel to any clicked LSD edge; press `D` to hide editor handles for a clean broadcast feed.
   - Every visible ad is composited through `CricketAdEngine` with **CIELAB $L^*$ lighting & shadow matching**, optional **foreground/person occlusion**, and **automatic sponsor rotation**.

### Core Pillars Implemented

| Feature | Technique | How It Works Now |
| :--- | :--- | :--- |
| **1. 3D Wall/Ground Placement** | Depth Anything V2 (ONNX) + RANSAC + LSD | 1-click 3D surface normal & edge-snapped perspective quad, plus `[M]` 4-corner magnetic cage for columns/boards. |
| **2. Zero-Jitter Lock & Relock** | LK Flow + 8-DOF `USAC_MAGSAC` + Keyframes + ECC | Smooth 30–60 FPS tracking, `< 0.35 px` still deadband, One-Euro smoothing, auto-hide when looking away, smooth fade-in on return. |
| **3. Lighting & Shadow Match** | CIELAB $L^*$ Luminance Transfer | Samples real-world surface luminance so natural shadows fall across the virtual ad while keeping sponsor colors readable (`[B]` to toggle). |
| **4. Player / Person Occlusion** | Adaptive Foreground Chroma Masking | Keeps people/hands walking in front of the wall or field in front of the virtual ad (`[O]` to toggle). |
| **5. Dynamic Sponsor Rotation** | Rotating Multi-Spot Playlist | Auto-rotates sponsor banners from `assets/` every 8 seconds across all placed spots (`[N]` to switch immediately). |

*(The previous 2D zero-rotation multi-place tracker from `src/wall_anchor_tracker.py` is still preserved as an optional `--mode 2d` fallback.)*

---

## 📱 Mobile Camera Setup (DroidCam)

### Prerequisites
1. **Python 3.9+** installed on your laptop.
2. Required Python packages:
   ```bash
   pip install opencv-python numpy onnxruntime
   ```
3. A smartphone (Android or iOS) with the **DroidCam** app installed from Google Play or Apple App Store.

### Connection Methods

#### Method 1: Direct Wi-Fi Stream (Quickest — No PC Client Required)
1. Connect your **phone** and **laptop** to the **same Wi-Fi network** (or your phone's hotspot).
2. Open **DroidCam** on your phone and note the **WiFi IP** (e.g., `192.168.1.50`) and **Port** (`4747`).
3. Run `main.py` with just the IP or the full stream URL:
   ```bash
   python main.py 192.168.1.50
   # or
   python main.py "http://192.168.1.50:4747/video"
   ```

#### Method 2: DroidCam Windows Client (Best for Low Latency via USB)
1. Install **DroidCam Client for PC** from [dev47apps.com](https://www.dev47apps.com/).
2. Enable **USB Debugging** on Android, connect via USB cable, select USB mode in DroidCam PC Client, and click **Start**.
3. Run `main.py` using the virtual webcam index (`1` or `2`; `0` is usually your built-in laptop webcam):
   ```bash
   python main.py 1
   ```

---

## 🚀 Running the Visualizer

```bash
# Interactive menu (prompts for DroidCam Wi-Fi IP or USB/webcam index):
python main.py

# DroidCam Wi-Fi (shorthand IP automatically expands to http://<IP>:4747/video):
python main.py 192.168.1.50

# DroidCam Wi-Fi (full URL):
python main.py "http://<PHONE_IP>:4747/video"

# DroidCam USB Client or laptop webcam:
python main.py 1

# Optional: run the legacy 2D zero-rotation tracker instead of Lab 4 3D:
python main.py --source 1 --mode 2d
```

### Optional CLI Flags
- `--source`: Camera index (`0`, `1`) or DroidCam URL/IP (alternative to positional argument).
- `--mode {3d,2d}`: `3d` (default, Lab 4 3D Wall/Column/Ground Lock) or `2d` (legacy zero-rotation tracker).
- `--assets`: Folder containing sponsor banners (default: `assets`).
- `--input-size`: Depth Anything V2 ONNX input resolution (default: `392`).
- `--deadband`: Stationary LK deadband in pixels (default: `0.35`).
- `--patch-radius`: RANSAC plane-fit patch radius in pixels (default: `45`).
- `--model`: Custom path to `depth_anything_v2_small.onnx`.

### Controls (Default 3D Mode)
- **Left-Click** (empty surface): Place a new 3D-locked sponsor ad (Depth Anything V2 + LSD edge-snap).
- **Drag Ad Body / Yellow Corner Handles**: Slide an existing ad along its 3D plane or resize it in 3D.
- **Right-Click** (on an ad) or **`U` / `Backspace`**: Remove that ad (or undo last ad).
- **`M`**: Enter **4-Corner Column/Wall Cage** mode (freezes frame + magnetic LSD edge/intersection snap; click 4 corners).
- **`S`**: Snap selected ad's orientation dead-on parallel to any clicked LSD edge.
- **Mouse Scroll Wheel** or **`+` / `-`**: Resize selected ad.
- **`[` / `]`**: Rotate selected ad in-plane (yaw).
- **`I / J / K / L`**: Fine 3D nudge along the surface plane.
- **`N`**: Switch to the next sponsor banner from `assets/`.
- **`O`**: Toggle Person / Foreground Occlusion ON/OFF.
- **`B`**: Toggle CIELAB Wall Lighting & Shadow Match ON/OFF.
- **`D`**: Toggle editor handles, cage & debug overlay (turn OFF for a clean broadcast view).
- **`E`**: Toggle LSD Edge-Snap ON/OFF for 1-click placement.
- **`SPACE`**: Freeze / unfreeze live video frame.
- **`C`**: Clear all placed anchors.
- **`Q` / `ESC`**: Cancel active edit mode (`M` / `S`) or quit.

### Customizing Sponsor Ads
Drop any `.png`, `.jpg`, or `.jpeg` banners into [`assets/`](assets/) and `CricketAdEngine` will automatically load and rotate through them across all locked surfaces.

---

## 🧪 Testing & Standalone Labs

### Camera Connectivity Check
```bash
# Quick camera test:
python tests/test_camera.py "http://<PHONE_IP>:4747/video"

# Camera FPS + approximate intrinsics K check (Lab 0):
python lab_tests/lab00_camera_check.py --source "http://<PHONE_IP>:4747/video"
```

### Standalone 3D R&D Labs (`lab_tests/`)
Each stage of the 3D pipeline can also be tested independently—see [`lab_tests/README.md`](lab_tests/README.md) for full details:
- `lab00_camera_check.py`: Camera feed, FPS & approximate pinhole intrinsics `K`.
- `lab01_depth_anything_v2.py`: Live RGB vs. Depth Anything V2 (ONNX) disparity map.
- `lab02_3d_plane_normal.py`: 1-click 3D RANSAC plane fitting, surface normal & `WALL`/`GROUND` classification.
- `lab03_3d_quad_projection.py`: LSD vertical-line gravity refinement + 3D perspective quad projection.
- `lab04_wall_lock_tracker.py`: Zero-jitter 3D wall/column/ground lock tracker + interactive plane editor (integrated into `main.py`).

---

## 🔧 Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **`Could not open camera source` (Wi-Fi)** | Devices on different networks or firewall block | Ensure phone and PC are on the same Wi-Fi subnet or mobile hotspot. Allow port `4747` through Windows Defender Firewall. `main.py` automatically tries `/mjpegfeed` if `/video` fails. |
| **Lag / High Latency on Wi-Fi** | Network congestion or 2.4 GHz interference | Use 5 GHz Wi-Fi, phone hotspot, or **Method 2 (USB Debugging)**. Set DroidCam resolution to 720p (`1280x720`). |
| **Black screen or wrong camera index** | OpenCV picked built-in laptop webcam | Try index `1`, `2`, or `3` instead of `0`. |
| **Slow first startup in 3D mode** | ONNX model downloading | On first run, `depth_anything_v2_small.onnx` (~99 MB) downloads automatically into `lab_tests/models/`. Subsequent runs start immediately. |
| **Stream drops when phone sleeps** | Background app battery restrictions | Keep DroidCam app in foreground, or disable battery optimization for DroidCam. |

---

## 📂 Repository Structure

- [`main.py`](main.py): Unified application entry point combining Lab 4's 3D lock tracker, `CricketAdEngine`, DroidCam setup, and optional `--mode 2d` fallback.
- [`lab_tests/`](lab_tests/): 3D perception & tracking modules and standalone R&D labs:
  - `lab04_wall_lock_tracker.py`: Zero-jitter 3D wall/column/ground lock tracker, 4-corner cage, 3D editor, multi-keyframe bank & ECC relock.
  - `lab00_camera_check.py` – `lab03_3d_quad_projection.py`: Intrinsics `K`, Depth Anything V2 ONNX wrapper, 3D plane normals & LSD projection.
  - `models/`: Cached `depth_anything_v2_small.onnx` weights.
- [`src/`](src/): Broadcast ad compositing & legacy 2D tracking modules:
  - `cricket_ad_engine.py`: Rotating sponsor ad loader, opacity-aware alpha blending, CIELAB lighting/shadow match, and foreground occlusion.
  - `wall_anchor_tracker.py`: Legacy 2D zero-rotation multi-place tracker (`--mode 2d`).
  - `homography_warper.py`, `plane_detector.py`, `wall_pinner.py`: Supporting geometry and pinning utilities.
- [`assets/`](assets/): Sponsor banners (`ad_sponsor1.png`–`ad_sponsor3.png`, `sample_poster.png`) rotated on locked spots.
- [`docs/`](docs/): Architecture design (`ARCHITECTURE_AND_DESIGN.md`), tech stack (`TECH_STACK.md`), and SpiritX 2.0 delegate booklet.
- [`tests/`](tests/): Camera connectivity and stream diagnostic script (`test_camera.py`).
