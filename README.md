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

## 🏏 Virtual Ad Visualizer (Mobile & Broadcast Engine)

This repository includes the complete live interactive visualizer (`main.py` and `src/`), bringing broadcast-grade virtual pitch and wall advertising directly to standard webcams and mobile smartphone cameras.

### The 4 Pillars Implemented (from Raptor Architecture):

| Feature | Broadcast Technique | How It Works in Visualizer |
| :--- | :--- | :--- |
| **1. 3D Perspective Projection** | Section 3: Homography Transfer | Calculates $H = \text{cv2.findHomography}()$ so the ad adheres flatly to the wall or field with true perspective foreshortening. |
| **2. Player / Person Occlusion** | Section 5: Adaptive Chroma-Key | When a person walks or holds their hand/arm in front of the surface, **they stay in front of the ad** (the ad doesn't draw over them!). |
| **3. Lighting & Shadow Integration** | Section 4: CIELAB $L^*$ Match | The virtual ad samples real-world surface luminance. If a shadow is cast on the wall/ground, it naturally falls on the virtual ad. |
| **4. Dynamic Sponsor Rotation** | Section 7: Rotating Ad Playlist | Auto-rotates sponsor ads every 8 seconds (or press `N` to switch), just like sponsor transitions during match overs. |

---

## 📌 Spatial Anchor & Relocalization (Auto Show When Looking at Spot)

Implements **Sections 2 & 3 of the Raptor Broadcast Architecture** (`ORB + CLAHE + USAC_MAGSAC + Lucas-Kanade Optical Flow + One-Euro Filter`):

```
 1. Select Wall Spot ONCE               2. Point Camera Away             3. Return to That Wall Spot
 ┌───────────────────────────┐          ┌───────────────────────────┐    ┌───────────────────────────┐
 │ [Door]   P1───P2  [Switch]│          │                           │    │  [Door]  ┌─────┐ [Switch] │
 │          │     │          │   ───>   │   (Poster Automatically   │ ─> │          │ AD  │          │
 │          P4───P3          │          │         HIDDEN)           │    │          └─────┘          │
 └───────────────────────────┘          └───────────────────────────┘    └───────────────────────────┘
 Saves Reference Wall + 4 Corners        No false screen-stuck overlay    Recognizes landmarks & locks!
```

### Key Capabilities:
1. **Reference Anchor (`anchor_data/`)**: When you anchor a spot, the engine freezes the frame so points align cleanly, then saves the **Reference image** and coordinates.
2. **Automatic Hide When Pointing Away**: When you pan away from that physical spot, the poster **automatically disappears** instead of staying stuck on screen.
3. **Automatic Re-Detection Every Time You Return**: A background thread matches live camera frames against saved reference anchors using `CLAHE + Multi-Scale ORB + USAC_MAGSAC` Homography + gradient structural verification. The instant your camera sees that spot again, it recovers the exact 3D perspective angle and automatically displays the ad.
4. **60 FPS Optical Flow + One-Euro Stabilization**: Forward-backward `Pyramidal Lucas-Kanade Optical Flow` tracks pan/tilt/zoom smoothly while rejecting moving hands/people, and a `One-Euro Filter` removes hand-shake jitter.
5. **Multi-Place Anchoring (Zero-Rotation)**: Left-click multiple places across surfaces. Tracks exact 3D position `(cx, cy)` across pan/tilt/zoom and 30°+ camera angles while keeping posters strictly upright (`0.00°` rotation, `90.00°` corners).

---

## 📱 Mobile Camera Setup (DroidCam)

Connect your smartphone camera to your laptop and stream the video feed into Python/OpenCV:

### 📋 Prerequisites
1. **Python 3.8+** installed on your laptop.
2. Required Python libraries:
   ```bash
   pip install opencv-python numpy
   ```
3. A smartphone (Android or iOS) with the **DroidCam** app installed from Google Play or Apple App Store.

### 🚀 Connection Methods

#### Method 1: Direct Wi-Fi Stream (Recommended — No Laptop Client Required)
1. Connect your **phone** and **laptop** to the **same Wi-Fi network** (or connect your laptop to your phone's Wi-Fi hotspot).
2. Open the **DroidCam** app on your phone.
3. Note the connection details displayed:
   - **WiFi IP**: `http://<PHONE_IP>` (e.g., `192.168.1.15`)
   - **DroidCam Port**: `4747` (default)
4. Your video stream endpoint will be:
   ```text
   http://<PHONE_IP>:4747/video
   ```

#### Method 2: DroidCam Windows Client (Virtual Webcam & USB)
1. **Install DroidCam Client for PC** from [dev47apps.com](https://www.dev47apps.com/).
2. **Connect via Wi-Fi**: Open DroidCam on phone and PC, enter Device IP & Port, and click **Start**.
3. **Connect via USB (Low Latency / Offline)**: Enable **USB Debugging** in Android Developer Options, connect USB cable, select USB mode in DroidCam PC Client, and click **Start**.

---

## 🚀 Running the Visualizer

```bash
# Using DroidCam Wi-Fi stream:
python main.py "http://<PHONE_IP>:4747/video"

# Using USB or laptop webcam:
python main.py 0
```
*(Or simply run `python main.py` and follow the prompt).*

### Controls:
- **Left Mouse Click**: Stick a new poster at that surface position (click as many places as you want!).
- **Right Mouse Click** (on a poster) or **`U`**: Remove that poster (or undo last placed poster).
- **`P`** or **`SPACE`**: Hide/Show the green placement cursor box for clean broadcast view.
- **`C`** or **`R`**: Clear **all** saved places to start fresh.
- **Mouse Scroll Wheel** or **`+` / `-`**: Resize posters larger or smaller.
- **`N`**: Rotate all placed spots to the next sponsor ad.
- **`O`**: Toggle Person Occlusion ON/OFF.
- **`L`**: Toggle Real-World Lighting & Shadows ON/OFF.
- **`Q`** or **`ESC`**: Quit the visualizer.

### Customizing the Ads:
Drop any `.png` or `.jpg` banners into [`assets/`](assets/) and the engine will automatically rotate through them on anchored spots.

---

## 🧪 Testing the Camera Feed

A camera test script [`tests/test_camera.py`](tests/test_camera.py) is included:

```bash
# Interactive mode:
python tests/test_camera.py

# Direct stream URL:
python tests/test_camera.py "http://<PHONE_IP>:4747/video"

# Device index:
python tests/test_camera.py 0
```
Press **`q`** on the video display window to exit.

---

## 🔧 Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **`Could not open camera source` (Wi-Fi)** | Devices on different networks or firewall block | Ensure phone and PC are on the same Wi-Fi subnet or mobile hotspot. Allow port `4747` through Windows Defender Firewall. |
| **Lag / High Latency on Wi-Fi** | Network congestion or 2.4 GHz interference | Use 5 GHz Wi-Fi, phone hotspot, or **Method 2 (USB Debugging)**. |
| **Black screen or wrong camera index** | OpenCV picked built-in laptop webcam | Try index `1`, `2`, or `3` instead of `0`. |
| **Stream drops when phone sleeps** | Background app battery restrictions | Keep DroidCam app in foreground, or disable battery optimization for DroidCam. |

---

## 📂 Repository Structure

- [`src/`](src/): Core visualizer engine modules:
  - `cricket_ad_engine.py`: Dynamic ad loader, alpha blending, CIELAB lighting match, and occlusion.
  - `homography_warper.py`: Perspective transformations and warp matrix operations.
  - `plane_detector.py`: Surface plane segmentation and boundary identification.
  - `wall_anchor_tracker.py`: Feature relocalization (ORB + USAC_MAGSAC + Lucas-Kanade + One-Euro).
  - `wall_pinner.py`: Interactive placement and coordinate transform handling.
- [`assets/`](assets/): Sponsor banners and sample posters for ad projection.
- [`docs/`](docs/): Architecture design, technical stack specifications, and SpiritX 2.0 details.
- [`lab_tests/`](lab_tests/): Standalone R&D labs (Depth Anything V2 ONNX, 3D plane normals, LSD edge snapping).
- [`tests/`](tests/): Camera connectivity and stream diagnostics.
- [`main.py`](main.py): Application entry point for live virtual ad projection.
