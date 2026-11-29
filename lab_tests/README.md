# 3D Wall & Ground Projection Labs (`lab_tests/`)

Standalone, single-concept scripts to test and learn each stage of the **3D angled-wall and ground/floor poster projection pipeline** independently—without modifying `Virtual_Ad_Visualizer_using_mobile_app/`.

All commands below use the project's virtual environment:
```powershell
$PY = ".\Virtual_Ad_Visualizer_using_mobile_app\.venv\Scripts\python.exe"
```

Pass `--source 0` for your laptop webcam, `--source 1` for your **Phone Link** connected camera, or `--source "http://<PHONE_IP>:4747/video"` for **DroidCam**.

---

## Lab 0 — Camera Feed & Approximate Intrinsics (`K`)
Verifies resolution, live FPS, principal point crosshair, and the pinhole intrinsics matrix `K`.

```powershell
& $PY lab_tests\lab00_camera_check.py --source 1
```
- **Controls:** `S` saves a snapshot into `lab_tests/snapshots/`, `Q`/`ESC` quits.

---

## Lab 1 — Depth Anything V2 Small (ONNX)
Auto-downloads `depth_anything_v2_small.onnx` on first run into `lab_tests/models/` and shows live `RGB | Disparity` side-by-side with per-frame CPU inference latency (ms).

```powershell
# Live camera (Phone Link = 1, Webcam = 0)
& $PY lab_tests\lab01_depth_anything_v2.py --source 1

# Or test on a single snapshot image
& $PY lab_tests\lab01_depth_anything_v2.py --image lab_tests\snapshots\your_photo.png
```
- **What to look for:** Point at an angled wall or across a floor/ground and verify a smooth color gradient from near (bright yellow/orange) to far (purple/dark).
- **Controls:** `1`/`2` switches resolution (`392` vs `518`) if the ONNX graph has dynamic axes; `Q`/`ESC` quits.

---

## Lab 2 — 1-Click 3D Plane & Surface Normal (`n`)
Left-click anywhere on an angled wall or floor/ground. Unprojects a local patch into 3D using `K`, fits a 3D plane via **RANSAC + SVD**, classifies **`WALL`** vs **`GROUND`**, highlights plane inliers in green, and draws the 3D normal arrow sticking out of the surface.

```powershell
& $PY lab_tests\lab02_3d_plane_normal.py --source 1
```
- **Controls:** Left-click to place/re-fit, `SPACE` to freeze/unfreeze frame, `Q`/`ESC` to quit.

---

## Lab 3 — Room "Up" Vector (LSD) + 3D Wall/Ground Quad Projection
Combines Lab 2's 3D surface normal with **LSD vertical-line gravity refinement** to project a true 3D perspective poster:
- On a **WALL**, the poster hangs plumb (`u` horizontal along wall, `v` vertical up wall) and foreshortens cleanly with the wall's 3D angle.
- On a **GROUND / FLOOR**, the poster lies flat on the ground facing you, and you can rotate its yaw with `[` and `]`.

```powershell
& $PY lab_tests\lab03_3d_quad_projection.py --source 1
```
- **Controls:** Left-click to stick poster, `SPACE` to freeze/unfreeze, `+`/`-` to resize, `[`/`]` to rotate yaw on ground surfaces, `C` to clear, `Q`/`ESC` to quit.
