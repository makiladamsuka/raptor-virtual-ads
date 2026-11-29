"""Lab 1: Depth Anything V2 Small (ONNX) Inference & Visualization.

Downloads the Depth Anything V2 Small ONNX model on first run and benchmarks
monocular relative depth (disparity) inference on either a live camera stream
or a single image. Works on both indoor angled walls and outdoor floors/grounds.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "depth_anything_v2_small.onnx"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _download_with_progress(url: str, dest: Path) -> None:
    """Download a file to dest while printing concise progress updates."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".onnx.part")
    print(f"[INFO] Downloading Depth Anything V2 Small ONNX from:\n  {url}")
    print(f"[INFO] Saving to: {dest}")

    last_pct = -1

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = int((downloaded * 100) / total_size)
        if pct >= last_pct + 10 or pct == 100:
            last_pct = pct
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"  ... {pct:3d}% ({mb_done:.1f} / {mb_total:.1f} MB)", flush=True)

    urllib.request.urlretrieve(url, str(tmp_path), reporthook=_hook)
    tmp_path.replace(dest)
    print("[INFO] Download complete.")


class DepthAnythingV2ONNX:
    """ONNX Runtime wrapper for Depth Anything V2 Small."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, input_size: int = 518) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            _download_with_progress(MODEL_URL, self.model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.expected_shape = inp.shape

        self.dynamic_hw = False
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.input_h = int(inp.shape[2])
            self.input_w = int(inp.shape[3])
        else:
            self.dynamic_hw = True
            snapped = self._snap_multiple_of_14(input_size)
            self.input_h = snapped
            self.input_w = snapped

    @staticmethod
    def _snap_multiple_of_14(size: int) -> int:
        size = max(140, int(size))
        return max(14, round(size / 14) * 14)

    def set_input_size(self, size: int) -> bool:
        """Update model input resolution if the ONNX graph has dynamic H/W axes."""
        if not self.dynamic_hw:
            return False
        snapped = self._snap_multiple_of_14(size)
        self.input_h = snapped
        self.input_w = snapped
        return True

    def _preprocess(self, bgr_frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_CUBIC)
        norm = resized.astype(np.float32) / 255.0
        norm = (norm - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Run depth inference and return a float32 HxW disparity map matching bgr_frame."""
        orig_h, orig_w = bgr_frame.shape[:2]
        blob = self._preprocess(bgr_frame)
        raw_out = self.session.run([self.output_name], {self.input_name: blob})[0]
        depth_2d = np.squeeze(raw_out).astype(np.float32)
        if depth_2d.ndim != 2:
            raise ValueError(f"Expected 2D depth map after squeeze, got shape {depth_2d.shape}")
        return cv2.resize(depth_2d, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def colorize(depth_map: np.ndarray) -> np.ndarray:
        """Normalize a float depth map to uint8 and apply COLORMAP_INFERNO."""
        d_min = float(np.min(depth_map))
        d_max = float(np.max(depth_map))
        denom = max(d_max - d_min, 1e-6)
        norm = np.clip((depth_map - d_min) / denom, 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)


def _run_image_mode(model: DepthAnythingV2ONNX, image_path: Path, save_out: Path | None, no_gui: bool) -> int:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return 1

    t0 = time.perf_counter()
    depth = model.predict(bgr)
    ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"[INFO] Image {image_path.name} ({bgr.shape[1]}x{bgr.shape[0]}) | "
        f"input={model.input_w}x{model.input_h} (dynamic={model.dynamic_hw}) | "
        f"latency={ms:.1f} ms | depth shape={depth.shape} "
        f"min={float(depth.min()):.4f} max={float(depth.max()):.4f}"
    )

    color = model.colorize(depth)
    side_by_side = np.hstack([bgr, color])
    cv2.putText(
        side_by_side,
        f"Depth Anything V2 Small | {ms:.1f} ms | {model.input_w}x{model.input_h}",
        (14, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if save_out is not None:
        save_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_out), side_by_side)
        print(f"[INFO] Saved visualization to {save_out}")

    if not no_gui:
        cv2.imshow("Lab 1 - Depth Anything V2 (Image)", side_by_side)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _run_camera_mode(model: DepthAnythingV2ONNX, source_arg: str) -> int:
    src: int | str = int(source_arg) if source_arg.isdigit() else source_arg
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source: {source_arg}")
        return 1

    hover_xy = [-1, -1]
    window_name = "Lab 1 - Depth Anything V2 Small (RGB | Disparity)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            hover_xy[0] = x
            hover_xy[1] = y

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[WARNING] Camera frame read failed.")
            break

        t0 = time.perf_counter()
        depth = model.predict(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(infer_ms, 1e-3)

        depth_vis = model.colorize(depth)
        h, w = frame.shape[:2]
        hx, hy = hover_xy
        hover_str = ""
        if 0 <= hy < h and 0 <= hx < 2 * w:
            lx = hx % w
            val = float(depth[hy, lx])
            hover_str = f" | Hover({lx},{hy}) disp={val:.3f}"
            cv2.circle(depth_vis, (lx, hy), 5, (0, 255, 0), 2)

        combined = np.hstack([frame, depth_vis])
        size_hint = "[1] 392  [2] 518" if model.dynamic_hw else f"fixed {model.input_w}x{model.input_h}"
        cv2.rectangle(combined, (0, 0), (2 * w, 40), (14, 14, 14), -1)
        cv2.putText(
            combined,
            f"DAv2-S ONNX | {infer_ms:.1f} ms ({fps:.1f} FPS) | {size_hint}{hover_str} | [Q] Quit",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, combined)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord("1"):
            model.set_input_size(392)
        elif key == ord("2"):
            model.set_input_size(518)

    cap.release()
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 1: Depth Anything V2 Small ONNX benchmark & viewer")
    parser.add_argument("--source", default="0", help="Camera index (0, 1, ...) or stream URL")
    parser.add_argument("--image", type=Path, default=None, help="Optional single image path instead of camera")
    parser.add_argument("--save-out", type=Path, default=None, help="Save side-by-side output image (image mode)")
    parser.add_argument("--no-gui", action="store_true", help="Run without cv2.imshow (for headless checks)")
    parser.add_argument("--input-size", type=int, default=518, help="Model input size if dynamic (default 518)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to ONNX model file")
    args = parser.parse_args()

    model = DepthAnythingV2ONNX(model_path=args.model, input_size=args.input_size)
    print(f"[INFO] Loaded ONNX model: {model.model_path} | input={model.input_name} {model.expected_shape}")

    if args.image is not None:
        return _run_image_mode(model, args.image, args.save_out, args.no_gui)
    if args.no_gui:
        print("[ERROR] --no-gui is only supported with --image.")
        return 1
    return _run_camera_mode(model, args.source)


if __name__ == "__main__":
    raise SystemExit(main())
