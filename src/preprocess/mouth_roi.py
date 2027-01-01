"""Trích xuất vùng miệng (Lip ROI) chuẩn hóa `(T, 96, 96)` uint8 @ 25.0 FPS (`T1-3`).

Hỗ trợ 2 nhánh độc lập theo giao thức Phương án A (`experiments/data_protocol.md`):
  1. `precropped_lip_roi=True` (ViCocktail): video đầu vào đã cắt sẵn 96x96 quanh miệng;
     chỉ bỏ âm thanh (`strip_audio=True`, `input_modality="visual_only"`), giải mã hình,
     chuyển grayscale `uint8`, chuẩn hóa `(96, 96)` và `25.0 FPS`.
  2. `precropped_lip_roi=False` (GRID & video toàn mặt cho Web Dashboard MVP): dò khuôn mặt
     theo khung hình (ưu tiên MediaPipe FaceMesh -> fallback OpenCV Haar/DNN -> fallback
     thuần NumPy/YCrCb), căn chỉnh góc nghiêng cơ bản, nội suy & làm mượt hộp tọa độ
     khi mất mặt thoáng qua, cắt vùng miệng `96x96` grayscale `uint8` @ `25.0 FPS`,
     ghi nhận `missing_face_ratio`.

Toàn bộ thư viện ngoài CI (`cv2`, `mediapipe`, `PIL`) được lazy-import bên trong hàm.
Các hàm xử lý tensor/mảng thuần NumPy (`extract_mouth_roi_from_frames`, `build_visual_qa_contact_sheet`)
chạy 100% không cần `cv2` hoặc `PIL` trên GitHub Actions CI.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import struct
import tempfile
import threading
import urllib.request
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TARGET_FPS = 25.0
DEFAULT_ROI_SIZE: tuple[int, int] = (96, 96)
LOCKED_STRIP_AUDIO = True
LOCKED_INPUT_MODALITY = "visual_only"

_FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_FACE_LANDMARKER_DEFAULT_PATH = Path.home() / ".cache" / "vsr_vn" / "face_landmarker.task"
_FACE_LANDMARKER_LOCK = threading.Lock()
_FACE_LANDMARKER_LOCAL = threading.local()

_MP_LEFT_EYE_IDXS = (33, 133)
_MP_RIGHT_EYE_IDXS = (362, 263)
_MP_OUTER_LIP_IDXS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)
_MP_LIP_CORNERS = (61, 291)
_MP_INNER_LIP_PAIRS = ((13, 14), (82, 87), (312, 317))


@dataclass(frozen=True)
class MouthDetection:
    """Tọa độ hộp vuông quanh miệng tại một khung hình."""

    cx: float
    cy: float
    side: float
    roll_deg: float = 0.0
    confidence: float = 1.0
    mar: float | None = None


FaceDetectorFn = Callable[[np.ndarray, int], MouthDetection | None]


def _validate_modality_lock(strip_audio: bool, input_modality: str) -> None:
    if strip_audio is not True:
        raise ValueError("strip_audio must remain locked to True for VSR visual_only pipeline")
    if input_modality != LOCKED_INPUT_MODALITY:
        raise ValueError(
            f"input_modality must remain locked to {LOCKED_INPUT_MODALITY!r}, got {input_modality!r}"
        )


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện `opencv-python` (`cv2`) để giải mã video. Hãy cài đặt bằng:\n"
            "  python -m pip install opencv-python"
        ) from exc
    return cv2


def _try_import_cv2() -> Any | None:
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def _try_import_mediapipe() -> Any | None:
    try:
        import mediapipe as mp
    except ImportError:
        return None
    return mp


def to_grayscale_frames(frames: np.ndarray, *, color_order: str = "rgb") -> np.ndarray:
    """Chuyển mảng khung hình `(T, H, W)` hoặc `(T, H, W, C)` thành `(T, H, W)` uint8."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        gray = arr
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        gray = arr[..., 0]
    elif arr.ndim == 4 and arr.shape[-1] in (3, 4):
        order = color_order.lower()
        rgb = arr[..., :3].astype(np.float32)
        if order.startswith("bgr"):
            gray_f = 0.114 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.299 * rgb[..., 2]
        elif order.startswith("rgb"):
            gray_f = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        else:
            raise ValueError(f"Unsupported color_order: {color_order!r}")
        gray = np.clip(np.rint(gray_f), 0, 255).astype(np.uint8)
    else:
        raise ValueError(
            f"Expected frames of shape (T, H, W) or (T, H, W, C), got {arr.shape}"
        )

    if gray.dtype != np.uint8:
        gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def resample_temporal_indices(
    num_frames: int,
    *,
    source_fps: float,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> np.ndarray:
    """Tính chỉ số khung hình lấy mẫu lại về `target_fps` (giữ nguyên 1:1 nếu sai lệch <= 1e-3)."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if target_fps <= 0 or not math.isfinite(target_fps):
        raise ValueError(f"target_fps must be finite and positive, got {target_fps}")
    if source_fps <= 0 or not math.isfinite(source_fps):
        source_fps = target_fps
    if abs(source_fps - target_fps) <= 1e-3:
        return np.arange(num_frames, dtype=np.int64)

    out_len = max(1, round(num_frames * (target_fps / source_fps)))
    indices = np.round(np.arange(out_len, dtype=np.float64) * (source_fps / target_fps)).astype(
        np.int64
    )
    return np.clip(indices, 0, num_frames - 1)


def _bilinear_resize_numpy(frame: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize ảnh grayscale 2D `(H, W)` sang `(out_h, out_w)` thuần NumPy."""
    in_h, in_w = frame.shape
    if (in_h, in_w) == (out_h, out_w):
        return np.ascontiguousarray(frame, dtype=np.uint8)

    y_coords = np.linspace(0.0, max(0, in_h - 1), out_h, dtype=np.float32)
    x_coords = np.linspace(0.0, max(0, in_w - 1), out_w, dtype=np.float32)

    y0 = np.floor(y_coords).astype(np.int64)
    x0 = np.floor(x_coords).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    f = frame.astype(np.float32)
    top_left = f[y0[:, None], x0[None, :]]
    top_right = f[y0[:, None], x1[None, :]]
    bot_left = f[y1[:, None], x0[None, :]]
    bot_right = f[y1[:, None], x1[None, :]]

    interp = (
        (1.0 - wy) * (1.0 - wx) * top_left
        + (1.0 - wy) * wx * top_right
        + wy * (1.0 - wx) * bot_left
        + wy * wx * bot_right
    )
    return np.clip(np.rint(interp), 0, 255).astype(np.uint8)


def resize_gray_frame(frame: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize khung hình grayscale 2D về `(out_h, out_w)` uint8 (ưu tiên OpenCV nếu có)."""
    if frame.shape == (out_h, out_w) and frame.dtype == np.uint8:
        return np.ascontiguousarray(frame)
    cv2 = _try_import_cv2()
    if cv2 is not None:
        interp = (
            cv2.INTER_AREA
            if (frame.shape[0] > out_h or frame.shape[1] > out_w)
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(frame, (out_w, out_h), interpolation=interp)
        return np.ascontiguousarray(resized, dtype=np.uint8)
    return _bilinear_resize_numpy(frame, out_h, out_w)


def _rotate_gray_frame(
    frame: np.ndarray,
    angle_deg: float,
    center_xy: tuple[float, float],
) -> np.ndarray:
    """Xoay nhẹ quanh `center_xy` để căn ngang đường mắt khi đầu bị nghiêng."""
    if abs(angle_deg) < 1.0:
        return frame
    clamped_angle = max(-35.0, min(35.0, float(angle_deg)))
    h, w = frame.shape
    cx, cy = center_xy

    cv2 = _try_import_cv2()
    if cv2 is not None:
        matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), clamped_angle, 1.0)
        rotated = cv2.warpAffine(
            frame,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.ascontiguousarray(rotated, dtype=np.uint8)

    theta = math.radians(clamped_angle)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - float(cx)
    dy = yy - float(cy)
    src_x = float(cx) + cos_t * dx - sin_t * dy
    src_y = float(cy) + sin_t * dx + cos_t * dy

    src_x = np.clip(src_x, 0.0, max(0, w - 1))
    src_y = np.clip(src_y, 0.0, max(0, h - 1))
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = src_x - x0
    wy = src_y - y0

    f = frame.astype(np.float32)
    out = (
        (1.0 - wy) * (1.0 - wx) * f[y0, x0]
        + (1.0 - wy) * wx * f[y0, x1]
        + wy * (1.0 - wx) * f[y1, x0]
        + wy * wx * f[y1, x1]
    )
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def crop_square_with_padding(
    frame: np.ndarray,
    cx: float,
    cy: float,
    side: float,
) -> np.ndarray:
    """Cắt vùng vuông cạnh `side` quanh `(cx, cy)`, giữ nguyên tỷ lệ 1:1 bằng pad biên nếu chạm mép."""
    h, w = frame.shape
    box_side = max(8, round(side))
    half = box_side // 2
    x0 = round(cx) - half
    y0 = round(cy) - half
    x1 = x0 + box_side
    y1 = y0 + box_side

    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - w)
    pad_bottom = max(0, y1 - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        padded = np.pad(
            frame,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="edge",
        )
        x0 += pad_left
        y0 += pad_top
        x1 += pad_left
        y1 += pad_top
        return np.ascontiguousarray(padded[y0:y1, x0:x1], dtype=np.uint8)
    return np.ascontiguousarray(frame[y0:y1, x0:x1], dtype=np.uint8)


def interpolate_detections(
    detections: Sequence[MouthDetection | None],
    *,
    frame_shape: tuple[int, int],
) -> tuple[list[MouthDetection], float]:
    """Nội suy tuyến tính tọa độ vùng miệng khi mất mặt thoáng qua và tính `missing_face_ratio`."""
    total = len(detections)
    if total == 0:
        raise ValueError("detections must be non-empty")

    missing_count = sum(1 for det in detections if det is None)
    missing_ratio = missing_count / float(total)
    h, w = frame_shape
    if missing_count == total:
        fallback = MouthDetection(
            cx=w * 0.5,
            cy=h * 0.68,
            side=max(24.0, min(h, w) * 0.45),
            roll_deg=0.0,
            confidence=0.0,
        )
        return [fallback] * total, 1.0

    valid_indices = [idx for idx, det in enumerate(detections) if det is not None]
    filled: list[MouthDetection | None] = list(detections)

    first_idx = valid_indices[0]
    first_det = detections[first_idx]
    assert first_det is not None
    for idx in range(first_idx):
        filled[idx] = first_det

    last_idx = valid_indices[-1]
    last_det = detections[last_idx]
    assert last_det is not None
    for idx in range(last_idx + 1, total):
        filled[idx] = last_det

    for left_idx, right_idx in itertools.pairwise(valid_indices):
        gap = right_idx - left_idx
        if gap <= 1:
            continue
        left_det = detections[left_idx]
        right_det = detections[right_idx]
        assert left_det is not None and right_det is not None
        for step in range(1, gap):
            alpha = step / float(gap)
            filled[left_idx + step] = MouthDetection(
                cx=(1.0 - alpha) * left_det.cx + alpha * right_det.cx,
                cy=(1.0 - alpha) * left_det.cy + alpha * right_det.cy,
                side=(1.0 - alpha) * left_det.side + alpha * right_det.side,
                roll_deg=(1.0 - alpha) * left_det.roll_deg + alpha * right_det.roll_deg,
                confidence=(1.0 - alpha) * left_det.confidence + alpha * right_det.confidence,
            )

    resolved = [det for det in filled if det is not None]
    return resolved, missing_ratio


def smooth_detections(
    detections: Sequence[MouthDetection],
    *,
    window_size: int = 5,
) -> list[MouthDetection]:
    """Làm mượt quỹ đạo `(cx, cy, side, roll_deg)` bằng trung bình trượt đối xứng."""
    n = len(detections)
    if n <= 1 or window_size <= 1:
        return list(detections)

    radius = max(1, window_size // 2)
    cxs = np.array([d.cx for d in detections], dtype=np.float64)
    cys = np.array([d.cy for d in detections], dtype=np.float64)
    sides = np.array([d.side for d in detections], dtype=np.float64)
    rolls = np.array([d.roll_deg for d in detections], dtype=np.float64)

    smoothed: list[MouthDetection] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        smoothed.append(
            MouthDetection(
                cx=float(cxs[lo:hi].mean()),
                cy=float(cys[lo:hi].mean()),
                side=float(sides[lo:hi].mean()),
                roll_deg=float(rolls[lo:hi].mean()),
                confidence=detections[i].confidence,
            )
        )
    return smoothed


def _ensure_face_landmarker_model() -> Path:
    custom = os.environ.get("VSR_FACE_LANDMARKER_MODEL")
    model_path = Path(custom).expanduser() if custom else _FACE_LANDMARKER_DEFAULT_PATH
    with _FACE_LANDMARKER_LOCK:
        if model_path.is_file() and model_path.stat().st_size > 0:
            return model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = model_path.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(_FACE_LANDMARKER_MODEL_URL, timeout=60) as resp:
                data = resp.read()
            if not data:
                raise RuntimeError("Downloaded face_landmarker.task is empty")
            tmp_path.write_bytes(data)
            tmp_path.replace(model_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return model_path


def _landmarks_to_mouth_detection(
    landmarks: Sequence[Any],
    w: int,
    h: int,
) -> MouthDetection:
    le_x = float(np.mean([landmarks[i].x * w for i in _MP_LEFT_EYE_IDXS]))
    le_y = float(np.mean([landmarks[i].y * h for i in _MP_LEFT_EYE_IDXS]))
    re_x = float(np.mean([landmarks[i].x * w for i in _MP_RIGHT_EYE_IDXS]))
    re_y = float(np.mean([landmarks[i].y * h for i in _MP_RIGHT_EYE_IDXS]))
    roll_deg = math.degrees(math.atan2(re_y - le_y, re_x - le_x))

    lip_xs = [landmarks[i].x * w for i in _MP_OUTER_LIP_IDXS]
    lip_ys = [landmarks[i].y * h for i in _MP_OUTER_LIP_IDXS]
    lip_w = max(lip_xs) - min(lip_xs)
    lip_h = max(lip_ys) - min(lip_ys)
    all_xs = [pt.x * w for pt in landmarks]
    face_w = max(all_xs) - min(all_xs)

    cx = 0.5 * (min(lip_xs) + max(lip_xs))
    cy = 0.5 * (min(lip_ys) + max(lip_ys))
    side = max(lip_w * 1.9, lip_h * 2.5, face_w * 0.45, 32.0)

    c_left, c_right = _MP_LIP_CORNERS
    lip_width = math.hypot(
        (landmarks[c_right].x - landmarks[c_left].x) * w,
        (landmarks[c_right].y - landmarks[c_left].y) * h,
    )
    inner_gaps = [
        math.hypot(
            (landmarks[upper].x - landmarks[lower].x) * w,
            (landmarks[upper].y - landmarks[lower].y) * h,
        )
        for upper, lower in _MP_INNER_LIP_PAIRS
    ]
    mar = (sum(inner_gaps) / len(inner_gaps)) / max(lip_width, 1.0)
    return MouthDetection(cx=cx, cy=cy, side=side, roll_deg=roll_deg, mar=mar)


def _compute_roi_quality_stats(
    roi: np.ndarray,
    raw_dets: Sequence[MouthDetection | None] | None = None,
) -> dict[str, Any]:
    """Tính các chỉ số chất lượng ROI thuần NumPy (an toàn trên CI không có cv2/mediapipe)."""
    t_len = int(roi.shape[0])
    roi_f = roi.astype(np.float32)

    if t_len == 0:
        min_frame_std = 0.0
    else:
        min_frame_std = float(roi_f.std(axis=(1, 2)).min())

    if t_len < 2:
        max_roi_diff = 0.0
        med_roi_diff = 0.0
        spike_ratio = 0.0
    else:
        diffs = np.abs(roi_f[1:] - roi_f[:-1]).mean(axis=(1, 2))
        max_roi_diff = float(diffs.max())
        med_roi_diff = float(np.median(diffs))
        spike_ratio = max_roi_diff / max(med_roi_diff, 1.0)

    edge_missing_face = False
    max_box_jump_ratio = 0.0
    mar_std: float | None = None
    mar_p95_p05: float | None = None
    mar_max: float | None = None

    if raw_dets is not None and len(raw_dets) > 0:
        edge_missing_face = bool(raw_dets[0] is None or raw_dets[-1] is None)
        prev_det: MouthDetection | None = None
        mar_values: list[float] = []
        for det in raw_dets:
            if det is None:
                continue
            if prev_det is not None:
                denom = max(prev_det.side, 1.0)
                center_jump = math.hypot(det.cx - prev_det.cx, det.cy - prev_det.cy) / denom
                side_jump = abs(det.side - prev_det.side) / denom
                max_box_jump_ratio = max(max_box_jump_ratio, center_jump, side_jump)
            prev_det = det
            if det.mar is not None:
                mar_values.append(float(det.mar))

        if len(mar_values) >= 2:
            mar_arr = np.asarray(mar_values, dtype=np.float32)
            mar_std = round(float(mar_arr.std()), 6)
            mar_p95_p05 = round(
                float(np.percentile(mar_arr, 95) - np.percentile(mar_arr, 5)),
                6,
            )
            mar_max = round(float(mar_arr.max()), 6)

    return {
        "edge_missing_face": edge_missing_face,
        "max_box_jump_ratio": round(float(max_box_jump_ratio), 6),
        "max_roi_frame_diff": round(float(max_roi_diff), 4),
        "median_roi_frame_diff": round(float(med_roi_diff), 4),
        "roi_diff_spike_ratio": round(float(spike_ratio), 4),
        "min_frame_std": round(float(min_frame_std), 4),
        "mar_std": mar_std,
        "mar_p95_p05": mar_p95_p05,
        "mar_max": mar_max,
    }


def _get_thread_face_landmarker(mp: Any) -> Any:
    landmarker = getattr(_FACE_LANDMARKER_LOCAL, "landmarker", None)
    if landmarker is not None:
        return landmarker
    from mediapipe.tasks.python import BaseOptions, vision

    model_path = _ensure_face_landmarker_model()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    _FACE_LANDMARKER_LOCAL.landmarker = landmarker
    return landmarker


def _detect_with_mediapipe_batch(
    frames_rgb: np.ndarray,
) -> list[MouthDetection | None] | None:
    mp = _try_import_mediapipe()
    if mp is None:
        return None

    h, w = frames_rgb.shape[1:3]
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        detections: list[MouthDetection | None] = []
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as mesh:
            for frame in frames_rgb:
                res = mesh.process(frame)
                if not res.multi_face_landmarks:
                    detections.append(None)
                    continue
                detections.append(
                    _landmarks_to_mouth_detection(res.multi_face_landmarks[0].landmark, w, h)
                )
        return detections

    if hasattr(mp, "tasks"):
        landmarker = _get_thread_face_landmarker(mp)
        detections = []
        for frame in frames_rgb:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame, dtype=np.uint8),
            )
            res = landmarker.detect(mp_image)
            if not res.face_landmarks:
                detections.append(None)
                continue
            detections.append(_landmarks_to_mouth_detection(res.face_landmarks[0], w, h))
        return detections

    return None


def _detect_with_opencv_haar(
    frames_gray: np.ndarray,
) -> list[MouthDetection | None] | None:
    cv2 = _try_import_cv2()
    if cv2 is None or not hasattr(cv2, "CascadeClassifier"):
        return None
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    face_xml = Path(cascade_dir) / "haarcascade_frontalface_default.xml"
    if not face_xml.is_file():
        return None

    classifier = cv2.CascadeClassifier(str(face_xml))
    if classifier.empty():
        return None

    detections: list[MouthDetection | None] = []
    for frame in frames_gray:
        faces = classifier.detectMultiScale(
            frame, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(faces) == 0:
            detections.append(None)
            continue
        # Chọn khuôn mặt chính lớn nhất (ưu tiên single-speaker).
        fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        detections.append(
            MouthDetection(
                cx=float(fx + 0.5 * fw),
                cy=float(fy + 0.74 * fh),
                side=max(float(fw) * 0.55, float(fh) * 0.45, 32.0),
                roll_deg=0.0,
            )
        )
    return detections


def _detect_heuristic_frame(frame: np.ndarray, *, color_order: str) -> MouthDetection | None:
    """Fallback dò mặt/miệng thuần NumPy dựa trên vùng da YCrCb hoặc tách nền foreground."""
    h, w = frame.shape[:2]
    mask: np.ndarray | None = None
    cr_diff: np.ndarray | None = None

    if frame.ndim == 3 and frame.shape[-1] >= 3:
        arr = frame[..., :3].astype(np.float32)
        if color_order.lower().startswith("bgr"):
            b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]
        else:
            r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cr = 128.0 + 0.713 * (r - y)
        cb = 128.0 + 0.564 * (b - y)
        skin_mask = (y > 35.0) & (cr >= 133.0) & (cr <= 175.0) & (cb >= 77.0) & (cb <= 127.0)
        skin_ratio = float(skin_mask.mean())
        if 0.015 <= skin_ratio <= 0.75:
            mask = skin_mask
            cr_diff = cr - cb

    if mask is None:
        gray = to_grayscale_frames(frame[None, ...], color_order=color_order)[0].astype(np.float32)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        bg = float(np.median(border))
        contrast = float(np.std(gray))
        if contrast < 4.0:
            return None
        fg_mask = np.abs(gray - bg) > max(15.0, 0.5 * contrast)
        fg_ratio = float(fg_mask.mean())
        if not (0.01 <= fg_ratio <= 0.80):
            return None
        mask = fg_mask

    row_counts = mask.sum(axis=1)
    positive_rows = row_counts[row_counts > 0]
    if len(positive_rows) < 6:
        return None
    peak_width = float(np.percentile(positive_rows, 90))
    if peak_width < 16.0:
        return None
    active_rows = np.where(row_counts >= max(4.0, 0.50 * peak_width))[0]
    if len(active_rows) < 6:
        return None

    fy = int(active_rows[0])
    fw = peak_width
    span_h = int(active_rows[-1]) - fy + 1
    fh = float(min(span_h, round(1.32 * fw)))
    head_mask = mask[fy : min(h, fy + round(fh)), :]
    _, xs = np.where(head_mask)
    if len(xs) == 0:
        return None
    fx = float(np.percentile(xs, 5))
    fx_right = float(np.percentile(xs, 95))
    face_w = max(fw, fx_right - fx)

    cx = fx + 0.5 * face_w
    cy = fy + 0.74 * fh
    side = max(0.65 * face_w, 0.50 * fh, 28.0)

    if cr_diff is not None:
        x_lo = max(0, round(fx + 0.25 * face_w))
        x_hi = min(w, round(fx + 0.75 * face_w))
        y_lo = max(0, round(fy + 0.62 * fh))
        y_hi = min(h, round(fy + 0.92 * fh))
        if x_hi > x_lo + 4 and y_hi > y_lo + 4:
            sub_score = np.maximum(0.0, cr_diff[y_lo:y_hi, x_lo:x_hi])
            if float(sub_score.max()) > 15.0:
                weights = sub_score**2
                total_w = float(weights.sum())
                if total_w > 0.0:
                    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
                    lip_cx = float((xx * weights).sum() / total_w)
                    lip_cy = float((yy * weights).sum() / total_w)
                    cx = 0.55 * cx + 0.45 * lip_cx
                    cy = 0.55 * cy + 0.45 * lip_cy

    return MouthDetection(cx=cx, cy=cy, side=side, roll_deg=0.0, confidence=0.8)


def _run_face_detectors(
    frames: np.ndarray,
    *,
    color_order: str,
    detector: str,
    face_detector_fn: FaceDetectorFn | None,
) -> tuple[list[MouthDetection | None], str]:
    if face_detector_fn is not None:
        return [face_detector_fn(frames[i], i) for i in range(len(frames))], "custom"

    choice = detector.lower()
    if choice not in {"auto", "mediapipe", "opencv", "heuristic"}:
        raise ValueError(f"Unsupported detector backend: {detector!r}")

    if choice in {"auto", "mediapipe"}:
        if frames.ndim == 4 and frames.shape[-1] >= 3:
            rgb = frames[..., :3]
            if color_order.lower().startswith("bgr"):
                rgb = rgb[..., ::-1]
        else:
            gray = to_grayscale_frames(frames, color_order=color_order)
            rgb = np.repeat(gray[..., None], 3, axis=-1)
        mp_dets = _detect_with_mediapipe_batch(rgb)
        if mp_dets is not None:
            return mp_dets, "mediapipe"
        if choice == "mediapipe":
            raise RuntimeError(
                "Thiếu thư viện `mediapipe` cho detector='mediapipe'. Hãy cài đặt hoặc dùng detector='auto'."
            )

    if choice in {"auto", "opencv"}:
        gray_frames = to_grayscale_frames(frames, color_order=color_order)
        cv_dets = _detect_with_opencv_haar(gray_frames)
        if cv_dets is not None:
            return cv_dets, "opencv_haar"
        if choice == "opencv":
            raise RuntimeError(
                "OpenCV Haar cascade XML không khả dụng trong môi trường hiện tại; hãy dùng detector='auto'."
            )

    return [_detect_heuristic_frame(frames[i], color_order=color_order) for i in range(len(frames))], "heuristic"


def extract_mouth_roi_from_frames(
    frames: np.ndarray,
    *,
    source_fps: float = DEFAULT_TARGET_FPS,
    target_fps: float = DEFAULT_TARGET_FPS,
    roi_size: tuple[int, int] = DEFAULT_ROI_SIZE,
    precropped_lip_roi: bool = False,
    color_order: str = "rgb",
    detector: str = "auto",
    smooth_window: int = 5,
    strip_audio: bool = LOCKED_STRIP_AUDIO,
    input_modality: str = LOCKED_INPUT_MODALITY,
    face_detector_fn: FaceDetectorFn | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Chuẩn hóa chuỗi khung hình thành tensor ROI `(T, 96, 96)` uint8 @ `25.0 FPS`."""
    _validate_modality_lock(strip_audio=strip_audio, input_modality=input_modality)
    if len(roi_size) != 2 or roi_size[0] <= 0 or roi_size[1] <= 0:
        raise ValueError(f"roi_size must be a pair of positive integers, got {roi_size!r}")
    out_h, out_w = int(roi_size[0]), int(roi_size[1])

    raw_frames = np.asarray(frames)
    if raw_frames.ndim not in (3, 4) or raw_frames.shape[0] <= 0:
        raise ValueError(f"Expected non-empty 3D/4D frame array, got shape {raw_frames.shape}")

    sample_idx = resample_temporal_indices(
        int(raw_frames.shape[0]),
        source_fps=source_fps,
        target_fps=target_fps,
    )
    sampled_frames = raw_frames[sample_idx]
    gray_frames = to_grayscale_frames(sampled_frames, color_order=color_order)

    if precropped_lip_roi:
        if gray_frames.shape[1:] == (out_h, out_w):
            roi = gray_frames
        else:
            roi = np.stack(
                [resize_gray_frame(gray_frames[t], out_h, out_w) for t in range(len(gray_frames))],
                axis=0,
            )
        roi_arr = np.ascontiguousarray(roi, dtype=np.uint8)
        stats = {
            "precropped_lip_roi": True,
            "detector": "none_precropped",
            "source_frames": int(raw_frames.shape[0]),
            "num_frames": int(roi_arr.shape[0]),
            "source_fps": float(source_fps),
            "target_fps": float(target_fps),
            "roi_size": [out_h, out_w],
            "missing_face_frames": 0,
            "missing_face_ratio": 0.0,
            "strip_audio": LOCKED_STRIP_AUDIO,
            "input_modality": LOCKED_INPUT_MODALITY,
        }
        stats.update(_compute_roi_quality_stats(roi_arr, raw_dets=None))
        return roi_arr, stats

    raw_dets, backend_used = _run_face_detectors(
        sampled_frames,
        color_order=color_order,
        detector=detector,
        face_detector_fn=face_detector_fn,
    )
    missing_frames = sum(1 for det in raw_dets if det is None)
    interp_dets, missing_ratio = interpolate_detections(
        raw_dets, frame_shape=(int(gray_frames.shape[1]), int(gray_frames.shape[2]))
    )
    final_dets = smooth_detections(interp_dets, window_size=smooth_window)

    cropped_frames: list[np.ndarray] = []
    for idx, det in enumerate(final_dets):
        aligned = _rotate_gray_frame(gray_frames[idx], det.roll_deg, (det.cx, det.cy))
        patch = crop_square_with_padding(aligned, det.cx, det.cy, det.side)
        cropped_frames.append(resize_gray_frame(patch, out_h, out_w))

    roi = np.ascontiguousarray(np.stack(cropped_frames, axis=0), dtype=np.uint8)
    stats = {
        "precropped_lip_roi": False,
        "detector": backend_used,
        "source_frames": int(raw_frames.shape[0]),
        "num_frames": int(roi.shape[0]),
        "source_fps": float(source_fps),
        "target_fps": float(target_fps),
        "roi_size": [out_h, out_w],
        "missing_face_frames": int(missing_frames),
        "missing_face_ratio": round(float(missing_ratio), 6),
        "strip_audio": LOCKED_STRIP_AUDIO,
        "input_modality": LOCKED_INPUT_MODALITY,
    }
    stats.update(_compute_roi_quality_stats(roi, raw_dets=raw_dets))
    return roi, stats


def decode_video_file(video_path: str | Path) -> tuple[np.ndarray, float]:
    """Giải mã toàn bộ luồng hình từ tệp video bằng OpenCV (bỏ hoàn toàn âm thanh)."""
    cv2 = _require_cv2()
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video file: {path}")

    frames: list[np.ndarray] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Decoded 0 video frames from {path}")
    return np.stack(frames, axis=0), (fps if fps > 0.0 and math.isfinite(fps) else DEFAULT_TARGET_FPS)


def decode_video_bytes(video_bytes: bytes, *, suffix: str = ".mp4") -> tuple[np.ndarray, float]:
    """Giải mã bytes `.video` từ WebDataset `.tar` qua tệp tạm bằng OpenCV."""
    if not video_bytes:
        raise ValueError("Empty video byte stream")
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        try:
            os.write(fd, video_bytes)
        finally:
            os.close(fd)
        return decode_video_file(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def extract_mouth_roi_from_video(
    video_source: str | Path | bytes,
    *,
    target_fps: float = DEFAULT_TARGET_FPS,
    roi_size: tuple[int, int] = DEFAULT_ROI_SIZE,
    precropped_lip_roi: bool = False,
    detector: str = "auto",
    smooth_window: int = 5,
    strip_audio: bool = LOCKED_STRIP_AUDIO,
    input_modality: str = LOCKED_INPUT_MODALITY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Trích ROI `(T, 96, 96)` uint8 @ `25 FPS` trực tiếp từ tệp video hoặc bytes MP4."""
    _validate_modality_lock(strip_audio=strip_audio, input_modality=input_modality)
    if isinstance(video_source, (bytes, bytearray)):
        frames_bgr, src_fps = decode_video_bytes(bytes(video_source))
    else:
        frames_bgr, src_fps = decode_video_file(video_source)

    return extract_mouth_roi_from_frames(
        frames_bgr,
        source_fps=src_fps,
        target_fps=target_fps,
        roi_size=roi_size,
        precropped_lip_roi=precropped_lip_roi,
        color_order="bgr",
        detector=detector,
        smooth_window=smooth_window,
        strip_audio=strip_audio,
        input_modality=input_modality,
    )


def _write_png(path: Path, image: np.ndarray) -> Path:
    """Ghi ảnh RGB/grayscale uint8 ra PNG bằng OpenCV/PIL nếu có hoặc zlib thuần Python."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.uint8)
    cv2 = _try_import_cv2()
    if cv2 is not None:
        to_write = arr[..., ::-1] if (arr.ndim == 3 and arr.shape[-1] == 3) else arr
        if cv2.imwrite(str(path), to_write):
            return path

    if arr.ndim == 2:
        rgb = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        rgb = arr
    else:
        raise ValueError(f"Expected 2D or 3D RGB uint8 image, got {arr.shape}")

    height, width, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)
    return path


def build_visual_qa_contact_sheet(
    items: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    *,
    num_samples: int = 36,
    frames_per_clip: int = 4,
    seed: int = 42,
) -> tuple[Path, Path, dict[str, Any]]:
    """Lấy mẫu ngẫu nhiên ROI `.npy`, trích 4 khung/clip ghép `qa_contact_sheet.png` và `qa_summary.json`."""
    if not items:
        raise ValueError("Cannot run Visual QA on an empty item list")
    if frames_per_clip < 1:
        raise ValueError(f"frames_per_clip must be >= 1, got {frames_per_clip}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    valid_items = [item for item in items if Path(item["roi_abs_path"]).is_file()]
    if not valid_items:
        raise FileNotFoundError("No valid .npy ROI files found for Visual QA")

    target_count = min(max(1, num_samples), len(valid_items))
    sampled = rng.sample(valid_items, target_count) if target_count < len(valid_items) else list(valid_items)
    sampled.sort(key=lambda entry: str(entry.get("id", "")))

    cv2 = _try_import_cv2()
    tile_h, tile_w = 96, 96
    gap = 2
    header_h = 18
    strip_w = frames_per_clip * tile_w + (frames_per_clip - 1) * gap
    strip_h = header_h + tile_h
    cols = 2 if len(sampled) >= 6 else 1
    rows_grid = math.ceil(len(sampled) / cols)
    pad_outer = 6

    canvas_w = cols * strip_w + (cols + 1) * pad_outer
    canvas_h = rows_grid * strip_h + (rows_grid + 1) * pad_outer
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    sample_stats: list[dict[str, Any]] = []
    flagged_clips: list[dict[str, Any]] = []
    missing_ratios: list[float] = []

    for idx, item in enumerate(sampled):
        roi_file = Path(item["roi_abs_path"])
        roi = np.load(roi_file, allow_pickle=False)
        if roi.ndim != 3 or roi.shape[0] <= 0 or roi.dtype != np.uint8:
            raise ValueError(f"Invalid ROI tensor in Visual QA: {roi_file} shape={roi.shape} dtype={roi.dtype}")

        t_len = int(roi.shape[0])
        frame_idxs = np.linspace(0, t_len - 1, frames_per_clip, dtype=int).tolist()
        frame_means = roi.mean(axis=(1, 2))
        frame_mins = roi.min(axis=(1, 2))
        frame_maxs = roi.max(axis=(1, 2))
        black_ratio = float(np.mean((frame_means < 5.0) | (frame_maxs < 10)))
        white_ratio = float(np.mean((frame_means > 250.0) | (frame_mins > 245)))
        raw_miss = item.get("missing_face_ratio")
        miss_ratio: float | None = None if raw_miss is None else float(raw_miss)
        if miss_ratio is not None:
            missing_ratios.append(miss_ratio)

        row_idx = idx // cols
        col_idx = idx % cols
        x_base = pad_outer + col_idx * (strip_w + pad_outer)
        y_base = pad_outer + row_idx * (strip_h + pad_outer)

        clip_label = str(item.get("id", roi_file.stem))
        if cv2 is not None:
            short_id = clip_label[-28:] if len(clip_label) > 28 else clip_label
            cv2.putText(
                canvas,
                f"{short_id} (T={t_len})",
                (x_base + 2, y_base + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

        for k, f_idx in enumerate(frame_idxs):
            patch = resize_gray_frame(roi[f_idx], tile_h, tile_w)
            patch_rgb = np.repeat(patch[..., None], 3, axis=-1)
            x0 = x_base + k * (tile_w + gap)
            y0 = y_base + header_h
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = patch_rgb

        is_flagged = (
            black_ratio > 0.2
            or white_ratio > 0.2
            or (miss_ratio is not None and miss_ratio > 0.25)
        )
        entry_stat = {
            "id": clip_label,
            "roi_path": str(item.get("roi_path", roi_file.as_posix())),
            "num_frames": t_len,
            "sampled_indices": frame_idxs,
            "min_val": int(roi.min()),
            "max_val": int(roi.max()),
            "mean_val": round(float(roi.mean()), 2),
            "black_frame_ratio": round(black_ratio, 4),
            "white_frame_ratio": round(white_ratio, 4),
            "missing_face_ratio": None if miss_ratio is None else round(miss_ratio, 4),
            "flagged": is_flagged,
        }
        sample_stats.append(entry_stat)
        if is_flagged:
            flagged_clips.append(entry_stat)

    sheet_path = out_path / "qa_contact_sheet.png"
    summary_path = out_path / "qa_summary.json"
    _write_png(sheet_path, canvas)

    summary_payload = {
        "num_clips_available": len(valid_items),
        "num_sampled": len(sampled),
        "frames_per_clip": frames_per_clip,
        "seed": seed,
        "contact_sheet_path": sheet_path.as_posix(),
        "min_frames": min(s["num_frames"] for s in sample_stats),
        "max_frames": max(s["num_frames"] for s in sample_stats),
        "min_pixel": min(s["min_val"] for s in sample_stats),
        "max_pixel": max(s["max_val"] for s in sample_stats),
        "black_frame_clips": sum(1 for s in sample_stats if s["black_frame_ratio"] > 0.2),
        "white_frame_clips": sum(1 for s in sample_stats if s["white_frame_ratio"] > 0.2),
        "mean_missing_face_ratio": round(float(np.mean(missing_ratios)), 6) if missing_ratios else None,
        "max_missing_face_ratio": round(float(max(missing_ratios)), 6) if missing_ratios else None,
        "flagged_count": len(flagged_clips),
        "flagged_clips": flagged_clips,
        "samples": sample_stats,
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return sheet_path, summary_path, summary_payload
