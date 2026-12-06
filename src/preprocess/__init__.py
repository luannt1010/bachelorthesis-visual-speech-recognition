"""Gói tiền xử lý ROI môi chuẩn hóa `(T, 96, 96)` uint8 @ 25 FPS cho VSR-VN (`T1-3`)."""

from src.preprocess.mouth_roi import (
    DEFAULT_ROI_SIZE,
    DEFAULT_TARGET_FPS,
    LOCKED_INPUT_MODALITY,
    LOCKED_STRIP_AUDIO,
    MouthDetection,
    build_visual_qa_contact_sheet,
    decode_video_bytes,
    decode_video_file,
    extract_mouth_roi_from_frames,
    extract_mouth_roi_from_video,
    interpolate_detections,
    smooth_detections,
)

__all__ = [
    "DEFAULT_ROI_SIZE",
    "DEFAULT_TARGET_FPS",
    "LOCKED_INPUT_MODALITY",
    "LOCKED_STRIP_AUDIO",
    "MouthDetection",
    "build_visual_qa_contact_sheet",
    "decode_video_bytes",
    "decode_video_file",
    "extract_mouth_roi_from_frames",
    "extract_mouth_roi_from_video",
    "interpolate_detections",
    "smooth_detections",
]
