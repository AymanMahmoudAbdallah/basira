"""Module C: Custom YOLO11 Detection Service + Temporary MockDetector for Testing.

Loads Basira's custom weights from `config.model_path` (default `models/best.pt`),
reads `model.names` dynamically, filters detections by the requested target class,
and applies the notebook's competing-class and box-area safeguards.

When `best.pt` or `ultralytics`/`torch` are unavailable in a test environment,
`MockDetectionService` can be used explicitly for pipeline testing; mock results
are always flagged with `is_mock_inference=True` and `detector_backend='mock_detector'`.
"""

from __future__ import annotations

import gc
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.services.video_preprocessor import SampledFrame
from app.utils.class_mapping import load_configured_class_names, resolve_target_class

logger = get_logger("basira.detection")


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Reused from `basira_phase3_step2.ipynb` Cell 4."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class FrameDetections:
    """Filtered target-class detections for one sampled frame."""

    sampled_idx: int
    raw_frame_idx: int
    timestamp_sec: float
    frame_shape: Tuple[int, int]
    candidates: List[Dict[str, Any]]
    raw_boxes_obj: Any = None
    keep_raw_indices: Optional[List[int]] = None
    inference_ms: float = 0.0
    suppressed_conflicts: int = 0
    context_candidates: List[Dict[str, Any]] = field(default_factory=list)
    all_detections: List[Dict[str, Any]] = field(default_factory=list)


class BaseDetectionService(ABC):
    """Abstract interface shared by real YOLO11 and temporary MockDetectionService."""

    backend_name: str
    is_mock: bool

    @property
    @abstractmethod
    def class_names(self) -> Dict[int, str]:
        """Returns `{class_id: class_name}` mapping."""

    def resolve_target(self, target_class: str) -> Tuple[int, str]:
        return resolve_target_class(target_class, self.class_names)

    @abstractmethod
    def detect_frame(
        self,
        sampled_frame: SampledFrame,
        target_class_id: int,
        canonical_class_name: str,
        conf_threshold: Optional[float] = None,
    ) -> FrameDetections:
        """Runs detection on a single sampled frame and returns filtered target candidates."""

    def unload(self) -> None:
        """Optional hook to release GPU memory before VLM inference (Phase 2+)."""


class YOLODetectionService(BaseDetectionService):
    """Production detection service backed by Ultralytics YOLO11 (`MODEL_PATH`)."""

    backend_name = "yolo11"
    is_mock = False

    def __init__(self, config: BasiraConfig) -> None:
        self.config = config
        if not config.model_path.exists():
            raise FileNotFoundError(
                f"YOLO model weights not found at '{config.model_path}'. "
                "Set MODEL_PATH or place weights at models/best.pt."
            )

        try:
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and Ultralytics are required for YOLODetectionService."
            ) from exc

        self._torch = torch
        t0 = time.perf_counter()
        logger.info(f"Loading YOLO11 model from '{config.model_path}' on device '{config.device}'...")
        self._model = YOLO(str(config.model_path))
        if not hasattr(self._model, "names") or not self._model.names:
            raise RuntimeError(f"Loaded YOLO model '{config.model_path}' exposes no class names.")
        self._names: Dict[int, str] = {int(k): str(v) for k, v in self._model.names.items()}
        if config.dataset_yaml_path.exists():
            expected_names = load_configured_class_names(
                dataset_yaml_path=config.dataset_yaml_path,
                class_names_path=config.class_names_path,
            )
            mismatches = [
                f"id={cid}: model='{self._names.get(cid)}' vs yaml='{cname}'"
                for cid, cname in expected_names.items()
                if self._names.get(cid) != cname
            ]
            if mismatches or len(self._names) != len(expected_names):
                msg = (
                    f"YOLO model classes ({len(self._names)}) do not match '{config.dataset_yaml_path}' "
                    f"({len(expected_names)}): {mismatches[:5]}"
                )
                if not config.allow_mock_fallback:
                    raise RuntimeError(msg)
                logger.warning(msg)
        logger.info(
            f"Loaded YOLO11 model in {(time.perf_counter() - t0):.2f}s "
            f"({len(self._names)} classes)."
        )

    @property
    def class_names(self) -> Dict[int, str]:
        return self._names

    def _precision_kwargs(self) -> Dict[str, Any]:
        use_fp16 = bool(self.config.use_half_precision and self.config.device.startswith("cuda"))
        return {"half": use_fp16}

    def detect_frame(
        self,
        sampled_frame: SampledFrame,
        target_class_id: int,
        canonical_class_name: str,
        conf_threshold: Optional[float] = None,
    ) -> FrameDetections:
        frame = sampled_frame.frame_bgr
        frame_h, frame_w = frame.shape[:2]
        frame_area = float(frame_h * frame_w)
        conf_floor = self.config.conf_threshold if conf_threshold is None else float(conf_threshold)
        infer_conf = min(conf_floor, self.config.track_low_thresh)

        t0 = time.perf_counter()
        with self._torch.inference_mode():
            results = self._model.predict(
                source=frame,
                imgsz=self.config.img_size,
                conf=infer_conf,
                iou=self.config.iou_threshold,
                device=self.config.device,
                **self._precision_kwargs(),
                verbose=False,
            )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        raw_boxes_obj = results[0].boxes if (results and results[0].boxes is not None) else None
        all_boxes: List[Dict[str, Any]] = []
        if raw_boxes_obj is not None and len(raw_boxes_obj) > 0:
            xyxy_arr = raw_boxes_obj.xyxy.cpu().numpy()
            conf_arr = raw_boxes_obj.conf.cpu().numpy()
            cls_arr = raw_boxes_obj.cls.cpu().numpy().astype(int)

            for raw_idx, (xyxy, score, pred_cls_id) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
                x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
                all_boxes.append({
                    "raw_idx": raw_idx,
                    "class_id": int(pred_cls_id),
                    "class_name": self._names.get(int(pred_cls_id), str(pred_cls_id)),
                    "confidence": round(float(score), 4),
                    "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                    "bbox_norm": [
                        round(max(0.0, min(1.0, x1 / frame_w)), 4),
                        round(max(0.0, min(1.0, y1 / frame_h)), 4),
                        round(max(0.0, min(1.0, x2 / frame_w)), 4),
                        round(max(0.0, min(1.0, y2 / frame_h)), 4),
                    ],
                })

        other_class_boxes = [b for b in all_boxes if b["class_id"] != target_class_id]
        passed_candidates: List[Dict[str, Any]] = []
        context_candidates: List[Dict[str, Any]] = []
        keep_raw_indices: List[int] = []
        suppressed = 0

        for box in all_boxes:
            bx1, by1, bx2, by2 = box["bbox"]
            area_ratio = max(0.0, (bx2 - bx1) * (by2 - by1)) / frame_area
            if area_ratio < self.config.min_box_area_ratio or area_ratio > self.config.max_box_area_ratio:
                if box["class_id"] == target_class_id:
                    suppressed += 1
                continue

            enriched = {
                **box,
                "timestamp_sec": sampled_frame.timestamp_sec,
                "sampled_frame_idx": sampled_frame.sampled_idx,
                "raw_frame_idx": sampled_frame.raw_frame_idx,
                "detection_source": self.backend_name,
            }

            if box["class_id"] != target_class_id:
                if box["confidence"] >= conf_floor and box["class_id"] in self._names:
                    context_candidates.append(enriched)
                continue

            if self.config.enable_competing_class_filter:
                conflict = False
                for other in other_class_boxes:
                    if other["confidence"] >= (box["confidence"] + self.config.competing_conf_margin):
                        if compute_iou(box["bbox_norm"], other["bbox_norm"]) >= self.config.competing_iou_threshold:
                            conflict = True
                            break
                if conflict:
                    suppressed += 1
                    continue

            passed_candidates.append(enriched)
            keep_raw_indices.append(box["raw_idx"])

        filtered_boxes_obj = None
        if raw_boxes_obj is not None and len(keep_raw_indices) > 0:
            idx_tensor = self._torch.as_tensor(
                keep_raw_indices, dtype=self._torch.long, device=raw_boxes_obj.data.device
            )
            filtered_boxes_obj = raw_boxes_obj[idx_tensor].cpu().numpy()

        return FrameDetections(
            sampled_idx=sampled_frame.sampled_idx,
            raw_frame_idx=sampled_frame.raw_frame_idx,
            timestamp_sec=sampled_frame.timestamp_sec,
            frame_shape=(frame_h, frame_w),
            candidates=passed_candidates,
            raw_boxes_obj=filtered_boxes_obj,
            keep_raw_indices=keep_raw_indices,
            inference_ms=round(inference_ms, 2),
            suppressed_conflicts=suppressed,
            context_candidates=context_candidates,
            all_detections=[*passed_candidates, *context_candidates],
        )

    def unload(self) -> None:
        if getattr(self, "_model", None) is not None:
            del self._model
            self._model = None
        gc.collect()
        if hasattr(self, "_torch") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        logger.info("Unloaded YOLO11 model and cleared CUDA cache.")


class MockDetectionService(BaseDetectionService):
    """Temporary testing dependency used ONLY when `best.pt` or PyTorch/Ultralytics are unavailable.

    Reads class names dynamically from `DATASET_YAML_PATH` / `CLASS_NAMES_PATH` (never hardcoded).
    Detects colored synthetic target blobs or accepts an optional custom detector callback.
    """

    backend_name = "mock_detector"
    is_mock = True

    def __init__(
        self,
        config: BasiraConfig,
        class_names: Optional[Dict[int, str]] = None,
        custom_fn: Optional[Callable[[SampledFrame, int, str], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.config = config
        self._names = class_names or load_configured_class_names(
            dataset_yaml_path=config.dataset_yaml_path,
            class_names_path=config.class_names_path,
        )
        self._custom_fn = custom_fn
        logger.warning(
            "MockDetectionService active (TEST-ONLY). Results are synthetic/mock and do NOT "
            "represent real YOLO11 best.pt inference."
        )

    @property
    def class_names(self) -> Dict[int, str]:
        return self._names

    def detect_frame(
        self,
        sampled_frame: SampledFrame,
        target_class_id: int,
        canonical_class_name: str,
        conf_threshold: Optional[float] = None,
    ) -> FrameDetections:
        frame = sampled_frame.frame_bgr
        frame_h, frame_w = frame.shape[:2]
        frame_area = float(frame_h * frame_w)
        conf_floor = self.config.conf_threshold if conf_threshold is None else float(conf_threshold)
        infer_conf = min(conf_floor, self.config.track_low_thresh)

        t0 = time.perf_counter()
        if self._custom_fn is not None:
            raw_cands = self._custom_fn(sampled_frame, target_class_id, canonical_class_name)
        else:
            raw_cands = self._detect_synthetic_blobs(frame, target_class_id, canonical_class_name)

        passed: List[Dict[str, Any]] = []
        context_passed: List[Dict[str, Any]] = []
        for idx, cand in enumerate(raw_cands):
            score = float(cand.get("confidence", 0.0))
            if score < infer_conf:
                continue
            bx1, by1, bx2, by2 = cand["bbox"]
            area_ratio = max(0.0, (bx2 - bx1) * (by2 - by1)) / frame_area
            if area_ratio < self.config.min_box_area_ratio or area_ratio > self.config.max_box_area_ratio:
                continue
            cid = int(cand.get("class_id", target_class_id))
            if cid not in self._names:
                continue
            cname = canonical_class_name if cid == target_class_id else self._names[cid]
            det_rec = {
                "raw_idx": idx,
                "class_id": cid,
                "class_name": cname,
                "confidence": round(float(cand["confidence"]), 4),
                "bbox": [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))],
                "bbox_norm": [
                    round(max(0.0, min(1.0, bx1 / frame_w)), 4),
                    round(max(0.0, min(1.0, by1 / frame_h)), 4),
                    round(max(0.0, min(1.0, bx2 / frame_w)), 4),
                    round(max(0.0, min(1.0, by2 / frame_h)), 4),
                ],
                "timestamp_sec": sampled_frame.timestamp_sec,
                "sampled_frame_idx": sampled_frame.sampled_idx,
                "raw_frame_idx": sampled_frame.raw_frame_idx,
                "detection_source": self.backend_name,
            }
            if cid == target_class_id:
                passed.append(det_rec)
            elif score >= conf_floor:
                context_passed.append(det_rec)

        return FrameDetections(
            sampled_idx=sampled_frame.sampled_idx,
            raw_frame_idx=sampled_frame.raw_frame_idx,
            timestamp_sec=sampled_frame.timestamp_sec,
            frame_shape=(frame_h, frame_w),
            candidates=passed,
            raw_boxes_obj=None,
            keep_raw_indices=list(range(len(passed))),
            inference_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            suppressed_conflicts=0,
            context_candidates=context_passed,
            all_detections=[*passed, *context_passed],
        )

    @staticmethod
    def _detect_synthetic_blobs(
        frame_bgr: np.ndarray,
        target_class_id: int,
        canonical_class_name: str,
    ) -> List[Dict[str, Any]]:
        """Detects bright foreground rectangles on dark/textured synthetic test frames."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 75, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 18 or h < 18:
                continue
            cands.append({
                "class_id": target_class_id,
                "class_name": canonical_class_name,
                "confidence": 0.88,
                "bbox": [x, y, x + w, y + h],
            })
        return cands


def build_detection_service(config: BasiraConfig) -> BaseDetectionService:
    """Instantiates `YOLODetectionService`, or `MockDetectionService` only if explicitly allowed."""
    try:
        return YOLODetectionService(config)
    except (FileNotFoundError, RuntimeError) as exc:
        if not config.allow_mock_fallback:
            raise
        logger.warning(f"Falling back to MockDetectionService because: {exc}")
        return MockDetectionService(config)
