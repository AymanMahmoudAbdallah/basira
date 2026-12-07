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
import os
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


def resolve_model_class_names(
    model_names: Dict[Any, Any],
    expected_names: Optional[Dict[int, str]] = None,
) -> Tuple[Dict[int, str], Optional[str]]:
    """Return the class mapping to use, plus a warning when it disagrees with the config.

    The model's own names win. A detector can only emit the classes it was trained on, so a
    configured list that disagrees describes a deployment expectation, not a fault in the
    model. Raising here would make every detector swap a code change: a general COCO model
    (80 classes) against this repo's 20-class default would refuse to start, which is exactly
    what happened when the tiled path was first run with yolo11x.
    """
    names = {int(k): str(v) for k, v in model_names.items()}
    if not expected_names:
        return names, None
    mismatches = [
        f"id={cid}: model='{names.get(cid)}' vs yaml='{cname}'"
        for cid, cname in expected_names.items()
        if names.get(cid) != cname
    ]
    if not mismatches and len(names) == len(expected_names):
        return names, None
    return names, (
        f"YOLO model classes ({len(names)}) do not match the configured class list "
        f"({len(expected_names)}): {mismatches[:5]}. Using the model's own names, which are "
        f"what this detector can actually produce."
    )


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
        self._last_target_center: Optional[Tuple[float, float]] = None
        logger.info(f"Loading YOLO11 model from '{config.model_path}' on device '{config.device}'...")
        self._model = YOLO(str(config.model_path))
        if not hasattr(self._model, "names") or not self._model.names:
            raise RuntimeError(f"Loaded YOLO model '{config.model_path}' exposes no class names.")
        expected_names = None
        if config.dataset_yaml_path.exists():
            expected_names = load_configured_class_names(
                dataset_yaml_path=config.dataset_yaml_path,
                class_names_path=config.class_names_path,
            )
        # Ultralytics resolves its default save_dir against the process's working
        # directory (predictor -> get_save_dir -> Path(save_dir).resolve()). If that
        # directory has been deleted under a running server - a notebook cell that
        # re-clones the repo while the old process is still alive - resolve() raises
        # FileNotFoundError before a single frame is read. An absolute project we
        # create ourselves, plus save=False, keeps prediction independent of the cwd.
        project = Path(config.storage_dir)
        if not project.is_absolute():
            project = Path(os.path.abspath(project))
        self._predict_project = project / "yolo_runs"
        self._predict_project.mkdir(parents=True, exist_ok=True)

        self._names, class_warning = resolve_model_class_names(self._model.names, expected_names)
        if class_warning:
            logger.warning(class_warning)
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
        infer_conf = min(conf_floor, self.config.track_low_thresh, self.config.track_continuation_floor)

        t0 = time.perf_counter()
        all_boxes: List[Dict[str, Any]] = []

        def _predict_raw(image):
            with self._torch.inference_mode():
                res = self._model.predict(
                    source=image,
                    imgsz=self.config.img_size,
                    conf=infer_conf,
                    iou=self.config.iou_threshold,
                    device=self.config.device,
                    **self._precision_kwargs(),
                    project=str(self._predict_project),
                    name="predict",
                    exist_ok=True,
                    save=False,
                    verbose=False,
                )
            out = []
            boxes = res[0].boxes if (res and res[0].boxes is not None) else None
            if boxes is not None and len(boxes) > 0:
                for xyxy, score, cls_id in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(int),
                ):
                    out.append(([float(v) for v in xyxy.tolist()], float(score), int(cls_id)))
            return out

        if getattr(self.config, "tiled_detection", False):
            raw_boxes = []
            for (tx1, ty1, tx2, ty2) in tile_windows(
                frame_h, frame_w,
                int(getattr(self.config, "tile_grid", 2)),
                float(getattr(self.config, "tile_overlap", 0.25)),
            ):
                tile = frame[ty1:ty2, tx1:tx2]
                if tile.size == 0:
                    continue
                window = (tx1, ty1, tx2, ty2)
                for (xyxy, score, cls_id) in _predict_raw(tile):
                    raw_boxes.append((
                        [xyxy[0] + tx1, xyxy[1] + ty1, xyxy[2] + tx1, xyxy[3] + ty1],
                        score,
                        cls_id,
                        window,
                    ))
            raw_boxes = merge_tile_boxes(raw_boxes, self.config.iou_threshold)
        else:
            raw_boxes = _predict_raw(frame)

        inference_ms = (time.perf_counter() - t0) * 1000.0

        if raw_boxes:
            for raw_idx, (xyxy, score, pred_cls_id) in enumerate(raw_boxes):
                x1, y1, x2, y2 = xyxy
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

            # Accept a sagging detection only while the target is still where it was; a new
            # object at low confidence is not accepted, so this is a continuation rule, not a
            # blanket lower threshold.
            accepted = box["confidence"] >= self.config.track_low_thresh
            if not accepted and self._last_target_center is not None:
                bx1n, by1n, bx2n, by2n = box["bbox_norm"]
                cx = (bx1n + bx2n) / 2.0
                cy = (by1n + by2n) / 2.0
                dx = cx - self._last_target_center[0]
                dy = cy - self._last_target_center[1]
                gate = self.config.track_continuation_gate
                accepted = (
                    box["confidence"] >= self.config.track_continuation_floor
                    and (dx * dx + dy * dy) <= gate * gate
                )
            if not accepted:
                suppressed += 1
                continue
            bx1n, by1n, bx2n, by2n = box["bbox_norm"]
            self._last_target_center = ((bx1n + bx2n) / 2.0, (by1n + by2n) / 2.0)
            passed_candidates.append(enriched)
            keep_raw_indices.append(box["raw_idx"])

        filtered_boxes_obj = None
        if raw_boxes and len(keep_raw_indices) > 0:
            filtered_boxes_obj = np.asarray(
                [[*xyxy, score, pred_cls] for (xyxy, score, pred_cls) in raw_boxes],
                dtype=float,
            )[np.asarray(keep_raw_indices, dtype=int)]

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
        infer_conf = min(conf_floor, self.config.track_low_thresh, self.config.track_continuation_floor)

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

# ---------------------------------------------------------------------------
# Tiled detection for small targets.
# ---------------------------------------------------------------------------

def tile_windows(frame_h: int, frame_w: int, grid: int = 2, overlap: float = 0.25) -> List[Tuple[int, int, int, int]]:
    """Overlapping tile windows covering the frame, as (x1, y1, x2, y2) in pixels.

    Geometric only: the grid and the overlap decide the windows, nothing about the
    content. A 1x1 grid returns the whole frame, so tiling can be disabled by geometry.
    """
    grid = max(1, int(grid))
    overlap = min(0.9, max(0.0, float(overlap)))
    if grid == 1:
        return [(0, 0, frame_w, frame_h)]
    tw = int(round(frame_w / grid * (1.0 + overlap)))
    th = int(round(frame_h / grid * (1.0 + overlap)))
    tw = min(frame_w, max(1, tw))
    th = min(frame_h, max(1, th))
    xs = [int(round(i * (frame_w - tw) / (grid - 1))) for i in range(grid)]
    ys = [int(round(i * (frame_h - th) / (grid - 1))) for i in range(grid)]
    return [(x, y, min(frame_w, x + tw), min(frame_h, y + th)) for y in ys for x in xs]


def merge_tile_boxes(
    raw_boxes,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.80,
    fragment_overlap: float = 0.50,
    edge_tolerance: float = 2.0,
    completeness_margin: float = 1.05,
):
    """Merge per-tile boxes into one frame-level list: same class, suppress duplicates.

    Two rules, both geometric and class-aware, and neither knows anything about a video.

    1. Same-extent duplicates. A box is a duplicate of a kept box of the same class when its
       IoU with it is at least ``iou_threshold`` (the same box seen twice) or its containment
       in it, measured as intersection over the smaller box's area, is at least
       ``containment_threshold`` (a partial view of the same object). Larger boxes are
       considered first, so a fragment never displaces the full view.

    2. Fragments across a tile border. A tall or wide object can be cut by a tile border so
       that no tile sees all of it: each tile returns a fragment, each fragment stops at the
       edge of the tile that produced it, and the two fragments overlap only where the tiles
       overlap. Their IoU and their containment both stay low, so rule 1 leaves them in and
       the tracker opens one track per fragment. Two same-class boxes are joined into their
       union when each is clipped by the tile edge that faces the other, the two windows sit
       on opposite sides of that edge, their extents overlap across the split by at least
       ``fragment_overlap`` of the smaller extent, and the boxes meet across the split.
       Joining repeats until no pair qualifies, so an object split across three or four tiles
       collapses to one box.

    A box may carry its source window as a fourth element, ``(box, score, cls_id, window)``,
    where window is ``(x1, y1, x2, y2)`` in frame pixels. Boxes without a window still get
    rule 1 and are never joined by rule 2: without the window there is no way to know which
    edge clipped the box. The return value is always ``(box, score, cls_id)`` triples.
    """
    if not raw_boxes:
        return []

    def _area(box) -> float:
        x1, y1, x2, y2 = box
        return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))

    def _containment(a, b) -> float:
        smaller = min(_area(a), _area(b))
        if smaller <= 0:
            return 0.0
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        return (iw * ih) / smaller

    entries = []
    for item in raw_boxes:
        box = [float(v) for v in item[0]]
        score = float(item[1])
        cls_id = int(item[2])
        window = tuple(float(v) for v in item[3]) if len(item) >= 4 and item[3] is not None else None
        entries.append((box, score, cls_id, window))

    # Highest confidence first, then replace rather than drop: a fragment scores high precisely
    # because it is a tight crop of part of the object, so among two boxes of the same object the
    # more complete extent has to win whatever the scores say. Only when the two cover the same
    # extent does the higher score decide, and the first entry of such a pair is the higher one.
    ordered = sorted(entries, key=lambda entry: entry[1], reverse=True)
    kept = []
    for (box, score, cls_id, window) in ordered:
        merged = False
        for idx, (kbox, _kscore, kcls, _kwin) in enumerate(kept):
            if kcls != cls_id:
                continue
            if (
                _box_iou_xyxy(box, kbox) < iou_threshold
                and _containment(box, kbox) < containment_threshold
            ):
                continue
            if _area(box) > _area(kbox) * completeness_margin:
                kept[idx] = (box, score, cls_id, window)
            merged = True
            break
        if not merged:
            kept.append((box, score, cls_id, window))

    def _touches(value, edge) -> bool:
        return abs(float(value) - float(edge)) <= edge_tolerance

    def _share(lo_a, hi_a, lo_b, hi_b) -> float:
        """Overlap of two extents, as a fraction of the smaller one."""
        smaller = min(hi_a - lo_a, hi_b - lo_b)
        if smaller <= 0:
            return 0.0
        return max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b)) / smaller

    def _union(a, b):
        """Union entry when the two boxes are fragments of one object, else None."""
        (abox, ascore, acls, awin) = a
        (bbox, bscore, bcls, bwin) = b
        if acls != bcls or awin is None or bwin is None or awin == bwin:
            return None
        ax1, ay1, ax2, ay2 = abox
        bx1, by1, bx2, by2 = bbox
        awx1, awy1, awx2, awy2 = awin
        bwx1, bwy1, bwx2, bwy2 = bwin

        # a is the left window, b the right one: a is cut by a's right edge, b by b's left.
        horizontal = (
            awx2 < bwx2 and bwx1 > awx1
            and _touches(ax2, awx2) and _touches(bx1, bwx1)
            and bx1 <= ax2 + edge_tolerance
            and _share(ay1, ay2, by1, by2) >= fragment_overlap
        ) or (
            bwx2 < awx2 and awx1 > bwx1
            and _touches(ax1, awx1) and _touches(bx2, bwx2)
            and ax1 <= bx2 + edge_tolerance
            and _share(ay1, ay2, by1, by2) >= fragment_overlap
        )
        # a is the top window, b the bottom one: a is cut by a's bottom edge, b by b's top.
        vertical = (
            awy2 < bwy2 and bwy1 > awy1
            and _touches(ay2, awy2) and _touches(by1, bwy1)
            and by1 <= ay2 + edge_tolerance
            and _share(ax1, ax2, bx1, bx2) >= fragment_overlap
        ) or (
            bwy2 < awy2 and awy1 > bwy1
            and _touches(ay1, awy1) and _touches(by2, bwy2)
            and ay1 <= by2 + edge_tolerance
            and _share(ax1, ax2, bx1, bx2) >= fragment_overlap
        )
        if not (horizontal or vertical):
            return None
        return (
            [min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)],
            max(ascore, bscore),
            acls,
            (min(awx1, bwx1), min(awy1, bwy1), max(awx2, bwx2), max(awy2, bwy2)),
        )

    joined = True
    while joined:
        joined = False
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                merged = _union(kept[i], kept[j])
                if merged is None:
                    continue
                kept[i] = merged
                del kept[j]
                joined = True
                break
            if joined:
                break

    return [(box, score, cls_id) for (box, score, cls_id, _window) in kept]

def _box_iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0
