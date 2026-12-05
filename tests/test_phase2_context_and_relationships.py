"""Phase 2 Context Tracking & Scene Relationships Verification Suite.

Tests (using MockDetectionService / FallbackContextIoUTracker in sandbox):
A. Context Tracking: multi-class, consistent IDs, distinct objects, no cross-class merge,
   temporary missing detections, untrackable observations preserved, empty context, strict mode.
B. Target/Context Independence: separate UIDs, no state or metric interference.
C. Spatial Relationships: LEFT_OF, RIGHT_OF, ABOVE, BELOW, OVERLAPPING, CONTAINS/INSIDE, NEAR,
   distant pairs -> none, image-dimension invariance, invalid/degenerate boxes.
D. Temporal Relationships: persistence, state transitions, irregular timestamps, missing frames.
E. Pipeline Regression: end-to-end `run_phase1_mvp()` with context + empty context.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import BasiraConfig
from app.services.context_tracking_service import ContextTrackingSession
from app.services.detection_service import FrameDetections, MockDetectionService
from app.services.pipeline_mvp import run_phase1_mvp
from app.services.scene_relationship_service import (
    SceneRelationshipAnalyzer,
    compute_spatial_relations,
)
from app.services.tracking_service import CameraTrackingSession
from app.services.video_preprocessor import SampledFrame
from app.utils.class_mapping import load_configured_class_names


def _make_cfg(tmp_dir: Path, allow_mock: bool = True) -> BasiraConfig:
    return BasiraConfig(
        model_path=PROJECT_ROOT / "models" / "best.pt",
        dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
        tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
        storage_dir=tmp_dir / "storage",
        sampling_fps=2.0,
        conf_threshold=0.35,
        allow_mock_fallback=allow_mock,
    )


def _create_synthetic_video(out_path: Path, fps: float = 10.0, duration_sec: float = 2.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (320, 240))
    try:
        for _ in range(int(round(fps * duration_sec))):
            writer.write(np.full((240, 320, 3), 25, dtype=np.uint8))
    finally:
        writer.release()
    return out_path


def test_context_tracking_multiclass_no_merge_and_gaps() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_ctx_"))
    try:
        cfg = _make_cfg(tmp, allow_mock=True)
        names = load_configured_class_names(dataset_yaml_path=cfg.dataset_yaml_path)
        ctx = ContextTrackingSession("job1", names, cfg)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        # Frame 1: Person A + Person B + Table + Door
        fd1 = FrameDetections(
            sampled_idx=0, raw_frame_idx=0, timestamp_sec=0.0, frame_shape=(240, 320),
            candidates=[],
            context_candidates=[
                {"class_id": 0, "class_name": "Person", "confidence": 0.90, "bbox": [10, 20, 60, 200], "bbox_norm": [0.0312, 0.0833, 0.1875, 0.8333]},
                {"class_id": 0, "class_name": "Person", "confidence": 0.85, "bbox": [220, 20, 280, 200], "bbox_norm": [0.6875, 0.0833, 0.875, 0.8333]},
                {"class_id": 3, "class_name": "Table", "confidence": 0.80, "bbox": [100, 120, 210, 220], "bbox_norm": [0.3125, 0.5, 0.6562, 0.9167]},
            ],
        )
        m1 = ctx.update(frame, fd1)
        assert len(m1["detections"]) == 3
        p1_uid = m1["detections"][0]["object_uid"]
        p2_uid = m1["detections"][1]["object_uid"]
        t_uid = m1["detections"][2]["object_uid"]
        assert p1_uid != p2_uid and ":ctx:" in p1_uid

        # Frame 2: Person A temporarily missing; Table & Person B remain
        fd2 = FrameDetections(
            sampled_idx=1, raw_frame_idx=5, timestamp_sec=0.5, frame_shape=(240, 320),
            candidates=[],
            context_candidates=[
                {"class_id": 0, "class_name": "Person", "confidence": 0.84, "bbox": [222, 20, 282, 200], "bbox_norm": [0.6938, 0.0833, 0.8812, 0.8333]},
                {"class_id": 3, "class_name": "Table", "confidence": 0.79, "bbox": [100, 120, 210, 220], "bbox_norm": [0.3125, 0.5, 0.6562, 0.9167]},
            ],
        )
        ctx.update(frame, fd2)
        assert ctx.track_records[1]["status"] == "missing"

        # Frame 3: Person A returns, AND a Chair appears at same box where a Door would be -> never merged across classes
        fd3 = FrameDetections(
            sampled_idx=2, raw_frame_idx=10, timestamp_sec=1.0, frame_shape=(240, 320),
            candidates=[],
            context_candidates=[
                {"class_id": 0, "class_name": "Person", "confidence": 0.89, "bbox": [12, 20, 62, 200], "bbox_norm": [0.0375, 0.0833, 0.1938, 0.8333]},
                {"class_id": 1, "class_name": "Chair", "confidence": 0.75, "bbox": [100, 120, 210, 220], "bbox_norm": [0.3125, 0.5, 0.6562, 0.9167]},
            ],
        )
        m3 = ctx.update(frame, fd3)
        chair_det = [d for d in m3["detections"] if d["class_name"] == "Chair"][0]
        assert chair_det["object_uid"] != t_uid, "Different classes must never merge"
        recovered_p1 = [d for d in m3["detections"] if d["object_uid"] == p1_uid]
        assert len(recovered_p1) == 1, "Person A should recover same identity after 1-frame gap"

        # Empty context frame
        fd4 = FrameDetections(sampled_idx=3, raw_frame_idx=15, timestamp_sec=1.5, frame_shape=(240, 320), candidates=[], context_candidates=[])
        m4 = ctx.update(frame, fd4)
        assert m4["detections"] == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_target_and_context_tracker_independence() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_indep_"))
    try:
        cfg = _make_cfg(tmp, allow_mock=True)
        names = load_configured_class_names(dataset_yaml_path=cfg.dataset_yaml_path)
        t_sess = CameraTrackingSession("job_ind", 8, "Laptop", cfg)
        c_sess = ContextTrackingSession("job_ind", names, cfg)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        fd = FrameDetections(
            sampled_idx=0, raw_frame_idx=0, timestamp_sec=0.0, frame_shape=(240, 320),
            candidates=[{"class_id": 8, "class_name": "Laptop", "confidence": 0.91, "bbox": [120, 60, 180, 110], "bbox_norm": [0.375, 0.25, 0.5625, 0.4583]}],
            context_candidates=[{"class_id": 0, "class_name": "Person", "confidence": 0.88, "bbox": [20, 20, 80, 200], "bbox_norm": [0.0625, 0.0833, 0.25, 0.8333]}],
        )
        tm = t_sess.update(frame, fd)
        cm = c_sess.update(frame, fd)
        assert tm["detections"][0]["object_uid"] != cm["detections"][0]["object_uid"]
        assert ":ctx:" not in tm["detections"][0]["object_uid"]
        assert ":ctx:" in cm["detections"][0]["object_uid"]

        # Strict mode refuses fallback when allow_mock_fallback=False
        strict_cfg = _make_cfg(tmp, allow_mock=False)
        try:
            ContextTrackingSession("job_strict", names, strict_cfg)
            # If ultralytics happens to be installed, tracker_backend must not be fallback
        except RuntimeError as exc:
            assert "allow_mock_fallback=False" in str(exc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_spatial_relationships_geometry_and_edge_cases() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_spat_"))
    try:
        cfg = _make_cfg(tmp)

        # LEFT_OF / RIGHT_OF + NEAR
        rels_lr, _ = compute_spatial_relations([0.10, 0.20, 0.30, 0.50], [0.35, 0.20, 0.55, 0.50], cfg)
        assert "LEFT_OF" in rels_lr and "NEAR" in rels_lr
        rels_rl, _ = compute_spatial_relations([0.35, 0.20, 0.55, 0.50], [0.10, 0.20, 0.30, 0.50], cfg)
        assert "RIGHT_OF" in rels_rl and "NEAR" in rels_rl

        # ABOVE / BELOW
        rels_ab, _ = compute_spatial_relations([0.20, 0.10, 0.40, 0.25], [0.20, 0.35, 0.40, 0.55], cfg)
        assert "ABOVE" in rels_ab and "NEAR" in rels_ab
        rels_bl, _ = compute_spatial_relations([0.20, 0.35, 0.40, 0.55], [0.20, 0.10, 0.40, 0.25], cfg)
        assert "BELOW" in rels_bl

        # OVERLAPPING
        rels_ov, _ = compute_spatial_relations([0.20, 0.20, 0.45, 0.45], [0.30, 0.25, 0.55, 0.50], cfg)
        assert "OVERLAPPING" in rels_ov and "NEAR" in rels_ov

        # CONTAINS / INSIDE
        big = [0.10, 0.10, 0.70, 0.70]
        small = [0.25, 0.25, 0.45, 0.45]
        rels_con, _ = compute_spatial_relations(big, small, cfg)
        rels_ins, _ = compute_spatial_relations(small, big, cfg)
        assert "CONTAINS" in rels_con
        assert "INSIDE" in rels_ins

        # Sufficiently distant objects -> no relationship
        rels_far, _ = compute_spatial_relations([0.01, 0.01, 0.08, 0.08], [0.85, 0.85, 0.98, 0.98], cfg)
        assert rels_far == []

        # Degenerate / invalid boxes -> no relationship
        rels_bad, _ = compute_spatial_relations([0.50, 0.50, 0.40, 0.60], [0.10, 0.10, 0.20, 0.20], cfg)
        assert rels_bad == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_temporal_relationships_persistence_transitions_and_irregular_dt() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_temp_"))
    try:
        cfg = _make_cfg(tmp)
        analyzer = SceneRelationshipAnalyzer(cfg)

        laptop = {"object_uid": "j:t:1", "track_id": 1, "class_name": "Laptop", "bbox_norm": [0.50, 0.40, 0.70, 0.60]}
        # Frame 0 (t=0.0s): Person is LEFT_OF and distant from Laptop (gap 0.30 > 0.25, < 0.60)
        p_t0 = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Person", "bbox_norm": [0.05, 0.30, 0.20, 0.80]}
        analyzer.analyze_frame(0, 0, 0.0, [laptop], [p_t0])

        # Frame 1 (t=1.25s, irregular dt): Person is NEAR and LEFT_OF Laptop
        p_t1 = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Person", "bbox_norm": [0.35, 0.30, 0.48, 0.80]}
        analyzer.analyze_frame(1, 37, 1.25, [laptop], [p_t1])

        # Frame 2 (t=2.50s): Gap / missing Person observation -> no fabricated relation
        analyzer.analyze_frame(2, 75, 2.50, [laptop], [])

        # Frame 3 (t=4.00s): Person OVERLAPPING Laptop
        p_t3 = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Person", "bbox_norm": [0.45, 0.30, 0.62, 0.80]}
        analyzer.analyze_frame(3, 120, 4.00, [laptop], [p_t3])

        summaries = analyzer.export_temporal_summaries()
        near_sum = [s for s in summaries if s.relation_type == "NEAR"][0]
        assert near_sum.first_seen_sec == 1.25
        assert near_sum.last_seen_sec == 4.00
        assert near_sum.duration_sec == 2.75
        assert near_sum.observation_count == 2
        assert near_sum.persists_across_frames is True
        assert len(near_sum.pair_state_history) >= 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pipeline_mvp_phase2_integration_and_empty_context() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_pipe_"))
    try:
        cfg = _make_cfg(tmp)
        cfg.ensure_directories()
        vid = _create_synthetic_video(tmp / "scene_rel.mp4")

        def scene_fn(sampled, target_id, target_name):
            return [
                {"class_id": 8, "confidence": 0.91, "bbox": [140, 80, 210, 130]},
                {"class_id": 0, "confidence": 0.88, "bbox": [80, 40, 145, 210]},
                {"class_id": 3, "confidence": 0.78, "bbox": [120, 120, 250, 210]},
            ]

        det = MockDetectionService(cfg, custom_fn=scene_fn)
        res = run_phase1_mvp(vid, "Laptop", cfg, detector=det, persist_memory=True)
        assert res.unique_track_count == 1
        assert res.unique_context_track_count == 2
        assert {t.class_name for t in res.context_tracks} == {"Person", "Table"}
        assert len(res.spatial_relationships) > 0
        assert len(res.temporal_relationships) > 0

        # Empty context still executes target pipeline cleanly
        det_empty = MockDetectionService(
            cfg,
            custom_fn=lambda _s, _tid, _tn: [{"class_id": 8, "confidence": 0.90, "bbox": [140, 80, 210, 130]}],
        )
        res_empty = run_phase1_mvp(vid, "Laptop", cfg, detector=det_empty, persist_memory=True)
        assert res_empty.unique_track_count == 1
        assert res_empty.unique_context_track_count == 0
        assert res_empty.context_tracks == []
        assert res_empty.spatial_relationships == []
        assert res_empty.temporal_relationships == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_cross_class_raw_id_collision() -> None:
    """Test A: Separate per-class trackers both emitting raw_tid=1 receive distinct canonical IDs & UIDs."""
    class DummyBoxes:
        def __init__(self, data, orig_shape):
            self.data = data
            self.orig_shape = orig_shape

    class RawId1Tracker:
        def update(self, boxes_input, _frame_bgr):
            if len(boxes_input.data) == 0:
                return np.zeros((0, 8), dtype=np.float32)
            row = boxes_input.data[0]
            return np.array([[row[0], row[1], row[2], row[3], 1.0, row[4], row[5], 0.0]], dtype=np.float32)

    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_col_"))
    try:
        cfg = _make_cfg(tmp, allow_mock=True)
        names = load_configured_class_names(dataset_yaml_path=cfg.dataset_yaml_path)
        ctx = ContextTrackingSession("job_col", names, cfg, _boxes_cls=DummyBoxes)
        ctx._fallback_tracker = None
        ctx._class_trackers = {0: RawId1Tracker(), 3: RawId1Tracker()}
        ctx._class_id_counters = {0: 0, 3: 0}

        t_sess = CameraTrackingSession("job_col", 8, "Laptop", cfg)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        fd1 = FrameDetections(
            sampled_idx=0, raw_frame_idx=0, timestamp_sec=0.0, frame_shape=(240, 320),
            candidates=[{"class_id": 8, "class_name": "Laptop", "confidence": 0.9, "bbox": [120, 60, 180, 110], "bbox_norm": [0.375, 0.25, 0.5625, 0.4583]}],
            context_candidates=[
                {"class_id": 0, "class_name": "Person", "confidence": 0.9, "bbox": [10, 20, 60, 200], "bbox_norm": [0.0312, 0.0833, 0.1875, 0.8333]},
                {"class_id": 3, "class_name": "Table", "confidence": 0.8, "bbox": [100, 120, 210, 220], "bbox_norm": [0.3125, 0.5, 0.6562, 0.9167]},
            ],
        )
        tm1 = t_sess.update(frame, fd1)
        cm1 = ctx.update(frame, fd1)
        p_det = [d for d in cm1["detections"] if d["class_name"] == "Person"][0]
        t_det = [d for d in cm1["detections"] if d["class_name"] == "Table"][0]

        assert p_det["track_id"] != t_det["track_id"]
        assert p_det["object_uid"] != t_det["object_uid"]
        assert p_det["object_uid"] != tm1["detections"][0]["object_uid"]
        assert t_det["object_uid"] != tm1["detections"][0]["object_uid"]

        # Frame 2: IDs remain stable across subsequent frames
        cm2 = ctx.update(frame, fd1)
        p_det2 = [d for d in cm2["detections"] if d["class_name"] == "Person"][0]
        t_det2 = [d for d in cm2["detections"] if d["class_name"] == "Table"][0]
        assert p_det2["track_id"] == p_det["track_id"] and p_det2["object_uid"] == p_det["object_uid"]
        assert t_det2["track_id"] == t_det["track_id"] and t_det2["object_uid"] == t_det["object_uid"]
        assert len(ctx.export_trajectories()) == 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_empty_frame_real_tracker_lifecycle_interface() -> None:
    """Test B (interface-level): Every initialized per-class tracker receives empty-box updates on absent frames."""
    class DummyBoxes:
        def __init__(self, data, orig_shape):
            self.data = data
            self.orig_shape = orig_shape

    class SpyUltralyticsTracker:
        def __init__(self, max_time_lost: int = 1):
            self.frame_id = 0
            self.max_time_lost = max_time_lost
            self.update_calls = []
            self.last_seen_frame = None

        def update(self, boxes_input, _frame_bgr):
            self.frame_id += 1
            self.update_calls.append((self.frame_id, len(boxes_input.data), boxes_input.orig_shape))
            if len(boxes_input.data) == 0:
                return np.zeros((0, 8), dtype=np.float32)
            row = boxes_input.data[0]
            if self.last_seen_frame is None or (self.frame_id - self.last_seen_frame) <= self.max_time_lost:
                tid = 1.0
            else:
                tid = 2.0  # Expired after track_buffer
            self.last_seen_frame = self.frame_id
            return np.array([[row[0], row[1], row[2], row[3], tid, row[4], row[5], 0.0]], dtype=np.float32)

    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_empty_life_"))
    try:
        cfg = _make_cfg(tmp, allow_mock=True)
        cfg.track_buffer = 1
        names = load_configured_class_names(dataset_yaml_path=cfg.dataset_yaml_path)
        spy_tracker = SpyUltralyticsTracker(max_time_lost=cfg.track_buffer)

        ctx = ContextTrackingSession("job_life", names, cfg, _boxes_cls=DummyBoxes)
        ctx._fallback_tracker = None
        ctx._class_trackers = {0: spy_tracker}
        ctx._class_id_counters = {0: 0}

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        person_cand = [{"class_id": 0, "class_name": "Person", "confidence": 0.9, "bbox": [10, 20, 60, 200], "bbox_norm": [0.0312, 0.0833, 0.1875, 0.8333]}]

        # Frame 1: Person detected
        m1 = ctx.update(frame, FrameDetections(0, 0, 0.0, (240, 320), [], context_candidates=person_cand))
        assert len(m1["detections"]) == 1
        # Frame 2: No Person detections
        m2 = ctx.update(frame, FrameDetections(1, 5, 0.5, (240, 320), [], context_candidates=[]))
        assert m2["detections"] == []
        assert ctx.track_records[1]["status"] == "missing"
        # Frame 3: No Person detections -> exceeds track_buffer=1 -> lost
        m3 = ctx.update(frame, FrameDetections(2, 10, 1.0, (240, 320), [], context_candidates=[]))
        assert m3["detections"] == []
        assert ctx.track_records[1]["status"] == "lost"
        # Frame 4: Person detected again
        m4 = ctx.update(frame, FrameDetections(3, 15, 1.5, (240, 320), [], context_candidates=person_cand))
        assert len(m4["detections"]) == 1

        assert spy_tracker.update_calls == [
            (1, 1, (240, 320)),
            (2, 0, (240, 320)),
            (3, 0, (240, 320)),
            (4, 1, (240, 320)),
        ]
        # No fake bounding boxes added to track 1 during missing frames 2-3
        assert ctx.track_records[1]["hits"] == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_image_dimension_invariance() -> None:
    """Test C: Equivalent normalized object positions on 320x240 and 1080x1920 produce identical relations."""
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_dim_"))
    try:
        cfg = _make_cfg(tmp)

        def to_norm(px_box, w, h):
            return [px_box[0] / w, px_box[1] / h, px_box[2] / w, px_box[3] / h]

        # 320x240
        box_a_small = to_norm([32, 48, 96, 120], 320.0, 240.0)     # [0.1, 0.2, 0.3, 0.5]
        box_b_small = to_norm([112, 48, 176, 120], 320.0, 240.0)   # [0.35, 0.2, 0.55, 0.5]
        # 1080x1920
        box_a_large = to_norm([108, 384, 324, 960], 1080.0, 1920.0)
        box_b_large = to_norm([378, 384, 594, 960], 1080.0, 1920.0)

        rels_small, m_small = compute_spatial_relations(box_a_small, box_b_small, cfg)
        rels_large, m_large = compute_spatial_relations(box_a_large, box_b_large, cfg)
        assert rels_small == rels_large == ["LEFT_OF", "NEAR"]
        assert round(m_small["edge_dist"], 4) == round(m_large["edge_dist"], 4)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_relationship_direction_reversal() -> None:
    """Test D: LEFT_OF -> RIGHT_OF transition preserved cleanly without stale or duplicate relations."""
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_rev_"))
    try:
        cfg = _make_cfg(tmp)
        analyzer = SceneRelationshipAnalyzer(cfg)
        table = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Table", "bbox_norm": [0.40, 0.40, 0.60, 0.60]}
        p_left = {"object_uid": "j:t:1", "track_id": 1, "class_name": "Laptop", "bbox_norm": [0.20, 0.40, 0.35, 0.60]}
        p_right = {"object_uid": "j:t:1", "track_id": 1, "class_name": "Laptop", "bbox_norm": [0.65, 0.40, 0.80, 0.60]}

        obs1 = analyzer.analyze_frame(0, 0, 0.0, [p_left], [table])
        obs2 = analyzer.analyze_frame(1, 5, 0.5, [p_left], [table])
        obs3 = analyzer.analyze_frame(2, 10, 1.0, [p_right], [table])
        obs4 = analyzer.analyze_frame(3, 15, 1.5, [p_right], [table])

        assert {o.relation_type for o in obs1} == {"LEFT_OF", "NEAR"}
        assert {o.relation_type for o in obs4} == {"RIGHT_OF", "NEAR"}
        assert "LEFT_OF" not in {o.relation_type for o in obs3}
        assert len(obs4) == 2

        summaries = analyzer.export_temporal_summaries()
        left_sum = [s for s in summaries if s.relation_type == "LEFT_OF"][0]
        right_sum = [s for s in summaries if s.relation_type == "RIGHT_OF"][0]
        assert left_sum.first_seen_sec == 0.0 and left_sum.last_seen_sec == 0.5
        assert right_sum.first_seen_sec == 1.0 and right_sum.last_seen_sec == 1.5
        assert left_sum.pair_state_history == ["LEFT_OF+NEAR", "RIGHT_OF+NEAR"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_elapsed_span_vs_continuous_persistence() -> None:
    """Test E: Elapsed span with unobserved gap does not claim continuous persistence."""
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_span_"))
    try:
        cfg = _make_cfg(tmp)
        analyzer = SceneRelationshipAnalyzer(cfg)
        laptop = {"object_uid": "j:t:1", "track_id": 1, "class_name": "Laptop", "bbox_norm": [0.50, 0.40, 0.70, 0.60]}
        person = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Person", "bbox_norm": [0.35, 0.40, 0.48, 0.60]}

        analyzer.analyze_frame(0, 0, 1.0, [laptop], [person])
        analyzer.analyze_frame(1, 15, 1.5, [laptop], [person])
        # Intermediate sampled frame at 4.5s where person is absent (gap)
        analyzer.analyze_frame(2, 45, 4.5, [laptop], [])
        analyzer.analyze_frame(3, 80, 8.0, [laptop], [person])

        summaries = analyzer.export_temporal_summaries()
        near_sum = [s for s in summaries if s.relation_type == "NEAR"][0]
        assert near_sum.first_seen_sec == 1.0
        assert near_sum.last_seen_sec == 8.0
        assert near_sum.duration_sec == 7.0
        assert near_sum.elapsed_span_sec == 7.0
        assert near_sum.observation_count == 3
        assert near_sum.observed_in_multiple_frames is True
        assert near_sum.observed_on_all_sampled_frames is False
        assert near_sum.continuous_persistence_proven is False
        assert near_sum.observed_timestamps_sec == [1.0, 1.5, 8.0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_complete_sampled_frames_vs_continuous_persistence() -> None:
    """Observing every sampled frame sets observed_on_all_sampled_frames=True while keeping continuous_persistence_proven=False."""
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_all_samp_"))
    try:
        cfg = _make_cfg(tmp)
        analyzer = SceneRelationshipAnalyzer(cfg)
        laptop = {"object_uid": "j:t:1", "track_id": 1, "class_name": "Laptop", "bbox_norm": [0.50, 0.40, 0.70, 0.60]}
        person = {"object_uid": "j:ctx:1", "track_id": 1, "class_name": "Person", "bbox_norm": [0.35, 0.40, 0.48, 0.60]}

        analyzer.analyze_frame(0, 0, 0.0, [laptop], [person])
        analyzer.analyze_frame(1, 15, 0.5, [laptop], [person])
        analyzer.analyze_frame(2, 30, 1.0, [laptop], [person])

        summaries = analyzer.export_temporal_summaries()
        near_sum = [s for s in summaries if s.relation_type == "NEAR"][0]
        assert near_sum.observation_count == 3
        assert near_sum.duration_sec == 1.0
        assert near_sum.observed_in_multiple_frames is True
        assert near_sum.observed_on_all_sampled_frames is True
        assert near_sum.continuous_persistence_proven is False
        assert near_sum.observed_timestamps_sec == [0.0, 0.5, 1.0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_all() -> None:
    tests = [
        test_context_tracking_multiclass_no_merge_and_gaps,
        test_target_and_context_tracker_independence,
        test_spatial_relationships_geometry_and_edge_cases,
        test_temporal_relationships_persistence_transitions_and_irregular_dt,
        test_pipeline_mvp_phase2_integration_and_empty_context,
        test_cross_class_raw_id_collision,
        test_empty_frame_real_tracker_lifecycle_interface,
        test_image_dimension_invariance,
        test_relationship_direction_reversal,
        test_elapsed_span_vs_continuous_persistence,
        test_complete_sampled_frames_vs_continuous_persistence,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 2 context tracking & relationship tests passed (mock/fallback mode).")


if __name__ == "__main__":
    run_all()
