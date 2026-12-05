"""Phase 6 Timeline Coverage, Tracking-vs-Visibility, Timestamp Integrity & Final-State Tests.

Covers Section 6 Tests 1-7:
  1. Full Timeline Coverage on real `sample2.mp4` (if present in workspace).
  2. Pickup and Carry sequence recognition.
  3. Interaction Without Pickup (synthetic fixture).
  4. Tracking Loss != Object Disappearance.
  5. Object Disappearance and Reappearance.
  6. Timestamp Integrity (global vs chunk-relative, frame mismatch, out-of-range).
  7. Final-State Integrity (incomplete temporal coverage -> UNKNOWN).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.vlm_config import Phase2Config
from app.schemas.result import Phase1TrackingResult, TrackTrajectory
from app.schemas.understanding import SelectedClipSegment, SelectedFrameMeta, TemporalEvent
from app.schemas.video import VideoMetadata
from app.services.clip_selector import ClipSelector, SelectedFramePayload
from app.services.description_generator import DescriptionGenerator
from app.services.event_extractor import TemporalEventExtractor
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.video_upload import extract_video_metadata
from app.services.vlm_service import (
    QwenVLMService,
    _filter_context_summary_for_frames,
    _parse_vlm_json_with_diagnostics,
)


def _find_sample2() -> Path:
    candidates = [
        Path("/working_dir/c_e31f2fe3ebd6a1a3/user_uploaded_files/ttl=63d/user_uploaded/sample2.mp4"),
        PROJECT_ROOT / "sample2.mp4",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("sample2.mp4 not found for Test 1")


def test_01_full_timeline_coverage_sample2() -> None:
    vid = _find_sample2()
    meta = extract_video_metadata(vid)
    cfg = Phase2Config()
    sel = ClipSelector(cfg)

    events = [
        TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.0, confidence=0.9, uncertainty="observed"),
        TemporalEvent(event_id="e2", event_type="POSSIBLE_INTERACTION", timestamp_sec=4.53, first_seen_sec=4.53, last_seen_sec=5.53, confidence=0.6, uncertainty="uncertain"),
        TemporalEvent(event_id="e3", event_type="OCCLUSION", timestamp_sec=6.53, possible_transition_start_sec=5.53, possible_transition_end_sec=6.53, confidence=0.5, uncertainty="uncertain"),
        TemporalEvent(event_id="e4", event_type="DISAPPEARANCE", timestamp_sec=13.53, last_seen_sec=5.53, possible_transition_start_sec=5.53, possible_transition_end_sec=13.53, confidence=0.6, uncertainty="uncertain"),
        TemporalEvent(event_id="e5", event_type="POSSIBLE_INTERACTION_LOSS", timestamp_sec=5.53, last_seen_sec=5.53, possible_transition_start_sec=5.53, possible_transition_end_sec=17.16, confidence=0.55, uncertainty="uncertain"),
    ]
    segs = sel.plan_segments(events, meta)
    segs, frames = sel.extract_frames_for_segments(vid, segs, meta)
    diag = sel.last_selection_diagnostics

    assert len(frames) == cfg.max_vlm_frames
    ts_list = [f.meta.timestamp_sec for f in frames]
    fidx_list = [f.meta.frame_idx for f in frames]
    assert len(fidx_list) == len(set(fidx_list)), "Duplicate frame indices selected"
    assert all(0.0 <= t <= meta.duration_sec for t in ts_list)
    assert ts_list[-1] >= 14.0, f"Late-video interval omitted; last frame at {ts_list[-1]:.2f}s"
    assert any(10.5 <= t <= 13.5 for t in ts_list), f"Pickup window (11-12s) not covered in {ts_list}"
    assert diag["timeline_coverage_ratio"] >= 0.85
    print(f"[PASS] test_01_full_timeline_coverage_sample2: span={ts_list[0]:.2f}s..{ts_list[-1]:.2f}s cov={diag['timeline_coverage_ratio']}")


def test_02_pickup_and_carry_state() -> None:
    cfg = Phase2Config(allow_mock_vlm_fallback=False)
    svc = QwenVLMService(cfg)
    svc._model = SimpleNamespace(device="cpu", hf_device_map={}, get_input_embeddings=lambda: None)
    svc._processor = SimpleNamespace()
    svc._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

    frames = [
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=i * 30, timestamp_sec=float(i * 4), width=160, height=120, reason="seg", segment_id="seg_1"),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        )
        for i in range(4)  # 0s, 4s, 8s, 12s
    ]
    seg = SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=16.0, frames=[f.meta for f in frames])

    def _fake_chunk(target_class, temporal_events, chunk_frames, context_summary, max_side):
        payload = {
            "initial_visible_state": "Laptop is on the desk.",
            "important_interactions": "Person approaches, grasps, and picks up the Laptop.",
            "movement_summary": "Person carries the Laptop toward the door and leaves.",
            "pickup_or_placement_assessment": "Person picked up and carried the Laptop away.",
            "last_visible_state": "Person carries the Laptop through the doorway; desk is empty.",
            "uncertain_periods": "None.",
            "frame_observations": [
                {"raw_frame_idx": f.meta.frame_idx, "timestamp_sec": f.meta.timestamp_sec, "visible_objects": ["Person", "Laptop"], "visual_observations": "Visible.", "uncertainties": []}
                for f in chunk_frames
            ],
            "cross_frame_observations": [],
        }
        res, diag = _parse_vlm_json_with_diagnostics(json.dumps(payload), cfg.vlm_model_id, target_class, chunk_frames)
        svc._latest_chunk_diag = diag
        return res

    svc._infer_single_chunk = _fake_chunk  # type: ignore[method-assign]
    # Cover up to 16s (last frame 12s -> tail_gap 4s -> INCOMPLETE unless end frame is at 15s)
    frames[-1] = SelectedFramePayload(
        meta=SelectedFrameMeta(frame_idx=450, timestamp_sec=15.0, width=160, height=120, reason="seg", segment_id="seg_1"),
        frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
    )
    res = svc.analyze_segments("Laptop", [], [seg], frames)
    assert res.is_complete_coverage is True
    assert res.final_video_state == "CARRIED"
    assert res.final_state_reason == "CONFIRMED_BY_LATE_FRAMES"
    print("[PASS] test_02_pickup_and_carry_state")


def test_03_interaction_without_pickup_synthetic() -> None:
    meta = VideoMetadata(filename="syn.mp4", file_size_bytes=1024, duration_sec=10.0, fps=10.0, width=320, height=240, frame_count=100)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=10.0, observation_count=10, peak_confidence=0.9,
        timestamps_sec=[0.0, 5.0, 10.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 3, final_status="active",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=10, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=10.0,
        tracks=[t_trk],
    )
    events = TemporalEventExtractor(Phase2Config()).extract(p1)
    assert not any(e.event_type == "POSSIBLE_PICKUP" for e in events)
    print("[PASS] test_03_interaction_without_pickup_synthetic")


def test_04_tracking_loss_vs_object_visibility() -> None:
    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=1024, duration_sec=17.16, fps=29.83, width=1080, height=1920, frame_count=512)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.53, observation_count=10, peak_confidence=0.9,
        timestamps_sec=[0.0, 5.53], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=35,
        total_target_detections=10, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53,
        tracks=[t_trk],
    )
    frames = [
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=283, timestamp_sec=9.53, width=1080, height=1920, reason="seg", segment_id="seg_1"),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        )
    ]
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=9.53, frames=[f.meta for f in frames])]
    vlm_payload = {
        "initial_visible_state": "Laptop on desk.",
        "important_interactions": "Person near Laptop.",
        "movement_summary": "Laptop remains visible.",
        "pickup_or_placement_assessment": "Not observed in these frames.",
        "last_visible_state": "Laptop visible at 9.53s.",
        "uncertain_periods": "Track lost after 5.53s.",
        "frame_observations": [{"raw_frame_idx": 283, "timestamp_sec": 9.53, "visible_objects": ["Laptop"], "visual_observations": "Laptop visible.", "uncertainties": []}],
        "cross_frame_observations": [],
    }
    res, _ = _parse_vlm_json_with_diagnostics(json.dumps(vlm_payload), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    rec = EvidenceReconciler().reconcile(p1, [], segs, res)
    assert any("TRACK_LOST" in note and "OBJECT_VISIBLE" in note for note in rec.tracking_vs_visibility_notes)
    print("[PASS] test_04_tracking_loss_vs_object_visibility")


def test_05_disappearance_and_reappearance() -> None:
    meta = VideoMetadata(filename="reapp.mp4", file_size_bytes=1024, duration_sec=12.0, fps=10.0, width=320, height=240, frame_count=120)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=4.0, observation_count=5, peak_confidence=0.9,
        timestamps_sec=[0.0, 4.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=24,
        total_target_detections=5, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=4.0,
        tracks=[t_trk],
        events=[
            {"event_type": "OBJECT_DISAPPEARED", "timestamp_sec": 5.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.7},
            {"event_type": "OBJECT_REAPPEARED", "timestamp_sec": 9.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.8},
        ],
    )
    events = TemporalEventExtractor(Phase2Config()).extract(p1)
    types = [e.event_type for e in events]
    assert "DISAPPEARANCE" in types and "REAPPEARANCE" in types
    print("[PASS] test_05_disappearance_and_reappearance")


def test_06_timestamp_integrity_and_chunk_scoping() -> None:
    frames = [
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=179, timestamp_sec=6.03, width=160, height=120, reason="seg", segment_id="seg_2"),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        ),
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=194, timestamp_sec=6.57, width=160, height=120, reason="seg", segment_id="seg_2"),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        ),
    ]
    # Context summary scoping filters out 0.00s..4.53s relation for chunk [6.03s..6.57s]
    ctx = "- Relation Person ABOVE Laptop: 0.00s..4.53s (obs=3)\n- Relation Person NEAR Laptop: 5.80s..6.57s (obs=2)"
    scoped = _filter_context_summary_for_frames(ctx, frames)
    assert "0.00s..4.53s" not in (scoped or "")
    assert "5.80s..6.57s" in (scoped or "")

    # Out-of-chunk cross_frame_observation interval (0.00..4.53 on 6.03..6.57 chunk) must fail semantic validation
    bad_ts_payload = {
        "initial_visible_state": "Laptop visible.",
        "important_interactions": "Person near Laptop.",
        "movement_summary": "Static.",
        "pickup_or_placement_assessment": "Not observed.",
        "last_visible_state": "Laptop visible.",
        "uncertain_periods": "None.",
        "frame_observations": [{"raw_frame_idx": 179, "timestamp_sec": 6.03, "visible_objects": ["Laptop"], "visual_observations": "Ok.", "uncertainties": []}],
        "cross_frame_observations": [
            {
                "observation_type": "Relation",
                "first_seen_sec": 0.0,
                "last_seen_sec": 4.53,
                "observed_frame_indices": [179, 194],
                "observed_timestamps_sec": [6.03, 6.57],
                "description": "Out of chunk bounds.",
                "uncertainty": "observed",
            }
        ],
    }
    res_bad, diag_bad = _parse_vlm_json_with_diagnostics(json.dumps(bad_ts_payload), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_bad.is_valid_structured is False
    assert diag_bad["failure_stage"] == "semantic_validation_failure"
    print("[PASS] test_06_timestamp_integrity_and_chunk_scoping")


def test_07_final_state_integrity_incomplete_coverage() -> None:
    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=1024, duration_sec=17.16, fps=29.83, width=1080, height=1920, frame_count=512)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.53, observation_count=10, peak_confidence=0.9,
        timestamps_sec=[0.0, 5.53], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=35,
        total_target_detections=10, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53,
        tracks=[t_trk],
    )
    frames = [
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=283, timestamp_sec=9.53, width=1080, height=1920, reason="seg", segment_id="seg_1"),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        )
    ]
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=9.53, frames=[f.meta for f in frames])]
    vlm_payload = {
        "initial_visible_state": "Laptop is on the table.",
        "important_interactions": "Person interacts with Laptop.",
        "movement_summary": "Laptop stays on table.",
        "pickup_or_placement_assessment": "Not observed in these frames.",
        "last_visible_state": "Laptop remains on the table.",
        "uncertain_periods": "Interval after 9.53s not covered.",
        "frame_observations": [{"raw_frame_idx": 283, "timestamp_sec": 9.53, "visible_objects": ["Laptop"], "visual_observations": "On table.", "uncertainties": []}],
        "cross_frame_observations": [],
    }
    res, _ = _parse_vlm_json_with_diagnostics(json.dumps(vlm_payload), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    rec = EvidenceReconciler().reconcile(p1, [], segs, res)
    assert rec.final_video_state == "UNKNOWN"
    assert "INCOMPLETE_TEMPORAL_COVERAGE" in rec.final_state_reason

    desc, _ = DescriptionGenerator().generate(p1, [], res, language="en", reconciliation=rec)
    assert "final video state remains unknown" in desc.lower()
    print("[PASS] test_07_final_state_integrity_incomplete_coverage")


def run_all() -> None:
    tests = [
        test_01_full_timeline_coverage_sample2,
        test_02_pickup_and_carry_state,
        test_03_interaction_without_pickup_synthetic,
        test_04_tracking_loss_vs_object_visibility,
        test_05_disappearance_and_reappearance,
        test_06_timestamp_integrity_and_chunk_scoping,
        test_07_final_state_integrity_incomplete_coverage,
    ]
    for fn in tests:
        fn()
    print(f"\nAll {len(tests)}/7 Timeline, Visibility, Timestamp & Final-State tests passed.")


if __name__ == "__main__":
    run_all()
