"""Phase 5 Qwen Visual Reasoning, Evidence Reconciliation & Description Verification Suite.

Tests (using mocked Qwen JSON responses & synthetic frames; real Qwen2.5-VL GPU inference
is not executed in this sandbox):
A. Original Image Payloads: BGR->RGB conversion, zero source mutation, ordering, metadata, deduplication.
B. Structured Output Validation: valid JSON, extra text around JSON, malformed/empty, missing/wrong types,
   negative timestamps, unprovided raw_frame_idx references.
C. Prompt & Message Metadata: raw_idx, timestamp, segment, event_ids, context_summary.
D. Evidence Reconciliation: agreement, validation failure, VLM-without-detection, Phase 3 event contradicted,
   unprovided frame reference, UID preservation.
E. Final Description Generation: integrates Qwen fields, preserves conflicts/uncertainty, empty/partial fallback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.schemas.result import Phase1TrackingResult, TrackTrajectory
from app.schemas.understanding import (
    SelectedClipSegment,
    SelectedFrameMeta,
    TemporalEvent,
    VLMAnalysisResult,
)
from app.schemas.video import VideoMetadata
from app.services.clip_selector import SelectedFramePayload
from app.services.description_generator import DescriptionGenerator
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.vlm_service import (
    _build_qwen_messages,
    _parse_vlm_json,
    prepare_image_payloads,
)


def _sample_frames() -> list[SelectedFramePayload]:
    # Frame 1: pure BGR (B=10, G=50, R=200) -> RGB must be (200, 50, 10)
    bgr1 = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr1[:, :] = (10, 50, 200)
    # Frame 2: pure BGR (B=220, G=30, R=40) -> RGB must be (40, 30, 220)
    bgr2 = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr2[:, :] = (220, 30, 40)

    return [
        SelectedFramePayload(
            meta=SelectedFrameMeta(
                frame_idx=5, timestamp_sec=0.5, width=320, height=240,
                reason="seg", segment_id="seg_1", event_ids=["evt_a"], selection_role="onset",
            ),
            frame_bgr=bgr1,
        ),
        SelectedFramePayload(
            meta=SelectedFrameMeta(
                frame_idx=25, timestamp_sec=2.5, width=320, height=240,
                reason="seg", segment_id="seg_2", event_ids=["evt_b"], selection_role="transition_interval",
            ),
            frame_bgr=bgr2,
        ),
    ]


def test_original_image_payload_bgr_to_rgb_and_integrity() -> None:
    frames = _sample_frames()
    orig1_copy = frames[0].frame_bgr.copy()

    # Duplicate frame_idx=5 from another segment/event appended to verify association preservation
    dup_meta = SelectedFrameMeta(
        frame_idx=5, timestamp_sec=0.5, width=320, height=240,
        reason="seg", segment_id="seg_3", event_ids=["evt_c"], selection_role="transition_interval",
    )
    dup = SelectedFramePayload(meta=dup_meta, frame_bgr=frames[0].frame_bgr)
    pils, meta_list = prepare_image_payloads([frames[0], frames[1], dup], max_side=160)

    assert len(pils) == 2 and len(meta_list) == 2
    # Source BGR array must not be mutated
    assert np.array_equal(frames[0].frame_bgr, orig1_copy)

    # Verify BGR -> RGB channel order
    rgb1 = np.array(pils[0])
    rgb2 = np.array(pils[1])
    assert tuple(rgb1[0, 0]) == (200, 50, 10)
    assert tuple(rgb2[0, 0]) == (40, 30, 220)

    # Verify preserved original dimensions, indices, timestamps, segment & event IDs
    assert meta_list[0]["raw_frame_idx"] == 5 and meta_list[0]["timestamp_sec"] == 0.5
    assert meta_list[0]["orig_width"] == 320 and meta_list[0]["orig_height"] == 240
    assert meta_list[0]["vlm_width"] == 160 and meta_list[0]["vlm_height"] == 120
    assert meta_list[0]["segment_id"] == "seg_1"
    assert meta_list[0]["segment_ids"] == ["seg_1", "seg_3"]
    assert meta_list[0]["event_ids"] == ["evt_a", "evt_c"]
    assert meta_list[1]["raw_frame_idx"] == 25 and meta_list[1]["timestamp_sec"] == 2.5

    # Empty frames handled safely
    empty_pils, empty_meta = prepare_image_payloads([])
    assert empty_pils == [] and empty_meta == []


def test_structured_vlm_output_validation() -> None:
    frames = _sample_frames()
    valid_payload = {
        "initial_visible_state": "The Laptop is open on the desk.",
        "important_interactions": "A person approaches, closes the Laptop, and lifts it at 2.50s.",
        "movement_summary": "The Laptop moves from the desk into the person's arms.",
        "pickup_or_placement_assessment": "The person picked up and carried the Laptop across the room.",
        "last_visible_state": "The desk is empty after the person exits.",
        "uncertain_periods": "Exact hand contact between 0.50s and 2.50s is partially occluded.",
        "frame_observations": [
            {"raw_frame_idx": 5, "timestamp_sec": 0.5, "visible_objects": ["Laptop"], "visual_observations": "Open on desk."},
            {"raw_frame_idx": 25, "timestamp_sec": 2.5, "visible_objects": ["Person", "Laptop"], "visual_observations": "Held by person."},
        ],
        "cross_frame_observations": [
            {
                "observation_type": "pickup_and_carry",
                "first_seen_sec": 0.5,
                "last_seen_sec": 2.5,
                "observed_frame_indices": [5, 25],
                "observed_timestamps_sec": [0.5, 2.5],
                "description": "Laptop transitioned from desk to person's hands.",
                "uncertainty": "strongly_supported",
            }
        ],
    }

    # 1. Valid JSON with extra surrounding text
    wrapped = "Here is the analysis:\n```json\n" + json.dumps(valid_payload) + "\n```\nDone."
    res_ok = _parse_vlm_json(wrapped, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_ok.is_valid_structured is True
    assert res_ok.validation_errors == []
    assert len(res_ok.frame_observations) == 2
    assert len(res_ok.cross_frame_observations) == 1

    # 2. Malformed JSON & empty output
    res_bad = _parse_vlm_json("{not: valid json}", "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_bad.is_valid_structured is False
    assert any("Malformed JSON" in e for e in res_bad.validation_errors)

    res_empty = _parse_vlm_json("", "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_empty.is_valid_structured is False
    assert "Empty VLM response." in res_empty.validation_errors

    # 3. Missing required field, wrong type, negative timestamp, unprovided frame index
    bad_payload = {
        "initial_visible_state": 12345,  # wrong type
        "frame_observations": [
            {"raw_frame_idx": 999, "timestamp_sec": 1.0},  # unprovided frame
            {"raw_frame_idx": 5, "timestamp_sec": -0.5},   # negative timestamp
        ],
    }
    res_fields = _parse_vlm_json(json.dumps(bad_payload), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_fields.is_valid_structured is False
    assert any("Missing required field" in e for e in res_fields.validation_errors)
    assert any("Invalid type" in e for e in res_fields.validation_errors)
    assert any("Unprovided raw_frame_idx 999" in e for e in res_fields.validation_errors)
    assert any("negative timestamp" in e.lower() for e in res_fields.validation_errors)


def test_qwen_messages_metadata_and_context_summary() -> None:
    frames = _sample_frames()
    pils, _ = prepare_image_payloads(frames, max_side=320)
    msgs = _build_qwen_messages(
        "Laptop",
        [TemporalEvent(event_id="evt_a", event_type="POSSIBLE_INTERACTION", timestamp_sec=0.5, confidence=0.6, uncertainty="uncertain")],
        frames,
        pils,
        context_summary="- Context Person (j:ctx:1): 0.00s..3.00s",
    )
    content = msgs[0]["content"]
    assert "raw_idx=5" in content[0]["text"] and "seg=seg_1" in content[0]["text"] and "evt_a" in content[0]["text"]
    assert "Context Person (j:ctx:1)" in content[-1]["text"]


def test_evidence_reconciliation_and_description_integration() -> None:
    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=2048, duration_sec=17.16, fps=10.0, width=320, height=240, frame_count=171)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.53, observation_count=13, peak_confidence=0.92,
        timestamps_sec=[0.0, 5.53], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p_trk = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=2.0, last_seen_sec=15.0, observation_count=10, peak_confidence=0.9,
        timestamps_sec=[2.0, 15.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 2, final_status="active",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=35,
        total_target_detections=13, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53,
        tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1,
    )
    events = [
        TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.0, track_id=1, object_uid="j:t:1", confidence=0.92, uncertainty="observed"),
        TemporalEvent(event_id="e2", event_type="POSSIBLE_INTERACTION", timestamp_sec=5.0, track_id=1, object_uid="j:t:1", subject_uid="j:ctx:1", confidence=0.58, uncertainty="uncertain"),
        TemporalEvent(event_id="e3", event_type="POSSIBLE_INTERACTION_LOSS", timestamp_sec=5.53, track_id=1, object_uid="j:t:1", subject_uid="j:ctx:1", confidence=0.53, uncertainty="uncertain"),
        TemporalEvent(event_id="e4", event_type="POSSIBLE_DISAPPEARANCE", timestamp_sec=5.53, track_id=1, object_uid="j:t:1", confidence=0.68, uncertainty="uncertain"),
    ]
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=15.0, frames=[f.meta for f in _sample_frames()])]

    # Case 1: Real valid VLM confirming pickup -> description integrates all VLM fields
    vlm_ok = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        is_mock_vlm=False,
        target_class="Laptop",
        initial_visible_state="The Laptop is open on the wooden desk",
        important_interactions="A person approaches the desk, closes the Laptop lid, and handles it",
        movement_summary="The person lifts the closed Laptop and carries it toward the doorway",
        pickup_or_placement_assessment="The person picked up and carried the Laptop out of the room",
        last_visible_state="The desk remains empty after the person exits",
        uncertain_periods="None noted.",
        segment_timestamps=[{"timestamp_sec": 0.5}, {"timestamp_sec": 2.5}],
        is_valid_structured=True,
    )
    rec = EvidenceReconciler().reconcile(p1, events, segs, vlm_ok)
    assert rec.target_uid == "j:t:1" and rec.context_uids == ["j:ctx:1"]
    assert "e2" in rec.supported_event_ids and "e4" in rec.uncertain_event_ids
    assert rec.conflicts == []

    desc, claims = DescriptionGenerator().generate(p1, events, vlm_ok, language="en", reconciliation=rec)
    assert "closes the Laptop lid" in desc
    assert "picked up and carried the Laptop" in desc
    assert "desk remains empty" in desc
    assert "cannot be inferred from disappearance alone" not in desc

    # Case 2: Conflict — VLM denies interaction while Phase 3 had POSSIBLE_INTERACTION
    vlm_conflict = vlm_ok.copy(update={
        "important_interactions": "No interaction occurred; the Laptop remained untouched.",
        "pickup_or_placement_assessment": "Not picked up.",
    })
    rec_c = EvidenceReconciler().reconcile(p1, events, segs, vlm_conflict)
    assert any(c.conflict_type == "event_contradicted_by_vlm" for c in rec_c.conflicts)
    assert rec_c.overall_certainty == "uncertain"
    desc_c, _ = DescriptionGenerator().generate(p1, events, vlm_conflict, language="en", reconciliation=rec_c)
    assert "unresolved uncertainty" in desc_c.lower()

    # Case 3: Conflict — VLM claims visible when YOLO had 0 detections
    p1_zero = p1.copy(update={"total_target_detections": 0, "tracks": []})
    rec_z = EvidenceReconciler().reconcile(p1_zero, [], segs, vlm_ok)
    assert any(c.conflict_type == "vlm_without_detection_support" for c in rec_z.conflicts)




def test_nested_structured_validation_errors() -> None:
    frames = _sample_frames()
    bad_nested = {
        "initial_visible_state": "ok",
        "important_interactions": "ok",
        "movement_summary": "ok",
        "pickup_or_placement_assessment": "ok",
        "last_visible_state": "ok",
        "uncertain_periods": "ok",
        "frame_observations": [
            {"raw_frame_idx": 5, "timestamp_sec": 0.5, "visible_objects": "not_a_list"},
            {"raw_frame_idx": 5, "timestamp_sec": float("nan")},
        ],
        "cross_frame_observations": [
            {
                "observation_type": "x",
                "first_seen_sec": 2.0,
                "last_seen_sec": 1.0,  # reversed
                "observed_frame_indices": [5],
                "observed_timestamps_sec": [0.5],
                "uncertainty": "possible",
            },
            {
                "observation_type": "y",
                "first_seen_sec": 0.5,
                "last_seen_sec": 2.5,
                "observed_frame_indices": [5, 25],
                "observed_timestamps_sec": [0.5, -1.0],
                "uncertainty": "invalid_level",
            },
        ],
    }
    res = _parse_vlm_json(json.dumps(bad_nested, allow_nan=True), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert len(res.validation_errors) >= 3


def test_reconciliation_insufficient_vs_contradiction_and_description_policy() -> None:
    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=2048, duration_sec=12.0, fps=10.0, width=320, height=240, frame_count=120)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.5, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 5.5], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p_trk = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=2.0, last_seen_sec=10.0, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[2.0, 10.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 2, final_status="active",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=24,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.5,
        tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1,
    )
    events = [
        TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.0, track_id=1, object_uid="j:t:1", confidence=0.9, uncertainty="observed"),
        TemporalEvent(event_id="e2", event_type="POSSIBLE_INTERACTION", timestamp_sec=5.0, track_id=1, object_uid="j:t:1", subject_uid="j:ctx:1", confidence=0.58, uncertainty="uncertain"),
        TemporalEvent(event_id="e4", event_type="POSSIBLE_DISAPPEARANCE", timestamp_sec=5.5, track_id=1, object_uid="j:t:1", confidence=0.65, uncertainty="uncertain"),
    ]
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=10.0, frames=[f.meta for f in _sample_frames()])]

    # Insufficient / not visually confirmed -> NOT a contradiction; event stays uncertain
    vlm_insuff = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        is_mock_vlm=False,
        target_class="Laptop",
        initial_visible_state="The Laptop is on the desk",
        important_interactions="Insufficient visual evidence; whether the person used or touched the Laptop cannot be confirmed.",
        movement_summary="No clear movement observed.",
        pickup_or_placement_assessment="Pickup cannot be confirmed from the selected frames.",
        last_visible_state="The Laptop is not visible in the final frame.",
        uncertain_periods="5.50s..12.00s",
        segment_timestamps=[{"timestamp_sec": 0.5}, {"timestamp_sec": 2.5}],
        is_valid_structured=True,
    )
    rec_insuff = EvidenceReconciler().reconcile(p1, events, segs, vlm_insuff)
    assert not any(c.conflict_type == "event_contradicted_by_vlm" for c in rec_insuff.conflicts)
    assert "e2" in rec_insuff.uncertain_event_ids
    assert rec_insuff.target_uid == "j:t:1"

    desc, _ = DescriptionGenerator().generate(p1, events, vlm_insuff, language="en", reconciliation=rec_insuff)
    assert "cannot be confirmed" in desc.lower()
    assert "person uses laptop" not in desc.lower()
    assert "person picked up laptop" not in desc.lower()


def run_all() -> None:
    tests = [
        test_original_image_payload_bgr_to_rgb_and_integrity,
        test_structured_vlm_output_validation,
        test_qwen_messages_metadata_and_context_summary,
        test_evidence_reconciliation_and_description_integration,
        test_nested_structured_validation_errors,
        test_reconciliation_insufficient_vs_contradiction_and_description_policy,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 5 VLM, reconciliation & description tests passed (mocked Qwen).")


if __name__ == "__main__":
    run_all()
