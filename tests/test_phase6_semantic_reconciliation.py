"""Tests A-H: Post-run semantic consistency, claim audit, omitted endpoint frames, and sample2.mp4 regression."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.schemas.result import TrackTrajectory, Phase1TrackingResult, VideoMetadata
import numpy as np
from app.schemas.understanding import (
    FrameLevelObservation,
    SelectedClipSegment,
    SelectedFrameMeta,
    TemporalEvent,
    VLMAnalysisResult,
)
from app.services.clip_selector import ClipSelector, SelectedFramePayload
from app.services.description_generator import DescriptionGenerator
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.vlm_service import QwenVLMService, _build_vlm_prompt


def _make_phase1(duration: float = 17.1635, last_seen: float = 4.6) -> Phase1TrackingResult:
    return Phase1TrackingResult(
        job_id="job_sem",
        target_class="Laptop",
        target_class_id=8,
        detector_backend="mock_detector",
        tracker_backend="fallback_iou",
        is_mock_inference=True,
        video_metadata=VideoMetadata(
            filename="sample2.mp4",
            file_size_bytes=1024,
            fps=29.8307,
            frame_count=512,
            width=1080,
            height=1920,
            duration_sec=duration,
        ),
        sampling_fps=2.0,
        sampled_frame_count=35,
        total_target_detections=30,
        unique_track_count=1,
        first_seen_sec=0.0,
        last_seen_sec=last_seen,
        tracks=[
            TrackTrajectory(
                object_uid="obj_laptop_1",
                track_id=1,
                class_id=8,
                class_name="Laptop",
                first_seen_sec=0.0,
                last_seen_sec=last_seen,
                observation_count=30,
                peak_confidence=0.9,
                timestamps_sec=[0.0, last_seen],
                bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2,
                final_status="lost",
            )
        ],
        context_tracks=[
            TrackTrajectory(
                object_uid="obj_person_1",
                track_id=2,
                class_id=0,
                class_name="Person",
                first_seen_sec=0.0,
                last_seen_sec=17.13,
                observation_count=80,
                peak_confidence=0.95,
                timestamps_sec=[0.0, 17.13],
                bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 2,
                final_status="active",
            )
        ],
        unique_context_track_count=1,
    )


def _make_events() -> list[TemporalEvent]:
    return [
        TemporalEvent(
            event_id="evt_first",
            event_type="FIRST_APPEARANCE",
            timestamp_sec=0.0,
            track_id=1,
            object_uid="obj_laptop_1",
            confidence=0.9,
            uncertainty="observed",
            description="Laptop first detected at 0.00s.",
        ),
        TemporalEvent(
            event_id="evt_inter",
            event_type="POSSIBLE_INTERACTION",
            timestamp_sec=11.53,
            track_id=1,
            object_uid="obj_laptop_1",
            subject_uid="obj_person_1",
            confidence=0.75,
            uncertainty="uncertain",
            description="Person near Laptop at 11.53s.",
        ),
        TemporalEvent(
            event_id="evt_dis",
            event_type="DISAPPEARANCE",
            timestamp_sec=13.53,
            track_id=1,
            object_uid="obj_laptop_1",
            confidence=0.65,
            uncertainty="uncertain",
            description="Track lost before 13.53s.",
            metadata={"track_expired_sec": 13.53},
        ),
    ]


def test_a_contradictory_left_behind_vs_carried():
    p1 = _make_phase1()
    events = _make_events()
    segs = [
        SelectedClipSegment(
            segment_id="seg_late",
            start_sec=11.53,
            end_sec=17.13,
            reason="late",
            frames=[
                SelectedFrameMeta(segment_id='seg', frame_idx=343, timestamp_sec=11.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=403, timestamp_sec=13.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=433, timestamp_sec=14.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=511, timestamp_sec=17.13, width=1080, height=1920, reason='event'),
            ],
        )
    ]
    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=4,
        total_chunks=4,
        initial_visible_state="Laptop is resting on the desk at 0.00s.",
        important_interactions="Person picks up the Laptop and carries it away.",
        movement_summary="Person walks away carrying the Laptop.",
        pickup_or_placement_assessment="Person picked up and carried the Laptop.",
        last_visible_state="The person exits through the open door, leaving the laptop behind.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        segment_timestamps=[
            {"frame_idx": 343, "timestamp_sec": 11.53},
            {"frame_idx": 403, "timestamp_sec": 13.53},
            {"frame_idx": 433, "timestamp_sec": 14.53},
            {"frame_idx": 511, "timestamp_sec": 17.13},
        ],
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=343, timestamp_sec=11.53, visible_objects=["Person", "Laptop"], visual_observations="Person holding the laptop."),
            FrameLevelObservation(raw_frame_idx=403, timestamp_sec=13.53, visible_objects=["Person", "Laptop"], visual_observations="Person walking while carrying the laptop."),
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying the laptop toward the door."),
            FrameLevelObservation(raw_frame_idx=511, timestamp_sec=17.13, visible_objects=["Person"], visual_observations="Person exiting through doorway."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, segs, vlm)
    assert rep.final_video_state == "CARRIED", rep.final_video_state
    assert any(c.conflict_type == "semantic_contradiction_carried_vs_left_behind" for c in rep.conflicts)
    assert any(c.claim_type == "CARRIED" and c.status == "accepted" for c in rep.claim_audit)
    assert any(c.claim_type == "LEFT_BEHIND" and c.status == "rejected" for c in rep.claim_audit)

    para, _ = DescriptionGenerator().generate(p1, events, vlm, "en", rep)
    assert "leaving the laptop behind" not in para.lower(), para
    assert "carried" in para.lower(), para
    print("PASS Test A: Contradictory LEFT_BEHIND rejected, CARRIED preserved")


def test_b_omitted_endpoint_frame_511():
    p1 = _make_phase1()
    events = _make_events()
    segs = [
        SelectedClipSegment(
            segment_id="seg_late",
            start_sec=11.53,
            end_sec=17.13,
            reason="late",
            frames=[
                SelectedFrameMeta(segment_id='seg', frame_idx=343, timestamp_sec=11.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=403, timestamp_sec=13.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=433, timestamp_sec=14.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=511, timestamp_sec=17.13, width=1080, height=1920, reason='event'),
            ],
        )
    ]
    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=4,
        total_chunks=4,
        initial_visible_state="Laptop on desk.",
        important_interactions="Person carrying Laptop.",
        movement_summary="Person walks toward exit carrying Laptop.",
        pickup_or_placement_assessment="Person picked up Laptop.",
        last_visible_state="The person exits, leaving the laptop behind.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        segment_timestamps=[
            {"frame_idx": 343, "timestamp_sec": 11.53},
            {"frame_idx": 403, "timestamp_sec": 13.53},
            {"frame_idx": 433, "timestamp_sec": 14.53},
            {"frame_idx": 511, "timestamp_sec": 17.13},
        ],
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=343, timestamp_sec=11.53, visible_objects=["Person", "Laptop"], visual_observations="Person holding laptop."),
            FrameLevelObservation(raw_frame_idx=403, timestamp_sec=13.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, segs, vlm)
    assert rep.omitted_endpoint_frames == [511], rep.omitted_endpoint_frames
    assert any("511" in note and "uncertain" in note.lower() for note in rep.tracking_vs_visibility_notes)

    para, _ = DescriptionGenerator().generate(p1, events, vlm, "en", rep)
    assert "17.13s" in para and "uncertain" in para.lower(), para
    assert "leaving the laptop behind" not in para.lower(), para
    print("PASS Test B: Omitted endpoint frame 511 tracked & uncertainty preserved")


def test_c_intermediate_chunk_omission():
    p1 = _make_phase1()
    events = _make_events()
    segs = [
        SelectedClipSegment(
            segment_id="seg_all",
            start_sec=0.0,
            end_sec=14.53,
            reason="full",
            frames=[
                SelectedFrameMeta(segment_id='seg', frame_idx=0, timestamp_sec=0.0, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=223, timestamp_sec=7.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=433, timestamp_sec=14.53, width=1080, height=1920, reason='event'),
            ],
        )
    ]
    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=3,
        total_chunks=3,
        initial_visible_state="Laptop on desk.",
        important_interactions="Person carrying Laptop.",
        movement_summary="Person carries Laptop.",
        pickup_or_placement_assessment="Person picked up Laptop.",
        last_visible_state="Person carrying Laptop.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=0, timestamp_sec=0.0, visible_objects=["Person", "Laptop"], visual_observations="Laptop on desk."),
            FrameLevelObservation(raw_frame_idx=223, timestamp_sec=7.53, visible_objects=["Person", "Desk"], visual_observations="Person standing near desk."),
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, segs, vlm)
    assert any("Intermediate omission" in note and "7.53s" in note for note in rep.tracking_vs_visibility_notes)
    print("PASS Test C: Intermediate omission noted without inventing removal")


def test_d_sequential_vs_overlapping_states():
    p1 = _make_phase1()
    events = _make_events()
    segs = [
        SelectedClipSegment(
            segment_id="seg",
            start_sec=0.0,
            end_sec=13.53,
            reason="seq",
            frames=[
                SelectedFrameMeta(segment_id='seg', frame_idx=0, timestamp_sec=0.0, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=403, timestamp_sec=13.53, width=1080, height=1920, reason='event'),
            ],
        )
    ]
    vlm_seq = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=2,
        total_chunks=2,
        initial_visible_state="Laptop on desk.",
        important_interactions="Person picks up Laptop.",
        movement_summary="Person stationary then walking.",
        pickup_or_placement_assessment="Person picked up Laptop.",
        last_visible_state="Person walking carrying Laptop.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=0, timestamp_sec=0.0, visible_objects=["Person", "Laptop"], visual_observations="Person standing; laptop on the desk."),
            FrameLevelObservation(raw_frame_idx=403, timestamp_sec=13.53, visible_objects=["Person", "Laptop"], visual_observations="Person walking while carrying laptop."),
        ],
    )
    rep_seq = EvidenceReconciler().reconcile(p1, events, segs, vlm_seq)
    assert any(c.claim_type == "STATIONARY_THEN_WALKING" and c.status == "accepted" for c in rep_seq.claim_audit)
    assert any(c.claim_type == "ON_SURFACE" and c.status == "accepted" for c in rep_seq.claim_audit)
    assert not any(c.conflict_type == "semantic_contradiction_surface_vs_carried" for c in rep_seq.conflicts)
    assert "ON_SURFACE" in rep_seq.object_state_sequence and "CARRIED" in rep_seq.object_state_sequence
    print("PASS Test D: Sequential ON_SURFACE -> CARRIED and STATIONARY -> WALKING accepted cleanly")


def test_e_picked_up_vs_not_picked_up():
    p1 = _make_phase1()
    events = _make_events()
    segs = [
        SelectedClipSegment(
            segment_id="seg",
            start_sec=11.53,
            end_sec=14.53,
            reason="late",
            frames=[
                SelectedFrameMeta(segment_id='seg', frame_idx=343, timestamp_sec=11.53, width=1080, height=1920, reason='event'),
                SelectedFrameMeta(segment_id='seg', frame_idx=433, timestamp_sec=14.53, width=1080, height=1920, reason='event'),
            ],
        )
    ]
    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=2,
        total_chunks=2,
        initial_visible_state="Laptop on desk.",
        important_interactions="Person carrying Laptop.",
        movement_summary="Person walks carrying Laptop.",
        pickup_or_placement_assessment="The laptop was not picked up.",
        last_visible_state="Person exits.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=343, timestamp_sec=11.53, visible_objects=["Person", "Laptop"], visual_observations="Person holding laptop."),
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, segs, vlm)
    assert any(c.conflict_type == "semantic_contradiction_pickup_vs_not_picked_up" for c in rep.conflicts)
    assert any(c.claim_type == "NOT_PICKED_UP" and c.status == "rejected" for c in rep.claim_audit)
    print("PASS Test E: PICKED_UP vs NOT_PICKED_UP contradiction caught and rejected")


def test_f_vlm_prompt_and_retry_counters():
    svc = QwenVLMService(BasiraConfig())
    dummy_img = np.zeros((8, 8, 3), dtype=np.uint8)
    prompt = _build_vlm_prompt(
        "Laptop",
        [],
        [
            SelectedFramePayload(meta=SelectedFrameMeta(segment_id="seg", frame_idx=343, timestamp_sec=11.53, width=1080, height=1920, reason="event"), frame_bgr=dummy_img),
            SelectedFramePayload(meta=SelectedFrameMeta(segment_id="seg", frame_idx=511, timestamp_sec=17.13, width=1080, height=1920, reason="event"), frame_bgr=dummy_img),
        ],
        "Person and Laptop tracked",
    )
    assert "NEVER make contradictory claims between your own JSON fields" in prompt
    assert "EVERY raw_frame_idx in this chunk" in prompt
    assert "oom_retry_count" in svc.last_run_stats
    assert "validation_retry_count" in svc.last_run_stats
    assert "total_retry_count" in svc.last_run_stats
    print("PASS Test F: QwenVLMService prompt rules and retry counters verified")


def test_g_description_dedup():
    p1 = _make_phase1()
    events = _make_events()
    dup_stmt = "Person carries the Laptop toward the exit"
    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=2,
        total_chunks=2,
        initial_visible_state="Laptop on desk.",
        important_interactions=dup_stmt,
        movement_summary=dup_stmt,
        pickup_or_placement_assessment="Person picked up the Laptop.",
        last_visible_state="Person carrying Laptop.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        segment_timestamps=[{"frame_idx": 433, "timestamp_sec": 14.53}],
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, [], vlm)
    para, _ = DescriptionGenerator().generate(p1, events, vlm, "en", rep)
    assert para.lower().count(dup_stmt.lower()) == 1, para
    print("PASS Test G: Duplicate sentences deduplicated")


def test_h_real_sample2_regression():
    sample2 = "/working_dir/c_e31f2fe3ebd6a1a3/user_uploaded_files/ttl=63d/user_uploaded/sample2.mp4"
    if not os.path.exists(sample2):
        print("SKIP Test H: sample2.mp4 not present")
        return

    p1 = _make_phase1(duration=17.1635, last_seen=4.6)
    events = _make_events()
    selector = ClipSelector(Phase2Config())
    planned = selector.plan_segments(events, p1.video_metadata)
    segments, _payloads = selector.extract_frames_for_segments(Path(sample2), planned, p1.video_metadata)
    all_frames = [f for s in segments for f in s.frames]
    assert all_frames, "ClipSelector returned no frames"
    cov = (all_frames[-1].timestamp_sec - all_frames[0].timestamp_sec) / 17.1635
    assert cov >= 0.99, f"Expected >=0.99 coverage, got {cov:.4f}"
    last_fidx = all_frames[-1].frame_idx
    assert last_fidx >= 510, f"Expected tail frame >= 510, got {last_fidx}"

    vlm = VLMAnalysisResult(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        target_class="Laptop",
        uncertain_periods="None.",
        is_mock_vlm=False,
        is_valid_structured=True,
        valid_chunk_count=4,
        total_chunks=4,
        initial_visible_state="The Laptop is on the desk with a person nearby.",
        important_interactions="Person picks up the Laptop and walks away carrying it.",
        movement_summary="Person walks toward the door carrying the Laptop.",
        pickup_or_placement_assessment="Person picked up and carried the Laptop.",
        last_visible_state="The person exits through the open door, leaving the laptop behind.",
        final_video_state="CARRIED",
        final_state_reason="CONFIRMED_BY_LATE_FRAMES",
        segment_timestamps=[{"frame_idx": f.frame_idx, "timestamp_sec": f.timestamp_sec} for f in all_frames],
        frame_observations=[
            FrameLevelObservation(raw_frame_idx=343, timestamp_sec=11.53, visible_objects=["Person", "Laptop"], visual_observations="Person holding laptop."),
            FrameLevelObservation(raw_frame_idx=403, timestamp_sec=13.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop."),
            FrameLevelObservation(raw_frame_idx=433, timestamp_sec=14.53, visible_objects=["Person", "Laptop"], visual_observations="Person carrying laptop toward doorway."),
        ],
    )
    rep = EvidenceReconciler().reconcile(p1, events, segments, vlm)
    assert rep.final_video_state == "CARRIED"
    assert last_fidx in rep.omitted_endpoint_frames
    assert rep.timeline_coverage_ratio >= 0.99
    para, _ = DescriptionGenerator().generate(p1, events, vlm, "en", rep)
    assert "leaving the laptop behind" not in para.lower()
    assert "carried" in para.lower()
    print(f"PASS Test H: Real sample2.mp4 regression (coverage={rep.timeline_coverage_ratio:.4f})")


if __name__ == "__main__":
    test_a_contradictory_left_behind_vs_carried()
    test_b_omitted_endpoint_frame_511()
    test_c_intermediate_chunk_omission()
    test_d_sequential_vs_overlapping_states()
    test_e_picked_up_vs_not_picked_up()
    test_f_vlm_prompt_and_retry_counters()
    test_g_description_dedup()
    test_h_real_sample2_regression()
    print("ALL TESTS A-H PASSED")
