"""Phase 3 Temporal Event Improvements Verification Suite.

Tests:
A. Interaction Events: sustained overlap/progression -> POSSIBLE_INTERACTION, NEAR alone -> no event,
   irregular timestamps, deduplication, distinct identities of same class.
B. Disappearance Events: short 1-frame gap -> no POSSIBLE_DISAPPEARANCE, elapsed-time gap -> POSSIBLE_DISAPPEARANCE
   with transition interval & uncertainty, no fabricated boxes.
C. Reappearance: confirmed tracker recovery vs heuristic_unverified ambiguity.
D. Possible Interaction-Loss Events: geometric separation, target unobserved/lost, temporary gap (no false loss),
   deduplication & reference to original interaction_event_id.
E. Uncertainty & Evidence-Based Confidence.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.vlm_config import Phase2Config
from app.schemas.result import (
    Phase1TrackingResult,
    SpatialRelationshipObservation,
    TemporalRelationshipSummary,
    TrackTrajectory,
)
from app.schemas.video import VideoMetadata
from app.services.event_extractor import (
    TemporalEventExtractor,
    _compute_disappearance_confidence,
    _compute_interaction_confidence,
)


def _base_meta(duration_sec: float = 15.0) -> VideoMetadata:
    return VideoMetadata(
        filename="test.mp4",
        file_size_bytes=1024,
        duration_sec=duration_sec,
        fps=10.0,
        width=640,
        height=480,
        frame_count=int(duration_sec * 10),
    )


def _rel_obs(
    ts: float,
    fidx: int,
    rtype: str,
    t_uid: str = "j:t:1",
    c_uid: str = "j:ctx:1",
    c_tid: int = 1,
    c_name: str = "Person",
    edge_dist: float = 0.0,
    iou: float = 0.25,
) -> SpatialRelationshipObservation:
    return SpatialRelationshipObservation(
        sampled_frame_idx=fidx,
        raw_frame_idx=fidx * 5,
        timestamp_sec=ts,
        subject_uid=t_uid,
        subject_track_id=1,
        subject_class_name="Laptop",
        subject_role="target",
        relation_type=rtype,
        object_uid=c_uid,
        object_track_id=c_tid,
        object_class_name=c_name,
        object_role="context",
        iou=iou,
        edge_distance_norm=edge_dist,
        center_distance_norm=edge_dist + 0.05,
    )


def test_interaction_near_alone_vs_sustained_overlap_and_dedup() -> None:
    cfg = Phase2Config(interaction_min_observations=2)
    ext = TemporalEventExtractor(cfg)

    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 4.0, 6.0],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4,
        final_status="active",
    )
    p1_trk = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=4, peak_confidence=0.88,
        timestamps_sec=[0.0, 2.0, 4.0, 6.0],
        bbox_norm_history=[[0.3, 0.3, 0.55, 0.8]] * 4,
        final_status="active",
    )
    p2_trk = TrackTrajectory(
        track_id=2, object_uid="j:ctx:2", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=3, peak_confidence=0.85,
        timestamps_sec=[0.0, 2.0, 6.0],
        bbox_norm_history=[[0.1, 0.3, 0.25, 0.8]] * 3,
        final_status="active",
    )

    # Person 1 has OVERLAPPING across 3 irregular timestamps; Person 2 is NEAR only
    spat = [
        _rel_obs(0.0, 0, "LEFT_OF", c_uid="j:ctx:1", c_tid=1, iou=0.0, edge_dist=0.15),
        _rel_obs(2.1, 1, "OVERLAPPING", c_uid="j:ctx:1", c_tid=1, iou=0.22, edge_dist=0.0),
        _rel_obs(3.7, 2, "OVERLAPPING", c_uid="j:ctx:1", c_tid=1, iou=0.30, edge_dist=0.0),
        _rel_obs(5.8, 3, "OVERLAPPING", c_uid="j:ctx:1", c_tid=1, iou=0.28, edge_dist=0.0),
        # Person 2: NEAR only across 3 frames -> insufficient for POSSIBLE_INTERACTION
        _rel_obs(0.0, 0, "NEAR", c_uid="j:ctx:2", c_tid=2, iou=0.0, edge_dist=0.12),
        _rel_obs(2.1, 1, "NEAR", c_uid="j:ctx:2", c_tid=2, iou=0.0, edge_dist=0.12),
        _rel_obs(5.8, 3, "NEAR", c_uid="j:ctx:2", c_tid=2, iou=0.0, edge_dist=0.12),
    ]
    tsums = [
        TemporalRelationshipSummary(
            relationship_id="r1", subject_uid="j:t:1", subject_track_id=1, subject_class_name="Laptop",
            subject_role="target", object_uid="j:ctx:1", object_track_id=1, object_class_name="Person",
            object_role="context", relation_type="OVERLAPPING", first_seen_sec=2.1, last_seen_sec=5.8,
            duration_sec=3.7, elapsed_span_sec=3.7, observation_count=3,
            pair_state_history=["LEFT_OF", "OVERLAPPING", "OVERLAPPING"],
        )
    ]

    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(6.0), sampling_fps=2.0, sampled_frame_count=4,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=6.0,
        tracks=[t_trk], context_tracks=[p1_trk, p2_trk], unique_context_track_count=2,
        spatial_relationships=spat, temporal_relationships=tsums,
    )
    events = ext.extract(p1)
    inter_evts = [e for e in events if e.event_type == "POSSIBLE_INTERACTION"]
    assert len(inter_evts) == 1, "Only Person 1 should trigger one deduplicated POSSIBLE_INTERACTION"
    ie = inter_evts[0]
    assert ie.subject_uid == "j:ctx:1"
    assert ie.object_uid == "j:t:1"
    assert ie.uncertainty == "uncertain"
    assert ie.event_status == "candidate"
    assert ie.first_seen_sec == 2.1 and ie.last_seen_sec == 5.8
    assert ie.observed_timestamps_sec == [2.1, 3.7, 5.8]
    assert 0.25 <= ie.confidence <= 0.75


def test_disappearance_elapsed_time_and_reappearance_ambiguity() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0)
    ext = TemporalEventExtractor(cfg)

    # Short 1-frame gap at end (last_seen=9.5s, duration=10.0s -> 0.5s < 2.0s) -> no POSSIBLE_DISAPPEARANCE
    short_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=9.5, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 3.0, 6.0, 9.5],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4,
        final_status="missing",
    )
    p1_short = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(10.0), sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=9.5,
        tracks=[short_trk],
    )
    evts_short = ext.extract(p1_short)
    assert not any(e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE") for e in evts_short)

    # Long gap (last_seen=5.53s, duration=17.16s -> 11.63s >= 2.0s) -> POSSIBLE_DISAPPEARANCE anchored at 5.53s
    long_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.53, observation_count=13, peak_confidence=0.92,
        timestamps_sec=[0.0, 5.53],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2,
        final_status="lost",
    )
    p1_long = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(17.16), sampling_fps=2.0, sampled_frame_count=35,
        total_target_detections=13, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53,
        tracks=[long_trk],
        events=[
            {"event_id": "r1", "event_type": "OBJECT_REAPPEARED", "timestamp_sec": 3.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.9, "frame_id": 6, "metadata": {}},
            {"event_id": "r2", "event_type": "OBJECT_REENTERED_FRAME", "timestamp_sec": 4.0, "track_id": 2, "object_uid": "j:t:2", "confidence": 0.8, "frame_id": 8, "metadata": {"identity_link": "heuristic_unverified"}},
        ],
    )
    evts_long = ext.extract(p1_long)
    pdis = [e for e in evts_long if e.event_type == "POSSIBLE_DISAPPEARANCE"]
    assert len(pdis) == 1
    assert pdis[0].timestamp_sec == 5.53
    assert pdis[0].possible_transition_start_sec == 5.53
    assert pdis[0].possible_transition_end_sec == 17.16
    assert pdis[0].uncertainty == "uncertain"

    reapps = [e for e in evts_long if e.event_type == "REAPPEARANCE"]
    assert len(reapps) == 2
    assert reapps[0].uncertainty == "observed"
    assert reapps[1].uncertainty == "uncertain"


def test_possible_interaction_loss_scenarios_and_temp_gap() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0, interaction_min_observations=2)
    ext = TemporalEventExtractor(cfg)

    # Case 1: Target disappears after interaction (like sample2.mp4) -> POSSIBLE_INTERACTION_LOSS
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.5, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 4.0, 5.5],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4,
        final_status="lost",
    )
    p_trk = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=2.0, last_seen_sec=13.0, observation_count=5, peak_confidence=0.9,
        timestamps_sec=[2.0, 4.0, 5.5, 9.0, 13.0],
        bbox_norm_history=[[0.3, 0.3, 0.55, 0.8]] * 5,
        final_status="active",
    )
    spat_loss = [
        _rel_obs(4.0, 2, "OVERLAPPING", iou=0.25),
        _rel_obs(5.5, 3, "OVERLAPPING", iou=0.30),
    ]
    p1_loss = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(15.0), sampling_fps=2.0, sampled_frame_count=30,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.5,
        tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1,
        spatial_relationships=spat_loss,
    )
    evts = ext.extract(p1_loss)
    inter = [e for e in evts if e.event_type == "POSSIBLE_INTERACTION"]
    iloss = [e for e in evts if e.event_type == "POSSIBLE_INTERACTION_LOSS"]
    assert len(inter) == 1 and len(iloss) == 1
    assert iloss[0].metadata["interaction_event_id"] == inter[0].event_id
    assert iloss[0].metadata["loss_category"] == "target_track_lost"
    assert iloss[0].uncertainty == "uncertain"
    assert iloss[0].possible_transition_start_sec == 5.5
    assert iloss[0].possible_transition_end_sec == 15.0

    # Case 2: Geometric separation after interaction -> loss_category == "geometric_separation"
    t_trk2 = t_trk.copy(update={"last_seen_sec": 9.0, "final_status": "active"})
    spat_sep = [
        _rel_obs(4.0, 2, "OVERLAPPING", iou=0.25),
        _rel_obs(5.5, 3, "OVERLAPPING", iou=0.30),
        _rel_obs(8.0, 4, "LEFT_OF", iou=0.0, edge_dist=0.40),
    ]
    p1_sep = p1_loss.copy(update={"tracks": [t_trk2], "spatial_relationships": spat_sep, "last_seen_sec": 9.0})
    evts_sep = ext.extract(p1_sep)
    iloss_sep = [e for e in evts_sep if e.event_type == "POSSIBLE_INTERACTION_LOSS"]
    assert len(iloss_sep) == 1
    assert iloss_sep[0].metadata["loss_category"] == "geometric_separation"
    assert iloss_sep[0].possible_transition_end_sec == 8.0

    # Case 3: Temporary gap (interaction at 4.0s and 8.0s, gap at 5.5s) -> NO false loss
    spat_gap = [
        _rel_obs(4.0, 2, "OVERLAPPING", iou=0.25),
        _rel_obs(8.0, 4, "OVERLAPPING", iou=0.25),
    ]
    p1_gap = p1_loss.copy(update={"tracks": [t_trk2], "spatial_relationships": spat_gap, "last_seen_sec": 9.0})
    evts_gap = ext.extract(p1_gap)
    assert not any(e.event_type == "POSSIBLE_INTERACTION_LOSS" for e in evts_gap)




def test_disappearance_semantics_5s_to_15s_and_temp_recovery() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0)
    ext = TemporalEventExtractor(cfg)

    # Observed at 5.0s and never again before video ends at 15.0s
    trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.0, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 1.3, 3.8, 5.0],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4,
        final_status="lost",
    )
    p1 = Phase1TrackingResult(
        job_id="j_dis", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(15.0), sampling_fps=2.0, sampled_frame_count=30,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.0,
        tracks=[trk],
    )
    evts = ext.extract(p1)
    pdis = [e for e in evts if e.event_type == "POSSIBLE_DISAPPEARANCE"]
    assert len(pdis) == 1
    assert pdis[0].last_observed_sec == 5.0
    assert pdis[0].evaluation_time_sec == 15.0
    assert pdis[0].actual_disappearance_time_sec is None
    assert pdis[0].possible_transition_start_sec == 5.0
    assert pdis[0].possible_transition_end_sec == 15.0

    # Temporarily missing and reappearing near end (14.2s on 15.0s video) -> NO disappearance
    trk_rec = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=14.2, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 12.0, 14.2],
        bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4,
        final_status="active",
    )
    p1_rec = p1.copy(update={"tracks": [trk_rec], "last_seen_sec": 14.2})
    evts_rec = ext.extract(p1_rec)
    assert not any(e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE") for e in evts_rec)


def test_interaction_single_overlap_vs_near_progression() -> None:
    cfg = Phase2Config(interaction_min_observations=2)
    ext = TemporalEventExtractor(cfg)

    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=3, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 6.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 3, final_status="active",
    )
    p_trk = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=3, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 6.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 3, final_status="active",
    )

    # Single-frame overlap -> NO POSSIBLE_INTERACTION
    p1_single = Phase1TrackingResult(
        job_id="j_single", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(6.0), sampling_fps=2.0, sampled_frame_count=3,
        total_target_detections=3, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=6.0,
        tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1,
        spatial_relationships=[_rel_obs(2.0, 1, "OVERLAPPING", iou=0.2)],
    )
    assert not any(e.event_type == "POSSIBLE_INTERACTION" for e in ext.extract(p1_single))

    # NEAR after documented spatial state progression (LEFT_OF -> LEFT_OF+NEAR -> LEFT_OF+NEAR)
    spat_prog = [
        _rel_obs(0.0, 0, "LEFT_OF", iou=0.0, edge_dist=0.30),
        _rel_obs(2.0, 1, "NEAR", iou=0.0, edge_dist=0.10),
        _rel_obs(4.0, 2, "NEAR", iou=0.0, edge_dist=0.08),
    ]
    tsum_prog = [
        TemporalRelationshipSummary(
            relationship_id="rp", subject_uid="j:t:1", subject_track_id=1, subject_class_name="Laptop",
            subject_role="target", object_uid="j:ctx:1", object_track_id=1, object_class_name="Person",
            object_role="context", relation_type="NEAR", first_seen_sec=2.0, last_seen_sec=4.0,
            duration_sec=2.0, elapsed_span_sec=2.0, observation_count=2,
            pair_state_history=["LEFT_OF", "LEFT_OF+NEAR"],
        )
    ]
    p1_prog = p1_single.copy(update={"spatial_relationships": spat_prog, "temporal_relationships": tsum_prog})
    evts_prog = ext.extract(p1_prog)
    inter_prog = [e for e in evts_prog if e.event_type == "POSSIBLE_INTERACTION"]
    assert len(inter_prog) == 1
    assert inter_prog[0].confidence < 0.60  # Lower confidence than sustained overlap


def test_interaction_loss_short_gap_and_distinct_categories() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0, interaction_min_observations=2)
    ext = TemporalEventExtractor(cfg)

    # Short gap at end (last_i=5.0s, duration=6.0s -> 1.0s < 2.0s) with status="missing" -> NO interaction loss
    t_short = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.0, observation_count=3, peak_confidence=0.9,
        timestamps_sec=[0.0, 3.0, 5.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 3, final_status="missing",
    )
    p_active = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 3.0, 5.0, 6.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 4, final_status="active",
    )
    spat = [_rel_obs(3.0, 1, "OVERLAPPING"), _rel_obs(5.0, 2, "OVERLAPPING")]
    p1_short = Phase1TrackingResult(
        job_id="j_il_short", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(6.0), sampling_fps=2.0, sampled_frame_count=12,
        total_target_detections=3, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.0,
        tracks=[t_short], context_tracks=[p_active], unique_context_track_count=1,
        spatial_relationships=spat,
    )
    assert not any(e.event_type == "POSSIBLE_INTERACTION_LOSS" for e in ext.extract(p1_short))

    # Long gap with status="missing" -> target_temporarily_missing (distinct from target_track_lost)
    p1_temp_miss = p1_short.copy(update={"video_metadata": _base_meta(10.0)})
    iloss_tm = [e for e in ext.extract(p1_temp_miss) if e.event_type == "POSSIBLE_INTERACTION_LOSS"]
    assert len(iloss_tm) == 1
    assert iloss_tm[0].metadata["loss_category"] == "target_temporarily_missing"


def test_reappearance_multiple_intervals_new_track_and_idempotency() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0)
    ext = TemporalEventExtractor(cfg)

    t1 = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=6.0, observation_count=3, peak_confidence=0.9,
        timestamps_sec=[0.0, 3.0, 6.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 3, final_status="lost",
    )
    t2 = TrackTrajectory(
        track_id=2, object_uid="j:t:2", class_id=8, class_name="Laptop",
        first_seen_sec=8.0, last_seen_sec=10.0, observation_count=2, peak_confidence=0.88,
        timestamps_sec=[8.0, 10.0], bbox_norm_history=[[0.1, 0.1, 0.25, 0.25]] * 2, final_status="active",
    )
    p1 = Phase1TrackingResult(
        job_id="j_idem", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(10.0), sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=5, unique_track_count=2, first_seen_sec=0.0, last_seen_sec=10.0,
        tracks=[t1, t2],
        events=[
            {"event_id": "fa1", "event_type": "OBJECT_APPEARED", "timestamp_sec": 0.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.9, "frame_id": 1, "metadata": {}},
            {"event_id": "ra1", "event_type": "OBJECT_REAPPEARED", "timestamp_sec": 3.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.9, "frame_id": 6, "metadata": {}},
            {"event_id": "ra2", "event_type": "OBJECT_REAPPEARED", "timestamp_sec": 6.0, "track_id": 1, "object_uid": "j:t:1", "confidence": 0.9, "frame_id": 12, "metadata": {}},
            {"event_id": "fa2", "event_type": "OBJECT_APPEARED", "timestamp_sec": 8.0, "track_id": 2, "object_uid": "j:t:2", "confidence": 0.88, "frame_id": 16, "metadata": {}},
        ],
    )
    evts1 = ext.extract(p1)
    evts2 = ext.extract(p1)
    assert [e.event_id for e in evts1] == [e.event_id for e in evts2]
    assert len([e for e in evts1 if e.event_type == "REAPPEARANCE"]) == 2
    assert len([e for e in evts1 if e.event_type == "FIRST_APPEARANCE"]) == 2
    assert len([e for e in evts1 if e.event_type == "POSSIBLE_DISAPPEARANCE"]) == 1




def test_context_interaction_loss_and_recovery() -> None:
    cfg = Phase2Config(disappearance_min_gap_sec=2.0, interaction_min_observations=2)
    ext = TemporalEventExtractor(cfg)

    t_active = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=10.0, observation_count=4, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 4.0, 10.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 4, final_status="active",
    )
    spat = [_rel_obs(2.0, 1, "OVERLAPPING"), _rel_obs(4.0, 2, "OVERLAPPING")]

    # A. Context Track Lost -> loss_category="context_track_lost"
    p_lost = TrackTrajectory(
        track_id=1, object_uid="j:ctx:1", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=4.0, observation_count=3, peak_confidence=0.9,
        timestamps_sec=[0.0, 2.0, 4.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 3, final_status="lost",
    )
    p1_lost = Phase1TrackingResult(
        job_id="j_ctx_lost", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(10.0), sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=4, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=10.0,
        tracks=[t_active], context_tracks=[p_lost], unique_context_track_count=1,
        spatial_relationships=spat,
    )
    evts_lost = ext.extract(p1_lost)
    inter_l = [e for e in evts_lost if e.event_type == "POSSIBLE_INTERACTION"]
    iloss_l = [e for e in evts_lost if e.event_type == "POSSIBLE_INTERACTION_LOSS"]
    assert len(inter_l) == 1 and len(iloss_l) == 1
    assert iloss_l[0].metadata["loss_category"] == "context_track_lost"
    assert iloss_l[0].metadata["interaction_event_id"] == inter_l[0].event_id
    assert iloss_l[0].uncertainty == "uncertain"

    # B1. Context Temporarily Missing with SHORT gap (5.0s - 4.0s = 1.0s < 2.0s) -> NO interaction loss
    p_miss = p_lost.copy(update={"final_status": "missing"})
    p1_ctx_short = p1_lost.copy(update={
        "video_metadata": _base_meta(5.0),
        "context_tracks": [p_miss],
        "tracks": [t_active.copy(update={"last_seen_sec": 5.0})],
    })
    assert not any(e.event_type == "POSSIBLE_INTERACTION_LOSS" for e in ext.extract(p1_ctx_short))

    # B2. Context Temporarily Missing with LONG gap (10.0s - 4.0s = 6.0s >= 2.0s) -> context_temporarily_missing
    p1_ctx_long = p1_lost.copy(update={"context_tracks": [p_miss]})
    iloss_cm = [e for e in ext.extract(p1_ctx_long) if e.event_type == "POSSIBLE_INTERACTION_LOSS"]
    assert len(iloss_cm) == 1
    assert iloss_cm[0].metadata["loss_category"] == "context_temporarily_missing"
    assert iloss_cm[0].uncertainty == "uncertain"

    # C. Context Recovery: same context identity returns at 8.0s -> NO contradictory interaction loss
    p_rec = p_lost.copy(update={
        "last_seen_sec": 8.0, "observation_count": 4,
        "timestamps_sec": [0.0, 2.0, 4.0, 8.0], "bbox_norm_history": [[0.3, 0.3, 0.5, 0.8]] * 4,
        "final_status": "active",
    })
    spat_rec = [*spat, _rel_obs(8.0, 4, "OVERLAPPING")]
    p1_rec = p1_lost.copy(update={"context_tracks": [p_rec], "spatial_relationships": spat_rec})
    evts_rec = ext.extract(p1_rec)
    assert len([e for e in evts_rec if e.event_type == "POSSIBLE_INTERACTION"]) == 1
    assert not any(e.event_type == "POSSIBLE_INTERACTION_LOSS" for e in evts_rec)


def test_confidence_heuristic_scoring_bounds_and_monotonicity() -> None:
    # Interaction confidence bounded in [0.25, 0.75] and increases monotonically with evidence
    c_low = _compute_interaction_confidence(obs_count=1, has_overlap=False, state_changes=1)
    c_mid = _compute_interaction_confidence(obs_count=2, has_overlap=True, state_changes=1)
    c_high = _compute_interaction_confidence(obs_count=4, has_overlap=True, state_changes=3)
    assert 0.25 <= c_low < c_mid < c_high <= 0.75

    # Disappearance confidence bounded in [0.30, 0.72] and increases with elapsed gap & track support
    d_low = _compute_disappearance_confidence(elapsed_gap_sec=0.2, min_gap_sec=2.0, obs_count=1)
    d_mid = _compute_disappearance_confidence(elapsed_gap_sec=2.0, min_gap_sec=2.0, obs_count=3)
    d_high = _compute_disappearance_confidence(elapsed_gap_sec=10.0, min_gap_sec=2.0, obs_count=5)
    assert 0.30 <= d_low < d_mid < d_high <= 0.72


def test_target_only_disappearance_scope() -> None:
    """Background context track loss must not pollute target disappearance summaries."""
    cfg = Phase2Config(disappearance_min_gap_sec=2.0)
    ext = TemporalEventExtractor(cfg)

    t_active = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=10.0, observation_count=5, peak_confidence=0.92,
        timestamps_sec=[0.0, 2.5, 5.0, 7.5, 10.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 5,
        final_status="active",
    )
    bg_chair_lost = TrackTrajectory(
        track_id=2, object_uid="j:ctx:2", class_id=1, class_name="Chair",
        first_seen_sec=0.0, last_seen_sec=3.0, observation_count=2, peak_confidence=0.80,
        timestamps_sec=[0.0, 3.0], bbox_norm_history=[[0.1, 0.1, 0.2, 0.3]] * 2,
        final_status="lost",
    )
    p1 = Phase1TrackingResult(
        job_id="j_scope", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=_base_meta(10.0), sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=5, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=10.0,
        tracks=[t_active], context_tracks=[bg_chair_lost], unique_context_track_count=1,
    )
    evts = ext.extract(p1)
    assert not any(e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE") for e in evts)


def run_all() -> None:
    tests = [
        test_interaction_near_alone_vs_sustained_overlap_and_dedup,
        test_disappearance_elapsed_time_and_reappearance_ambiguity,
        test_possible_interaction_loss_scenarios_and_temp_gap,
        test_disappearance_semantics_5s_to_15s_and_temp_recovery,
        test_interaction_single_overlap_vs_near_progression,
        test_interaction_loss_short_gap_and_distinct_categories,
        test_reappearance_multiple_intervals_new_track_and_idempotency,
        test_context_interaction_loss_and_recovery,
        test_confidence_heuristic_scoring_bounds_and_monotonicity,
        test_target_only_disappearance_scope,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 3 temporal event tests passed.")


if __name__ == "__main__":
    run_all()
