"""Phase 4 Event-Adaptive Clip Selection Verification Suite.

Tests (using synthetic MP4 videos with known pixel markers):
A. Frame-Budget Allocation: small budget, no early starvation, unequal durations,
   unused-budget redistribution, global cap, budget > available frames, deduplication.
B. Transition-Focused Sampling: POSSIBLE_INTERACTION, POSSIBLE_INTERACTION_LOSS,
   POSSIBLE_DISAPPEARANCE transition interval sampling, REAPPEARANCE.
C. Temporal Coverage: start/end events, no-event fallback, very short video.
D. Original Frame Preservation: untouched BGR pixels, dimensions, raw frame_idx, timestamps.
E. Determinism & Diversity: identical outputs on repeat runs, chronological order, no duplicates.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.vlm_config import Phase2Config
from typing import get_args
from app.schemas.understanding import CandidateEventType, SelectedClipSegment, TemporalEvent
from app.schemas.video import VideoMetadata
from app.services.clip_selector import ClipSelector


def _create_marker_video(
    out_path: Path,
    fps: float = 10.0,
    duration_sec: float = 12.0,
    width: int = 320,
    height: int = 240,
    dynamic_after_sec: float = 0.0,
) -> tuple[Path, List[np.ndarray]]:
    """Creates a synthetic video where each frame encodes a unique deterministic BGR pattern."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    frames: List[np.ndarray] = []
    total = int(round(fps * duration_sec))
    try:
        for i in range(total):
            ts = i / fps
            val = (i * 5) % 240
            frame = np.full((height, width, 3), 20, dtype=np.uint8)
            if ts >= dynamic_after_sec:
                x = 10 + (i * 4) % max(20, width - 70)
                cv2.rectangle(frame, (x, 40), (x + 50, 120), (val, 180, 255 - val), -1)
            writer.write(frame)
            frames.append(frame)
    finally:
        writer.release()
    return out_path, frames


def _read_exact_source_frames(video_path: Path) -> dict[int, tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    out = {}
    idx = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            ts = round((pos_ms / 1000.0) if (pos_ms > 0.0 or idx == 0) else (idx / fps), 4)
            out[idx] = (ts, fr)
            idx += 1
    finally:
        cap.release()
    return out


def test_budget_allocation_redistribution_and_no_starvation() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_alloc_"))
    try:
        vid, _ = _create_marker_video(tmp / "alloc.mp4", fps=10.0, duration_sec=12.0)
        meta = VideoMetadata(
            filename="alloc.mp4", file_size_bytes=1024, duration_sec=12.0,
            fps=10.0, width=320, height=240, frame_count=120,
        )
        cfg = Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, merge_gap_sec=0.2, max_vlm_frames=6)
        selector = ClipSelector(cfg)

        events = [
            TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.5, confidence=0.9, uncertainty="observed"),
            TemporalEvent(event_id="e2", event_type="POSSIBLE_INTERACTION", timestamp_sec=5.5, first_seen_sec=5.0, last_seen_sec=6.0, confidence=0.6, uncertainty="uncertain"),
            TemporalEvent(event_id="e3", event_type="POSSIBLE_INTERACTION_LOSS", timestamp_sec=10.5, possible_transition_start_sec=10.0, possible_transition_end_sec=11.5, confidence=0.55, uncertainty="uncertain"),
        ]
        segs = selector.plan_segments(events, meta)
        assert len(segs) == 3
        segs, payloads = selector.extract_frames_for_segments(vid, segs, meta)

        assert len(payloads) == 6
        assert all(len(s.frames) >= 1 for s in segs), "No segment may be starved"
        # Interaction & interaction-loss segments should have higher or equal quota than first appearance
        assert len(segs[1].frames) + len(segs[2].frames) >= 4

        # Global deduplication & chronological order
        fidxs = [p.meta.frame_idx for p in payloads]
        tss = [p.meta.timestamp_sec for p in payloads]
        assert len(fidxs) == len(set(fidxs)), "Duplicate source frames selected"
        assert tss == sorted(tss), "Selected frames must be chronological"

        # Unused budget redistribution: if segment 1 has tiny window (0.1s -> ~2 frames) & budget=10,
        # other segment absorbs remaining budget up to 10
        cfg_redist = Phase2Config(pre_context_sec=0.05, post_context_sec=0.05, merge_gap_sec=0.1, max_vlm_frames=10)
        sel_r = ClipSelector(cfg_redist)
        evts_r = [
            TemporalEvent(event_id="tiny", event_type="FIRST_APPEARANCE", timestamp_sec=0.5, confidence=0.9, uncertainty="observed"),
            TemporalEvent(event_id="wide", event_type="POSSIBLE_DISAPPEARANCE", timestamp_sec=5.0, possible_transition_start_sec=5.0, possible_transition_end_sec=10.0, confidence=0.6, uncertainty="uncertain"),
        ]
        segs_r = sel_r.plan_segments(evts_r, meta)
        segs_r, payloads_r = sel_r.extract_frames_for_segments(vid, segs_r, meta)
        assert len(payloads_r) == 10
        assert len(segs_r[1].frames) >= 7

        # Budget > total available frames -> returns all unique frames without fabrication
        short_vid, _ = _create_marker_video(tmp / "short.mp4", fps=5.0, duration_sec=1.0)
        short_meta = VideoMetadata(filename="short.mp4", file_size_bytes=512, duration_sec=1.0, fps=5.0, width=320, height=240, frame_count=5)
        sel_over = ClipSelector(Phase2Config(max_vlm_frames=50, fallback_frame_count=50))
        fb_segs = sel_over.plan_segments([], short_meta)
        _, fb_payloads = sel_over.extract_frames_for_segments(short_vid, fb_segs, short_meta)
        assert len(fb_payloads) == 5
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_transition_interval_sampling_and_original_frame_preservation() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_orig_"))
    try:
        vid, _ = _create_marker_video(tmp / "trans.mp4", fps=10.0, duration_sec=15.0)
        src_map = _read_exact_source_frames(vid)
        meta = VideoMetadata(
            filename="trans.mp4", file_size_bytes=2048, duration_sec=15.0,
            fps=10.0, width=320, height=240, frame_count=len(src_map),
        )
        cfg = Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, max_vlm_frames=8)
        selector = ClipSelector(cfg)

        events = [
            TemporalEvent(
                event_id="p_dis",
                event_type="POSSIBLE_DISAPPEARANCE",
                timestamp_sec=5.5,
                last_seen_sec=5.5,
                possible_transition_start_sec=5.5,
                possible_transition_end_sec=14.0,
                confidence=0.65,
                uncertainty="uncertain",
            ),
        ]
        segs = selector.plan_segments(events, meta)
        segs, payloads = selector.extract_frames_for_segments(vid, segs, meta)

        assert len(payloads) == 8
        # Verify sampling spans across the transition interval [5.5, 14.0] rather than clustering at 5.5s
        assert payloads[0].meta.timestamp_sec <= 6.0
        assert payloads[-1].meta.timestamp_sec >= 12.0

        # Verify untouched original pixels, dimensions, and timestamps
        for p in payloads:
            orig_ts, orig_bgr = src_map[p.meta.frame_idx]
            assert p.meta.timestamp_sec == orig_ts
            assert p.meta.width == 320 and p.meta.height == 240
            assert p.frame_bgr.shape == orig_bgr.shape
            assert np.array_equal(p.frame_bgr, orig_bgr), "Original frame pixels must remain untouched"
            assert p.meta.event_ids == ["p_dis"]
            assert p.meta.segment_id == segs[0].segment_id
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_determinism_and_no_event_fallback() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_det_"))
    try:
        vid, _ = _create_marker_video(tmp / "det.mp4", fps=10.0, duration_sec=6.0)
        meta = VideoMetadata(
            filename="det.mp4", file_size_bytes=1024, duration_sec=6.0,
            fps=10.0, width=320, height=240, frame_count=60,
        )
        cfg = Phase2Config(max_vlm_frames=6, fallback_frame_count=5)
        events = [
            TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.5, confidence=0.9, uncertainty="observed"),
            TemporalEvent(event_id="e2", event_type="REAPPEARANCE", timestamp_sec=5.0, confidence=0.85, uncertainty="observed"),
        ]

        s1 = ClipSelector(cfg)
        segs1, p1 = s1.extract_frames_for_segments(vid, s1.plan_segments(events, meta), meta)
        s2 = ClipSelector(cfg)
        segs2, p2 = s2.extract_frames_for_segments(vid, s2.plan_segments(events, meta), meta)
        assert [x.meta.frame_idx for x in p1] == [x.meta.frame_idx for x in p2]
        assert [x.meta.timestamp_sec for x in p1] == [x.meta.timestamp_sec for x in p2]

        # No-event fallback preserves video-wide coverage
        fb_segs, fb_p = s1.extract_frames_for_segments(vid, s1.plan_segments([], meta), meta)
        assert fb_segs[0].is_fallback is True
        assert len(fb_p) == 5
        assert fb_p[0].meta.timestamp_sec < 1.0 and fb_p[-1].meta.timestamp_sec > 4.5
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_event_merging_and_nearby_independent_segments() -> None:
    meta = VideoMetadata(filename="m.mp4", file_size_bytes=1024, duration_sec=20.0, fps=10.0, width=320, height=240, frame_count=200)
    cfg = Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, merge_gap_sec=0.5)
    sel = ClipSelector(cfg)

    events = [
        TemporalEvent(event_id="ev1", event_type="FIRST_APPEARANCE", timestamp_sec=1.0, confidence=0.9, uncertainty="observed"),
        # Within merge_gap_sec=0.5 of [0.5, 1.5] -> merges with ev1
        TemporalEvent(event_id="ev2", event_type="POSSIBLE_INTERACTION", timestamp_sec=2.0, confidence=0.6, uncertainty="uncertain"),
        # Beyond merge_gap_sec=0.5 of [0.5, 2.5] -> independent segment
        TemporalEvent(event_id="ev3", event_type="POSSIBLE_INTERACTION_LOSS", timestamp_sec=4.0, confidence=0.55, uncertainty="uncertain"),
    ]
    segs = sel.plan_segments(events, meta)
    assert len(segs) == 2
    assert set(segs[0].trigger_event_ids) == {"ev1", "ev2"}
    assert 1.0 in segs[0].anchor_timestamps_sec and 2.0 in segs[0].anchor_timestamps_sec
    assert segs[1].trigger_event_ids == ["ev3"]
    assert 4.0 in segs[1].anchor_timestamps_sec


def test_severe_budget_constraints_15_segments_8_frames() -> None:
    cfg = Phase2Config(max_vlm_frames=8)
    sel = ClipSelector(cfg)

    # 15 equal-priority segments with budget=8 -> must spread across timeline (not just 0..7)
    segs_eq = [
        SelectedClipSegment(segment_id=f"s_{i}", start_sec=float(i), end_sec=float(i) + 0.8, priority_weight=1.0)
        for i in range(15)
    ]
    avail = {s.segment_id: 5 for s in segs_eq}
    avail["s_0"] = 1  # single-frame segment
    q_eq = sel._allocate_segment_quotas(segs_eq, 8, available_counts=avail)
    assert sum(q_eq.values()) == 8
    assert all(q_eq[sid] <= avail[sid] for sid in q_eq)
    assert q_eq["s_14"] == 1, "Later equal-priority segment must not be starved"

    # Unequal priorities: high-priority late segment (s_14, weight=2.5) must be selected
    segs_uneq = [
        SelectedClipSegment(
            segment_id=f"u_{i}", start_sec=float(i), end_sec=float(i) + 0.8,
            priority_weight=2.5 if i in (10, 14) else 1.0,
        )
        for i in range(15)
    ]
    q_uneq = sel._allocate_segment_quotas(segs_uneq, 8, available_counts={s.segment_id: 4 for s in segs_uneq})
    assert sum(q_uneq.values()) == 8
    assert q_uneq["u_10"] == 1 and q_uneq["u_14"] == 1


def test_visually_similar_frames_preserve_transition_anchors() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_sim_"))
    try:
        # Static frames for first 8 seconds (visually identical), dynamic after 8s
        vid, _ = _create_marker_video(tmp / "static_trans.mp4", fps=10.0, duration_sec=10.0, dynamic_after_sec=8.0)
        meta = VideoMetadata(filename="static_trans.mp4", file_size_bytes=1024, duration_sec=10.0, fps=10.0, width=320, height=240, frame_count=100)
        cfg = Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, max_vlm_frames=6)
        sel = ClipSelector(cfg)

        events = [
            TemporalEvent(
                event_id="ev_static",
                event_type="POSSIBLE_INTERACTION",
                timestamp_sec=2.0,
                first_seen_sec=2.0,
                last_seen_sec=6.0,
                confidence=0.6,
                uncertainty="uncertain",
            )
        ]
        segs = sel.plan_segments(events, meta)
        segs, payloads = sel.extract_frames_for_segments(vid, segs, meta)
        assert len(payloads) == 6
        tss = [p.meta.timestamp_sec for p in payloads]
        # Must preserve onset (~2.0s) and last_supporting (~6.0s) even when frames are visually identical
        assert any(abs(t - 2.0) <= 0.15 for t in tss)
        assert any(abs(t - 6.0) <= 0.15 for t in tss)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_empty_video_and_zero_eligible_frames() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_empty_"))
    try:
        vid, _ = _create_marker_video(tmp / "short_only.mp4", fps=10.0, duration_sec=1.0)
        meta = VideoMetadata(filename="short_only.mp4", file_size_bytes=512, duration_sec=1.0, fps=10.0, width=320, height=240, frame_count=10)
        sel = ClipSelector(Phase2Config(max_vlm_frames=6))

        # Segment outside video duration -> 0 eligible frames -> empty payload without fabrication
        out_of_range = [SelectedClipSegment(segment_id="oor", start_sec=5.0, end_sec=8.0, trigger_event_ids=["x"])]
        _, payloads = sel.extract_frames_for_segments(vid, out_of_range, meta)
        assert payloads == []
        assert sel.extract_frames_for_segments(vid, [], meta) == ([], [])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_all_candidate_event_types_mapped() -> None:
    meta = VideoMetadata(filename="all_types.mp4", file_size_bytes=1024, duration_sec=60.0, fps=10.0, width=320, height=240, frame_count=600)
    sel = ClipSelector(Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, merge_gap_sec=0.1))
    all_types = list(get_args(CandidateEventType))
    assert len(all_types) >= 11

    for idx, etype in enumerate(all_types):
        ts = 2.0 + idx * 4.0
        evt = TemporalEvent(
            event_id=f"ev_{etype}",
            event_type=etype,
            timestamp_sec=ts,
            confidence=0.7,
            uncertainty="uncertain" if etype.startswith("POSSIBLE") else "observed",
        )
        segs = sel.plan_segments([evt], meta)
        assert len(segs) == 1
        assert segs[0].trigger_event_ids == [f"ev_{etype}"]
        assert ts in segs[0].anchor_timestamps_sec


def test_temporal_boundaries_clamping_and_missing_optional_fields() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p4_bnd_"))
    try:
        vid, _ = _create_marker_video(tmp / "bnd.mp4", fps=10.0, duration_sec=5.0)
        meta = VideoMetadata(filename="bnd.mp4", file_size_bytes=1024, duration_sec=5.0, fps=10.0, width=320, height=240, frame_count=50)
        sel = ClipSelector(Phase2Config(pre_context_sec=1.0, post_context_sec=1.0, max_vlm_frames=8))

        events = [
            # At t=0.0 -> must clamp start_sec >= 0.0 (no negative timestamps)
            TemporalEvent(event_id="e0", event_type="FIRST_APPEARANCE", timestamp_sec=0.0, confidence=0.9, uncertainty="observed"),
            # Near end with transition interval partly beyond duration=5.0s -> must clamp to <= 5.0s
            TemporalEvent(
                event_id="e_end",
                event_type="POSSIBLE_DISAPPEARANCE",
                timestamp_sec=4.5,
                first_seen_sec=None,
                last_seen_sec=None,
                possible_transition_start_sec=4.2,
                possible_transition_end_sec=9.0,
                confidence=0.6,
                uncertainty="uncertain",
            ),
        ]
        segs = sel.plan_segments(events, meta)
        assert all(s.start_sec >= 0.0 and s.end_sec <= 5.0 for s in segs)
        segs, payloads = sel.extract_frames_for_segments(vid, segs, meta)
        assert len(payloads) >= 2
        for p in payloads:
            assert 0.0 <= p.meta.timestamp_sec <= 5.0
            assert 0 <= p.meta.frame_idx < 50
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_merged_priority_weight_bounded() -> None:
    meta = VideoMetadata(filename="prio.mp4", file_size_bytes=1024, duration_sec=30.0, fps=10.0, width=320, height=240, frame_count=300)
    sel = ClipSelector(Phase2Config(pre_context_sec=0.5, post_context_sec=0.5, merge_gap_sec=0.5))

    # Merge 10 low-priority MOVEMENT events (weight=1.2) -> capped at 1.2 + 0.45 = 1.65 (< 2.5 POSSIBLE_INTERACTION_LOSS)
    low_evts = [
        TemporalEvent(event_id=f"m_{i}", event_type="MOVEMENT", timestamp_sec=1.0 + i * 0.4, confidence=0.8, uncertainty="observed")
        for i in range(10)
    ]
    high_evt = TemporalEvent(event_id="loss_1", event_type="POSSIBLE_INTERACTION_LOSS", timestamp_sec=20.0, confidence=0.6, uncertainty="uncertain")
    segs = sel.plan_segments([*low_evts, high_evt], meta)
    assert len(segs) == 2
    assert segs[0].priority_weight <= 1.65
    assert segs[1].priority_weight > segs[0].priority_weight


def run_all() -> None:
    tests = [
        test_budget_allocation_redistribution_and_no_starvation,
        test_transition_interval_sampling_and_original_frame_preservation,
        test_determinism_and_no_event_fallback,
        test_event_merging_and_nearby_independent_segments,
        test_severe_budget_constraints_15_segments_8_frames,
        test_visually_similar_frames_preserve_transition_anchors,
        test_empty_video_and_zero_eligible_frames,
        test_all_candidate_event_types_mapped,
        test_temporal_boundaries_clamping_and_missing_optional_fields,
        test_merged_priority_weight_bounded,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 4 event-adaptive clip selection tests passed (synthetic MP4).")


if __name__ == "__main__":
    run_all()
