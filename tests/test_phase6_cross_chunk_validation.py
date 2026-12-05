"""Cross-Chunk Temporal Validation, Global Reconstruction & Track-Expiration Regression Tests.

Covers all 8 required scenarios:
  1. Valid events entirely inside a chunk.
  2. Events starting before the current chunk (rejected without clamping).
  3. Events ending after the current chunk (rejected without clamping).
  4. Events exactly on chunk boundaries (accepted).
  5. Events spanning multiple chunks (global reconstruction).
  6. Retry correction of invalid timestamps (retry prompt includes chunk bounds).
  7. Event scoping prevents stale 4.53..5.53 leakage into Chunk 2 & Chunk 3.
  8. Preservation of PICKED_UP and separation of last_seen_sec vs track_expired_sec vs first_confirmed_absent_sec.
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
from app.services.clip_selector import SelectedFramePayload
from app.services.description_generator import DescriptionGenerator
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.vlm_service import (
    QwenVLMService,
    _filter_events_for_frames,
    _parse_vlm_json_with_diagnostics,
)


def _frames_from_pairs(pairs: list[tuple[int, float]], seg_id: str = "seg_1") -> list[SelectedFramePayload]:
    return [
        SelectedFramePayload(
            meta=SelectedFrameMeta(
                frame_idx=fidx, timestamp_sec=ts, width=160, height=120,
                reason="seg", segment_id=seg_id,
            ),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        )
        for fidx, ts in pairs
    ]


def _base_payload(first_s: float, last_s: float, idxs: list[int], ts_list: list[float], obs_type: str = "INTERACTION") -> str:
    return json.dumps({
        "initial_visible_state": "Person near Laptop.",
        "important_interactions": "Person interacts with Laptop.",
        "movement_summary": "Minor hand movement.",
        "pickup_or_placement_assessment": "Not observed in these frames.",
        "last_visible_state": "Laptop remains on desk.",
        "uncertain_periods": "None noted.",
        "frame_observations": [
            {"raw_frame_idx": i, "timestamp_sec": t, "visible_objects": ["Person", "Laptop"], "visual_observations": "Visible.", "uncertainties": []}
            for i, t in zip(idxs, ts_list)
        ],
        "cross_frame_observations": [
            {
                "observation_type": obs_type,
                "first_seen_sec": first_s,
                "last_seen_sec": last_s,
                "observed_frame_indices": idxs,
                "observed_timestamps_sec": ts_list,
                "description": f"{obs_type} in chunk.",
                "uncertainty": "observed",
            }
        ],
    })


def test_01_valid_event_inside_chunk() -> None:
    frames = _frames_from_pairs([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    raw = _base_payload(5.90, 6.27, [175, 186], [5.90, 6.27])
    res, diag = _parse_vlm_json_with_diagnostics(raw, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is True
    assert diag["failure_stage"] is None


def test_02_event_starting_before_chunk_rejected() -> None:
    # Chunk 2 is 5.53..6.63; VLM emits 4.53..5.53 -> must fail without clamping
    frames = _frames_from_pairs([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    raw = _base_payload(4.53, 5.53, [164, 175], [5.53, 5.90])
    res, diag = _parse_vlm_json_with_diagnostics(raw, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "semantic_validation_failure"
    assert any("outside chunk range" in e for e in res.validation_errors)


def test_03_event_ending_after_chunk_rejected() -> None:
    frames = _frames_from_pairs([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    raw = _base_payload(5.90, 8.43, [175, 196], [5.90, 6.63])
    res, diag = _parse_vlm_json_with_diagnostics(raw, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "semantic_validation_failure"


def test_04_event_exact_chunk_boundaries_accepted() -> None:
    frames = _frames_from_pairs([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    raw = _base_payload(5.53, 6.63, [164, 196], [5.53, 6.63])
    res, _ = _parse_vlm_json_with_diagnostics(raw, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is True


def test_05_and_07_multi_chunk_global_reconstruction_and_no_leakage() -> None:
    # Verify _filter_events_for_frames does NOT leak 4.53..5.53 event into Chunk 3 (7.00..9.53)
    evt_early = TemporalEvent(
        event_id="e_early", event_type="POSSIBLE_INTERACTION", timestamp_sec=4.53,
        first_seen_sec=4.53, last_seen_sec=5.53, observed_timestamps_sec=[4.53, 5.03, 5.53],
        possible_transition_start_sec=5.53, possible_transition_end_sec=17.16,
        confidence=0.6, uncertainty="uncertain",
    )
    chunk3_frames = _frames_from_pairs([(207, 7.00), (223, 7.53), (250, 8.43), (283, 9.53)])
    scoped = _filter_events_for_frames([evt_early], chunk3_frames)
    assert scoped == [], f"Stale early event leaked into Chunk 3: {scoped}"

    # Multi-chunk global reconstruction across Chunk 1 and Chunk 2
    cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_chunk_size=2, vlm_max_validation_retries=0)
    svc = QwenVLMService(cfg)
    svc._model = SimpleNamespace(device="cpu", hf_device_map={}, get_input_embeddings=lambda: None)
    svc._processor = SimpleNamespace()
    svc._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

    all_frames = _frames_from_pairs([(0, 0.0), (134, 4.53), (164, 5.53), (196, 6.63)])
    seg = SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=6.63, frames=[f.meta for f in all_frames])

    def _fake_chunk(target_class, temporal_events, chunk_frames, context_summary, max_side):
        idxs = [f.meta.frame_idx for f in chunk_frames]
        ts = [f.meta.timestamp_sec for f in chunk_frames]
        raw = _base_payload(ts[0], ts[-1], idxs, ts, obs_type="INTERACTION")
        res, diag = _parse_vlm_json_with_diagnostics(raw, cfg.vlm_model_id, target_class, chunk_frames)
        svc._latest_chunk_diag = diag
        return res

    svc._infer_single_chunk = _fake_chunk  # type: ignore[method-assign]
    out = svc.analyze_segments("Laptop", [], [seg], all_frames)
    assert out.is_valid_structured is True
    assert len(out.global_cross_frame_observations) == 1
    g_obs = out.global_cross_frame_observations[0]
    assert g_obs.first_seen_sec == 0.0 and g_obs.last_seen_sec == 6.63
    assert g_obs.observed_frame_indices == [0, 134, 164, 196]


def test_06_retry_correction_includes_chunk_bounds() -> None:
    cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_max_validation_retries=1)
    svc = QwenVLMService(cfg)
    svc._processor = SimpleNamespace(apply_chat_template=lambda *a, **k: "p")

    chunk_frames = _frames_from_pairs([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    seen_retry_prompts: list[str] = []
    bad_raw = _base_payload(4.53, 5.53, [164, 175], [5.53, 5.90])
    good_raw = _base_payload(5.53, 6.63, [164, 196], [5.53, 6.63])
    calls = iter([(bad_raw, 100, 200), (good_raw, 120, 210)])

    def _fake_gen(messages, pil_images, greedy=False):
        if greedy:
            seen_retry_prompts.append(messages[0]["content"][-1]["text"])
        return next(calls)

    svc._run_model_generation = _fake_gen  # type: ignore[method-assign]
    res = svc._infer_single_chunk("Laptop", [], chunk_frames, None, 448)
    assert res.is_valid_structured is True
    assert svc._latest_chunk_diag["validation_retries_used"] == 1
    assert len(seen_retry_prompts) == 1
    assert "5.53s" in seen_retry_prompts[0] and "6.63s" in seen_retry_prompts[0]
    assert "outside" in seen_retry_prompts[0]


def test_08_picked_up_and_disappearance_time_separation() -> None:
    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=1024, duration_sec=17.16, fps=29.83, width=1080, height=1920, frame_count=512)
    t_trk = TrackTrajectory(
        track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.53, observation_count=10, peak_confidence=0.9,
        timestamps_sec=[0.0, 5.53], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost",
    )
    p_trk = TrackTrajectory(
        track_id=2, object_uid="j:ctx:2", class_id=0, class_name="Person",
        first_seen_sec=0.0, last_seen_sec=17.13, observation_count=20, peak_confidence=0.95,
        timestamps_sec=[0.0, 17.13], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 2, final_status="active",
    )
    p1 = Phase1TrackingResult(
        job_id="j", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=35,
        total_target_detections=10, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53,
        tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1,
    )
    events = [
        TemporalEvent(
            event_id="e_dis", event_type="DISAPPEARANCE", timestamp_sec=13.53,
            track_id=1, object_uid="j:t:1", confidence=0.65, uncertainty="uncertain",
            metadata={"track_expired_sec": 13.53, "last_seen_sec": 5.53},
        )
    ]
    frames = _frames_from_pairs([(343, 11.53), (403, 13.53), (511, 17.13)])
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=17.13, frames=[f.meta for f in frames])]
    vlm_raw = json.dumps({
        "initial_visible_state": "Laptop on desk.",
        "important_interactions": "Person picked up the Laptop at 11.53s.",
        "movement_summary": "Person carries Laptop toward exit.",
        "pickup_or_placement_assessment": "Person picked up and carried the Laptop away.",
        "last_visible_state": "Person exits through door; Laptop is absent from desk.",
        "uncertain_periods": "None.",
        "frame_observations": [
            {"raw_frame_idx": 343, "timestamp_sec": 11.53, "visible_objects": ["Person", "Laptop"], "visual_observations": "Holding laptop.", "uncertainties": []},
            {"raw_frame_idx": 403, "timestamp_sec": 13.53, "visible_objects": ["Person"], "visual_observations": "Walking away.", "uncertainties": []},
            {"raw_frame_idx": 511, "timestamp_sec": 17.13, "visible_objects": ["Person"], "visual_observations": "Exiting.", "uncertainties": []},
        ],
        "cross_frame_observations": [
            {
                "observation_type": "DEPARTURE",
                "first_seen_sec": 11.53,
                "last_seen_sec": 17.13,
                "observed_frame_indices": [343, 403, 511],
                "observed_timestamps_sec": [11.53, 13.53, 17.13],
                "description": "Person carries Laptop out.",
                "uncertainty": "observed",
            }
        ],
    })
    res, _ = _parse_vlm_json_with_diagnostics(vlm_raw, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    res = res.copy(update={"final_video_state": "PICKED_UP", "final_state_reason": "CONFIRMED_BY_LATE_FRAMES", "is_complete_coverage": True})
    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert rec.last_seen_sec == 5.53
    assert rec.track_expired_sec == 13.53
    assert rec.first_confirmed_absent_sec == 13.53
    assert rec.final_video_state == "PICKED_UP"

    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "picked up" in desc.lower()


def run_all() -> None:
    tests = [
        test_01_valid_event_inside_chunk,
        test_02_event_starting_before_chunk_rejected,
        test_03_event_ending_after_chunk_rejected,
        test_04_event_exact_chunk_boundaries_accepted,
        test_05_and_07_multi_chunk_global_reconstruction_and_no_leakage,
        test_06_retry_correction_includes_chunk_bounds,
        test_08_picked_up_and_disappearance_time_separation,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Cross-Chunk Temporal Validation & Disappearance tests passed.")


if __name__ == "__main__":
    run_all()
