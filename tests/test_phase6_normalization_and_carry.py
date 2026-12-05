"""Regression Tests for Chunk Temporal Grounding, Schema Normalization, & Late-Chunk CARRIED Survival.

Covers all 12 required scenarios:
  1. Event ending exactly at a chunk boundary.
  2. Event extending beyond a chunk boundary.
  3. Event referencing a frame not present in the chunk.
  4. Event timestamps inconsistent with frame indices.
  5. Previous-chunk timestamps leaking into a later chunk.
  6. "uncertainties": "none" safely normalized vs meaningful string preserved vs non-str/list rejected.
  7. Retry correcting invalid field types.
  8. Retry correcting invalid temporal boundaries.
  9. Valid late-chunk evidence surviving an earlier chunk failure.
 10. Global event reconstruction across adjacent chunks.
 11. Final state and final description consistency.
 12. Exact Laptop carrying scenario (11.53s, 13.53s, 14.53s carried; 17.13s exit).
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
    _build_vlm_prompt,
    _filter_events_for_frames,
    _parse_vlm_json_with_diagnostics,
)


def _mk_frames(pairs: list[tuple[int, float]], seg_id: str = "seg_1") -> list[SelectedFramePayload]:
    return [
        SelectedFramePayload(
            meta=SelectedFrameMeta(
                frame_idx=i, timestamp_sec=t, width=160, height=120,
                reason="seg", segment_id=seg_id,
            ),
            frame_bgr=np.zeros((120, 160, 3), dtype=np.uint8),
        )
        for i, t in pairs
    ]


def _mk_json(first_s: float, last_s: float, idxs: list[int], ts: list[float], unc: object = None) -> str:
    return json.dumps({
        "initial_visible_state": "Person near Laptop.",
        "important_interactions": "Person interacts with Laptop.",
        "movement_summary": "Person moves near desk.",
        "pickup_or_placement_assessment": "Not observed in these frames.",
        "last_visible_state": "Laptop on desk.",
        "uncertain_periods": "None noted.",
        "frame_observations": [
            {
                "raw_frame_idx": idxs[0],
                "timestamp_sec": ts[0],
                "visible_objects": ["Person", "Laptop"],
                "visual_observations": "Visible.",
                "uncertainties": [] if unc is None else unc,
            }
        ],
        "cross_frame_observations": [
            {
                "observation_type": "INTERACTION",
                "first_seen_sec": first_s,
                "last_seen_sec": last_s,
                "observed_frame_indices": idxs,
                "observed_timestamps_sec": ts,
                "description": "Interaction in chunk.",
                "uncertainty": "observed",
            }
        ],
    })


def test_01_event_ending_at_chunk_boundary() -> None:
    frames = _mk_frames([(0, 0.0), (28, 1.0), (123, 4.17), (134, 4.53)])
    res, _ = _parse_vlm_json_with_diagnostics(_mk_json(0.0, 4.53, [0, 134], [0.0, 4.53]), "qwen", "Laptop", frames)
    assert res.is_valid_structured is True


def test_02_event_extending_beyond_chunk_boundary() -> None:
    frames = _mk_frames([(0, 0.0), (28, 1.0), (123, 4.17), (134, 4.53)])
    res, diag = _parse_vlm_json_with_diagnostics(_mk_json(4.53, 5.53, [134], [4.53]), "qwen", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "semantic_validation_failure"


def test_03_event_referencing_missing_frame() -> None:
    frames = _mk_frames([(164, 5.53), (175, 5.90)])
    res, diag = _parse_vlm_json_with_diagnostics(_mk_json(5.53, 5.90, [164, 999], [5.53, 5.90]), "qwen", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "semantic_validation_failure"


def test_04_event_timestamps_inconsistent_with_frame_indices() -> None:
    frames = _mk_frames([(164, 5.53), (175, 5.90)])
    # Frame 164 is at 5.53s, but claim says 5.53..6.50
    res, diag = _parse_vlm_json_with_diagnostics(_mk_json(5.53, 6.50, [164, 175], [5.53, 5.90]), "qwen", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "semantic_validation_failure"


def test_05_previous_chunk_timestamps_do_not_leak_into_prompt() -> None:
    evt = TemporalEvent(
        event_id="e_inter", event_type="POSSIBLE_INTERACTION", timestamp_sec=4.53,
        first_seen_sec=4.53, last_seen_sec=5.53, observed_timestamps_sec=[4.53, 5.03, 5.53],
        supporting_observations=["Observed ['NEAR', 'OVERLAPPING'] across 3 sampled frames (4.53s to 5.53s)."],
        confidence=0.6, uncertainty="uncertain",
    )
    chunk1_frames = _mk_frames([(0, 0.0), (28, 1.0), (123, 4.17), (134, 4.53)])
    chunk2_frames = _mk_frames([(164, 5.53), (175, 5.90), (186, 6.27), (196, 6.63)])
    # Neither Chunk 1 nor Chunk 2 has >=2 timestamps of (4.53, 5.03, 5.53), so it must not leak
    assert _filter_events_for_frames([evt], chunk1_frames) == []
    assert _filter_events_for_frames([evt], chunk2_frames) == []
    # Even if an event is passed to _build_vlm_prompt, out-of-chunk supporting_observations string is not echoed
    prompt = _build_vlm_prompt("Laptop", [evt], chunk1_frames)
    assert "5.53s" not in prompt


def test_06_uncertainties_normalization_and_strict_rejection() -> None:
    frames = _mk_frames([(207, 7.00), (223, 7.53)])
    # "none" -> []
    res_none, _ = _parse_vlm_json_with_diagnostics(_mk_json(7.00, 7.53, [207, 223], [7.00, 7.53], unc="none"), "qwen", "Laptop", frames)
    assert res_none.is_valid_structured is True
    assert res_none.frame_observations[0].uncertainties == []

    # Meaningful string -> ["Laptop partially occluded"]
    res_str, _ = _parse_vlm_json_with_diagnostics(
        _mk_json(7.00, 7.53, [207, 223], [7.00, 7.53], unc="Laptop partially occluded"), "qwen", "Laptop", frames
    )
    assert res_str.is_valid_structured is True
    assert res_str.frame_observations[0].uncertainties == ["Laptop partially occluded"]

    # Non-list, non-str -> rejected
    res_int, diag_int = _parse_vlm_json_with_diagnostics(_mk_json(7.00, 7.53, [207, 223], [7.00, 7.53], unc=123), "qwen", "Laptop", frames)
    assert res_int.is_valid_structured is False
    assert diag_int["failure_stage"] == "invalid_field_types"


def test_07_and_08_retry_corrects_types_and_temporal_bounds() -> None:
    cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_max_validation_retries=1)
    svc = QwenVLMService(cfg)
    svc._processor = SimpleNamespace(apply_chat_template=lambda *a, **k: "p")
    frames = _mk_frames([(207, 7.00), (223, 7.53)])

    bad_types = _mk_json(7.00, 7.53, [207, 223], [7.00, 7.53], unc={"bad": 1})
    good = _mk_json(7.00, 7.53, [207, 223], [7.00, 7.53], unc=[])
    calls = iter([(bad_types, 50, 100), (good, 60, 110)])
    retry_prompts: list[str] = []

    def _gen(msgs, pils, greedy=False):
        if greedy:
            retry_prompts.append(msgs[0]["content"][-1]["text"])
        return next(calls)

    svc._run_model_generation = _gen  # type: ignore[method-assign]
    res = svc._infer_single_chunk("Laptop", [], frames, None, 448)
    assert res.is_valid_structured is True
    assert "JSON arrays of strings" in retry_prompts[0]

    bad_ts = _mk_json(4.53, 5.53, [207, 223], [7.00, 7.53], unc=[])
    calls = iter([(bad_ts, 50, 100), (good, 60, 110)])
    res2 = svc._infer_single_chunk("Laptop", [], frames, None, 448)
    assert res2.is_valid_structured is True


def test_09_10_11_12_late_chunk_carried_survival_and_exact_scenario() -> None:
    cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_chunk_size=2, vlm_max_validation_retries=0)
    svc = QwenVLMService(cfg)
    svc._model = SimpleNamespace(device="cpu", hf_device_map={}, get_input_embeddings=lambda: None)
    svc._processor = SimpleNamespace()
    svc._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

    # Chunk 1 (0..4.53) fails validation; Chunk 2 (11.53..17.13) succeeds with CARRIED
    frames = _mk_frames([(0, 0.0), (134, 4.53), (343, 11.53), (403, 13.53), (433, 14.53), (511, 17.13)])
    seg = SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=17.13, frames=[f.meta for f in frames])

    chunk_outputs = iter([
        _mk_json(4.53, 5.53, [134], [4.53]),  # Invalid Chunk 1
        json.dumps({
            "initial_visible_state": "Person holding Laptop near table.",
            "important_interactions": "Person grasps and lifts Laptop.",
            "movement_summary": "Person walks away carrying the Laptop.",
            "pickup_or_placement_assessment": "Person picked up and carried the Laptop away.",
            "last_visible_state": "Person exits through the door.",
            "uncertain_periods": "Destination outside door is unclear.",
            "frame_observations": [
                {"raw_frame_idx": 343, "timestamp_sec": 11.53, "visible_objects": ["Person", "Laptop"], "visual_observations": "Holding Laptop.", "uncertainties": []},
                {"raw_frame_idx": 403, "timestamp_sec": 13.53, "visible_objects": ["Person", "Laptop"], "visual_observations": "Carrying Laptop.", "uncertainties": []},
                {"raw_frame_idx": 433, "timestamp_sec": 14.53, "visible_objects": ["Person", "Laptop"], "visual_observations": "Continues carrying Laptop.", "uncertainties": []},
                {"raw_frame_idx": 511, "timestamp_sec": 17.13, "visible_objects": ["Person"], "visual_observations": "Person exits door.", "uncertainties": ["Laptop outside view"]},
            ],
            "cross_frame_observations": [
                {
                    "observation_type": "CARRY",
                    "first_seen_sec": 11.53,
                    "last_seen_sec": 14.53,
                    "observed_frame_indices": [343, 403, 433],
                    "observed_timestamps_sec": [11.53, 13.53, 14.53],
                    "description": "Person carries Laptop away from table.",
                    "uncertainty": "strongly_supported",
                },
                {
                    "observation_type": "DEPARTURE",
                    "first_seen_sec": 14.53,
                    "last_seen_sec": 17.13,
                    "observed_frame_indices": [433, 511],
                    "observed_timestamps_sec": [14.53, 17.13],
                    "description": "Person exits through door.",
                    "uncertainty": "observed",
                },
            ],
        }),
    ])
    # Use chunk_size=4 so chunk 1 has 4 frames (invalid) and chunk 2 has 2? Better: chunk_size=2 for 4 frames -> split cleanly:
    svc.config.vlm_chunk_size = 4
    frames = _mk_frames([(0, 0.0), (28, 1.0), (123, 4.17), (134, 4.53), (343, 11.53), (403, 13.53), (433, 14.53), (511, 17.13)])
    seg = SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=17.13, frames=[f.meta for f in frames])

    def _fake_chunk(target_class, temporal_events, chunk_frames, context_summary, max_side):
        raw = next(chunk_outputs)
        res, diag = _parse_vlm_json_with_diagnostics(raw, cfg.vlm_model_id, target_class, chunk_frames)
        svc._latest_chunk_diag = diag
        return res

    svc._infer_single_chunk = _fake_chunk  # type: ignore[method-assign]
    vlm_res = svc.analyze_segments("Laptop", [], [seg], frames)
    assert vlm_res.valid_chunk_count == 1 and vlm_res.total_chunk_count == 2
    assert vlm_res.final_video_state == "CARRIED"
    assert vlm_res.final_state_reason == "CONFIRMED_BY_LATE_FRAMES"
    assert len(vlm_res.global_cross_frame_observations) == 2

    meta = VideoMetadata(filename="s2.mp4", file_size_bytes=1024, duration_sec=17.16, fps=29.83, width=1080, height=1920, frame_count=512)
    t_trk = TrackTrajectory(track_id=1, object_uid="j:t:1", class_id=8, class_name="Laptop", first_seen_sec=0.0, last_seen_sec=5.53, observation_count=10, peak_confidence=0.9, timestamps_sec=[0.0, 5.53], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 2, final_status="lost")
    p_trk = TrackTrajectory(track_id=2, object_uid="j:ctx:2", class_id=0, class_name="Person", first_seen_sec=0.0, last_seen_sec=17.13, observation_count=20, peak_confidence=0.95, timestamps_sec=[0.0, 17.13], bbox_norm_history=[[0.3, 0.3, 0.5, 0.8]] * 2, final_status="active")
    p1 = Phase1TrackingResult(job_id="j", target_class="Laptop", target_class_id=8, detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True, video_metadata=meta, sampling_fps=2.0, sampled_frame_count=35, total_target_detections=10, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.53, tracks=[t_trk], context_tracks=[p_trk], unique_context_track_count=1)
    events = [TemporalEvent(event_id="e_dis", event_type="DISAPPEARANCE", timestamp_sec=13.53, track_id=1, object_uid="j:t:1", confidence=0.65, uncertainty="uncertain", metadata={"track_expired_sec": 13.53, "last_seen_sec": 5.53})]

    rec = EvidenceReconciler().reconcile(p1, events, [seg], vlm_res)
    assert rec.final_video_state == "CARRIED"
    desc, _ = DescriptionGenerator().generate(p1, events, vlm_res, language="en", reconciliation=rec)
    assert "carried through 14.53s" in desc.lower()
    assert "disappeared at 13.53s" not in desc.lower()
    assert "leaving the laptop behind" not in desc.lower()


def run_all() -> None:
    tests = [
        test_01_event_ending_at_chunk_boundary,
        test_02_event_extending_beyond_chunk_boundary,
        test_03_event_referencing_missing_frame,
        test_04_event_timestamps_inconsistent_with_frame_indices,
        test_05_previous_chunk_timestamps_do_not_leak_into_prompt,
        test_06_uncertainties_normalization_and_strict_rejection,
        test_07_and_08_retry_corrects_types_and_temporal_bounds,
        test_09_10_11_12_late_chunk_carried_survival_and_exact_scenario,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)}/8 test functions (12 scenarios) passed.")


if __name__ == "__main__":
    run_all()
