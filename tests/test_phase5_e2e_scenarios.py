"""End-to-End Structured Output, Reconciliation & Description Test Suite (10 Required Scenarios).

Tests the complete path from QwenVLMService generation/parsing/repair/regeneration
through Pydantic validation, EvidenceReconciler, and DescriptionGenerator.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.schemas.result import Phase1TrackingResult, TrackTrajectory
from app.schemas.understanding import (
    SelectedClipSegment,
    SelectedFrameMeta,
    TemporalEvent,
)
from app.schemas.video import VideoMetadata
from app.services.clip_selector import SelectedFramePayload
from app.services.description_generator import DescriptionGenerator
from app.services.detection_service import MockDetectionService
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.pipeline_understanding import run_phase2_understanding
from app.services.vlm_service import (
    QwenVLMService,
    _parse_vlm_json_with_diagnostics,
)


def _make_frames() -> list[SelectedFramePayload]:
    frames = []
    for idx, ts in [(0, 0.0), (15, 2.5), (30, 5.0)]:
        bgr = np.full((120, 160, 3), 80 + idx, dtype=np.uint8)
        frames.append(SelectedFramePayload(
            meta=SelectedFrameMeta(
                frame_idx=idx, timestamp_sec=ts, width=160, height=120,
                reason="event", segment_id="seg_1", event_ids=["e1"], selection_role="onset",
            ),
            frame_bgr=bgr,
        ))
    return frames


def _make_p1_and_events(with_person: bool = True, with_disappearance: bool = False):
    meta = VideoMetadata(
        filename="test.mp4", file_size_bytes=1024, duration_sec=10.0,
        fps=10.0, width=160, height=120, frame_count=100,
    )
    t_trk = TrackTrajectory(
        track_id=1, object_uid="job1:t:1", class_id=8, class_name="Laptop",
        first_seen_sec=0.0, last_seen_sec=5.0, observation_count=6, peak_confidence=0.92,
        timestamps_sec=[0.0, 2.5, 5.0], bbox_norm_history=[[0.4, 0.4, 0.6, 0.6]] * 3,
        final_status="lost" if with_disappearance else "active",
    )
    ctx_tracks = []
    events = [
        TemporalEvent(
            event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.0,
            track_id=1, object_uid="job1:t:1", confidence=0.92, uncertainty="observed",
        ),
    ]
    if with_person:
        ctx_tracks.append(TrackTrajectory(
            track_id=2, object_uid="job1:ctx:2", class_id=0, class_name="Person",
            first_seen_sec=1.5, last_seen_sec=5.0, observation_count=5, peak_confidence=0.90,
            timestamps_sec=[1.5, 2.5, 5.0], bbox_norm_history=[[0.3, 0.3, 0.5, 0.7]] * 3,
            final_status="active",
        ))
        events.append(TemporalEvent(
            event_id="e2", event_type="POSSIBLE_INTERACTION", timestamp_sec=2.5,
            track_id=1, object_uid="job1:t:1", subject_uid="job1:ctx:2",
            confidence=0.60, uncertainty="uncertain",
        ))
    if with_disappearance:
        events.append(TemporalEvent(
            event_id="e3", event_type="POSSIBLE_DISAPPEARANCE", timestamp_sec=5.0,
            track_id=1, object_uid="job1:t:1", confidence=0.65, uncertainty="uncertain",
        ))
    p1 = Phase1TrackingResult(
        job_id="job1", target_class="Laptop", target_class_id=8,
        detector_backend="mock_detector", tracker_backend="fallback_iou", is_mock_inference=True,
        video_metadata=meta, sampling_fps=2.0, sampled_frame_count=20,
        total_target_detections=6, unique_track_count=1, first_seen_sec=0.0, last_seen_sec=5.0,
        tracks=[t_trk], context_tracks=ctx_tracks, unique_context_track_count=len(ctx_tracks),
    )
    segs = [SelectedClipSegment(segment_id="seg_1", start_sec=0.0, end_sec=5.0, frames=[f.meta for f in _make_frames()])]
    return p1, events, segs


def _valid_payload_dict() -> dict:
    return {
        "initial_visible_state": "The Laptop is open on the desk at 0.00s.",
        "important_interactions": "A person approaches and lifts the Laptop at 2.50s.",
        "movement_summary": "The Laptop moves from the desk into the person's hands.",
        "pickup_or_placement_assessment": "The person picked up the Laptop at 2.50s.",
        "last_visible_state": "The Laptop is carried away by 5.00s.",
        "uncertain_periods": "Exact hand contact between 2.50s and 5.00s is brief.",
        "frame_observations": [
            {"raw_frame_idx": 0, "timestamp_sec": 0.0, "visible_objects": ["Laptop"], "visual_observations": "Open on desk.", "uncertainties": []},
            {"raw_frame_idx": 15, "timestamp_sec": 2.5, "visible_objects": ["Person", "Laptop"], "visual_observations": "Person lifting Laptop.", "uncertainties": []},
            {"raw_frame_idx": 30, "timestamp_sec": 5.0, "visible_objects": ["Person"], "visual_observations": "Desk is empty.", "uncertainties": []},
        ],
        "cross_frame_observations": [
            {
                "observation_type": "pickup_and_carry",
                "first_seen_sec": 0.0,
                "last_seen_sec": 5.0,
                "observed_frame_indices": [0, 15, 30],
                "observed_timestamps_sec": [0.0, 2.5, 5.0],
                "description": "Laptop transitioned from desk to person.",
                "uncertainty": "strongly_supported",
            }
        ],
    }


def test_01_valid_vlm_json_complete_fields() -> None:
    frames = _make_frames()
    res, diag = _parse_vlm_json_with_diagnostics(
        json.dumps(_valid_payload_dict()), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames
    )
    assert res.is_valid_structured is True
    assert res.validation_errors == []
    assert diag["failure_stage"] is None
    assert diag["pydantic_valid"] is True
    assert len(res.frame_observations) == 3
    assert len(res.cross_frame_observations) == 1


def test_02_malformed_json_repair_and_regeneration() -> None:
    frames = _make_frames()
    # 2a. Unrecoverable truncated JSON remains invalid and preserves raw response
    truncated = '{"initial_visible_state": "Open on desk", "important_interactions": "Person'
    res_t, diag_t = _parse_vlm_json_with_diagnostics(truncated, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_t.is_valid_structured is False
    assert diag_t["failure_stage"] == "json_syntax_failure"
    assert diag_t["repair_succeeded"] is False
    assert res_t.raw_response == truncated

    # 2b. Controlled trailing-comma repair succeeds without fabricating content
    trailing = json.dumps(_valid_payload_dict()).replace('"uncertainties": []}', '"uncertainties": [],}')
    res_r, diag_r = _parse_vlm_json_with_diagnostics(trailing, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_r.is_valid_structured is True
    assert diag_r["repair_attempted"] is True
    assert diag_r["repair_succeeded"] is True

    # 2c. Validation-aware regeneration in QwenVLMService recovers from malformed attempt 0
    cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_max_validation_retries=1)
    svc = QwenVLMService(cfg)
    svc._processor = SimpleNamespace(
        apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True: "prompt",
        __call__=lambda **kw: {"input_ids": np.zeros((1, 5), dtype=np.int64)},
    )
    responses = iter([
        (truncated, 10, 512),
        (json.dumps(_valid_payload_dict()), 15, 220),
    ])
    svc._run_model_generation = lambda msgs, pils, greedy=False: next(responses)  # type: ignore[method-assign]
    svc._processor = lambda **kw: {"input_ids": np.zeros((1, 5), dtype=np.int64)}  # noqa
    svc._processor = SimpleNamespace(apply_chat_template=lambda *a, **k: "p")
    res_regen = svc._infer_single_chunk("Laptop", [], frames, None, 448)
    assert res_regen.is_valid_structured is True
    assert svc._latest_chunk_diag["validation_retries_used"] == 1


def test_03_valid_json_missing_required_fields() -> None:
    frames = _make_frames()
    p = _valid_payload_dict()
    del p["movement_summary"]
    res, diag = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "missing_required_fields"
    assert any("movement_summary" in e for e in res.validation_errors)


def test_04_incorrect_nested_field_types() -> None:
    frames = _make_frames()
    p = _valid_payload_dict()
    p["frame_observations"][0]["visible_objects"] = "Laptop"  # should be list
    p["cross_frame_observations"][0]["observed_frame_indices"] = "0,15"  # should be list
    res, diag = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "invalid_field_types"
    assert len(res.validation_errors) >= 2


def test_05_unsupported_object_interaction_claim() -> None:
    p1, events, segs = _make_p1_and_events(with_person=False, with_disappearance=False)
    frames = _make_frames()
    res, _ = _parse_vlm_json_with_diagnostics(json.dumps(_valid_payload_dict()), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is True

    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert any(c.conflict_type == "unsupported_vlm_interaction_claim" for c in rec.conflicts)
    assert rec.overall_certainty == "uncertain"
    assert rec.rejected_vlm_claims

    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "picked up the Laptop" not in desc
    assert "unresolved uncertainty" in desc.lower()


def test_06_object_disappearance_without_confirmed_pickup() -> None:
    p1, events, segs = _make_p1_and_events(with_person=True, with_disappearance=True)
    frames = _make_frames()
    p = _valid_payload_dict()
    p["important_interactions"] = "A person was near the desk, but contact with the Laptop cannot be confirmed."
    p["pickup_or_placement_assessment"] = "Pickup cannot be confirmed from the available frames."
    p["last_visible_state"] = "The Laptop is not visible in the final frame at 5.00s."
    res, _ = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)

    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert "e3" in rec.uncertain_event_ids
    assert "e3" not in rec.supported_event_ids
    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "cannot be confirmed" in desc.lower()
    assert "stole" not in desc.lower()


def test_07_contradictory_tracking_and_vlm_evidence() -> None:
    p1, events, segs = _make_p1_and_events(with_person=True, with_disappearance=False)
    frames = _make_frames()
    p = _valid_payload_dict()
    p["important_interactions"] = "No interaction occurred; the Laptop remained untouched."
    p["pickup_or_placement_assessment"] = "Not picked up."
    res, _ = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)

    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert any(c.conflict_type == "event_contradicted_by_vlm" for c in rec.conflicts)
    assert rec.overall_certainty == "uncertain"
    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "unresolved uncertainty" in desc.lower()


def test_08_missing_initial_visible_state() -> None:
    p1, events, segs = _make_p1_and_events(with_person=True, with_disappearance=True)
    frames = _make_frames()
    p = _valid_payload_dict()
    del p["initial_visible_state"]
    res, diag = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "missing_required_fields"

    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert any(c.conflict_type == "vlm_validation_failure" for c in rec.conflicts)
    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "validation failed: initial state unavailable" not in desc.lower()
    assert "could not be validated" in desc.lower() or "validation failed" in desc.lower()


def test_09_missing_important_interactions() -> None:
    p1, events, segs = _make_p1_and_events(with_person=True, with_disappearance=True)
    frames = _make_frames()
    p = _valid_payload_dict()
    del p["important_interactions"]
    res, diag = _parse_vlm_json_with_diagnostics(json.dumps(p), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res.is_valid_structured is False
    assert diag["failure_stage"] == "missing_required_fields"

    rec = EvidenceReconciler().reconcile(p1, events, segs, res)
    assert rec.overall_certainty == "uncertain"
    desc, _ = DescriptionGenerator().generate(p1, events, res, language="en", reconciliation=rec)
    assert "unresolved uncertainty" in desc.lower()


def test_10_complete_valid_end_to_end_video_analysis() -> None:
    with tempfile.TemporaryDirectory(prefix="basira_e2e_") as tmp:
        tmp_path = Path(tmp)
        vid_path = tmp_path / "e2e.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (320, 240))
        for _ in range(30):
            writer.write(np.full((240, 320, 3), 120, dtype=np.uint8))
        writer.release()

        p1_cfg = BasiraConfig(
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            storage_dir=tmp_path / "storage",
            allow_mock_fallback=True,
            tracker_type="fallback_iou",
        )
        p1_cfg.ensure_directories()
        p2_cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_max_validation_retries=0)

        from app.services.detection_service import FrameDetections
        class _DetStub:
            is_mock = True
            backend_name = "mock_detector"
            class_names = {8: "Laptop"}
            def resolve_target(self, target_class: str):
                return 8, "Laptop"
            def detect_frame(self, sampled_frame, target_class_id: int, canonical_class_name: str):
                det_item = {
                    "class_id": 8, "class_name": "Laptop", "confidence": 0.92,
                    "bbox": [80.0, 60.0, 200.0, 160.0], "bbox_norm": [0.25, 0.25, 0.625, 0.667],
                    "timestamp_sec": sampled_frame.timestamp_sec,
                    "sampled_frame_idx": sampled_frame.sampled_idx,
                    "raw_frame_idx": sampled_frame.raw_frame_idx,
                }
                return FrameDetections(
                    sampled_idx=sampled_frame.sampled_idx,
                    raw_frame_idx=sampled_frame.raw_frame_idx,
                    timestamp_sec=sampled_frame.timestamp_sec,
                    frame_shape=(240, 320),
                    candidates=[det_item],
                    context_candidates=[],
                    all_detections=[det_item],
                )
            def unload(self):
                return
        det = _DetStub()
        svc = QwenVLMService(p2_cfg)
        svc._model = SimpleNamespace(device="cpu", hf_device_map={}, get_input_embeddings=lambda: None)
        svc._processor = SimpleNamespace()
        svc._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

        def _fake_chunk(target_class, temporal_events, chunk_frames, context_summary, max_side):
            f0, f1 = chunk_frames[0], chunk_frames[-1]
            payload = {
                "initial_visible_state": f"The {target_class} is visible on the surface at {f0.meta.timestamp_sec:.2f}s.",
                "important_interactions": f"The {target_class} was observed across {len(chunk_frames)} frames.",
                "movement_summary": f"Observed {target_class} from {f0.meta.timestamp_sec:.2f}s to {f1.meta.timestamp_sec:.2f}s.",
                "pickup_or_placement_assessment": "No pickup confirmed.",
                "last_visible_state": f"The {target_class} remained visible at {f1.meta.timestamp_sec:.2f}s.",
                "uncertain_periods": "None noted.",
                "frame_observations": [
                    {"raw_frame_idx": f.meta.frame_idx, "timestamp_sec": f.meta.timestamp_sec, "visible_objects": [target_class], "visual_observations": "Visible.", "uncertainties": []}
                    for f in chunk_frames
                ],
                "cross_frame_observations": [],
            }
            res, diag = _parse_vlm_json_with_diagnostics(json.dumps(payload), p2_cfg.vlm_model_id, target_class, chunk_frames)
            svc._latest_chunk_diag = diag
            return res

        svc._infer_single_chunk = _fake_chunk  # type: ignore[method-assign]
        out = run_phase2_understanding(
            video_path=vid_path,
            target_class="Laptop",
            phase1_config=p1_cfg,
            phase2_config=p2_cfg,
            language="en",
            detector=det,
            vlm_service=svc,
        )
        assert out.vlm_analysis.is_valid_structured is True
        assert out.reconciliation is not None
        assert out.reconciliation.overall_certainty in ("observed", "partially_supported")
        assert len(out.evidence_claims) >= 1
        assert "Laptop" in out.final_description


def run_all() -> None:
    tests = [
        test_01_valid_vlm_json_complete_fields,
        test_02_malformed_json_repair_and_regeneration,
        test_03_valid_json_missing_required_fields,
        test_04_incorrect_nested_field_types,
        test_05_unsupported_object_interaction_claim,
        test_06_object_disappearance_without_confirmed_pickup,
        test_07_contradictory_tracking_and_vlm_evidence,
        test_08_missing_initial_visible_state,
        test_09_missing_important_interactions,
        test_10_complete_valid_end_to_end_video_analysis,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)}/10 End-to-End Structured Output & Reconciliation scenarios passed.")


if __name__ == "__main__":
    run_all()
