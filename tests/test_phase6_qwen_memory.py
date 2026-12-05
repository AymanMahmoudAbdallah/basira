"""Phase 6 Regression Tests: Dual-T4 Memory Management, Device Routing & Adaptive Chunked Qwen Inference.

Tests run using deterministic fake model/torch stubs in CPU environments.
They do NOT claim real CUDA/Qwen2.5-VL-7B-Instruct GPU execution.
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
from app.schemas.understanding import SelectedClipSegment, SelectedFrameMeta
from app.services.clip_selector import SelectedFramePayload
from app.services.vlm_service import QwenVLMService


def _make_frames(n: int) -> list[SelectedFramePayload]:
    out = []
    for i in range(n):
        bgr = np.full((64, 96, 3), 50 + i * 5, dtype=np.uint8)
        meta = SelectedFrameMeta(
            frame_idx=i * 3,
            timestamp_sec=round(i * 0.5, 2),
            width=96,
            height=64,
            reason="event_window",
            segment_id="seg_0",
            event_ids=["evt_1"],
            priority=1.0,
            selection_role="context",
        )
        out.append(SelectedFramePayload(meta=meta, frame_bgr=bgr))
    return out


def _make_fake_service(
    chunk_size: int = 4,
    min_chunk_size: int = 1,
    max_oom_retries: int = 3,
    fail_until_chunk_le: int = 4,
    always_oom: bool = False,
):
    cfg = Phase2Config(
        allow_mock_vlm_fallback=False,
        vlm_chunk_size=chunk_size,
        vlm_min_chunk_size=min_chunk_size,
        vlm_max_oom_retries=max_oom_retries,
        vlm_max_image_side=448,
    )
    svc = QwenVLMService(cfg)

    class FakeOOM(RuntimeError):
        pass

    class FakeCUDA:
        OutOfMemoryError = FakeOOM
        sync_calls = 0
        empty_cache_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 2

        @staticmethod
        def get_device_properties(idx: int):
            return SimpleNamespace(total_memory=15 * (1024 ** 3))

        @classmethod
        def synchronize(cls) -> None:
            cls.sync_calls += 1

        @classmethod
        def empty_cache(cls) -> None:
            cls.empty_cache_calls += 1

    svc._torch = SimpleNamespace(cuda=FakeCUDA)

    class FakeInputs(dict):
        def __init__(self, n_imgs: int):
            super().__init__(input_ids=SimpleNamespace(shape=(1, 10)))
            self.n_imgs = n_imgs
            self.routed_to = None

        def to(self, dev):
            self.routed_to = dev
            return self

    class FakeModel:
        device = "cuda:0"
        hf_device_map = {
            "model.visual": 0,
            "model.language_model.embed_tokens": 0,
            "model.language_model.layers.0": 0,
            "model.language_model.layers.20": 1,
            "lm_head": 1,
        }

        @staticmethod
        def get_input_embeddings():
            return SimpleNamespace(weight=SimpleNamespace(device="cuda:0"))

    svc._model = FakeModel()
    svc._processor = SimpleNamespace()
    routed_devices = []
    chunk_calls = []

    def fake_infer_single(target_class, temporal_events, chunk_frames, context_summary, max_side):
        chunk_calls.append((len(chunk_frames), max_side))
        inp = FakeInputs(len(chunk_frames))
        routed_devices.append(inp.to(svc._get_input_device()).routed_to)
        try:
            if always_oom or len(chunk_frames) > fail_until_chunk_le:
                raise FakeOOM("CUDA out of memory.")
            first_f = chunk_frames[0]
            last_f = chunk_frames[-1]
            payload = {
                "initial_visible_state": f"Visible at {first_f.meta.timestamp_sec:.2f}s.",
                "important_interactions": f"Interaction check at {first_f.meta.timestamp_sec:.2f}s.",
                "movement_summary": f"Observed {len(chunk_frames)} frames up to {last_f.meta.timestamp_sec:.2f}s.",
                "pickup_or_placement_assessment": "Not confirmed.",
                "last_visible_state": f"Last seen at {last_f.meta.timestamp_sec:.2f}s.",
                "uncertain_periods": "None noted.",
                "frame_observations": [
                    {
                        "raw_frame_idx": f.meta.frame_idx,
                        "timestamp_sec": f.meta.timestamp_sec,
                        "visible_objects": [target_class],
                        "visual_observations": f"Obs {f.meta.frame_idx}",
                        "uncertainties": [],
                    }
                    for f in chunk_frames
                ],
                "cross_frame_observations": [
                    {
                        "observation_type": "state_change",
                        "first_seen_sec": first_f.meta.timestamp_sec,
                        "last_seen_sec": last_f.meta.timestamp_sec,
                        "observed_frame_indices": [f.meta.frame_idx for f in chunk_frames],
                        "observed_timestamps_sec": [f.meta.timestamp_sec for f in chunk_frames],
                        "description": "Consistent target state.",
                        "uncertainty": "observed",
                    }
                ],
            }
            from app.services.vlm_service import _parse_vlm_json
            return _parse_vlm_json(json.dumps(payload), cfg.vlm_model_id, target_class, chunk_frames)
        finally:
            svc._cleanup_cuda_memory()

    svc._infer_single_chunk = fake_infer_single  # type: ignore[method-assign]
    return svc, FakeCUDA, routed_devices, chunk_calls


def test_device_map_and_max_memory_and_no_duplicate_load() -> None:
    svc, fake_cuda, _, _ = _make_fake_service()
    dmap = svc.get_device_map_summary()
    assert dmap["loaded"] is True
    assert dmap["input_device"] == "cuda:0"
    assert dmap["device_counts"]["0"] == 3
    assert dmap["device_counts"]["1"] == 2

    max_mem = svc._build_max_memory(svc._torch)
    assert max_mem == {0: "12288MiB", 1: "12288MiB"}

    # Calling load() when _model is already loaded must not reload
    svc.load_count = 1
    svc.load()
    assert svc.load_count == 1
    print("[PASS] test_device_map_and_max_memory_and_no_duplicate_load")


def test_chunked_inference_preserves_all_frames_and_metadata() -> None:
    svc, fake_cuda, routed, calls = _make_fake_service(chunk_size=4, fail_until_chunk_le=4)
    frames = _make_frames(10)
    seg = SelectedClipSegment(
        segment_id="seg_0",
        start_sec=0.0,
        end_sec=4.5,
        reason="test",
        event_ids=["evt_1"],
        priority=1.0,
        allocated_frames=10,
    )
    res = svc.analyze_segments("Laptop", [], [seg], frames)

    assert not res.is_mock_vlm
    assert res.is_valid_structured
    assert all(r == "cuda:0" for r in routed)
    assert [c[0] for c in calls] == [4, 4, 2]
    assert fake_cuda.empty_cache_calls >= 3
    assert [fo.raw_frame_idx for fo in res.frame_observations] == [f.meta.frame_idx for f in frames]
    assert len(res.frame_observations) == len({fo.raw_frame_idx for fo in res.frame_observations})
    assert svc.last_run_stats["retry_count"] == 0
    print("[PASS] test_chunked_inference_preserves_all_frames_and_metadata")


def test_oom_retry_reduces_chunk_size_and_enforces_limit() -> None:
    # 1) Succeeds after reducing chunk_size 4 -> 2
    svc, fake_cuda, _, calls = _make_fake_service(chunk_size=4, fail_until_chunk_le=2, max_oom_retries=3)
    frames = _make_frames(4)
    res = svc.analyze_segments("Laptop", [], [], frames)
    assert res.is_valid_structured
    assert svc.last_run_stats["retry_count"] == 1
    assert calls[0][0] == 4 and calls[1][0] == 2 and calls[2][0] == 2
    assert len(res.frame_observations) == 4
    assert fake_cuda.empty_cache_calls >= 3

    # 2) Exhausts retry limit and raises RuntimeError without mock fallback
    svc_fail, _, _, _ = _make_fake_service(chunk_size=4, always_oom=True, max_oom_retries=2)
    raised = False
    try:
        svc_fail.analyze_segments("Laptop", [], [], frames)
    except RuntimeError as exc:
        raised = "Attempted configs" in str(exc)
    assert raised, "Expected RuntimeError with attempted configs when retries exhausted"
    print("[PASS] test_oom_retry_reduces_chunk_size_and_enforces_limit")




def test_validation_diagnosis_stages_and_balanced_extraction() -> None:
    from app.services.vlm_service import _parse_vlm_json_with_diagnostics, _extract_json_candidate

    frames = _make_frames(2)

    # 1. Generation failure (empty)
    res_e, diag_e = _parse_vlm_json_with_diagnostics("", "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert not res_e.is_valid_structured
    assert diag_e["failure_stage"] == "generation_failure"
    assert diag_e["raw_response"] == ""

    # 2. JSON extraction failure (no braces)
    res_x, diag_x = _parse_vlm_json_with_diagnostics("No json here at all.", "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert not res_x.is_valid_structured
    assert diag_x["failure_stage"] == "json_extraction_failure"
    assert diag_x["extracted_json_candidate"] is None

    # 3. JSON syntax failure (truncated mid-JSON) preserves extracted candidate
    trunc = '{"initial_visible_state": "On desk", "important_interactions": "None'
    res_s, diag_s = _parse_vlm_json_with_diagnostics(trunc, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert not res_s.is_valid_structured
    assert diag_s["failure_stage"] == "json_syntax_failure"
    assert diag_s["extraction_method"] == "unclosed_brace_truncated"
    assert diag_s["extracted_json_candidate"] == trunc
    assert diag_s["json_parse_ok"] is False

    # 4. Balanced extraction ignores trailing prose with braces
    valid_obj = {
        "initial_visible_state": "On desk",
        "important_interactions": "None",
        "movement_summary": "Static",
        "pickup_or_placement_assessment": "Not picked up",
        "last_visible_state": "On desk",
        "uncertain_periods": "None",
        "frame_observations": [],
        "cross_frame_observations": [],
    }
    noisy = f"Output: {json.dumps(valid_obj)} Note: {{extra_brace_in_prose}}"
    cand, method = _extract_json_candidate(noisy)
    assert method == "balanced_brace"
    res_ok, diag_ok = _parse_vlm_json_with_diagnostics(noisy, "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert res_ok.is_valid_structured
    assert diag_ok["failure_stage"] is None
    assert diag_ok["pydantic_valid"] is True

    # 5. Missing required fields vs invalid types vs semantic validation
    miss = dict(valid_obj)
    del miss["important_interactions"]
    _, diag_m = _parse_vlm_json_with_diagnostics(json.dumps(miss), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert diag_m["failure_stage"] == "missing_required_fields"

    wrong_t = dict(valid_obj, initial_visible_state=123)
    _, diag_t = _parse_vlm_json_with_diagnostics(json.dumps(wrong_t), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert diag_t["failure_stage"] == "invalid_field_types"

    sem = dict(valid_obj, frame_observations=[{"raw_frame_idx": 999, "timestamp_sec": 0.5}])
    _, diag_sem = _parse_vlm_json_with_diagnostics(json.dumps(sem), "Qwen/Qwen2.5-VL-7B-Instruct", "Laptop", frames)
    assert diag_sem["failure_stage"] == "semantic_validation_failure"
    print("[PASS] test_validation_diagnosis_stages_and_balanced_extraction")


def test_device_map_embedding_vs_first_entry_and_event_scoping() -> None:
    from app.schemas.understanding import TemporalEvent
    from app.services.vlm_service import _filter_events_for_frames

    svc, _, _, _ = _make_fake_service()
    # Put model.visual (first entry) on GPU 1, while embed_tokens is on GPU 0
    svc._model.hf_device_map = {
        "model.visual": 1,
        "model.language_model.embed_tokens": 0,
        "lm_head": 1,
    }
    dmap = svc.get_device_map_summary()
    assert dmap["first_hf_device_map_device"] == "1"
    assert dmap["embedding_device"] == "cuda:0"
    assert dmap["input_device"] == "cuda:0"

    frames = _make_frames(2)  # 0.0s, 0.5s
    ev_in = TemporalEvent(event_id="e1", event_type="FIRST_APPEARANCE", timestamp_sec=0.2, confidence=0.9, uncertainty="observed")
    ev_out = TemporalEvent(event_id="e2", event_type="DISAPPEARANCE", timestamp_sec=12.0, confidence=0.9, uncertainty="observed")
    scoped = _filter_events_for_frames([ev_in, ev_out], frames)
    assert [e.event_id for e in scoped] == ["e1"]
    print("[PASS] test_device_map_embedding_vs_first_entry_and_event_scoping")


if __name__ == "__main__":
    test_device_map_and_max_memory_and_no_duplicate_load()
    test_chunked_inference_preserves_all_frames_and_metadata()
    test_oom_retry_reduces_chunk_size_and_enforces_limit()
    test_validation_diagnosis_stages_and_balanced_extraction()
    test_device_map_embedding_vs_first_entry_and_event_scoping()
    print("\nAll 5 Phase 6 Qwen memory & chunking regression tests passed.")
