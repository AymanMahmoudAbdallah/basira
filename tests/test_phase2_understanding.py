"""Phase 2 Video Understanding Verification Suite.

Tests (clearly separated from real Qwen2.5-VL-7B-Instruct / YOLO best.pt inference):
1. TemporalEventExtractor: event translation, trajectory hypotheses, and strict uncertainty
   grounding (never claiming pickup/carrying/placement/theft from disappearance alone).
2. ClipSelector: pre/post context windows, overlapping segment merge, max_vlm_frames cap,
   timestamped frame extraction from synthetic MP4, and tracking-failure uniform fallback.
3. DescriptionGenerator: single chronological paragraph (English & Arabic), internal
   EvidenceClaim timestamp/event mappings, and zero-detection handling.
4. VLM Service Factory: strict RuntimeError when `allow_mock_vlm_fallback=False` and
   `transformers`/`torch` are unavailable.
5. End-to-end `run_phase2_understanding` on a synthetic MP4 using MockDetectionService + MockVLMService.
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

from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.schemas.result import Phase1TrackingResult, TrackTrajectory
from app.schemas.understanding import TemporalEvent, VLMAnalysisResult
from app.schemas.video import VideoMetadata
from app.services.clip_selector import ClipSelector
from app.services.description_generator import DescriptionGenerator
from app.services.detection_service import MockDetectionService
from app.services.event_extractor import TemporalEventExtractor
from app.services.pipeline_understanding import run_phase2_understanding
from app.services.vlm_service import MockVLMService, _build_qwen_messages, _resize_for_vlm, build_vlm_service


def _create_synthetic_video(
    out_path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    duration_sec: float = 4.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")
    total_frames = int(round(fps * duration_sec))
    try:
        for i in range(total_frames):
            frame = np.full((height, width, 3), 20, dtype=np.uint8)
            x1 = 25 + i * 5
            cv2.rectangle(frame, (x1, 40), (x1 + 50, 90), (230, 230, 230), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _sample_phase1_result() -> Phase1TrackingResult:
    meta = VideoMetadata(
        filename="sample.mp4",
        file_size_bytes=1024,
        width=320,
        height=240,
        fps=10.0,
        frame_count=40,
        duration_sec=4.0,
    )
    track = TrackTrajectory(
        object_uid="job123:track_1",
        track_id=1,
        class_id=9,
        class_name="Mobile Phone",
        first_seen_sec=0.5,
        last_seen_sec=3.0,
        observation_count=4,
        peak_confidence=0.91,
        timestamps_sec=[0.5, 1.5, 2.5, 3.0],
        # Moves up (pickup hypothesis), across (carried), and down away from edge (placement hypothesis)
        bbox_norm_history=[
            [0.20, 0.70, 0.30, 0.80],
            [0.35, 0.45, 0.45, 0.55],
            [0.55, 0.45, 0.65, 0.55],
            [0.65, 0.68, 0.75, 0.78],
        ],
        final_status="disappeared",
    )
    events = [
        {
            "event_id": "evt_1",
            "event_type": "OBJECT_APPEARED",
            "timestamp_sec": 0.5,
            "track_id": 1,
            "object_uid": "job123:track_1",
            "confidence": 0.91,
            "frame_id": 5,
            "metadata": {},
        },
        {
            "event_id": "evt_2",
            "event_type": "OBJECT_MOVED",
            "timestamp_sec": 1.5,
            "track_id": 1,
            "object_uid": "job123:track_1",
            "confidence": 0.89,
            "frame_id": 15,
            "metadata": {"displacement_norm": 0.29},
        },
        {
            "event_id": "evt_3",
            "event_type": "OBJECT_TEMPORARILY_LOST",
            "timestamp_sec": 2.0,
            "track_id": 1,
            "object_uid": "job123:track_1",
            "confidence": 0.70,
            "frame_id": 20,
            "metadata": {"cause_hint": "possible_occlusion"},
        },
        {
            "event_id": "evt_4",
            "event_type": "OBJECT_REAPPEARED",
            "timestamp_sec": 2.5,
            "track_id": 1,
            "object_uid": "job123:track_1",
            "confidence": 0.88,
            "frame_id": 25,
            "metadata": {},
        },
        {
            "event_id": "evt_5",
            "event_type": "OBJECT_DISAPPEARED",
            "timestamp_sec": 3.5,
            "track_id": 1,
            "object_uid": "job123:track_1",
            "confidence": 0.75,
            "frame_id": 35,
            "metadata": {},
        },
    ]
    return Phase1TrackingResult(
        job_id="job123",
        target_class="Mobile Phone",
        target_class_id=9,
        detector_backend="mock_detector",
        tracker_backend="fallback_iou",
        is_mock_inference=True,
        video_metadata=meta,
        sampling_fps=2.0,
        sampled_frame_count=8,
        total_target_detections=4,
        unique_track_count=1,
        first_seen_sec=0.5,
        last_seen_sec=3.0,
        tracks=[track],
        events=events,
    )


def test_temporal_event_extractor_grounding_and_hypotheses() -> None:
    cfg = Phase2Config()
    extractor = TemporalEventExtractor(cfg)
    p1 = _sample_phase1_result()
    events = extractor.extract(p1)

    types = [e.event_type for e in events]
    assert "FIRST_APPEARANCE" in types
    assert "MOVEMENT" in types
    assert "OCCLUSION" in types
    assert "REAPPEARANCE" in types
    assert "DISAPPEARANCE" in types
    assert "POSSIBLE_CARRIED" in types
    assert "POSSIBLE_PLACEMENT" in types

    # Chronological ordering
    timestamps = [e.timestamp_sec for e in events]
    assert timestamps == sorted(timestamps), "Events must be sorted chronologically"

    # Strict grounding: candidate action hypotheses must remain 'uncertain'
    for evt in events:
        if evt.event_type in ("POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "POSSIBLE_PLACEMENT", "OCCLUSION"):
            assert evt.uncertainty == "uncertain", f"{evt.event_type} must be marked uncertain"
        obs_text = " ".join(evt.supporting_observations).lower()
        assert "theft" not in obs_text and "stolen" not in obs_text

    # Disappearance from OBJECT_DISAPPEARED must also be marked uncertain
    dis_evts = [e for e in events if e.event_type == "DISAPPEARANCE"]
    assert dis_evts and dis_evts[0].uncertainty == "uncertain"


def test_clip_selector_windows_merge_budget_and_fallback() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_clip_"))
    try:
        video_path = _create_synthetic_video(tmp / "clip_test.mp4", fps=10.0, duration_sec=4.0)
        cfg = Phase2Config(
            pre_context_sec=0.5,
            post_context_sec=0.5,
            merge_gap_sec=0.3,
            max_vlm_frames=6,
            clip_sample_fps=4.0,
            fallback_frame_count=4,
        )
        selector = ClipSelector(cfg)
        p1 = _sample_phase1_result()
        events = TemporalEventExtractor(cfg).extract(p1)

        segments = selector.plan_segments(events, p1.video_metadata)
        assert len(segments) >= 1
        assert all(not s.is_fallback for s in segments)
        segments, payloads = selector.extract_frames_for_segments(video_path, segments, p1.video_metadata)
        assert 1 <= len(payloads) <= cfg.max_vlm_frames
        frame_ts = [p.meta.timestamp_sec for p in payloads]
        assert frame_ts == sorted(frame_ts), "Selected frames must be chronological"

        # Fallback when tracking produces no events
        fb_segments = selector.plan_segments([], p1.video_metadata)
        assert len(fb_segments) == 1 and fb_segments[0].is_fallback is True
        fb_segments, fb_payloads = selector.extract_frames_for_segments(video_path, fb_segments, p1.video_metadata)
        assert 1 <= len(fb_payloads) <= cfg.max_vlm_frames
        assert all(p.meta.reason == "fallback_uniform_sampling" for p in fb_payloads)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_description_generator_english_arabic_and_evidence_claims() -> None:
    cfg = Phase2Config()
    p1 = _sample_phase1_result()
    events = TemporalEventExtractor(cfg).extract(p1)
    vlm = MockVLMService(cfg).analyze_segments(
        target_class=p1.target_class,
        temporal_events=events,
        segments=[],
        frames=[],
    )
    gen = DescriptionGenerator()

    en_para, en_claims = gen.generate(p1, events, vlm, language="en")
    assert "\n" not in en_para, "Output should be one coherent chronological paragraph"
    assert "0.50s" in en_para and "3.50s" in en_para
    assert "cannot be inferred from disappearance alone" in en_para.lower()
    assert "theft" not in en_para.lower() and "stolen" not in en_para.lower()
    assert len(en_claims) >= 3
    assert all(c.timestamps_sec for c in en_claims)

    ar_para, ar_claims = gen.generate(p1, events, vlm, language="ar")
    assert "\n" not in ar_para
    assert "0.50s" in ar_para and "3.50s" in ar_para
    assert "لا يمكن الجزم بسبب الاختفاء" in ar_para
    assert len(ar_claims) >= 3

    # Zero-detection handling
    empty_p1 = p1.copy(update={"total_target_detections": 0, "tracks": [], "events": []})
    empty_para, empty_claims = gen.generate(empty_p1, [], vlm, language="en")
    assert "No confirmed instances" in empty_para
    assert len(empty_claims) == 1 and empty_claims[0].is_uncertain is True


def test_vlm_service_strict_mode_without_mock_fallback() -> None:
    strict_cfg = Phase2Config(allow_mock_vlm_fallback=False)
    try:
        svc = build_vlm_service(strict_cfg)
        # If transformers & torch happen to be installed in another environment, this returns QwenVLMService
        assert svc.is_mock is False
    except RuntimeError as exc:
        assert "allow_mock_vlm_fallback=False" in str(exc)


def test_end_to_end_phase2_understanding_with_mocks() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_e2e_"))
    try:
        video_path = _create_synthetic_video(tmp / "e2e_phase2.mp4", fps=10.0, duration_sec=3.0)
        p1_cfg = BasiraConfig(
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            storage_dir=tmp / "storage",
            sampling_fps=2.0,
            allow_mock_fallback=True,
        )
        p1_cfg.ensure_directories()
        p2_cfg = Phase2Config(
            allow_mock_vlm_fallback=True,
            max_vlm_frames=8,
            sequential_gpu_offload=True,
        )

        result = run_phase2_understanding(
            video_path=video_path,
            target_class="Mobile Phone",
            phase1_config=p1_cfg,
            phase2_config=p2_cfg,
            language="en",
            detector=MockDetectionService(p1_cfg),
            vlm_service=MockVLMService(p2_cfg),
        )

        assert result.target_class == "Mobile Phone"
        assert result.is_mock_inference is True
        assert result.is_mock_vlm is True
        assert result.vlm_model_id == "mock:Qwen/Qwen2.5-VL-7B-Instruct"
        assert len(result.temporal_events) >= 1
        assert len(result.selected_segments) >= 1
        assert len(result.evidence_claims) >= 1
        assert len(result.final_description) > 20
        assert any("MockVLMService" in w for w in result.warnings)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)




def test_clip_selector_multi_segment_no_starvation() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_multiseg_"))
    try:
        video_path = _create_synthetic_video(tmp / "long_clip.mp4", fps=10.0, duration_sec=12.0)
        meta = VideoMetadata(
            filename="long_clip.mp4",
            file_size_bytes=2048,
            width=320,
            height=240,
            fps=10.0,
            frame_count=120,
            duration_sec=12.0,
        )
        cfg = Phase2Config(
            pre_context_sec=1.0,
            post_context_sec=1.0,
            merge_gap_sec=0.5,
            max_vlm_frames=4,
            clip_sample_fps=2.0,
        )
        events = [
            TemporalEvent(
                event_id="e_early",
                event_type="FIRST_APPEARANCE",
                timestamp_sec=1.0,
                confidence=0.9,
                uncertainty="observed",
            ),
            TemporalEvent(
                event_id="e_late",
                event_type="DISAPPEARANCE",
                timestamp_sec=10.5,
                confidence=0.8,
                uncertainty="uncertain",
            ),
        ]
        selector = ClipSelector(cfg)
        segments = selector.plan_segments(events, meta)
        assert len(segments) == 2, f"Expected 2 separate segments, got {len(segments)}"
        segments, payloads = selector.extract_frames_for_segments(video_path, segments, meta)
        assert len(payloads) == 4
        assert len(segments[0].frames) >= 1, "Early segment must have frames"
        assert len(segments[1].frames) >= 1, "Late segment must NOT be starved"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sequential_gpu_offload_cleanup_on_exception() -> None:
    class SpyDetector(MockDetectionService):
        def __init__(self, cfg: BasiraConfig) -> None:
            super().__init__(cfg)
            self.unloaded = False

        def unload(self) -> None:
            self.unloaded = True

    class FailingVLM(MockVLMService):
        def __init__(self, cfg: Phase2Config) -> None:
            super().__init__(cfg)
            self.unloaded = False

        def analyze_segments(self, *args, **kwargs):
            raise RuntimeError("Simulated VLM OOM")

        def unload(self) -> None:
            self.unloaded = True

    tmp = Path(tempfile.mkdtemp(prefix="basira_p2_oom_"))
    try:
        video_path = _create_synthetic_video(tmp / "oom.mp4", fps=10.0, duration_sec=2.0)
        p1_cfg = BasiraConfig(
            model_path=PROJECT_ROOT / "models" / "best.pt",
            dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
            tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
            storage_dir=tmp / "storage",
            sampling_fps=2.0,
            allow_mock_fallback=True,
        )
        p1_cfg.ensure_directories()
        p2_cfg = Phase2Config(allow_mock_vlm_fallback=True, sequential_gpu_offload=True)
        spy_det = SpyDetector(p1_cfg)
        failing_vlm = FailingVLM(p2_cfg)

        try:
            run_phase2_understanding(
                video_path=video_path,
                target_class="Mobile Phone",
                phase1_config=p1_cfg,
                phase2_config=p2_cfg,
                detector=spy_det,
                vlm_service=failing_vlm,
            )
            raise AssertionError("Expected RuntimeError from FailingVLM")
        except RuntimeError as exc:
            assert "Simulated VLM OOM" in str(exc)

        assert spy_det.unloaded is True, "Detector must be unloaded before VLM runs"
        assert failing_vlm.unloaded is True, "VLM must be unloaded even on exception"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_qwen_message_interleaving_and_temporal_prompt() -> None:
    from app.schemas.understanding import SelectedFrameMeta
    from app.services.clip_selector import SelectedFramePayload

    large_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = _resize_for_vlm(large_frame, max_side=768)
    assert max(resized.shape[:2]) == 768

    frames = [
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=0, timestamp_sec=0.5, width=320, height=240, reason="seg"),
            frame_bgr=np.zeros((240, 320, 3), dtype=np.uint8),
        ),
        SelectedFramePayload(
            meta=SelectedFrameMeta(frame_idx=10, timestamp_sec=1.5, width=320, height=240, reason="seg"),
            frame_bgr=np.zeros((240, 320, 3), dtype=np.uint8),
        ),
    ]
    msgs = _build_qwen_messages("Mobile Phone", [], frames, ["img1", "img2"])
    content = msgs[0]["content"]
    assert content[0]["text"] == "[Frame 1 | raw_idx=0 | t=0.50s]"
    assert content[1]["image"] == "img1"
    assert content[2]["text"] == "[Frame 2 | raw_idx=10 | t=1.50s]"
    assert content[3]["image"] == "img2"
    prompt_text = content[4]["text"]
    assert "TEMPORAL CHANGES" in prompt_text
    assert "Compare consecutive frames" in prompt_text




def test_strict_tracker_refuses_fallback_iou_when_mock_disabled() -> None:
    from app.services.tracking_service import _create_tracker

    strict_cfg = BasiraConfig(
        model_path=PROJECT_ROOT / "models" / "best.pt",
        dataset_yaml_path=PROJECT_ROOT / "models" / "data.yaml",
        tracker_config_path=PROJECT_ROOT / "configs" / "basira_botsort.yaml",
        allow_mock_fallback=False,
    )
    try:
        tracker, backend = _create_tracker(strict_cfg)
        assert backend != "fallback_iou", "Strict mode must never silently fall back to fallback_iou"
    except RuntimeError as exc:
        assert "allow_mock_fallback=False" in str(exc)


def run_all() -> None:
    tests = [
        test_temporal_event_extractor_grounding_and_hypotheses,
        test_clip_selector_windows_merge_budget_and_fallback,
        test_clip_selector_multi_segment_no_starvation,
        test_description_generator_english_arabic_and_evidence_claims,
        test_vlm_service_strict_mode_without_mock_fallback,
        test_strict_tracker_refuses_fallback_iou_when_mock_disabled,
        test_sequential_gpu_offload_cleanup_on_exception,
        test_qwen_message_interleaving_and_temporal_prompt,
        test_end_to_end_phase2_understanding_with_mocks,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Phase 2 understanding tests passed (mock/fallback mode).")


if __name__ == "__main__":
    run_all()
