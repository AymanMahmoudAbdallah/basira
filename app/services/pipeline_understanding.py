"""Phase 2 Video Understanding Orchestrator.

Executes the full Video Understanding pipeline:
  1. Phase 1 tracking (or accepts an existing `Phase1TrackingResult`)
  2. Sequential GPU offload: unloads YOLO before loading Qwen2.5-VL
  3. Module E: `TemporalEventExtractor`
  4. Module F: `ClipSelector` (timestamped frames with tracking-failure fallback)
  5. Module G: `BaseVLMService` (`QwenVLMService` or test-only `MockVLMService`)
  6. Module H: `DescriptionGenerator` (single chronological paragraph + evidence claims)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Callable, Optional

from app.core.config import BasiraConfig
from app.core.logging import get_logger
from app.core.vlm_config import Phase2Config
from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import Phase2UnderstandingResult
from app.services.clip_selector import ClipSelector
from app.services.description_generator import DescriptionGenerator
from app.services.evidence_reconciler import EvidenceReconciler
from app.services.detection_service import BaseDetectionService, build_detection_service
from app.services.event_extractor import TemporalEventExtractor
from app.services.pipeline_mvp import run_phase1_mvp
from app.services.vlm_service import BaseVLMService, build_vlm_service

logger = get_logger("basira.pipeline_understanding")




def _build_context_summary(phase1_result: Phase1TrackingResult) -> Optional[str]:
    lines: list[str] = []
    for t in (phase1_result.context_tracks or [])[:15]:
        lines.append(
            f"- Context {t.class_name} ({t.object_uid}): observed {t.first_seen_sec:.2f}s..{t.last_seen_sec:.2f}s "
            f"(obs={t.observation_count}, status={t.final_status})"
        )
    for r in (phase1_result.temporal_relationships or [])[:15]:
        lines.append(
            f"- Relation {r.subject_class_name} {r.relation_type} {r.object_class_name}: "
            f"{r.first_seen_sec:.2f}s..{r.last_seen_sec:.2f}s (obs={r.observation_count})"
        )
    return "\n".join(lines) if lines else None

def run_phase2_understanding(
    video_path: Path,
    target_class: str,
    phase1_config: BasiraConfig,
    phase2_config: Phase2Config,
    language: Optional[str] = None,
    detector: Optional[BaseDetectionService] = None,
    vlm_service: Optional[BaseVLMService] = None,
    phase1_result: Optional[Phase1TrackingResult] = None,
    progress_callback: Optional[Callable[[str, str], None]] = None,
    unload_vlm: Optional[bool] = None,
) -> Phase2UnderstandingResult:
    """Runs Phase 1 + Phase 2 end-to-end with sequential GPU memory management.

    `progress_callback(stage, state)` (optional) is called with state 'started' or 'completed'
    at real stage boundaries; it never changes pipeline behavior. `unload_vlm` (optional)
    overrides `phase2_config.sequential_gpu_offload` for the VLM unload only, so a long-lived
    server can keep Qwen resident between jobs. Defaults preserve the original behavior.
    """
    lang = (language or phase2_config.default_language).strip().lower()
    do_unload_vlm = phase2_config.sequential_gpu_offload if unload_vlm is None else bool(unload_vlm)

    def _notify(stage: str, state: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(stage, state)
            except Exception:  # progress reporting must never break inference
                logger.warning("progress_callback raised; ignored", exc_info=True)

    if phase1_result is None:
        det = detector or build_detection_service(phase1_config)
        try:
            phase1_result = run_phase1_mvp(
                video_path=video_path,
                target_class=target_class,
                config=phase1_config,
                detector=det,
                persist_memory=True,
            )
        finally:
            if phase2_config.sequential_gpu_offload:
                det.unload()

    # Module E: Temporal Event Extraction
    _notify("temporal_events", "started")
    extractor = TemporalEventExtractor(phase2_config)
    temporal_events = extractor.extract(phase1_result)
    _notify("temporal_events", "completed")

    # Module F: Relevant Clip & Frame Selection
    _notify("clip_selection", "started")
    selector = ClipSelector(phase2_config)
    segments = selector.plan_segments(temporal_events, phase1_result.video_metadata)
    segments, sampled_frames = selector.extract_frames_for_segments(
        video_path=video_path,
        segments=segments,
        video_metadata=phase1_result.video_metadata,
    )
    _notify("clip_selection", "completed")

    # Module G: VLM Analysis (Sequential GPU Load -> Infer -> Unload)
    vlm = vlm_service or build_vlm_service(phase2_config)
    _notify("vlm_analysis", "started")
    try:
        vlm.load()
        context_summary = _build_context_summary(phase1_result)
        analyze_params = inspect.signature(vlm.analyze_segments).parameters
        if "context_summary" in analyze_params:
            vlm_analysis = vlm.analyze_segments(
                target_class=phase1_result.target_class,
                temporal_events=temporal_events,
                segments=segments,
                frames=sampled_frames,
                context_summary=context_summary,
            )
        else:
            vlm_analysis = vlm.analyze_segments(
                target_class=phase1_result.target_class,
                temporal_events=temporal_events,
                segments=segments,
                frames=sampled_frames,
            )
    finally:
        if do_unload_vlm:
            vlm.unload()
    _notify("vlm_analysis", "completed")

    # Phase 5: Evidence Reconciliation & Natural Language Description Generation
    _notify("evidence_reconciliation", "started")
    reconciler = EvidenceReconciler()
    reconciliation = reconciler.reconcile(
        phase1_result=phase1_result,
        temporal_events=temporal_events,
        segments=segments,
        vlm_result=vlm_analysis,
    )
    _notify("evidence_reconciliation", "completed")
    _notify("final_description", "started")
    generator = DescriptionGenerator()
    final_paragraph, claims = generator.generate(
        phase1_result=phase1_result,
        temporal_events=temporal_events,
        vlm_result=vlm_analysis,
        language=lang,
        reconciliation=reconciliation,
    )
    _notify("final_description", "completed")

    warnings = list(phase1_result.warnings)
    if vlm.is_mock:
        warnings.append(
            "Temporary MockVLMService was used; results do NOT represent real Qwen2.5-VL-7B-Instruct inference."
        )

    return Phase2UnderstandingResult(
        job_id=phase1_result.job_id,
        target_class=phase1_result.target_class,
        language=lang,
        final_description=final_paragraph,
        first_seen_sec=phase1_result.first_seen_sec,
        last_seen_sec=phase1_result.last_seen_sec,
        is_mock_inference=phase1_result.is_mock_inference,
        is_mock_vlm=vlm.is_mock,
        vlm_model_id=vlm_analysis.model_id,
        temporal_events=temporal_events,
        selected_segments=segments,
        vlm_analysis=vlm_analysis,
        evidence_claims=claims,
        reconciliation=reconciliation,
        warnings=warnings,
    )
