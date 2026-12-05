"""Module H: Reconciled Chronological Description Generator (Phase 5).

Synthesizes ONE coherent chronological natural-language paragraph (English default,
Arabic supported) from reconciled YOLO/tracking/relationship/Phase-3-event/Qwen
evidence. Integrates `important_interactions`, `movement_summary`,
`pickup_or_placement_assessment`, and `last_visible_state` when real VLM output
is valid, preserves unresolved conflicts/uncertainty, and never falls back to a
generic disappearance template when stronger visual evidence is available.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import (
    EvidenceClaim,
    ReconciliationReport,
    TemporalEvent,
    VLMAnalysisResult,
)


def _format_ts(sec: float) -> str:
    return f"{sec:.2f}s"


def _is_informative(text: str, placeholders: Tuple[str, ...]) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    return not any(p in low for p in placeholders)


class DescriptionGenerator:
    """Synthesizes grounded chronological descriptions from reconciled tracking + VLM evidence."""

    def generate(
        self,
        phase1_result: Phase1TrackingResult,
        temporal_events: List[TemporalEvent],
        vlm_result: VLMAnalysisResult,
        language: str = "en",
        reconciliation: Optional[ReconciliationReport] = None,
    ) -> Tuple[str, List[EvidenceClaim]]:
        lang = (language or "en").strip().lower()
        target = phase1_result.target_class
        claims: List[EvidenceClaim] = []
        conflict_types = {c.conflict_type for c in reconciliation.conflicts} if reconciliation else set()
        vlm_rejected_visibility = "vlm_without_detection_support" in conflict_types
        vlm_rejected_interaction = (
            "unsupported_vlm_interaction_claim" in conflict_types
            or "event_contradicted_by_vlm" in conflict_types
        )
        has_real_vlm = (
            (not vlm_result.is_mock_vlm)
            and bool(vlm_result.segment_timestamps)
            and vlm_result.is_valid_structured
        )
        has_confirmed_late_carry = bool(
            reconciliation is not None
            and not vlm_result.is_mock_vlm
            and reconciliation.final_video_state in ("CARRIED", "PICKED_UP")
            and "CONFIRMED_BY_LATE_FRAMES" in (reconciliation.final_state_reason or "")
        )
        src_label = "tracking+vlm" if ((has_real_vlm or has_confirmed_late_carry) and not vlm_rejected_visibility) else "tracking_only"

        if phase1_result.total_target_detections == 0 and not temporal_events and not has_real_vlm:
            if lang == "ar":
                para = (
                    f"لم يتم رصد أي ظهور مؤكد للكائن المستهدف ({target}) خلال مقاطع الفيديو المفحوصة، "
                    "ولا توجد أدلة بصرية كافية لتحديد حالته الأولية أو أي أحداث مرتبطة به."
                )
            else:
                para = (
                    f"No confirmed instances of the {target} were detected in the sampled video frames, "
                    "and there is insufficient visual evidence to determine its initial state or any subsequent events."
                )
            claims.append(EvidenceClaim(
                statement=para,
                timestamps_sec=[0.0],
                supporting_event_ids=[],
                evidence_source="tracking+vlm",
                is_uncertain=True,
            ))
            return para, claims

        # 1. Initial appearance / state + visible surroundings (strictly reconciled)
        first_evts = [e for e in temporal_events if e.event_type == "FIRST_APPEARANCE"]
        t_first = first_evts[0].timestamp_sec if first_evts else (phase1_result.first_seen_sec or 0.0)
        init_vlm_usable = (
            has_real_vlm
            and not vlm_rejected_visibility
            and _is_informative(vlm_result.initial_visible_state, ("validation failed", "unavailable", "unobservable"))
        )
        if lang == "ar":
            if phase1_result.total_target_detections > 0 or first_evts:
                s_init = f"ظهر الكائن ({target}) لأول مرة عند الثانية {_format_ts(t_first)}."
            else:
                s_init = f"لم يتم تأكيد ظهور الكائن ({target}) في التتبع عند بداية المقطع."
        elif init_vlm_usable:
            s_init = f"{vlm_result.initial_visible_state.rstrip('.')} (first detected at {_format_ts(t_first)})."
        elif vlm_result.is_mock_vlm and _is_informative(vlm_result.initial_visible_state, ("validation failed",)):
            s_init = f"{vlm_result.initial_visible_state.rstrip('.')} (first detected at {_format_ts(t_first)})."
        elif phase1_result.total_target_detections > 0 or first_evts:
            s_init = (
                f"Tracking first detected the {target} at {_format_ts(t_first)}, "
                "though structured VLM visual details for the initial state could not be validated."
            )
        else:
            s_init = f"No confirmed detections of the {target} were recorded by tracking."
        claims.append(EvidenceClaim(
            statement=s_init,
            timestamps_sec=[t_first],
            supporting_event_ids=[e.event_id for e in first_evts],
            evidence_source=src_label,
            is_uncertain=False,
        ))

        # 2. Movement & interactions (reconciling Phase 3 POSSIBLE_INTERACTION + VLM interactions/movement)
        move_evts = [e for e in temporal_events if e.event_type == "MOVEMENT"]
        inter_evts = [e for e in temporal_events if e.event_type == "POSSIBLE_INTERACTION"]
        if has_real_vlm and not vlm_rejected_visibility and not vlm_rejected_interaction and _is_informative(
            vlm_result.important_interactions,
            ("none observed", "validation failed", "could not be visually verified"),
        ):
            inter_times = sorted({e.timestamp_sec for e in inter_evts}) or [t_first]
            s_inter = vlm_result.important_interactions.rstrip(".") + "."
            claims.append(EvidenceClaim(
                statement=s_inter,
                timestamps_sec=inter_times,
                supporting_event_ids=[e.event_id for e in inter_evts],
                evidence_source="tracking+vlm",
                is_uncertain="possible" in s_inter.lower() or "uncertain" in s_inter.lower(),
            ))
        elif move_evts:
            move_times = sorted({e.timestamp_sec for e in move_evts})
            if lang == "ar":
                s_move = (
                    f"لوحظ تحرك الكائن ({target}) خلال الفيديو عند "
                    f"{', '.join(_format_ts(t) for t in move_times[:3])}."
                )
            else:
                s_move = (
                    f"Between {_format_ts(move_times[0])} and {_format_ts(move_times[-1])}, "
                    f"the {target} showed observed movement across the frame."
                )
            claims.append(EvidenceClaim(
                statement=s_move,
                timestamps_sec=move_times,
                supporting_event_ids=[e.event_id for e in move_evts],
                evidence_source=src_label,
                is_uncertain=False,
            ))

        if has_real_vlm and not vlm_rejected_visibility and _is_informative(
            vlm_result.movement_summary,
            ("no visual frames", "validation failed", "could not be determined"),
        ):
            s_vlm_move = vlm_result.movement_summary.rstrip(".") + "."
            if s_vlm_move not in {c.statement for c in claims}:
                claims.append(EvidenceClaim(
                    statement=s_vlm_move,
                    timestamps_sec=[t_first],
                    supporting_event_ids=[e.event_id for e in move_evts],
                    evidence_source="tracking+vlm",
                    is_uncertain=False,
                ))

        # 3. Uncertain candidate actions & pickup/placement assessment
        uncertain_evts = [
            e for e in temporal_events
            if e.event_type in (
                "POSSIBLE_PICKUP",
                "POSSIBLE_CARRIED",
                "POSSIBLE_PLACEMENT",
                "OCCLUSION",
                "POSSIBLE_INTERACTION",
                "POSSIBLE_INTERACTION_LOSS",
            )
        ]
        if (has_real_vlm or has_confirmed_late_carry) and not vlm_rejected_visibility and not vlm_rejected_interaction and _is_informative(
            vlm_result.pickup_or_placement_assessment,
            ("unobservable", "validation failed", "cannot be confirmed without real vlm"),
        ):
            u_times = sorted({e.timestamp_sec for e in uncertain_evts}) or [t_first]
            s_unc = vlm_result.pickup_or_placement_assessment.rstrip(".") + "."
            is_unc = any(w in s_unc.lower() for w in ("uncertain", "cannot", "possible", "may have"))
            claims.append(EvidenceClaim(
                statement=s_unc,
                timestamps_sec=u_times,
                supporting_event_ids=[e.event_id for e in uncertain_evts],
                evidence_source="tracking+vlm",
                is_uncertain=is_unc,
            ))
        elif uncertain_evts:
            u_times = sorted({e.timestamp_sec for e in uncertain_evts})
            if lang == "ar":
                s_unc = (
                    f"أشارت بيانات التتبع إلى تغيرات حركية أو احتجاب أو تفاعل محتمل قرب "
                    f"{_format_ts(u_times[0])}، لكن تأكيد الالتقاط أو الحمل أو الوضع غير مؤكد دون تحليل بصري كامل."
                )
            else:
                s_unc = (
                    f"Tracking noted candidate motion, proximity, or occlusion around {_format_ts(u_times[0])}, "
                    "though whether the object was picked up, carried, or placed remains uncertain without full visual confirmation."
                )
            claims.append(EvidenceClaim(
                statement=s_unc,
                timestamps_sec=u_times,
                supporting_event_ids=[e.event_id for e in uncertain_evts],
                evidence_source=src_label,
                is_uncertain=True,
            ))

        # 4. Reappearance & Disappearance / Last observed state
        dis_evts = [
            e for e in temporal_events
            if e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE")
        ]
        reapp_evts = [e for e in temporal_events if e.event_type == "REAPPEARANCE"]
        t_last = phase1_result.last_seen_sec if phase1_result.last_seen_sec is not None else t_first

        if reapp_evts:
            r_ts = reapp_evts[-1].timestamp_sec
            if lang == "ar":
                s_re = f"عاد الكائن ({target}) للظهور عند {_format_ts(r_ts)}."
            else:
                s_re = f"The {target} later reappeared in view at {_format_ts(r_ts)}."
            claims.append(EvidenceClaim(
                statement=s_re,
                timestamps_sec=[r_ts],
                supporting_event_ids=[e.event_id for e in reapp_evts],
                evidence_source=src_label,
                is_uncertain=reapp_evts[-1].uncertainty == "uncertain",
            ))

        incomplete_cov = bool(
            reconciliation is not None
            and "INCOMPLETE_TEMPORAL_COVERAGE" in (reconciliation.final_state_reason or "")
        )
        has_carried_vs_left_behind = "semantic_contradiction_carried_vs_left_behind" in conflict_types or (
            reconciliation is not None
            and any(c.claim_type == "LEFT_BEHIND" and c.status == "rejected" for c in reconciliation.claim_audit)
        )
        omitted_endpoints = list(reconciliation.omitted_endpoint_frames) if reconciliation else []
        if (has_confirmed_late_carry or has_carried_vs_left_behind) and not vlm_rejected_visibility:
            target_kw_l = target.lower()
            carry_times = [
                float(fo.timestamp_sec)
                for fo in vlm_result.frame_observations
                if any(target_kw_l in o.lower() for o in fo.visible_objects)
                and float(fo.timestamp_sec) > (phase1_result.last_seen_sec or 0.0)
            ]
            if not carry_times and reconciliation:
                for rec_c in reconciliation.claim_audit:
                    if rec_c.claim_type == "CARRIED" and rec_c.status == "accepted" and rec_c.supporting_timestamps_sec:
                        carry_times.extend(float(t) for t in rec_c.supporting_timestamps_sec)
            last_carry_t = max(carry_times) if carry_times else t_last
            seg_max_t = max((float(x.get("timestamp_sec", 0.0)) for x in vlm_result.segment_timestamps), default=last_carry_t)
            obs_max_t = max((float(fo.timestamp_sec) for fo in vlm_result.frame_observations), default=last_carry_t)
            last_frame_t = max(seg_max_t, obs_max_t, last_carry_t)
            if omitted_endpoints:
                s_last = (
                    f"The {target} was confirmed being carried through {_format_ts(last_carry_t)}, "
                    f"while the final sampled frame ({_format_ts(last_frame_t)}) lacked a detailed VLM frame observation, "
                    f"so the {target}'s final outcome remains uncertain."
                )
            elif last_frame_t > last_carry_t:
                s_last = (
                    f"The {target} was confirmed being carried through {_format_ts(last_carry_t)}, "
                    f"and at the final frame ({_format_ts(last_frame_t)}) the person exited the view "
                    f"leaving the {target}'s destination outside the camera view uncertain."
                )
            else:
                s_last = f"The {target} was last confirmed being carried at {_format_ts(last_carry_t)}."
            claims.append(EvidenceClaim(
                statement=s_last,
                timestamps_sec=[last_carry_t, last_frame_t] if last_frame_t > last_carry_t else [last_carry_t],
                supporting_event_ids=[e.event_id for e in dis_evts],
                evidence_source="tracking+vlm",
                is_uncertain=(last_frame_t > last_carry_t) or bool(omitted_endpoints),
            ))
        elif has_real_vlm and not vlm_rejected_visibility and _is_informative(
            vlm_result.last_visible_state,
            ("unobservable", "validation failed", "not clearly observed"),
        ):
            if incomplete_cov:
                dur = float(phase1_result.video_metadata.duration_sec or 0.0)
                last_obs_t = max((float(x.get("timestamp_sec", t_last)) for x in vlm_result.segment_timestamps), default=t_last)
                s_last = (
                    f"At the last inspected frame ({_format_ts(last_obs_t)}), {vlm_result.last_visible_state.rstrip('.')}; "
                    f"however, the final interval up to {_format_ts(dur)} was not covered, so the final video state remains unknown."
                )
            else:
                s_last = vlm_result.last_visible_state.rstrip(".") + "."
            claims.append(EvidenceClaim(
                statement=s_last,
                timestamps_sec=[t_last],
                supporting_event_ids=[e.event_id for e in dis_evts],
                evidence_source="tracking+vlm",
                is_uncertain=bool(dis_evts),
            ))
        elif dis_evts:
            d_evt = dis_evts[-1]
            d_ts = d_evt.timestamp_sec
            is_track_exp = bool(d_evt.metadata and d_evt.metadata.get("track_expired_sec") is not None)
            if lang == "ar":
                s_last = f"انتهى تتبع الكائن ({target}) عند {_format_ts(d_ts)} (آخر رصد مؤكد عند {_format_ts(t_last)})، ولا يمكن الجزم بسبب الاختفاء من التتبع وحده."
            elif is_track_exp:
                s_last = (
                    f"The {target} was last detected by tracking at {_format_ts(t_last)} (track buffer expired at {_format_ts(d_ts)}), "
                    "and whether it was physically removed cannot be inferred from disappearance alone."
                )
            else:
                s_last = (
                    f"The {target} was last observed around {_format_ts(t_last)} before disappearing from view at {_format_ts(d_ts)}, "
                    "and the cause of its disappearance cannot be inferred from disappearance alone."
                )
            claims.append(EvidenceClaim(
                statement=s_last,
                timestamps_sec=[t_last, d_ts],
                supporting_event_ids=[e.event_id for e in dis_evts],
                evidence_source=src_label,
                is_uncertain=True,
            ))
        else:
            if lang == "ar":
                s_last = f"ظل الكائن ({target}) مرئياً حتى آخر رصد له عند {_format_ts(t_last)}."
            else:
                s_last = f"The {target} remained visible through its last observation at {_format_ts(t_last)}."
            claims.append(EvidenceClaim(
                statement=s_last,
                timestamps_sec=[t_last],
                supporting_event_ids=[],
                evidence_source=src_label,
                is_uncertain=False,
            ))

        # 5. Preserve unresolved reconciliation conflicts & validation failures explicitly
        if reconciliation and reconciliation.conflicts:
            conflict_desc = "; ".join(c.description.rstrip(".") for c in reconciliation.conflicts[:2])
            if lang == "ar":
                c_stmt = f"ملاحظة حول عدم اليقين أو تعارض الأدلة: {conflict_desc}."
            else:
                c_stmt = f"Note on unresolved uncertainty: {conflict_desc}."
            claims.append(EvidenceClaim(
                statement=c_stmt,
                timestamps_sec=reconciliation.conflicts[0].timestamps_sec or [t_last],
                supporting_event_ids=reconciliation.conflicts[0].event_ids,
                evidence_source=src_label,
                is_uncertain=True,
            ))
        elif not vlm_result.is_valid_structured and not vlm_result.is_mock_vlm:
            if lang == "ar":
                v_stmt = "ملاحظة: فشل التحقق البنيوي من مخرجات نموذج الرؤية، لذا يعتمد الوصف على أدلة التتبع فقط."
            else:
                v_stmt = "Note on unresolved uncertainty: Structured VLM validation failed, so this summary relies on tracking evidence only."
            claims.append(EvidenceClaim(
                statement=v_stmt,
                timestamps_sec=[t_last],
                supporting_event_ids=[],
                evidence_source="tracking_only",
                is_uncertain=True,
            ))

        deduped_claims: List[EvidenceClaim] = []
        seen_stmts = set()
        for c in claims:
            norm = " ".join(c.statement.lower().split())
            if norm and norm not in seen_stmts:
                seen_stmts.add(norm)
                deduped_claims.append(c)
        paragraph = " ".join(c.statement for c in deduped_claims)
        return paragraph, deduped_claims
