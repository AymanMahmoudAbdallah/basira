"""Module H: Reconciled Chronological Description Generator (Phase 5).

Synthesizes ONE coherent chronological natural-language paragraph (English default,
Arabic supported) from reconciled YOLO/tracking/relationship/Phase-3-event/Qwen
evidence. Integrates `important_interactions`, `movement_summary`,
`pickup_or_placement_assessment`, and `last_visible_state` when real VLM output
is valid, preserves unresolved conflicts/uncertainty, and never falls back to a
generic disappearance template when stronger visual evidence is available.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional, Tuple

from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import (
    EvidenceClaim,
    ReconciliationReport,
    TemporalEvent,
    VLMAnalysisResult,
)


def _format_ts(sec: float) -> str:
    return f"{sec:.2f}s"


_PLACEMENT_ACTION_RE = re.compile(
    r"\b(is|was|were|has been|had been)\s+(placed|put|set|positioned|laid)\s+(on|onto|upon|at|in|inside)\b",
    re.IGNORECASE,
)


def _strip_unearned_placement(text: str, has_placement_event: bool) -> str:
    """Keeps where the object was, drops how it got there.

    A VLM phrase such as "is placed on a table" asserts a placing action. Unless the tracked
    timeline actually contains a PLACEMENT event, that action is not in the evidence, so the
    phrase keeps its location and loses the verb.
    """
    if has_placement_event:
        return text
    return _PLACEMENT_ACTION_RE.sub(lambda m: f"{m.group(1)} {m.group(3)}", text)


def _is_informative(text: str, placeholders: Tuple[str, ...]) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    return not any(p in low for p in placeholders)

logger = logging.getLogger("basira.description_generator")

# Sentences that assert the target did not interact, move, get picked up or get
# placed. The VLM emits these inside fields such as important_interactions and
# movement_summary, so they can land in the paragraph next to a tracked pickup,
# a tracked movement or a final state of CARRIED. When the tracked evidence says
# otherwise, those sentences are removed instead of being printed side by side.
# Sentences that deny an action come in many phrasings ("no significant
# interactions", "no movement of the chair is observed", "no pickup or placement
# of objects is observed", "there is no indication of the laptop being picked
# up"). Rather than enumerate phrasings, classify by what the sentence denies.
_ABSENCE_MARKERS = (
    r"\bno\b",
    r"\bnot\b",
    r"\bnever\b",
    r"\bwithout\b",
)
_DENIED_OBSERVATION = r"\b(?:observed|seen|detected|noted|recorded|indication|evidence)\b"
_DENIED_MOVEMENT = r"\b(?:interactions?|interacts?|movement|moves?|moving)\b"
_DENIED_TRANSFER = r"\b(?:pickup|picked up|picks up|picking up|pick up|placement|placed|places|placing|placed down|put down|puts down|lifts?|lifting|lifted|carries|carrying|carried|holds? up|held up)\b"
_DENIED_STATIONARY = (
    r"\b(?:remains?|remained|stays?|stayed|keeps?|kept)\s+(?:relatively\s+|mostly\s+|largely\s+)?(?:stationary|still|in\s+place)\b"
    r"|\bdoes\s+not\s+move\b"
    r"|\b(?:minimal|little|no)\s+(?:visible\s+)?movement\b"
    r"|\bremains?\s+(?:near|by|beside|at)\b"
    r"|\b(?:focusing|focused)\s+on\s+the\s+(?:task|desk|laptop|screen|work)\b"
)

_POSITIVE_EVENT_TYPES = frozenset({
    "POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "POSSIBLE_PLACEMENT",
    "PICKUP", "CARRIED", "PLACEMENT", "MOVEMENT",
})

_POSITIVE_FINAL_STATES = frozenset({"CARRIED", "PICKED_UP", "PLACED", "MOVED"})

_TRANSFER_EVENT_TYPES = frozenset({
    "POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "POSSIBLE_PLACEMENT",
    "PICKUP", "CARRIED", "PLACEMENT",
})

_TRANSFER_FINAL_STATES = frozenset({"CARRIED", "PICKED_UP", "PLACED"})


# A sentence that asserts the target is still where it started ("still present on the table
# at the end", "remains on the desk") cannot stand when the tracked timeline ends in a pickup
# or a carry: the two describe opposite outcomes, and printing both is a contradiction.
_STILL_PRESENT = (
    r"\b(?:still|remains?|remained|continues?\s+to\s+be|keeps?)\b[^.]{0,60}"
    r"\b(?:present|on\s+the|on\s+a|in\s+place|in\s+view|there|table|desk|surface)\b"
)
_PRESENCE_NOTE_TYPES = frozenset({"POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "PICKUP", "CARRIED"})


def _asserts_continued_presence(sentence: str) -> bool:
    """True when the sentence says the target is still in its original place.

    Sentences that mention the transfer itself ("was still being carried at 22.56s") are not
    presence claims: they are the tracked outcome, and dropping them would delete the truth.
    """
    low = (sentence or "").lower()
    if "carried" in low or "picked up" in low or "pickup" in low:
        return False
    return bool(re.search(_STILL_PRESENT, low))


def _transfer_near_end(temporal_events: List[Any], t_last: float, window_sec: float = 4.0) -> Optional[Any]:
    """Return the last pickup/carry event if the timeline ends in one, else None."""
    candidates = [
        e for e in temporal_events
        if getattr(e, "event_type", None) in _PRESENCE_NOTE_TYPES
        and float(getattr(e, "timestamp_sec", 0.0)) >= (t_last - window_sec)
    ]
    return max(candidates, key=lambda e: float(getattr(e, "timestamp_sec", 0.0))) if candidates else None


def _split_sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s]


def _denied_action(sentence: str) -> Optional[str]:
    """Return "transfer", "movement" or None for what the sentence denies."""
    low = sentence.lower()
    if not any(re.search(marker, low) for marker in _ABSENCE_MARKERS):
        return None
    # The observation cue ("observed", "indication") is not required: the VLM also writes
    # denials as "does not lift the chair" or "no pickup or placement", and requiring a cue
    # let those through. A negation plus a transfer or movement term is what matters.
    if re.search(_DENIED_TRANSFER, low):
        return "transfer"
    if re.search(_DENIED_MOVEMENT, low):
        return "movement"
    return None


def _is_absence_sentence(sentence: str, allowed: Tuple[str, ...] = ("transfer", "movement")) -> bool:
    return _denied_action(sentence) in allowed


def _filter_contradictory_claims(
    claims: List[EvidenceClaim],
    positive_action: bool,
    transfer_action: bool = False,
    stationary_contradicted: bool = False,
) -> Tuple[List[EvidenceClaim], List[str]]:
    """Drop sentences that deny interaction/movement when tracked evidence shows it.

    A denied pickup/placement is only removed when the timeline actually carries a
    pickup, carry or placement; a target that merely moved keeps an honest
    "no placement observed" statement.
    """
    if not positive_action:
        return claims, []
    allowed = ("movement", "transfer") if transfer_action else ("movement",)
    kept_claims: List[EvidenceClaim] = []
    dropped: List[str] = []
    def _should_drop(sentence: str) -> bool:
        if _is_absence_sentence(sentence, allowed):
            return True
        # "The person remains stationary" cannot stand when the timeline shows the target
        # moving or carried, or the person leaving: it describes the opposite.
        if stationary_contradicted and re.search(_DENIED_STATIONARY, sentence.lower()):
            return True
        return False

    for claim in claims:
        sentences = _split_sentences(claim.statement)
        if len(sentences) <= 1:
            if sentences and _should_drop(sentences[0]):
                dropped.append(sentences[0])
                continue
            kept_claims.append(claim)
            continue
        keep = []
        for sentence in sentences:
            if _should_drop(sentence):
                dropped.append(sentence)
            else:
                keep.append(sentence)
        if not keep:
            continue
        if len(keep) != len(sentences):
            new_statement = " ".join(keep)
            try:
                claim = claim.model_copy(update={"statement": new_statement})
            except AttributeError:  # pydantic v1
                claim = claim.copy(update={"statement": new_statement})
        kept_claims.append(claim)
    return kept_claims, dropped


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

        if not phase1_result.tracks:
            logger.warning(
                "No target track for %s: %d candidate detection(s) across %d sampled frame(s) formed no track; "
                "the paragraph reports the tracking failure instead of describing a timeline.",
                target,
                int(phase1_result.total_target_detections),
                int(phase1_result.sampled_frame_count),
            )
            para = _no_track_paragraph(
                target,
                int(phase1_result.total_target_detections),
                int(phase1_result.sampled_frame_count),
                lang,
            )
            claims.append(EvidenceClaim(
                statement=para,
                timestamps_sec=[],
                supporting_event_ids=[],
                evidence_source="tracking_only",
                is_uncertain=True,
            ))
            return para, claims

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

        has_placement_event = any(
            e.event_type in ("PLACEMENT", "POSSIBLE_PLACEMENT") for e in temporal_events
        )
        # 1. Initial appearance / state + visible surroundings (strictly reconciled)
        first_evts = [e for e in temporal_events if e.event_type == "FIRST_APPEARANCE"]
        t_first = first_evts[0].timestamp_sec if first_evts else (phase1_result.first_seen_sec or 0.0)
        # A VLM sentence that is itself a validation notice ("... could not be validated") is
        # not a description of the scene, so it must not become the opening sentence.
        _INIT_PLACEHOLDERS = (
            "validation failed", "unavailable", "unobservable",
            "could not be validated", "could not be visually verified", "cannot be validated",
        )
        init_vlm_usable = (
            has_real_vlm
            and not vlm_rejected_visibility
            and _is_informative(vlm_result.initial_visible_state, _INIT_PLACEHOLDERS)
        )
        if lang == "ar":
            if phase1_result.total_target_detections > 0 or first_evts:
                s_init = f"ظهر الكائن ({target}) لأول مرة عند الثانية {_format_ts(t_first)}."
            else:
                s_init = f"لم يتم تأكيد ظهور الكائن ({target}) في التتبع عند بداية المقطع."
        elif init_vlm_usable:
            _init_text = _strip_unearned_placement(vlm_result.initial_visible_state, has_placement_event)
            s_init = f"{_init_text.rstrip('.')} (first detected at {_format_ts(t_first)})."
        elif vlm_result.is_mock_vlm and _is_informative(vlm_result.initial_visible_state, ("validation failed",)):
            _init_text = _strip_unearned_placement(vlm_result.initial_visible_state, has_placement_event)
            s_init = f"{_init_text.rstrip('.')} (first detected at {_format_ts(t_first)})."
        elif phase1_result.total_target_detections > 0 or first_evts:
            # The opening sentence describes the scene. Why the VLM detail was unusable is an
            # uncertainty note, and it is appended at the end with the other notes.
            s_init = f"Tracking first detected the {target} at {_format_ts(t_first)}."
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
                s_move = _movement_sentence(move_times[0], move_times[-1], target)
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

        # 3b. A pickup or placement in the timeline must reach the words, with its timestamp,
        # even when the VLM's own summary left it out. The event is evidence, so the sentence
        # says what the evidence is and keeps the timing hedged when the event is a candidate.
        spoken = " ".join(c.statement for c in claims).lower()
        for ev_type, verb in (("POSSIBLE_PICKUP", "picked up"), ("POSSIBLE_PLACEMENT", "put down")):
            evs = [e for e in temporal_events if e.event_type == ev_type]
            if not evs:
                continue
            times = sorted({e.timestamp_sec for e in evs})
            if all(_format_ts(t) in spoken for t in times):
                continue
            when = ", ".join(_format_ts(t) for t in times)
            if lang == "ar":
                s_ev = f"تشير بيانات التتبع إلى أن الكائن ({target}) ربما تم {verb} عند {when}."
            else:
                s_ev = (
                    f"Tracking evidence indicates the {target} was {verb} at {when}; "
                    "the exact instant is a candidate timing rather than a confirmed observation."
                )
            claims.append(EvidenceClaim(
                statement=s_ev,
                timestamps_sec=times,
                supporting_event_ids=[e.event_id for e in evs],
                evidence_source="tracking_only",
                is_uncertain=True,
            ))
            spoken = " ".join(c.statement for c in claims).lower()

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
            # "Confirmed" may only outlive the tracker as far as the visual analysis reaches:
            # past the last tracked observation the carrying is a VLM observation, not a
            # tracking confirmation, and the sentence has to say which is which.
            tracking_last_t = phase1_result.last_seen_sec
            tracked_through = (
                tracking_last_t is not None and last_carry_t <= (tracking_last_t + 0.5)
            )
            carry_clause = _carry_clause(last_carry_t, tracking_last_t, target)
            if omitted_endpoints:
                s_last = (
                    f"The {target} {carry_clause}. "
                    f"The final sampled frame ({_format_ts(last_frame_t)}) lacked a detailed VLM frame observation, "
                    f"so the {target}'s final outcome remains uncertain."
                )
            elif last_frame_t > last_carry_t:
                s_last = (
                    f"The {target} {carry_clause}. "
                    f"At the final frame ({_format_ts(last_frame_t)}) the person exited the view, "
                    f"leaving the {target}'s destination outside the camera view uncertain."
                )
            else:
                s_last = f"The {target} {carry_clause}."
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
        ) and not (
            _asserts_continued_presence(vlm_result.last_visible_state)
            and _transfer_near_end(temporal_events, t_last) is not None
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

        # The VLM's "still there at the end" claim was refused above when tracking ends in a
        # pickup or carry. Print the disagreement rather than hiding it.
        late_transfer = _transfer_near_end(temporal_events, t_last)
        if (
            late_transfer is not None
            and has_real_vlm
            and not vlm_rejected_visibility
            and _asserts_continued_presence(vlm_result.last_visible_state)
        ):
            tr_t = float(getattr(late_transfer, "timestamp_sec", t_last))
            if lang == "ar":
                tr_stmt = (
                    f"ملاحظة حول عدم اليقين: يشير التتبع إلى انتقال الكائن ({target}) عند {_format_ts(tr_t)}، "
                    "بينما وصفه تحليل بصري بأنه ما زال في مكانه الأصلي؛ التعارض غير محسوم."
                )
            else:
                tr_stmt = (
                    f"Note on unresolved uncertainty: tracking shows the {target} was picked up or carried "
                    f"at {_format_ts(tr_t)}, while the visual analysis described it as still in its original "
                    "place; the two disagree and the disagreement is not resolved."
                )
            claims.append(EvidenceClaim(
                statement=tr_stmt,
                timestamps_sec=[tr_t],
                supporting_event_ids=[late_transfer.event_id],
                evidence_source="tracking+vlm",
                is_uncertain=True,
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

        # Validation notices belong at the end, never in the opening sentence.
        if has_real_vlm and not vlm_result.is_mock_vlm and not init_vlm_usable:
            if lang == "ar":
                init_stmt = (
                    "ملاحظة حول عدم اليقين: لم يكن تفصيل الحالة الأولية من نموذج الرؤية قابلاً للتحقق، "
                    "لذا تعتمد جملة البداية على أدلة التتبع فقط."
                )
            else:
                init_stmt = (
                    "Note on unresolved uncertainty: the structured VLM detail for the initial state "
                    "could not be validated, so the opening sentence relies on tracking evidence only."
                )
            claims.append(EvidenceClaim(
                statement=init_stmt,
                timestamps_sec=[t_first],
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
        positive_action = bool(
            {e.event_type for e in temporal_events} & _POSITIVE_EVENT_TYPES
        ) or bool(
            reconciliation is not None
            and reconciliation.final_video_state in _POSITIVE_FINAL_STATES
        )
        transfer_action = bool(
            {e.event_type for e in temporal_events} & _TRANSFER_EVENT_TYPES
        ) or bool(
            reconciliation is not None
            and reconciliation.final_video_state in _TRANSFER_FINAL_STATES
        )
        person_left = any(
            e.event_type in ("POSSIBLE_CARRIED", "CARRIED", "DISAPPEARANCE", "POSSIBLE_PICKUP", "PICKUP")
            for e in temporal_events
        ) or bool(
            reconciliation is not None
            and reconciliation.final_video_state in _TRANSFER_FINAL_STATES
        )
        deduped_claims, dropped_sentences = _filter_contradictory_claims(
            deduped_claims, positive_action, transfer_action, stationary_contradicted=person_left
        )
        if dropped_sentences:
            logger.warning(
                "description: dropped %d sentence(s) that denied interaction/movement "
                "while the tracked timeline shows it: %s",
                len(dropped_sentences),
                " | ".join(dropped_sentences[:6]),
            )
            note = (
                f"Removed {len(dropped_sentences)} sentence(s) that asserted no interaction or "
                f"movement for the {target} while the tracked timeline shows otherwise."
            )
            deduped_claims.append(EvidenceClaim(
                statement=note,
                timestamps_sec=[t_last],
                supporting_event_ids=[],
                evidence_source="tracking_only",
                is_uncertain=True,
            ))
        def _is_note(c: EvidenceClaim) -> bool:
            low = c.statement.strip().lower()
            return low.startswith("note on unresolved uncertainty") or low.startswith("removed ")

        # A presence claim is not only a final-state field problem: the VLM also writes "the
        # phone remained on the table throughout the sequence" into its movement summary. When
        # tracking ends in a pickup or carry, any sentence asserting the target is still in its
        # original place is false, whichever field it came from.
        if late_transfer is not None:
            tr_time = float(getattr(late_transfer, "timestamp_sec", t_last))
            presence_dropped: List[str] = []
            kept_after_presence: List[EvidenceClaim] = []
            for claim in deduped_claims:
                if _is_note(claim):
                    kept_after_presence.append(claim)
                    continue
                sentences = _split_sentences(claim.statement)
                keep_sents = []
                for sent in sentences:
                    if _asserts_continued_presence(sent):
                        presence_dropped.append(sent)
                    else:
                        keep_sents.append(sent)
                if len(keep_sents) == len(sentences):
                    kept_after_presence.append(claim)
                elif keep_sents:
                    kept_after_presence.append(claim.model_copy(update={"statement": " ".join(keep_sents)}))
            if presence_dropped:
                logger.warning(
                    "description: dropped %d sentence(s) asserting the target stayed in place "
                    "while the timeline ends in a pickup/carry at %.2fs: %s",
                    len(presence_dropped), tr_time, " | ".join(presence_dropped[:6]),
                )
                kept_after_presence.append(EvidenceClaim(
                    statement=(
                        f"Removed {len(presence_dropped)} sentence(s) that described the {target} as still "
                        f"in its original place while tracking shows it was picked up or carried at "
                        f"{_format_ts(tr_time)}."
                    ),
                    timestamps_sec=[tr_time],
                    supporting_event_ids=[late_transfer.event_id],
                    evidence_source="tracking_only",
                    is_uncertain=True,
                ))
            deduped_claims = kept_after_presence

        # Rule 12: a pickup or carry sentence must cite pickup-class evidence or be marked
        # uncertain, the same way the placement guard refuses an unearned placing verb.
        deduped_claims, pickup_actions = _enforce_pickup_evidence(
            deduped_claims, temporal_events, target, is_note=_is_note
        )
        if pickup_actions:
            logger.warning(
                "description: %d pickup/carry sentence(s) carried no pickup-class evidence in "
                "their claim; hedged or removed: %s",
                len(pickup_actions),
                " | ".join(
                    "%s: %s" % (a["action"], a["sentence"][:120]) for a in pickup_actions[:6]
                ),
            )

        # State events in the order they happened. Uncertainty notes stay at the end, where a
        # reader expects them, so only the narrative claims are sorted.
        narrative = [c for c in deduped_claims if not _is_note(c)]
        notes = [c for c in deduped_claims if _is_note(c)]
        narrative.sort(key=lambda c: min(c.timestamps_sec) if c.timestamps_sec else 0.0)
        # A drop count is process, not an observation of the video: it stays in the log,
        # never in the paragraph a reader sees.
        notes = [c for c in notes if not _is_pipeline_note(c.statement)]
        ordered = narrative + notes
        paragraph = " ".join(c.statement for c in ordered)
        return paragraph, ordered

# ---------------------------------------------------------------------------
# Placement / interval / diagnostic-note hardening.
# Appended on purpose: the functions above look these names up at call time,
# so the appended versions are the ones that run.
# ---------------------------------------------------------------------------

_PLACEMENT_ACTION_RE = re.compile(
    r"\b(is|was|were|has been|had been|being|been)\s+"
    r"(placed|put|set|positioned|laid)(?:\s+(?:down|up))?\s+(on|onto|upon|at|in|inside)\b",
    re.IGNORECASE,
)


def _movement_sentence(t_first: float, t_last: float, target: str) -> str:
    if _format_ts(t_first) == _format_ts(t_last):
        return f"At {_format_ts(t_first)}, the {target} showed observed movement across the frame."
    return (
        f"Between {_format_ts(t_first)} and {_format_ts(t_last)}, "
        f"the {target} showed observed movement across the frame."
    )


_PIPELINE_NOTE_RE = re.compile(
    r"(\brejected\b"
    r"|\bcontradict(?:ed|s|ion)\b"
    r"|\bphase\s*\d"
    r"|\bfailed validation\b"
    r"|\bstructured output\b"
    r"|\bchunk\s*\d+\b"
    # A claim identifier such as NOT_PICKED_UP is upper case by construction, so this
    # alternative stays case-sensitive even though the whole pattern ignores case.
    r"|(?-i:\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b)"
    r"|^\s*removed\b)",
    re.IGNORECASE,
)


def _is_pipeline_note(statement: str) -> bool:
    """True when the sentence describes the pipeline, not the video."""
    return bool(_PIPELINE_NOTE_RE.search(statement or ""))


def _carry_clause(last_carry_t: float, tracking_last_t, target: str) -> str:
    """Clause describing carrying past the tracked window, with its provenance.

    Three cases, because the sentence must never imply a tracking confirmation the
    pipeline does not have:
      1. tracking never observed the target at all (tracking_last_t is None);
      2. carrying ends inside the tracked window, so tracking does confirm it;
      3. carrying continues past the last tracked observation, where each timestamp
         comes from a different source and the sentence says which.
    """
    if tracking_last_t is None:
        return (
            f"was still being carried at {_format_ts(last_carry_t)} in the visual analysis, "
            f"while tracking never confirmed the {target} on camera"
        )
    if last_carry_t <= (float(tracking_last_t) + 0.5):
        return f"was confirmed being carried through {_format_ts(last_carry_t)}"
    return (
        f"was still being carried at {_format_ts(last_carry_t)} in the visual analysis, "
        f"while tracking last confirmed it on camera at {_format_ts(tracking_last_t)}"
    )


def _no_track_paragraph(target: str, detection_count: int, sampled_frames: int, lang: str = "en") -> str:
    """Paragraph for a run where the target never entered a track.

    It states the tracking outcome with the numbers the pipeline actually has and says
    that the visual analysis is unverified by tracking. It asserts nothing about where
    the target was, when it appeared or what happened to it, because no observation
    supports any of that.
    """
    if (lang or "en").strip().lower() == "ar":
        return (
            f"لم يتم تتبع الهدف ({target}) في هذا الفيديو: أنتج الكاشف {detection_count} كشفاً مرشحاً "
            f"عبر {sampled_frames} إطاراً مفحوصاً، ولم يشكّل أي منها مساراً، لذا تعذّر بناء خط زمني للهدف. "
            "التحليل البصري للإطارات المفحوصة هو الدليل الوحيد المتاح، وهو غير مؤكد بالتتبع."
        )
    return (
        f"The {target} was not tracked in this video: the detector returned {detection_count} candidate "
        f"detection(s) across {sampled_frames} sampled frame(s), and none of them formed a track, so no "
        f"timeline of the {target} could be built. The visual analysis of the sampled frames is therefore "
        f"the only evidence available, and it is not confirmed by tracking."
    )

# ---------------------------------------------------------------------------
# Rule 12: a pickup or carry claim has to cite pickup-class evidence.
#
# The placement guard refuses a placing verb ("is placed on the table") when the timeline
# holds no placement event: it keeps where the object was and drops how it got there. The
# same asymmetry existed on the other side of the transfer. A sentence that says the target
# was picked up, lifted, carried, taken or moved away could be printed with no pickup or
# carry event behind it and with is_uncertain left false, so the reader got an action the
# evidence did not contain. It showed up on real runs: "The person moves from standing near
# the table to walking away while holding the laptop" carried zero event ids and was marked
# certain, and "The cell phone moved from the table to an unknown location" did the same.
#
# The rule is class- and verb-based and knows nothing about any video: a sentence about the
# target that asserts a transfer must be backed by a pickup-class event id in its own claim,
# or be marked uncertain. Three outcomes, in this order:
#   1. the claim is already uncertain, or cites a pickup-class event id: nothing to do;
#   2. the sentence itself hedges ("likely", "may have"): the claim is marked uncertain,
#      because the flag and the words have to agree;
#   3. the claim cites no pickup-class id: it is marked uncertain, and when the timeline does
#      hold pickup-class events they are added to its evidence, so the reader can follow the
#      sentence to them.
# The words are never rewritten or removed. A sentence the visual analysis produced is
# evidence of what it saw, even when tracking did not confirm it; the honest fix is to mark
# it uncertain, not to delete it. Every action is logged.
# ---------------------------------------------------------------------------

_PICKUP_EVENT_TYPES = frozenset({"PICKUP", "POSSIBLE_PICKUP", "CARRIED", "POSSIBLE_CARRIED"})

# Verbs that assert the target left its place, in someone's hands or under its own power.
_TRANSFER_VERB_RE = re.compile(
    r"(?:\bpick(?:s|ed)?\s+up\b"
    r"|\bpicking\s+up\b"
    r"|\bpick-?up\b"
    r"|\blift(?:s|ed|ing)?\b"
    r"|\bcarr(?:y|ies|ied|ying)\b"
    r"|\bhold(?:s|ing)?\b|\bheld\b"
    r"|\btak(?:e|es|en|ing)\s+(?:it|them|the|away|out)\b"
    r"|\btook\s+(?:it|them|the|away|out)\b"
    r"|\bremov(?:e|es|ed|ing)\b"
    r"|\bmov(?:e|es|ed|ing)\s+(?:it|them|the\s+\w+)?\s*"
    r"(?:off\b|away\b|out\s+of\b|from\s+[^.]{0,60}?\bto\b))",
    re.IGNORECASE,
)

# Words that already present the action as a possibility rather than a fact.
_HEDGE_RE = re.compile(
    r"\b(?:likely|probably|possibly|possible|may|might|could|appears?|seems?|suggests?|"
    r"uncertain|unclear|candidate|cannot|can't)\b",
    re.IGNORECASE,
)


def _target_terms(target: str) -> Tuple[str, ...]:
    """How a sentence may name the target: the full class name and its head noun.

    "cell phone" also appears as "phone", so the last word counts as a name too.
    """
    low = (target or "").strip().lower()
    if not low:
        return ()
    terms = {low}
    words = low.split()
    if len(words) > 1:
        terms.add(words[-1])
    return tuple(sorted(terms))


def _asserts_transfer(sentence: str, terms: Tuple[str, ...]) -> bool:
    """True when the sentence says the target was picked up, carried, taken or moved away.

    A sentence that names no form of the target is about something else and is left alone,
    and a sentence that denies the action ("no pickup of the laptop is observed") is not an
    assertion.
    """
    low = (sentence or "").lower()
    if not low or not terms or not any(term in low for term in terms):
        return False
    if _denied_action(sentence) == "transfer":
        return False
    return bool(_TRANSFER_VERB_RE.search(low))


def _claim_update(claim: EvidenceClaim, **updates: Any) -> EvidenceClaim:
    try:
        return claim.model_copy(update=updates)
    except AttributeError:  # pydantic v1
        return claim.copy(update=updates)


def _enforce_pickup_evidence(
    claims: List[EvidenceClaim],
    temporal_events: List[Any],
    target: str,
    is_note: Optional[Any] = None,
) -> Tuple[List[EvidenceClaim], List[dict]]:
    """Hedge or remove transfer sentences that carry no pickup-class evidence.

    Returns the claims and a list of the actions taken, so the caller can log them. Notes
    (uncertainty notes and pipeline notes) are never rewritten: they are the place where the
    pipeline says what it does not know.
    """
    terms = _target_terms(target)
    pickup_ids: List[str] = []
    for event in temporal_events:
        if getattr(event, "event_type", None) not in _PICKUP_EVENT_TYPES:
            continue
        event_id = getattr(event, "event_id", None)
        if event_id and event_id not in pickup_ids:
            pickup_ids.append(event_id)
    pickup_id_set = set(pickup_ids)

    kept: List[EvidenceClaim] = []
    actions: List[dict] = []
    for claim in claims:
        if is_note is not None and is_note(claim):
            kept.append(claim)
            continue
        sentences = _split_sentences(claim.statement)
        transfer = [s for s in sentences if _asserts_transfer(s, terms)]
        if not transfer:
            kept.append(claim)
            continue
        cited = set(claim.supporting_event_ids or [])
        if claim.is_uncertain or (cited & pickup_id_set):
            kept.append(claim)
            continue
        joined = " ".join(transfer)
        if any(_HEDGE_RE.search(s) for s in transfer):
            kept.append(_claim_update(claim, is_uncertain=True))
            actions.append({"action": "marked_uncertain_hedged", "sentence": joined})
            continue
        if pickup_ids:
            added = [i for i in pickup_ids if i not in cited]
            kept.append(_claim_update(
                claim,
                is_uncertain=True,
                supporting_event_ids=list(claim.supporting_event_ids or []) + added,
            ))
            actions.append({"action": "marked_uncertain_with_pickup_events", "sentence": joined})
            continue
        kept.append(_claim_update(claim, is_uncertain=True))
        actions.append({"action": "marked_uncertain_no_pickup_evidence", "sentence": joined})
    return kept, actions
