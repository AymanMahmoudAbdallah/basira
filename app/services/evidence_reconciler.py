"""Phase 5: Multi-Source Evidence Reconciliation & Semantic Contradiction Layer.

Reconciles:
  1. YOLO target & context detections
  2. Target & context tracking identities (UIDs)
  3. Phase 2 spatial & temporal relationships
  4. Phase 3 temporal events (`POSSIBLE_INTERACTION`, `POSSIBLE_INTERACTION_LOSS`, `POSSIBLE_DISAPPEARANCE`, etc.)
  5. Qwen2.5-VL frame_observations, cross_frame_observations, and free-text assessments

Builds a structured `claim_audit` trail, detects temporal-aware contradictions
(CARRIED vs LEFT_BEHIND, PICKED_UP vs NOT_PICKED_UP, ON_SURFACE vs CARRIED, STATIONARY vs WALKING),
tracks omitted endpoint/intermediate frames without inventing absence, and resolves
a grounded `final_video_state` and `object_state_sequence`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.schemas.result import Phase1TrackingResult
from app.schemas.understanding import (
    ReconciledClaimRecord,
    ReconciledConflict,
    ReconciliationReport,
    SelectedClipSegment,
    TemporalEvent,
    VLMAnalysisResult,
)


def _overlaps(a: Tuple[float, float], b: Tuple[float, float], tol: float = 0.25) -> bool:
    return min(a[1], b[1]) >= (max(a[0], b[0]) - tol)


class EvidenceReconciler:
    """Reconciles tracking/geometric/event evidence with Qwen visual observations."""

    def reconcile(
        self,
        phase1_result: Phase1TrackingResult,
        temporal_events: List[TemporalEvent],
        segments: List[SelectedClipSegment],
        vlm_result: VLMAnalysisResult,
    ) -> ReconciliationReport:
        target_uid = phase1_result.tracks[0].object_uid if phase1_result.tracks else None
        context_uids = [t.object_uid for t in (phase1_result.context_tracks or [])]

        supported_ids: List[str] = []
        uncertain_ids: List[str] = []
        conflicts: List[ReconciledConflict] = []
        summary_points: List[str] = []
        rejected_vlm_claims: List[str] = []
        tracking_vs_visibility_notes: List[str] = []
        claim_audit: List[ReconciledClaimRecord] = []
        object_state_sequence: List[str] = []

        target_kw = phase1_result.target_class.lower()
        has_valid_late_evidence = (
            not vlm_result.is_mock_vlm
            and (vlm_result.is_valid_structured or vlm_result.valid_chunk_count > 0)
            and vlm_result.final_state_reason == "CONFIRMED_BY_LATE_FRAMES"
        )
        vlm_usable = (not vlm_result.is_mock_vlm) and (vlm_result.is_valid_structured or has_valid_late_evidence)

        # 1. Structured VLM validation errors
        if not vlm_result.is_valid_structured:
            err_msg = "; ".join(vlm_result.validation_errors[:3])
            conflicts.append(ReconciledConflict(
                conflict_type="vlm_validation_failure",
                description=f"VLM structured output failed validation: {err_msg}",
                object_uids=[u for u in [target_uid] if u],
            ))
            rejected_vlm_claims.append(f"Unvalidated VLM output rejected ({err_msg}).")

        # 2. Check for VLM claiming visibility when YOLO/tracking had zero detections
        init_lower = vlm_result.initial_visible_state.lower()
        vis_text_lower = (
            f"{vlm_result.initial_visible_state} {vlm_result.important_interactions} "
            f"{vlm_result.movement_summary} {vlm_result.last_visible_state}"
        ).lower()
        if (
            not vlm_result.is_mock_vlm
            and phase1_result.total_target_detections == 0
            and any(kw in vis_text_lower for kw in ("visible", "present", target_kw))
            and not any(neg in init_lower for neg in ("not ", "no ", "unobservable", "unavailable", "validation failed"))
        ):
            conflicts.append(ReconciledConflict(
                conflict_type="vlm_without_detection_support",
                description=(
                    f"VLM reported '{phase1_result.target_class}' as visible, but YOLO/tracking recorded 0 target detections."
                ),
            ))
            rejected_vlm_claims.append(
                f"Rejected visibility claim for '{phase1_result.target_class}' (0 YOLO/tracking detections)."
            )

        # 3. Check frame-level & cross-frame VLM observations against provided frames & timestamps
        provided_frame_ts: Dict[int, float] = {
            int(f.frame_idx): float(f.timestamp_sec)
            for seg in segments
            for f in seg.frames
        }
        if not provided_frame_ts and vlm_result.segment_timestamps:
            provided_frame_ts = {
                int(x["frame_idx"]): float(x["timestamp_sec"])
                for x in vlm_result.segment_timestamps
                if "frame_idx" in x and "timestamp_sec" in x
            }

        for fobs in vlm_result.frame_observations:
            if provided_frame_ts and fobs.raw_frame_idx not in provided_frame_ts:
                conflicts.append(ReconciledConflict(
                    conflict_type="unprovided_frame_reference",
                    description=f"VLM referenced frame {fobs.raw_frame_idx}, which was not in selected frames.",
                    timestamps_sec=[fobs.timestamp_sec],
                ))
            elif provided_frame_ts and fobs.raw_frame_idx in provided_frame_ts:
                expected_ts = provided_frame_ts[fobs.raw_frame_idx]
                if abs(fobs.timestamp_sec - expected_ts) > 0.25:
                    conflicts.append(ReconciledConflict(
                        conflict_type="timestamp_mismatch",
                        description=(
                            f"VLM frame {fobs.raw_frame_idx} timestamp {fobs.timestamp_sec:.2f}s "
                            f"mismatches selected frame timestamp {expected_ts:.2f}s."
                        ),
                        timestamps_sec=[fobs.timestamp_sec, expected_ts],
                    ))

        for cobs in vlm_result.cross_frame_observations:
            if provided_frame_ts and any(int(r) not in provided_frame_ts for r in cobs.observed_frame_indices):
                conflicts.append(ReconciledConflict(
                    conflict_type="unprovided_frame_reference",
                    description="VLM cross_frame_observation referenced unprovided frame index.",
                    timestamps_sec=[cobs.first_seen_sec, cobs.last_seen_sec],
                ))
            if cobs.last_seen_sec < cobs.first_seen_sec:
                conflicts.append(ReconciledConflict(
                    conflict_type="invalid_temporal_order",
                    description=(
                        f"VLM cross_frame_observation has reversed timestamps "
                        f"({cobs.first_seen_sec:.2f}s > {cobs.last_seen_sec:.2f}s)."
                    ),
                    timestamps_sec=[cobs.first_seen_sec, cobs.last_seen_sec],
                ))

        # 3a. Detect omitted endpoint frames (e.g. final frame 511 missing from frame_observations)
        omitted_endpoint_frames: List[int] = []
        if provided_frame_ts and vlm_usable and vlm_result.frame_observations:
            observed_fidxs = {int(fo.raw_frame_idx) for fo in vlm_result.frame_observations}
            max_fidx = max(provided_frame_ts.keys(), key=lambda k: provided_frame_ts[k])
            if max_fidx not in observed_fidxs:
                omitted_endpoint_frames.append(max_fidx)
                tracking_vs_visibility_notes.append(
                    f"Endpoint frame {max_fidx} ({provided_frame_ts[max_fidx]:.2f}s) had no detailed VLM frame_observation; "
                    "state at final frame preserved as uncertain without fabricating absence."
                )

        # 3b. Detect intermediate chunk omission (present earlier and later, omitted in between)
        sorted_fobs = sorted(vlm_result.frame_observations, key=lambda x: x.timestamp_sec)
        if vlm_usable and len(sorted_fobs) >= 3:
            vis_flags = [any(target_kw in o.lower() for o in fo.visible_objects) for fo in sorted_fobs]
            first_true = next((i for i, v in enumerate(vis_flags) if v), None)
            last_true = next((len(vis_flags) - 1 - i for i, v in enumerate(reversed(vis_flags)) if v), None)
            if first_true is not None and last_true is not None and last_true > first_true + 1:
                omitted_mid = [sorted_fobs[i] for i in range(first_true + 1, last_true) if not vis_flags[i]]
                if omitted_mid:
                    t_a, t_b = omitted_mid[0].timestamp_sec, omitted_mid[-1].timestamp_sec
                    tracking_vs_visibility_notes.append(
                        f"Intermediate omission of '{phase1_result.target_class}' in frames [{t_a:.2f}s..{t_b:.2f}s]; "
                        "object re-observed later, so omission does not indicate removal."
                    )

        # 3c. Distinguish tracker ID loss from actual visual presence/disappearance
        if phase1_result.tracks and vlm_usable:
            t_trk = phase1_result.tracks[0]
            if t_trk.final_status in ("lost", "missing"):
                later_vis_times = [
                    fobs.timestamp_sec
                    for fobs in vlm_result.frame_observations
                    if fobs.timestamp_sec > (t_trk.last_seen_sec + 0.25)
                    and any(target_kw in obj.lower() for obj in fobs.visible_objects)
                ]
                if later_vis_times:
                    tracking_vs_visibility_notes.append(
                        f"TRACK_LOST at {t_trk.last_seen_sec:.2f}s while OBJECT_VISIBLE visually in VLM frames up to {max(later_vis_times):.2f}s."
                    )

        # 3d. Disappearance claimed while later VLM observations still show target object
        if vlm_usable and sorted_fobs:
            max_vis_ts = max(
                (fo.timestamp_sec for fo in sorted_fobs if any(target_kw in o.lower() for o in fo.visible_objects)),
                default=-1.0,
            )
            for evt in temporal_events:
                if evt.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE") and max_vis_ts > (evt.timestamp_sec + 0.5):
                    tracking_vs_visibility_notes.append(
                        f"{evt.event_type} at {evt.timestamp_sec:.2f}s superseded by visual presence at {max_vis_ts:.2f}s."
                    )

        # 4. Build structured Claim Audit & Semantic Contradiction Checks
        claim_seq = 0

        def _next_id(prefix: str) -> str:
            nonlocal claim_seq
            claim_seq += 1
            return f"{prefix}_{claim_seq}"

        # 4a. Extract carrying / pickup / left-behind / motion claims from frame_observations + cross_frame_observations
        carry_frame_idxs: List[int] = []
        carry_frame_ts: List[float] = []
        surface_frame_idxs: List[int] = []
        surface_frame_ts: List[float] = []
        stationary_spans: List[Tuple[float, float]] = []
        walking_spans: List[Tuple[float, float]] = []

        for fo in sorted_fobs:
            obs_low = fo.visual_observations.lower()
            has_target = any(target_kw in o.lower() for o in fo.visible_objects)
            if has_target and any(w in obs_low for w in ("carrying", "carries", "holding", "holds", "with the " + target_kw, "with " + target_kw)):
                carry_frame_idxs.append(fo.raw_frame_idx)
                carry_frame_ts.append(fo.timestamp_sec)
            elif has_target and any(w in obs_low for w in ("on desk", "on a desk", "on the desk", "on table", "on the table", "on a table")):
                surface_frame_idxs.append(fo.raw_frame_idx)
                surface_frame_ts.append(fo.timestamp_sec)
            if any(w in obs_low for w in ("standing", "stationary")):
                stationary_spans.append((fo.timestamp_sec, fo.timestamp_sec))
            if any(w in obs_low for w in ("walking", "exits", "exiting", "moving away")):
                walking_spans.append((fo.timestamp_sec, fo.timestamp_sec))

        for cobs in (vlm_result.global_cross_frame_observations or vlm_result.cross_frame_observations):
            desc_low = cobs.description.lower()
            obs_t = cobs.observation_type.upper()
            if any(w in desc_low for w in ("carrying", "carries", "picked up")) or obs_t in ("CARRY", "PICKUP", "DEPARTURE"):
                if any(w in desc_low for w in ("carrying", "carries", target_kw)):
                    for fi, ft in zip(cobs.observed_frame_indices, cobs.observed_timestamps_sec):
                        if fi not in carry_frame_idxs:
                            carry_frame_idxs.append(fi)
                            carry_frame_ts.append(ft)

        # Also check movement_summary / important_interactions for carrying if frame_observations support target+person
        vlm_carry_text = f"{vlm_result.important_interactions} {vlm_result.movement_summary} {vlm_result.pickup_or_placement_assessment}".lower()
        has_carry_evidence = bool(carry_frame_idxs) or (
            vlm_usable
            and any(w in vlm_carry_text for w in ("carrying", "carries", "carried"))
            and not any(neg in vlm_carry_text for neg in ("not carried", "cannot be confirmed", "no evidence"))
        )
        if has_carry_evidence:
            carry_id = _next_id("claim_carry")
            claim_audit.append(ReconciledClaimRecord(
                claim_id=carry_id,
                claim_type="CARRIED",
                supporting_frame_indices=sorted(carry_frame_idxs),
                supporting_timestamps_sec=sorted(carry_frame_ts),
                uncertainty="strongly_supported" if len(carry_frame_idxs) >= 2 else "possible",
                status="accepted",
                resolution_reason="Supported by multi-frame visual observations of person holding/carrying target.",
            ))
        else:
            carry_id = None

        # Check LEFT_BEHIND claim in last_visible_state
        last_low = vlm_result.last_visible_state.lower()
        claims_left_behind = any(
            kw in last_low
            for kw in ("left behind", "leaving the " + target_kw + " behind", "leaving " + target_kw + " behind", "leaves the " + target_kw + " behind")
        )
        # Check whether any post-exit frame observation shows target alone on surface (without person)
        has_post_exit_surface_proof = False
        if sorted_fobs:
            last_fo = sorted_fobs[-1]
            last_objs_low = [o.lower() for o in last_fo.visible_objects]
            last_obs_low = last_fo.visual_observations.lower()
            if (
                any(target_kw in o for o in last_objs_low)
                and not any("person" in o for o in last_objs_low)
                and any(w in last_obs_low for w in ("on desk", "on the desk", "on table", "on the table", "remains"))
            ):
                has_post_exit_surface_proof = True

        if claims_left_behind:
            lb_id = _next_id("claim_left_behind")
            if carry_id is not None and not has_post_exit_surface_proof:
                claim_audit.append(ReconciledClaimRecord(
                    claim_id=lb_id,
                    claim_type="LEFT_BEHIND",
                    supporting_frame_indices=[],
                    supporting_timestamps_sec=[],
                    uncertainty="unknown",
                    contradictory_claim_ids=[carry_id],
                    status="rejected",
                    resolution_reason=(
                        "Rejected LEFT_BEHIND: no post-exit frame shows target remaining on surface; "
                        "contradicted by accepted CARRIED evidence."
                    ),
                ))
                # Link back to carry_id
                for rec_c in claim_audit:
                    if rec_c.claim_id == carry_id:
                        rec_c.contradictory_claim_ids.append(lb_id)
                conflicts.append(ReconciledConflict(
                    conflict_type="semantic_contradiction_carried_vs_left_behind",
                    description=(
                        "Rejected contradictory LEFT_BEHIND claim in last_visible_state because frames show "
                        f"'{phase1_result.target_class}' being carried with no post-exit surface evidence."
                    ),
                    timestamps_sec=sorted(carry_frame_ts),
                ))
                rejected_vlm_claims.append(f"Rejected LEFT_BEHIND claim: {vlm_result.last_visible_state}")
            elif has_post_exit_surface_proof:
                claim_audit.append(ReconciledClaimRecord(
                    claim_id=lb_id,
                    claim_type="LEFT_BEHIND",
                    supporting_frame_indices=[sorted_fobs[-1].raw_frame_idx],
                    supporting_timestamps_sec=[sorted_fobs[-1].timestamp_sec],
                    uncertainty="observed",
                    status="accepted",
                    resolution_reason="Confirmed by post-exit frame showing target remaining on surface.",
                ))

        # Check ON_SURFACE vs CARRIED (contradictory if overlapping timestamps; valid if sequential)
        if surface_frame_ts and carry_frame_ts:
            surf_id = _next_id("claim_surface")
            overlap_sc = any(abs(st - ct) <= 0.25 for st in surface_frame_ts for ct in carry_frame_ts)
            if overlap_sc:
                claim_audit.append(ReconciledClaimRecord(
                    claim_id=surf_id,
                    claim_type="ON_SURFACE",
                    supporting_frame_indices=sorted(surface_frame_idxs),
                    supporting_timestamps_sec=sorted(surface_frame_ts),
                    uncertainty="unknown",
                    contradictory_claim_ids=[carry_id] if carry_id else [],
                    status="rejected",
                    resolution_reason="Overlapping ON_SURFACE and CARRIED timestamps detected.",
                ))
                conflicts.append(ReconciledConflict(
                    conflict_type="semantic_contradiction_surface_vs_carried",
                    description="Conflicting ON_SURFACE and CARRIED claims at overlapping timestamps.",
                    timestamps_sec=sorted(set(surface_frame_ts) & set(carry_frame_ts)) or sorted(carry_frame_ts),
                ))
            else:
                claim_audit.append(ReconciledClaimRecord(
                    claim_id=surf_id,
                    claim_type="ON_SURFACE",
                    supporting_frame_indices=sorted(surface_frame_idxs),
                    supporting_timestamps_sec=sorted(surface_frame_ts),
                    uncertainty="observed",
                    status="accepted",
                    resolution_reason="Sequential transition: ON_SURFACE earlier, CARRIED later.",
                ))

        # Check sequential STATIONARY vs WALKING (only flag if overlapping at same timestamp)
        if stationary_spans and walking_spans:
            overlap_sw = any(_overlaps(s, w, tol=0.05) for s in stationary_spans for w in walking_spans)
            if not overlap_sw:
                claim_audit.append(ReconciledClaimRecord(
                    claim_id=_next_id("claim_seq_motion"),
                    claim_type="STATIONARY_THEN_WALKING",
                    supporting_timestamps_sec=sorted({t[0] for t in stationary_spans + walking_spans}),
                    uncertainty="observed",
                    status="accepted",
                    resolution_reason="Valid sequential transition (stationary early, walking later).",
                ))

        # 4b. Reconcile Phase 3 events with VLM interaction/pickup assessment
        vlm_inter_lower = f"{vlm_result.important_interactions} {vlm_result.pickup_or_placement_assessment}".lower()
        uncertain_phrases = (
            "cannot be confirmed", "not confirmed", "uncertain", "no evidence",
            "unclear", "unobservable", "insufficient", "not clearly visible",
        )
        vlm_denies_interaction = any(
            neg in vlm_inter_lower
            for neg in ("no interaction", "did not interact", "no contact", "remained untouched", "not picked up", "no one")
        )
        vlm_insufficient = any(kw in vlm_inter_lower for kw in uncertain_phrases)
        vlm_supports_pickup = (
            vlm_usable
            and not vlm_denies_interaction
            and not vlm_insufficient
            and (
                vlm_result.final_video_state in ("CARRIED", "PICKED_UP")
                or has_carry_evidence
                or any(kw in vlm_inter_lower for kw in ("picked up", "picks up", "lifted", "lifts", "carries", "carried", "carrying", "removes"))
            )
        )
        vlm_claims_interaction = (
            vlm_usable
            and not vlm_denies_interaction
            and not vlm_insufficient
            and (
                vlm_supports_pickup
                or any(kw in vlm_inter_lower for kw in ("person", "hand", "touches", "touched", "holds", "held", "interacts"))
            )
        )

        has_interaction_evidence = bool(
            phase1_result.context_tracks
            or phase1_result.temporal_relationships
            or any(
                e.event_type in (
                    "POSSIBLE_INTERACTION", "POSSIBLE_INTERACTION_LOSS",
                    "POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "POSSIBLE_PLACEMENT",
                )
                for e in temporal_events
            )
        )
        # Check PICKED_UP vs NOT_PICKED_UP contradiction
        denies_pickup_text = any(
            p in f"{vlm_result.last_visible_state} {vlm_result.pickup_or_placement_assessment}".lower()
            for p in ("not picked up", "never picked up", "remained untouched", "not lifted")
        )
        if has_carry_evidence and denies_pickup_text:
            np_id = _next_id("claim_not_picked_up")
            claim_audit.append(ReconciledClaimRecord(
                claim_id=np_id,
                claim_type="NOT_PICKED_UP",
                uncertainty="unknown",
                contradictory_claim_ids=[carry_id] if carry_id else [],
                status="rejected",
                resolution_reason="Rejected NOT_PICKED_UP because multi-frame carrying evidence was observed.",
            ))
            conflicts.append(ReconciledConflict(
                conflict_type="semantic_contradiction_pickup_vs_not_picked_up",
                description="Rejected contradictory NOT_PICKED_UP claim against observed carrying frames.",
                timestamps_sec=sorted(carry_frame_ts),
            ))

        if vlm_claims_interaction and not has_interaction_evidence:
            conflicts.append(ReconciledConflict(
                conflict_type="unsupported_vlm_interaction_claim",
                description=(
                    "VLM claimed person/object interaction or pickup, but tracking, context, "
                    "and temporal events recorded no supporting context tracks or interaction evidence."
                ),
                object_uids=[u for u in [target_uid] if u],
            ))
            rejected_vlm_claims.append(
                f"Rejected unsupported VLM interaction/pickup claim: {vlm_result.important_interactions}"
            )

        for evt in temporal_events:
            if evt.uncertainty == "observed":
                supported_ids.append(evt.event_id)
                continue

            if evt.event_type in ("POSSIBLE_INTERACTION", "POSSIBLE_INTERACTION_LOSS", "POSSIBLE_PICKUP", "POSSIBLE_CARRIED"):
                if not vlm_result.is_mock_vlm and vlm_denies_interaction and not vlm_insufficient:
                    conflicts.append(ReconciledConflict(
                        conflict_type="event_contradicted_by_vlm",
                        description=(
                            f"Phase 3 {evt.event_type} at {evt.timestamp_sec:.2f}s was directly contradicted by VLM."
                        ),
                        event_ids=[evt.event_id],
                        object_uids=[u for u in [evt.object_uid, evt.subject_uid] if u],
                        timestamps_sec=[evt.timestamp_sec],
                    ))
                    uncertain_ids.append(evt.event_id)
                    rejected_vlm_claims.append(
                        f"Conflict on {evt.event_type} at {evt.timestamp_sec:.2f}s: VLM denied interaction."
                    )
                elif vlm_supports_pickup and has_interaction_evidence:
                    supported_ids.append(evt.event_id)
                else:
                    uncertain_ids.append(evt.event_id)
            else:
                uncertain_ids.append(evt.event_id)

        # 5. Resolve Object-State Sequence & Final Video State
        if surface_frame_idxs or (phase1_result.total_target_detections > 0 and ("desk" in init_lower or "table" in init_lower)):
            object_state_sequence.append("ON_SURFACE")
        if has_interaction_evidence or any(e.event_type == "POSSIBLE_INTERACTION" for e in temporal_events):
            object_state_sequence.append("BEING_HANDLED")
        if vlm_supports_pickup and has_interaction_evidence:
            object_state_sequence.append("PICKED_UP")
        if has_carry_evidence and has_interaction_evidence:
            object_state_sequence.append("CARRIED")

        video_duration = float(phase1_result.video_metadata.duration_sec or 0.0)
        seg_max_ts = max((float(f.timestamp_sec) for seg in segments for f in seg.frames), default=0.0)
        seg_min_ts = min((float(f.timestamp_sec) for seg in segments for f in seg.frames), default=0.0)
        if seg_max_ts == 0.0 and vlm_result.segment_timestamps:
            seg_max_ts = max((float(x.get("timestamp_sec", 0.0)) for x in vlm_result.segment_timestamps), default=0.0)
            seg_min_ts = min((float(x.get("timestamp_sec", 0.0)) for x in vlm_result.segment_timestamps), default=0.0)
        cov_ratio = round((seg_max_ts - seg_min_ts) / video_duration, 4) if video_duration > 0.0 else 1.0
        tail_gap = max(0.0, video_duration - seg_max_ts) if video_duration > 0.0 else 0.0

        if video_duration > 0.0 and tail_gap > 2.5 and not vlm_result.is_mock_vlm:
            final_video_state = "UNKNOWN"
            final_state_reason = f"INCOMPLETE_TEMPORAL_COVERAGE (covered_end={seg_max_ts:.2f}s, video_duration={video_duration:.2f}s)"
        elif has_post_exit_surface_proof and not has_carry_evidence:
            final_video_state = "ON_SURFACE"
            final_state_reason = "CONFIRMED_LEFT_BEHIND_ON_SURFACE"
        elif has_valid_late_evidence and vlm_result.final_video_state in ("PICKED_UP", "CARRIED"):
            final_video_state = vlm_result.final_video_state
            final_state_reason = vlm_result.final_state_reason or "CONFIRMED_BY_LATE_FRAMES"
        elif has_carry_evidence and has_interaction_evidence and (vlm_result.is_valid_structured or has_valid_late_evidence):
            final_video_state = "CARRIED"
            final_state_reason = "CONFIRMED_BY_LATE_FRAMES"
        elif has_valid_late_evidence and vlm_result.final_video_state not in ("", "UNKNOWN"):
            final_video_state = vlm_result.final_video_state
            final_state_reason = vlm_result.final_state_reason
        elif not vlm_result.is_valid_structured:
            final_video_state = "UNKNOWN"
            final_state_reason = "VLM_VALIDATION_FAILED"
        else:
            final_video_state = vlm_result.final_video_state or "UNKNOWN"
            final_state_reason = vlm_result.final_state_reason or "RECONCILED_FROM_LATE_FRAMES"

        # Build concise reconciled summary points
        if phase1_result.tracks:
            summary_points.append(
                f"Target '{phase1_result.target_class}' tracked from {phase1_result.first_seen_sec:.2f}s to {phase1_result.last_seen_sec:.2f}s."
            )
        if phase1_result.context_tracks:
            ctx_classes = sorted({t.class_name for t in phase1_result.context_tracks})
            summary_points.append(f"Context objects tracked: {', '.join(ctx_classes)}.")
        if (
            vlm_usable
            and not any(
                c.conflict_type in ("vlm_without_detection_support", "unsupported_vlm_interaction_claim")
                for c in conflicts
            )
        ):
            summary_points.append(f"VLM interaction assessment: {vlm_result.important_interactions}")
            summary_points.append(f"VLM pickup/placement assessment: {vlm_result.pickup_or_placement_assessment}")

        if conflicts or vlm_result.is_mock_vlm or not vlm_result.is_valid_structured:
            certainty = "uncertain"
        elif uncertain_ids:
            certainty = "partially_supported"
        else:
            certainty = "observed"

        last_seen_val = phase1_result.last_seen_sec
        track_exp_vals = [
            float(e.metadata["track_expired_sec"])
            for e in temporal_events
            if e.metadata and e.metadata.get("track_expired_sec") is not None
        ]
        track_expired_val = max(track_exp_vals) if track_exp_vals else None
        first_absent_val = None
        if vlm_usable and sorted_fobs:
            ref_t = last_seen_val if last_seen_val is not None else -1.0
            absent_ts = [
                float(fobs.timestamp_sec)
                for fobs in sorted_fobs
                if fobs.timestamp_sec > ref_t
                and not any(target_kw in obj.lower() for obj in fobs.visible_objects)
                and final_video_state in ("PICKED_UP", "CARRIED", "ABSENT")
            ]
            if absent_ts:
                first_absent_val = absent_ts[0]

        return ReconciliationReport(
            target_uid=target_uid,
            context_uids=context_uids,
            supported_event_ids=supported_ids,
            uncertain_event_ids=uncertain_ids,
            conflicts=conflicts,
            reconciled_summary_points=summary_points,
            rejected_vlm_claims=rejected_vlm_claims,
            tracking_vs_visibility_notes=tracking_vs_visibility_notes,
            final_video_state=final_video_state,
            final_state_reason=final_state_reason,
            timeline_coverage_ratio=cov_ratio,
            last_seen_sec=last_seen_val,
            track_expired_sec=track_expired_val,
            first_confirmed_absent_sec=first_absent_val,
            claim_audit=claim_audit,
            object_state_sequence=object_state_sequence,
            omitted_endpoint_frames=omitted_endpoint_frames,
            overall_certainty=certainty,  # type: ignore[arg-type]
        )
