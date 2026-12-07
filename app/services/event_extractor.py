"""Module E: Temporal Event Extraction (Phase 3 Improved).

Consumes Phase 1 target trajectories & EventPipeline outputs plus Phase 2 context tracks,
spatial relationships, and temporal relationship summaries to produce grounded chronological
`TemporalEvent` records:
  - FIRST_APPEARANCE
  - MOVEMENT
  - POSSIBLE_INTERACTION (requires overlap or spatial state progression across >=2 frames; NEAR alone is insufficient)
  - POSSIBLE_INTERACTION_LOSS (geometric separation, target/context absence, or track loss after POSSIBLE_INTERACTION)
  - POSSIBLE_PICKUP / POSSIBLE_PLACEMENT / POSSIBLE_CARRIED
  - OCCLUSION
  - DISAPPEARANCE / POSSIBLE_DISAPPEARANCE (elapsed-time grounded; never equates lost track with physical theft)
  - REAPPEARANCE (preserves uncertainty when identity link is heuristic/unverified)

Strict grounding: Bounding-box geometry and sparse sampling alone never prove semantic
actions (`HOLDING`, `USING`, `PICKING_UP`, `THEFT`) or continuous persistence between samples.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.vlm_config import Phase2Config
from app.schemas.result import (
    Phase1TrackingResult,
    SpatialRelationshipObservation,
    TemporalRelationshipSummary,
    TrackTrajectory,
)
from app.schemas.understanding import TemporalEvent




def _deterministic_event_id(job_id: str, event_type: str, obj_uid: Optional[str], subj_uid: Optional[str], ts: float) -> str:
    raw = f"{job_id}|{event_type}|{obj_uid or ''}|{subj_uid or ''}|{ts:.4f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]

def _center(bbox_norm: List[float]) -> tuple[float, float]:
    return (bbox_norm[0] + bbox_norm[2]) * 0.5, (bbox_norm[1] + bbox_norm[3]) * 0.5


def _at_edge(bbox_norm: List[float], margin: float) -> bool:
    return (
        bbox_norm[0] <= margin
        or bbox_norm[1] <= margin
        or bbox_norm[2] >= (1.0 - margin)
        or bbox_norm[3] >= (1.0 - margin)
    )


_SETTLE_STEP_NORM = 0.02      # a step shorter than this counts as "not moving" (normalized center distance)
_SETTLE_MIN_SAMPLES = 3        # consecutive still samples needed before a settle counts
_SETTLE_DEDUPE_SEC = 0.5       # two placement candidates closer than this are the same event
_LIFT_STEP_NORM = 0.004        # one upward step at least this large (normalized) starts a rise
_LIFT_MIN_PRIOR_SAMPLES = 2    # samples the object must be seen in before a rise can count as a pickup
_SAMPLE_GAP_FACTOR = 1.6       # a step longer than this multiple of the median interval breaks a rise


def _compute_interaction_confidence(obs_count: int, has_overlap: bool, state_changes: int) -> float:
    """Deterministic evidence-based confidence bounded in [0.25, 0.75] for unconfirmed interaction candidates."""
    obs_factor = 0.08 * min(max(0, obs_count), 4)
    overlap_bonus = 0.15 if has_overlap else 0.0
    progression_bonus = 0.05 * min(max(0, state_changes - 1), 2)
    return round(min(0.75, max(0.25, 0.25 + obs_factor + overlap_bonus + progression_bonus)), 4)


def _compute_disappearance_confidence(elapsed_gap_sec: float, min_gap_sec: float, obs_count: int) -> float:
    """Deterministic evidence-based confidence bounded in [0.30, 0.72] for possible disappearance."""
    gap_ratio = min(1.0, max(0.0, elapsed_gap_sec / max(0.5, min_gap_sec * 2.0)))
    track_support = min(0.15, 0.03 * min(obs_count, 5))
    return round(min(0.72, max(0.30, 0.35 + 0.22 * gap_ratio + track_support)), 4)


class TemporalEventExtractor:
    """Extracts grounded temporal events from Phase 1 tracking and Phase 2 scene relationships."""

    def __init__(self, config: Phase2Config) -> None:
        self.config = config

    def extract(self, phase1_result: Phase1TrackingResult) -> List[TemporalEvent]:
        events: List[TemporalEvent] = []
        raw_events = phase1_result.events or []
        tracks_by_uid: Dict[str, TrackTrajectory] = {
            t.object_uid: t for t in phase1_result.tracks
        }
        ctx_tracks_by_uid: Dict[str, TrackTrajectory] = {
            t.object_uid: t for t in (phase1_result.context_tracks or [])
        }
        video_duration = float(phase1_result.video_metadata.duration_sec or 0.0)

        # 1. Translate EventPipeline records into Phase 2/3 TemporalEvents
        for raw in raw_events:
            etype = raw.get("event_type", "")
            ts = float(raw.get("timestamp_sec", raw.get("timestamp_utc", 0.0)))
            tid = raw.get("track_id")
            uid = raw.get("object_uid")
            conf = float(raw.get("confidence", 0.5))
            frame_id = int(raw.get("frame_id", 0))
            meta = raw.get("metadata", {}) or {}
            trk = tracks_by_uid.get(uid) if uid else None

            if etype == "OBJECT_APPEARED":
                events.append(TemporalEvent(
                    event_id=raw.get("event_id", uuid.uuid4().hex),
                    event_type="FIRST_APPEARANCE",
                    timestamp_sec=ts,
                    track_id=tid,
                    object_uid=uid,
                    supporting_observations=[
                        f"Detected {phase1_result.target_class} (track {tid}) at {ts:.2f}s."
                    ],
                    confidence=conf,
                    uncertainty="observed",
                    event_status="observed",
                    first_seen_sec=ts,
                    last_seen_sec=ts,
                    observed_timestamps_sec=[ts],
                    related_frames=[frame_id] if frame_id > 0 else [],
                    metadata=meta,
                ))
            elif etype == "OBJECT_MOVED":
                disp = meta.get("displacement_norm", 0.0)
                events.append(TemporalEvent(
                    event_id=raw.get("event_id", uuid.uuid4().hex),
                    event_type="MOVEMENT",
                    timestamp_sec=ts,
                    track_id=tid,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {tid} shifted position by {disp:.3f} (normalized) at {ts:.2f}s."
                    ],
                    confidence=conf,
                    uncertainty="observed",
                    event_status="observed",
                    observed_timestamps_sec=[ts],
                    related_frames=[frame_id] if frame_id > 0 else [],
                    metadata=meta,
                ))
            elif etype == "OBJECT_TEMPORARILY_LOST":
                cause = meta.get("cause_hint", "unknown")
                mapped_type = "OCCLUSION" if cause == "possible_occlusion" else "DISAPPEARANCE"
                meta = {**meta, "visibility_state": "OBJECT_OCCLUDED" if mapped_type == "OCCLUSION" else "TRACK_LOST"}
                events.append(TemporalEvent(
                    event_id=raw.get("event_id", uuid.uuid4().hex),
                    event_type=mapped_type,
                    timestamp_sec=ts,
                    track_id=tid,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {tid} became temporarily unobservable at {ts:.2f}s (hint: {cause})."
                    ],
                    confidence=min(conf, 0.65),
                    uncertainty="uncertain",
                    event_status="uncertain",
                    uncertainty_reason=f"Temporary observation loss (hint={cause}); does not confirm physical removal.",
                    possible_transition_start_sec=trk.last_seen_sec if trk else ts,
                    possible_transition_end_sec=ts,
                    related_frames=[frame_id] if frame_id > 0 else [],
                    metadata=meta,
                ))
            elif etype in ("OBJECT_DISAPPEARED", "OBJECT_LEFT_FRAME"):
                is_left = etype == "OBJECT_LEFT_FRAME"
                reason = "left camera view at frame boundary" if is_left else "no longer detected"
                t_start = trk.last_seen_sec if trk else ts
                events.append(TemporalEvent(
                    event_id=raw.get("event_id", uuid.uuid4().hex),
                    event_type="DISAPPEARANCE",
                    timestamp_sec=ts,
                    track_id=tid,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {tid} {reason} (last detected at {t_start:.2f}s, track buffer expired at {ts:.2f}s)."
                    ],
                    confidence=conf if is_left else min(conf, 0.7),
                    uncertainty="observed" if is_left else "uncertain",
                    event_status="observed" if is_left else "uncertain",
                    uncertainty_reason=(
                        None if is_left
                        else "Track expired after unobserved interval; physical disappearance from scene requires visual confirmation."
                    ),
                    first_seen_sec=trk.first_seen_sec if trk else None,
                    last_seen_sec=t_start,
                    possible_transition_start_sec=t_start,
                    possible_transition_end_sec=ts,
                    related_frames=[frame_id] if frame_id > 0 else [],
                    metadata={**meta, "visibility_state": "OBJECT_DISAPPEARED" if is_left else "TRACK_LOST", "track_expired_sec": ts, "last_seen_sec": t_start},
                ))
            elif etype in ("OBJECT_REAPPEARED", "OBJECT_REENTERED_FRAME"):
                id_link = meta.get("identity_link", "")
                is_heuristic = id_link == "heuristic_unverified"
                events.append(TemporalEvent(
                    event_id=raw.get("event_id", uuid.uuid4().hex),
                    event_type="REAPPEARANCE",
                    timestamp_sec=ts,
                    track_id=tid,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {tid} reappeared at {ts:.2f}s"
                        + (" (heuristic identity link; unverified)." if is_heuristic else ".")
                    ],
                    confidence=min(conf, 0.6) if is_heuristic else conf,
                    uncertainty="uncertain" if is_heuristic else "observed",
                    event_status="uncertain" if is_heuristic else "observed",
                    uncertainty_reason=(
                        "Re-entry matched via heuristic exit window without confirmed track continuity."
                        if is_heuristic else None
                    ),
                    observed_timestamps_sec=[ts],
                    related_frames=[frame_id] if frame_id > 0 else [],
                    metadata=meta,
                ))

        # 2. Trajectory-level candidate hypotheses & elapsed-time disappearance checks
        for uid, track in tracks_by_uid.items():
            if not any(e.object_uid == uid and e.event_type == "FIRST_APPEARANCE" for e in events):
                events.append(TemporalEvent(
                    event_id=_deterministic_event_id(phase1_result.job_id, "FIRST_APPEARANCE", uid, None, track.first_seen_sec),
                    event_type="FIRST_APPEARANCE",
                    timestamp_sec=track.first_seen_sec,
                    track_id=track.track_id,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {track.track_id} first observed at {track.first_seen_sec:.2f}s."
                    ],
                    confidence=track.peak_confidence,
                    uncertainty="observed",
                    event_status="observed",
                    first_seen_sec=track.first_seen_sec,
                    last_seen_sec=track.first_seen_sec,
                    observed_timestamps_sec=[track.first_seen_sec],
                    related_frames=[1],
                ))

            if len(track.bbox_norm_history) >= 2:
                self._analyze_trajectory_hypotheses(track, events)

            # Elapsed-time POSSIBLE_DISAPPEARANCE when track stops well before video ends
            elapsed_after_last = max(0.0, video_duration - track.last_seen_sec)
            has_dis_evt = any(
                e.object_uid == uid and e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE")
                for e in events
            )
            if (
                not has_dis_evt
                and elapsed_after_last >= self.config.disappearance_min_gap_sec
                and track.final_status in ("missing", "lost", "disappeared", "active")
            ):
                p_conf = _compute_disappearance_confidence(
                    elapsed_after_last, self.config.disappearance_min_gap_sec, track.observation_count
                )
                events.append(TemporalEvent(
                    event_id=_deterministic_event_id(phase1_result.job_id, "POSSIBLE_DISAPPEARANCE", uid, None, track.last_seen_sec),
                    event_type="POSSIBLE_DISAPPEARANCE",
                    timestamp_sec=track.last_seen_sec,
                    track_id=track.track_id,
                    object_uid=uid,
                    supporting_observations=[
                        f"Track {track.track_id} was last observed at {track.last_seen_sec:.2f}s and remained "
                        f"unobserved for {elapsed_after_last:.2f}s until evaluation at {video_duration:.2f}s "
                        "(actual disappearance time unknown)."
                    ],
                    confidence=p_conf,
                    uncertainty="uncertain",
                    event_status="uncertain",
                    uncertainty_reason=(
                        "Target unobserved after last_seen_sec; occlusion, detection failure, or physical departure "
                        "cannot be distinguished without visual confirmation."
                    ),
                    first_seen_sec=track.first_seen_sec,
                    last_seen_sec=track.last_seen_sec,
                    last_observed_sec=track.last_seen_sec,
                    evaluation_time_sec=round(video_duration, 4),
                    actual_disappearance_time_sec=None,
                    observed_timestamps_sec=list(track.timestamps_sec),
                    possible_transition_start_sec=track.last_seen_sec,
                    possible_transition_end_sec=round(video_duration, 4),
                    metadata={
                        "elapsed_unobserved_sec": round(elapsed_after_last, 4),
                        "final_track_status": track.final_status,
                        "visibility_state": "TRACK_LOST" if track.final_status == "lost" else "OBJECT_NOT_DETECTED",
                    },
                ))

        # 3. Phase 3: Interaction & Possible Interaction-Loss from Phase 2 relationships
        self._extract_interaction_events(
            phase1_result=phase1_result,
            tracks_by_uid=tracks_by_uid,
            ctx_tracks_by_uid=ctx_tracks_by_uid,
            video_duration=video_duration,
            events=events,
        )

        events.sort(key=lambda e: (e.timestamp_sec, e.track_id or 0, e.event_type))
        return events

    def _extract_interaction_events(
        self,
        phase1_result: Phase1TrackingResult,
        tracks_by_uid: Dict[str, TrackTrajectory],
        ctx_tracks_by_uid: Dict[str, TrackTrajectory],
        video_duration: float,
        events: List[TemporalEvent],
    ) -> None:
        spatial_obs = phase1_result.spatial_relationships or []
        temporal_sums = phase1_result.temporal_relationships or []
        if not spatial_obs and not temporal_sums:
            return

        # Group observations by (target_uid, context_uid)
        pair_obs: Dict[Tuple[str, str], List[SpatialRelationshipObservation]] = {}
        for obs in spatial_obs:
            if obs.subject_role == "target" and obs.object_role == "context":
                key = (obs.subject_uid, obs.object_uid)
            elif obs.subject_role == "context" and obs.object_role == "target":
                key = (obs.object_uid, obs.subject_uid)
            else:
                continue
            if key[0] not in tracks_by_uid or key[1] not in ctx_tracks_by_uid:
                continue
            pair_obs.setdefault(key, []).append(obs)

        sum_by_pair: Dict[Tuple[str, str], List[TemporalRelationshipSummary]] = {}
        for s in temporal_sums:
            if s.subject_role == "target" and s.object_role == "context":
                key = (s.subject_uid, s.object_uid)
            elif s.subject_role == "context" and s.object_role == "target":
                key = (s.object_uid, s.subject_uid)
            else:
                continue
            sum_by_pair.setdefault(key, []).append(s)

        seen_interactions: Set[Tuple[str, str]] = set()
        seen_losses: Set[Tuple[str, str]] = set()
        min_obs = max(2, int(self.config.interaction_min_observations))

        for (t_uid, c_uid), obs_list in sorted(pair_obs.items()):
            if (t_uid, c_uid) in seen_interactions:
                continue
            t_trk = tracks_by_uid[t_uid]
            c_trk = ctx_tracks_by_uid[c_uid]

            # Group by timestamp for this pair
            by_ts: Dict[float, List[SpatialRelationshipObservation]] = {}
            for o in obs_list:
                by_ts.setdefault(round(float(o.timestamp_sec), 4), []).append(o)

            interaction_timestamps: List[float] = []
            has_overlap = False
            supporting_rel_types: Set[str] = set()
            for ts_val, items in sorted(by_ts.items()):
                rtypes = {it.relation_type for it in items}
                if rtypes & {"OVERLAPPING", "CONTAINS", "INSIDE"}:
                    has_overlap = True
                    interaction_timestamps.append(ts_val)
                    supporting_rel_types.update(rtypes & {"OVERLAPPING", "CONTAINS", "INSIDE", "NEAR"})

            pair_summaries = sum_by_pair.get((t_uid, c_uid), [])
            state_history: List[str] = []
            for ps in pair_summaries:
                if len(ps.pair_state_history) > len(state_history):
                    state_history = list(ps.pair_state_history)

            # Qualification: repeated OVERLAPPING/CONTAINS/INSIDE (>= min_obs) OR spatial progression with NEAR+overlap
            if not interaction_timestamps and len(state_history) >= 2:
                # Check if pair transitioned into NEAR from a non-NEAR state across >= min_obs timestamps
                near_ts = sorted({
                    round(float(o.timestamp_sec), 4)
                    for o in obs_list
                    if o.relation_type == "NEAR"
                })
                if len(near_ts) >= min_obs and any("OVERLAPPING" in st or "NEAR" in st for st in state_history[1:]):
                    # Require directional/state progression plus multiple NEAR frames (never single-frame NEAR)
                    if len(state_history) >= 2 and any("NEAR" not in st for st in state_history):
                        interaction_timestamps = near_ts
                        supporting_rel_types.add("NEAR")

            if len(interaction_timestamps) < min_obs:
                # NEAR alone or single-frame overlap is insufficient for POSSIBLE_INTERACTION
                continue

            seen_interactions.add((t_uid, c_uid))
            first_i = interaction_timestamps[0]
            last_i = interaction_timestamps[-1]
            conf_i = _compute_interaction_confidence(
                obs_count=len(interaction_timestamps),
                has_overlap=has_overlap,
                state_changes=len(state_history),
            )
            inter_id = _deterministic_event_id(phase1_result.job_id, 'POSSIBLE_INTERACTION', t_uid, c_uid, first_i)
            events.append(TemporalEvent(
                event_id=inter_id,
                event_type="POSSIBLE_INTERACTION",
                timestamp_sec=first_i,
                track_id=t_trk.track_id,
                object_uid=t_uid,
                subject_uid=c_uid,
                related_context_track_ids=[c_trk.track_id],
                supporting_observations=[
                    f"Observed {sorted(supporting_rel_types)} between {c_trk.class_name} ({c_uid}) and "
                    f"{t_trk.class_name} ({t_uid}) across {len(interaction_timestamps)} sampled frames "
                    f"({first_i:.2f}s to {last_i:.2f}s)."
                ],
                confidence=conf_i,
                uncertainty="uncertain",
                event_status="candidate",
                uncertainty_reason=(
                    "Geometric proximity/overlap progression observed across sparse sampled frames; "
                    "physical interaction requires visual confirmation."
                ),
                first_seen_sec=first_i,
                last_seen_sec=last_i,
                observed_timestamps_sec=interaction_timestamps,
                metadata={
                    "context_class_name": c_trk.class_name,
                    "context_track_id": c_trk.track_id,
                    "supporting_relations": sorted(supporting_rel_types),
                    "pair_state_history": state_history,
                    "observation_count": len(interaction_timestamps),
                },
            ))

            # Check for POSSIBLE_INTERACTION_LOSS strictly AFTER last_i
            if (t_uid, c_uid) in seen_losses:
                continue

            later_obs_ts = sorted(t for t in by_ts.keys() if t > last_i + 1e-6)
            separated_ts: Optional[float] = None
            for t_later in later_obs_ts:
                rtypes_later = {it.relation_type for it in by_ts[t_later]}
                if not (rtypes_later & {"OVERLAPPING", "CONTAINS", "INSIDE", "NEAR"}):
                    separated_ts = t_later
                    break

            elapsed_since_inter = max(0.0, video_duration - last_i)
            target_track_lost = t_trk.last_seen_sec <= last_i + 1e-4 and t_trk.final_status in ("lost", "disappeared")
            target_temp_missing = (
                t_trk.last_seen_sec <= last_i + 1e-4
                and not target_track_lost
                and elapsed_since_inter >= self.config.disappearance_min_gap_sec
            )
            ctx_track_lost = c_trk.last_seen_sec <= last_i + 1e-4 and c_trk.final_status in ("lost", "disappeared")
            ctx_temp_missing = (
                c_trk.last_seen_sec <= last_i + 1e-4
                and c_trk.final_status == "missing"
                and elapsed_since_inter >= self.config.disappearance_min_gap_sec
            )

            loss_reason: Optional[str] = None
            loss_category: Optional[str] = None
            end_interval: Optional[float] = None

            if separated_ts is not None:
                loss_category = "geometric_separation"
                loss_reason = (
                    f"Pair ({c_trk.class_name} & {t_trk.class_name}) separated geometrically by {separated_ts:.2f}s "
                    f"after interaction evidence ended at {last_i:.2f}s."
                )
                end_interval = separated_ts
            elif target_track_lost:
                loss_category = "target_track_lost"
                loss_reason = (
                    f"Target {t_trk.class_name} ({t_uid}) track became lost after {last_i:.2f}s; "
                    "physical interaction termination cannot be confirmed from track loss alone."
                )
                end_interval = round(max(last_i, video_duration), 4) if video_duration > last_i else None
            elif target_temp_missing:
                loss_category = "target_temporarily_missing"
                loss_reason = (
                    f"Target {t_trk.class_name} ({t_uid}) remained unobserved for {elapsed_since_inter:.2f}s "
                    f"after {last_i:.2f}s; interaction status is uncertain."
                )
                end_interval = round(max(last_i, video_duration), 4) if video_duration > last_i else None
            elif ctx_track_lost:
                loss_category = "context_track_lost"
                loss_reason = (
                    f"Context {c_trk.class_name} ({c_uid}) track became lost after {last_i:.2f}s; "
                    "interaction status is uncertain."
                )
                end_interval = round(max(last_i, video_duration), 4) if video_duration > last_i else None
            elif ctx_temp_missing:
                loss_category = "context_temporarily_missing"
                loss_reason = (
                    f"Context {c_trk.class_name} ({c_uid}) remained unobserved for {elapsed_since_inter:.2f}s "
                    f"after {last_i:.2f}s; interaction status is uncertain."
                )
                end_interval = round(max(last_i, video_duration), 4) if video_duration > last_i else None

            if loss_category is not None:
                seen_losses.add((t_uid, c_uid))
                loss_conf = round(min(0.70, max(0.30, conf_i - 0.05)), 4)
                events.append(TemporalEvent(
                    event_id=_deterministic_event_id(phase1_result.job_id, "POSSIBLE_INTERACTION_LOSS", t_uid, c_uid, last_i),
                    event_type="POSSIBLE_INTERACTION_LOSS",
                    timestamp_sec=last_i,
                    track_id=t_trk.track_id,
                    object_uid=t_uid,
                    subject_uid=c_uid,
                    related_context_track_ids=[c_trk.track_id],
                    supporting_observations=[loss_reason],
                    confidence=loss_conf,
                    uncertainty="uncertain",
                    event_status="uncertain",
                    uncertainty_reason=(
                        f"{loss_category}: candidate interaction last supported at {last_i:.2f}s; "
                        "exact transition time and physical outcome remain uncertain."
                    ),
                    first_seen_sec=first_i,
                    last_seen_sec=last_i,
                    observed_timestamps_sec=interaction_timestamps,
                    possible_transition_start_sec=last_i,
                    possible_transition_end_sec=end_interval,
                    metadata={
                        "interaction_event_id": inter_id,
                        "loss_category": loss_category,
                        "context_class_name": c_trk.class_name,
                        "context_track_id": c_trk.track_id,
                        "pair_state_history": state_history,
                    },
                ))

    def _analyze_trajectory_hypotheses(
        self, track: TrackTrajectory, events: List[TemporalEvent]
    ) -> None:
        boxes = track.bbox_norm_history
        times = track.timestamps_sec
        start_c = _center(boxes[0])
        end_c = _center(boxes[-1])
        total_disp = math.hypot(end_c[0] - start_c[0], end_c[1] - start_c[1])

        # A pickup needs evidence that an object entering the frame cannot supply: the object
        # must already be observed before the rise starts, the rise must be a continuous run
        # of samples (one step across a sampling gap is not motion), and it must clear the
        # vertical threshold. The event is stamped where the rise completes, not at the
        # track's second sample, which is what made every appearance read as a pickup.
        for lift_idx, up_dy in self._lift_candidates(boxes, times):
            if any(
                e.object_uid == track.object_uid
                and e.event_type == "POSSIBLE_PICKUP"
                and abs(e.timestamp_sec - times[lift_idx]) < _SETTLE_DEDUPE_SEC
                for e in events
            ):
                continue
            events.append(TemporalEvent(
                event_id=uuid.uuid4().hex,
                event_type="POSSIBLE_PICKUP",
                timestamp_sec=times[lift_idx],
                track_id=track.track_id,
                object_uid=track.object_uid,
                supporting_observations=[
                    f"Track {track.track_id} rose by {up_dy:.3f} (normalized) from a position it had "
                    f"already been observed in, completing at {times[lift_idx]:.2f}s; "
                    "requires VLM confirmation for pickup."
                ],
                confidence=round(min(0.65, 0.35 + up_dy), 4),
                uncertainty="uncertain",
                event_status="candidate",
                uncertainty_reason="Upward displacement from an established position only; pickup unconfirmed.",
            ))

        if total_disp >= self.config.movement_norm_threshold:
            if not any(e.object_uid == track.object_uid and e.event_type == "MOVEMENT" for e in events):
                events.append(TemporalEvent(
                    event_id=uuid.uuid4().hex,
                    event_type="MOVEMENT",
                    timestamp_sec=times[len(times) // 2],
                    track_id=track.track_id,
                    object_uid=track.object_uid,
                    supporting_observations=[
                        f"Track {track.track_id} moved across frame (net displacement={total_disp:.3f})."
                    ],
                    confidence=track.peak_confidence,
                    uncertainty="observed",
                    event_status="observed",
                ))
            if len(boxes) >= 3:
                events.append(TemporalEvent(
                    event_id=uuid.uuid4().hex,
                    event_type="POSSIBLE_CARRIED",
                    timestamp_sec=times[len(times) // 2],
                    track_id=track.track_id,
                    object_uid=track.object_uid,
                    supporting_observations=[
                        f"Track {track.track_id} exhibited sustained displacement ({total_disp:.3f}); "
                        "may be carried or pushed—requires VLM confirmation."
                    ],
                    confidence=round(min(0.60, 0.30 + total_disp * 0.5), 4),
                    uncertainty="uncertain",
                    event_status="candidate",
                    uncertainty_reason="Sustained trajectory displacement without visual confirmation of carrying.",
                ))

        if len(boxes) >= 3:
            mid_c = _center(boxes[len(boxes) // 2])
            if (end_c[1] - mid_c[1]) >= self.config.vertical_pickup_norm_threshold and not _at_edge(
                boxes[-1], self.config.edge_margin_norm
            ):
                events.append(TemporalEvent(
                    event_id=uuid.uuid4().hex,
                    event_type="POSSIBLE_PLACEMENT",
                    timestamp_sec=times[-1],
                    track_id=track.track_id,
                    object_uid=track.object_uid,
                    supporting_observations=[
                        f"Track {track.track_id} moved downward and stabilized away from frame edges at {times[-1]:.2f}s."
                    ],
                    confidence=round(min(0.62, 0.32 + (end_c[1] - mid_c[1])), 4),
                    uncertainty="uncertain",
                    event_status="candidate",
                    uncertainty_reason="Downward trajectory stabilization without visual confirmation of placement.",
                ))

        # Mid-track placements: an object that moves downward and then settles away from the
        # frame edges has been put down even when the track continues afterwards (a second
        # pickup, or a carry out of frame). The rule above only compares the whole track's
        # midpoint with its end, so a placement followed by another lift is invisible to it.
        for settle_idx, down_dy in self._settle_candidates(boxes, times):
            if any(
                e.object_uid == track.object_uid
                and e.event_type == "POSSIBLE_PLACEMENT"
                and abs(e.timestamp_sec - times[settle_idx]) < _SETTLE_DEDUPE_SEC
                for e in events
            ):
                continue
            events.append(TemporalEvent(
                event_id=uuid.uuid4().hex,
                event_type="POSSIBLE_PLACEMENT",
                timestamp_sec=times[settle_idx],
                track_id=track.track_id,
                object_uid=track.object_uid,
                supporting_observations=[
                    f"Track {track.track_id} moved downward (dy={down_dy:.3f}) and then settled at "
                    f"{times[settle_idx]:.2f}s away from the frame edges."
                ],
                confidence=round(min(0.62, 0.32 + down_dy), 4),
                uncertainty="uncertain",
                event_status="candidate",
                uncertainty_reason=(
                    "Downward motion followed by a stationary run; placement unconfirmed without visual evidence."
                ),
            ))

    def _lift_candidates(self, boxes, times):
        """Return (index, upward_dy) for rises that start from an established position.

        An object that appears low and then sits higher has not been picked up. A rise only
        counts when the object was already observed in at least `_LIFT_MIN_PRIOR_SAMPLES`
        earlier samples, every step in the rise is a real upward move inside the sampling
        cadence, and the total rise clears the configured pickup threshold.
        """
        n = len(boxes)
        if n < _LIFT_MIN_PRIOR_SAMPLES + 1:
            return []
        centers = [_center(b) for b in boxes]
        dts = [times[i + 1] - times[i] for i in range(n - 1)]
        med = sorted(dts)[len(dts) // 2] if dts else 0.0
        gap_limit = med * _SAMPLE_GAP_FACTOR if med > 0 else None
        out = []
        i = 0
        while i < n - 1:
            step_up = centers[i][1] - centers[i + 1][1]
            continuous = gap_limit is None or dts[i] <= gap_limit
            if step_up > _LIFT_STEP_NORM and continuous:
                j = i
                up = 0.0
                while j < n - 1:
                    dy = centers[j][1] - centers[j + 1][1]
                    if dy <= 0:
                        break
                    if gap_limit is not None and dts[j] > gap_limit:
                        break
                    up += dy
                    j += 1
                if up >= self.config.vertical_pickup_norm_threshold and i >= _LIFT_MIN_PRIOR_SAMPLES:
                    out.append((j, up))
                i = j + 1 if j > i else i + 1
            else:
                i += 1
        return out

    def _settle_candidates(self, boxes, times):
        """Return (index, downward_dy) for still runs that follow a net downward move."""
        n = len(boxes)
        if n < _SETTLE_MIN_SAMPLES + 1:
            return []
        centers = [_center(b) for b in boxes]
        out = []
        i = 1
        while i < n:
            j = i
            while j + 1 < n and math.hypot(
                centers[j + 1][0] - centers[j][0], centers[j + 1][1] - centers[j][1]
            ) <= _SETTLE_STEP_NORM:
                j += 1
            run_len = j - i + 1
            if run_len >= _SETTLE_MIN_SAMPLES and i > 0:
                # Walk back over the motion that preceded this still run, so the downward
                # displacement covers the whole move and not just its last step.
                k = i - 1
                while k > 0 and math.hypot(
                    centers[k][0] - centers[k - 1][0], centers[k][1] - centers[k - 1][1]
                ) > _SETTLE_STEP_NORM:
                    k -= 1
                down_dy = centers[i][1] - centers[k][1]
                # A still run cannot be leaving the frame, so the only edge that still matters
                # is a horizontal one: an object that settles against the left or right border
                # may simply be sliding out of view. The bottom edge is where objects on the
                # floor legitimately sit, so it must not veto a placement.
                bx = boxes[j]
                m = self.config.edge_margin_norm
                at_side_edge = bx[0] <= m or bx[2] >= (1.0 - m)
                if down_dy >= self.config.vertical_pickup_norm_threshold and not at_side_edge:
                    out.append((j, down_dy))
                i = j + 1
            else:
                i += 1
        return out
