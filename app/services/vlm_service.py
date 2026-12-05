"""Module G: Configurable Vision-Language Model Service (Qwen2.5-VL-7B-Instruct, Phase 5).

Supports:
- Configurable model ID (`VLM_MODEL_ID`, default `Qwen/Qwen2.5-VL-7B-Instruct`)
- 4-bit / 8-bit quantization via `BitsAndBytesConfig` (`VLM_QUANTIZATION=4bit|8bit|none`)
- Sequential GPU loading/unloading (`load()`, `unload()`)
- Verified BGR->RGB original image payload preparation (`prepare_image_payloads`)
- Temporal reasoning prompt with Phase 2/3 context metadata & structured JSON validation
- Test-only `MockVLMService` clearly marked `is_mock_vlm=True`
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2

from app.core.logging import get_logger
from app.core.vlm_config import Phase2Config
from app.schemas.understanding import (
    CrossFrameObservation,
    FrameLevelObservation,
    SelectedClipSegment,
    TemporalEvent,
    VLMAnalysisResult,
)
from app.services.clip_selector import SelectedFramePayload

logger = get_logger("basira.vlm_service")

_REQUIRED_VLM_KEYS = (
    "initial_visible_state",
    "important_interactions",
    "movement_summary",
    "pickup_or_placement_assessment",
    "last_visible_state",
    "uncertain_periods",
)


def _resize_for_vlm(frame_bgr: Any, max_side: int) -> Any:
    """Returns a resized copy if `max(h, w) > max_side`; never mutates `frame_bgr`."""
    if max_side <= 0:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_bgr.copy()
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def prepare_image_payloads(
    frames: List[SelectedFramePayload],
    max_side: int = 768,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Converts untouched BGR frames to RGB PIL images without mutating originals or duplicating indices."""
    from PIL import Image  # type: ignore

    pil_images: List[Any] = []
    payload_meta: List[Dict[str, Any]] = []
    meta_by_ridx: Dict[int, Dict[str, Any]] = {}

    for f in frames:
        ridx = int(f.meta.frame_idx)
        if ridx in meta_by_ridx:
            existing = meta_by_ridx[ridx]
            if f.meta.segment_id and f.meta.segment_id not in existing["segment_ids"]:
                existing["segment_ids"].append(f.meta.segment_id)
            for eid in f.meta.event_ids:
                if eid not in existing["event_ids"]:
                    existing["event_ids"].append(eid)
            if f.meta.selection_role and f.meta.selection_role not in existing["selection_roles"]:
                existing["selection_roles"].append(f.meta.selection_role)
            continue

        orig_h, orig_w = f.frame_bgr.shape[:2]
        resized_bgr = _resize_for_vlm(f.frame_bgr, max_side=max_side)
        rgb_arr = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_arr)
        pil_images.append(pil_img)
        entry = {
            "raw_frame_idx": ridx,
            "timestamp_sec": float(f.meta.timestamp_sec),
            "orig_width": orig_w,
            "orig_height": orig_h,
            "vlm_width": pil_img.width,
            "vlm_height": pil_img.height,
            "segment_id": f.meta.segment_id,
            "segment_ids": [f.meta.segment_id] if f.meta.segment_id else [],
            "event_ids": list(dict.fromkeys(f.meta.event_ids)),
            "selection_role": f.meta.selection_role,
            "selection_roles": [f.meta.selection_role] if f.meta.selection_role else [],
        }
        meta_by_ridx[ridx] = entry
        payload_meta.append(entry)

    return pil_images, payload_meta


def _build_vlm_prompt(
    target_class: str,
    temporal_events: List[TemporalEvent],
    frames: List[SelectedFramePayload],
    context_summary: Optional[str] = None,
) -> str:
    """Builds a temporal-reasoning prompt instructing Qwen2.5-VL to analyze changes across frames."""
    c_min = min((float(f.meta.timestamp_sec) for f in frames), default=0.0)
    c_max = max((float(f.meta.timestamp_sec) for f in frames), default=0.0)
    event_lines = []
    for e in temporal_events[:25]:
        local_ts = [float(t) for t in (e.observed_timestamps_sec or []) if (c_min - 0.1) <= float(t) <= (c_max + 0.1)]
        ts_info = f"frames_ts={[round(t, 2) for t in local_ts]}" if local_ts else f"t={e.timestamp_sec:.2f}s"
        event_lines.append(f"- {e.event_type} (track={e.track_id}, {e.uncertainty}, {ts_info})")
    frame_times = ", ".join(f"{f.meta.timestamp_sec:.2f}s(f={f.meta.frame_idx})" for f in frames)
    c_idxs = [int(f.meta.frame_idx) for f in frames]
    events_block = "\n".join(event_lines) if event_lines else "- No confirmed tracking events in this chunk window."
    ctx_block = f"\nContext & relationship metadata (for this chunk window):\n{context_summary}\n" if context_summary else "\n"

    is_single_frame = len(frames) <= 1
    if is_single_frame:
        step1 = (
            "1. Inspect the single provided frame carefully for target visibility, nearby context objects, "
            "and any occlusion or uncertainty (set cross_frame_observations to [] since only 1 frame is provided).\n"
        )
    else:
        step1 = (
            "1. Compare consecutive frames and reason about TEMPORAL CHANGES across the sequence "
            "(target visibility, occlusion, person-object interaction, lifting, carrying, placement, or departure) "
            "rather than describing each frame independently.\n"
        )

    return (
        f"You are analyzing a chronological sequence of original video frames focused on the target object: '{target_class}'.\n"
        f"Each image above is labeled with its source frame index and timestamp: [{frame_times}].\n"
        f"Tracking & candidate event evidence (hypotheses, not guaranteed visual truth):\n{events_block}\n"
        f"{ctx_block}"
        "Instructions:\n"
        f"{step1}"
        "2. Describe state transitions concisely (e.g., APPROACH, INTERACTION, GRASP, PICKUP, CARRY, DEPARTURE, PLACEMENT) "
        "without repeating identical interaction lines. Distinguish: (a) direct visual observations, (b) inferences, "
        "(c) uncertainties, and (d) unobserved intervals.\n"
        "3. Never infer object absence from omission or track loss, and NEVER make contradictory claims between your own JSON fields "
        "(e.g., do NOT claim 'left behind' in last_visible_state if frames show the person carrying the object). "
        "Include one frame_observations entry for EVERY raw_frame_idx in this chunk. "
        "Do NOT claim pickup, carrying, placement, or theft solely from proximity or track loss, and do NOT claim a confirmed final location if the last frame is inconclusive.\n"
        f"4. CHUNK TIME RANGE: [{c_min:.2f}s .. {c_max:.2f}s] (valid frame indices: {c_idxs}). "
        "All cross_frame_observations MUST be strictly chunk-local: only cite frame indices and timestamps from THIS chunk, "
        f"and first_seen_sec / last_seen_sec MUST lie within [{c_min:.2f}s .. {c_max:.2f}s] and equal min/max of observed_timestamps_sec. "
        "NEVER copy timestamps from earlier chunks or prior events outside this range.\n"
        "5. Output ONLY a single valid JSON object matching this exact schema (no markdown fences, no commentary, no trailing commas; "
        'top-level 6 fields MUST each be a single non-empty JSON string, NEVER a list or object):\n'
        '{\n'
        '  "initial_visible_state": "<concise 1-2 sentence string>",\n'
        '  "important_interactions": "<concise 1-2 sentence string>",\n'
        '  "movement_summary": "<concise 1-2 sentence string>",\n'
        '  "pickup_or_placement_assessment": "<concise 1-2 sentence string>",\n'
        '  "last_visible_state": "<concise 1-2 sentence string>",\n'
        '  "uncertain_periods": "<concise 1-2 sentence string>",\n'
        '  "frame_observations": [{"raw_frame_idx": 0, "timestamp_sec": 0.0, "visible_objects": ["<string>"], "visual_observations": "<string>", "uncertainties": ["<string>"]}],\n'
        '  "cross_frame_observations": [{"observation_type": "<string>", "first_seen_sec": 0.0, "last_seen_sec": 0.0, "observed_frame_indices": [0], "observed_timestamps_sec": [0.0], "description": "<string>", "uncertainty": "observed|strongly_supported|possible|unknown"}]\n'
        '}'
    )


def _build_qwen_messages(
    target_class: str,
    temporal_events: List[TemporalEvent],
    frames: List[SelectedFramePayload],
    pil_images: List[Any],
    context_summary: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Interleaves explicit timestamp/index/segment markers with each image for Qwen2.5-VL processor."""
    content: List[Dict[str, Any]] = []
    for idx, (frame_payload, img) in enumerate(zip(frames, pil_images), start=1):
        seg_txt = f" | seg={frame_payload.meta.segment_id}" if frame_payload.meta.segment_id else ""
        evt_txt = f" | events={','.join(frame_payload.meta.event_ids[:3])}" if frame_payload.meta.event_ids else ""
        content.append({
            "type": "text",
            "text": f"[Frame {idx} | raw_idx={frame_payload.meta.frame_idx} | t={frame_payload.meta.timestamp_sec:.2f}s{seg_txt}{evt_txt}]",
        })
        content.append({"type": "image", "image": img})
    content.append({
        "type": "text",
        "text": _build_vlm_prompt(target_class, temporal_events, frames, context_summary=context_summary),
    })
    return [{"role": "user", "content": content}]


def _extract_json_candidate(raw_text: str) -> Tuple[Optional[str], str]:
    """Extracts the primary JSON object candidate without greedy multi-object capture."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None, "empty_response"

    # 1. Prefer explicit fenced ```json ... ``` or ``` ... ``` block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip(), "fenced_block"

    # 2. Balanced-brace scan from the first '{'
    first_brace = cleaned.find("{")
    if first_brace == -1:
        return None, "no_open_brace"

    depth = 0
    in_string = False
    escape = False
    for idx in range(first_brace, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[first_brace:idx + 1], "balanced_brace"

    # 3. Unclosed '{' (e.g. truncated at max_new_tokens): preserve candidate for diagnostics
    return cleaned[first_brace:], "unclosed_brace_truncated"


def _attempt_controlled_json_repair(candidate: str, extraction_method: str) -> Tuple[Optional[str], List[str]]:
    """Applies strictly syntax-only, semantics-preserving repairs (never closes truncated JSON)."""
    if not candidate or extraction_method == "unclosed_brace_truncated":
        return None, []
    notes: List[str] = []
    repaired = candidate
    # Remove trailing commas before } or ]
    no_trailing = re.sub(r",(\s*[}\]])", r"\1", repaired)
    if no_trailing != repaired:
        repaired = no_trailing
        notes.append("removed_trailing_commas")
    # Escape raw control characters inside JSON string literals
    out_chars: List[str] = []
    in_str = False
    esc = False
    fixed_ctrl = False
    for ch in repaired:
        if in_str:
            if esc:
                out_chars.append(ch)
                esc = False
            elif ch == "\\":
                out_chars.append(ch)
                esc = True
            elif ch == '"':
                out_chars.append(ch)
                in_str = False
            elif ch == "\n":
                out_chars.append("\\n")
                fixed_ctrl = True
            elif ch == "\r":
                out_chars.append("\\r")
                fixed_ctrl = True
            elif ch == "\t":
                out_chars.append("\\t")
                fixed_ctrl = True
            else:
                out_chars.append(ch)
        else:
            if ch == '"':
                in_str = True
            out_chars.append(ch)
    if fixed_ctrl:
        repaired = "".join(out_chars)
        notes.append("escaped_control_chars_in_strings")
    if not notes:
        return None, []
    return repaired, notes


def _parse_vlm_json_with_diagnostics(
    raw_text: str,
    model_id: str,
    target_class: str,
    frames: List[SelectedFramePayload],
) -> Tuple[VLMAnalysisResult, Dict[str, Any]]:
    """Parses & validates structured JSON VLM output with stage-by-stage diagnostics."""
    cleaned = (raw_text or "").strip()
    errors: List[str] = []
    failure_stages: List[str] = []
    parsed: Dict[str, Any] = {}
    extracted_candidate: Optional[str] = None
    extraction_method = "none"
    json_parse_ok = False
    json_parse_error: Optional[str] = None
    repair_attempted = False
    repair_succeeded = False
    repair_notes: List[str] = []

    def _add_stage(stage: str) -> None:
        if stage not in failure_stages:
            failure_stages.append(stage)

    if not cleaned:
        errors.append("Empty VLM response.")
        _add_stage("generation_failure")
    else:
        extracted_candidate, extraction_method = _extract_json_candidate(cleaned)
        if not extracted_candidate:
            errors.append("No JSON object found in VLM response.")
            _add_stage("json_extraction_failure")
        else:
            repair_attempted = False
            repair_succeeded = False
            repair_notes: List[str] = []
            try:
                candidate = json.loads(extracted_candidate)
                if not isinstance(candidate, dict):
                    errors.append("Parsed JSON root is not an object.")
                    _add_stage("json_syntax_failure")
                else:
                    parsed = candidate
                    json_parse_ok = True
            except json.JSONDecodeError as exc:
                repaired_str, r_notes = _attempt_controlled_json_repair(extracted_candidate, extraction_method)
                if repaired_str is not None:
                    repair_attempted = True
                    repair_notes = r_notes
                    try:
                        rep_obj = json.loads(repaired_str)
                        if isinstance(rep_obj, dict):
                            parsed = rep_obj
                            json_parse_ok = True
                            repair_succeeded = True
                            extracted_candidate = repaired_str
                        else:
                            json_parse_error = str(exc)
                            errors.append(f"Malformed JSON in VLM response: {exc}")
                            _add_stage("json_syntax_failure")
                    except json.JSONDecodeError:
                        json_parse_error = str(exc)
                        errors.append(f"Malformed JSON in VLM response: {exc}")
                        _add_stage("json_syntax_failure")
                else:
                    json_parse_error = str(exc)
                    errors.append(f"Malformed JSON in VLM response: {exc}")
                    _add_stage("json_syntax_failure")

    for req_key in _REQUIRED_VLM_KEYS:
        if req_key not in parsed:
            errors.append(f"Missing required field '{req_key}'.")
            if json_parse_ok:
                _add_stage("missing_required_fields")
        elif not isinstance(parsed[req_key], str):
            errors.append(f"Invalid type for '{req_key}' (expected str).")
            _add_stage("invalid_field_types")
        elif not parsed[req_key].strip():
            errors.append(f"Empty required field '{req_key}'.")
            _add_stage("missing_required_fields")

    provided_fidxs = {int(f.meta.frame_idx) for f in frames}
    frame_obs_out: List[FrameLevelObservation] = []
    raw_fobs = parsed.get("frame_observations", [])
    if isinstance(raw_fobs, list):
        for item in raw_fobs:
            if not isinstance(item, dict):
                errors.append("Invalid frame_observation entry (expected dict).")
                _add_stage("invalid_field_types")
                continue
            try:
                fidx = int(item["raw_frame_idx"])
                ts = float(item["timestamp_sec"])
                if not math.isfinite(ts) or ts < 0.0:
                    errors.append(f"Invalid/negative timestamp {ts} in frame_observation.")
                    _add_stage("semantic_validation_failure")
                    continue
                if provided_fidxs and fidx not in provided_fidxs:
                    errors.append(f"Unprovided raw_frame_idx {fidx} referenced by VLM.")
                    _add_stage("semantic_validation_failure")
                    continue
                frame_ts_map = {int(f.meta.frame_idx): float(f.meta.timestamp_sec) for f in frames}
                if fidx in frame_ts_map and abs(ts - frame_ts_map[fidx]) > 0.25:
                    errors.append(
                        f"Timestamp mismatch for raw_frame_idx {fidx}: got {ts:.2f}s, expected {frame_ts_map[fidx]:.2f}s."
                    )
                    _add_stage("semantic_validation_failure")
                    continue
                vis_raw = item.get("visible_objects", [])
                unc_raw = item.get("uncertainties", [])
                if not isinstance(vis_raw, list):
                    errors.append("Invalid type for frame_observation.visible_objects (expected list).")
                    _add_stage("invalid_field_types")
                    continue
                if isinstance(unc_raw, str):
                    u_clean = unc_raw.strip()
                    if u_clean.lower() in ("", "none", "n/a", "na", "nil", "null", "no uncertainties", "none noted"):
                        unc_raw = []
                    else:
                        unc_raw = [u_clean]
                elif not isinstance(unc_raw, list):
                    errors.append("Invalid type for frame_observation.uncertainties (expected list).")
                    _add_stage("invalid_field_types")
                    continue
                frame_obs_out.append(FrameLevelObservation(
                    raw_frame_idx=fidx,
                    timestamp_sec=ts,
                    visible_objects=[str(x) for x in vis_raw],
                    visual_observations=str(item.get("visual_observations", "")),
                    uncertainties=[str(x) for x in unc_raw],
                ))
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"Malformed frame_observation: {exc}")
                _add_stage("invalid_field_types")
    elif "frame_observations" in parsed:
        errors.append("Invalid type for 'frame_observations' (expected list).")
        _add_stage("invalid_field_types")

    cross_obs_out: List[CrossFrameObservation] = []
    raw_cobs = parsed.get("cross_frame_observations", [])
    if isinstance(raw_cobs, list):
        for item in raw_cobs:
            if not isinstance(item, dict):
                errors.append("Invalid cross_frame_observation entry.")
                _add_stage("invalid_field_types")
                continue
            try:
                fs = float(item.get("first_seen_sec", 0.0))
                ls = float(item.get("last_seen_sec", fs))
                if not (math.isfinite(fs) and math.isfinite(ls)) or fs < 0.0 or ls < 0.0 or ls < fs:
                    errors.append("Invalid/negative or reversed timestamps in cross_frame_observation.")
                    _add_stage("semantic_validation_failure")
                    continue
                raw_ridxs = item.get("observed_frame_indices", [])
                raw_ots = item.get("observed_timestamps_sec", [])
                if not isinstance(raw_ridxs, list) or not isinstance(raw_ots, list):
                    errors.append("Invalid type for observed_frame_indices or observed_timestamps_sec (expected list).")
                    _add_stage("invalid_field_types")
                    continue
                ref_idxs = [int(x) for x in raw_ridxs]
                obs_ts_list = [float(t) for t in raw_ots]
                if any((not math.isfinite(t)) or t < 0.0 for t in obs_ts_list):
                    errors.append("Invalid/negative timestamp in observed_timestamps_sec.")
                    _add_stage("semantic_validation_failure")
                    continue
                if provided_fidxs and any(r not in provided_fidxs for r in ref_idxs):
                    errors.append("Unprovided frame index referenced in cross_frame_observation.")
                    _add_stage("semantic_validation_failure")
                    continue
                if frames:
                    chunk_min_ts = min(float(f.meta.timestamp_sec) for f in frames)
                    chunk_max_ts = max(float(f.meta.timestamp_sec) for f in frames)
                    if fs < (chunk_min_ts - 0.25) or ls > (chunk_max_ts + 0.25):
                        errors.append(
                            f"cross_frame_observation interval ({fs:.2f}s..{ls:.2f}s) outside chunk range "
                            f"({chunk_min_ts:.2f}s..{chunk_max_ts:.2f}s)."
                        )
                        _add_stage("semantic_validation_failure")
                        continue
                    frame_ts_map = {int(f.meta.frame_idx): float(f.meta.timestamp_sec) for f in frames}
                    if ref_idxs and all(r in frame_ts_map for r in ref_idxs):
                        derived_ts = [round(frame_ts_map[r], 4) for r in ref_idxs]
                        obs_ts_list = derived_ts
                        if abs(fs - min(derived_ts)) > 0.25 or abs(ls - max(derived_ts)) > 0.25:
                            errors.append(
                                f"cross_frame_observation bounds ({fs:.2f}s..{ls:.2f}s) do not match observed frames "
                                f"({min(derived_ts):.2f}s..{max(derived_ts):.2f}s)."
                            )
                            _add_stage("semantic_validation_failure")
                            continue
                unc_val = str(item.get("uncertainty", "possible")).lower()
                if unc_val not in ("observed", "strongly_supported", "possible", "unknown"):
                    errors.append(f"Invalid uncertainty value '{unc_val}' in cross_frame_observation.")
                    _add_stage("semantic_validation_failure")
                    continue
                cross_obs_out.append(CrossFrameObservation(
                    observation_type=str(item.get("observation_type", "state_change")),
                    first_seen_sec=fs,
                    last_seen_sec=ls,
                    observed_frame_indices=ref_idxs,
                    observed_timestamps_sec=obs_ts_list,
                    description=str(item.get("description", "")),
                    uncertainty=unc_val,  # type: ignore[arg-type]
                ))
            except (TypeError, ValueError) as exc:
                errors.append(f"Malformed cross_frame_observation: {exc}")
                _add_stage("invalid_field_types")
    elif "cross_frame_observations" in parsed:
        errors.append("Invalid type for 'cross_frame_observations' (expected list).")
        _add_stage("invalid_field_types")

    is_valid = len(errors) == 0

    def _safe_str(key: str, default: str) -> str:
        val = parsed.get(key)
        return val.strip() if isinstance(val, str) and val.strip() else default

    result = VLMAnalysisResult(
        model_id=model_id,
        is_mock_vlm=False,
        target_class=target_class,
        initial_visible_state=_safe_str("initial_visible_state", "Validation failed: initial state unavailable."),
        important_interactions=_safe_str("important_interactions", "Validation failed: interactions unavailable."),
        movement_summary=_safe_str("movement_summary", "Validation failed: movement summary unavailable."),
        pickup_or_placement_assessment=_safe_str("pickup_or_placement_assessment", "Validation failed: pickup/placement assessment unavailable."),
        last_visible_state=_safe_str("last_visible_state", "Validation failed: last visible state unavailable."),
        uncertain_periods=_safe_str("uncertain_periods", "Structured VLM output validation failed." if not is_valid else "None noted."),
        raw_response=raw_text,
        segment_timestamps=[{"timestamp_sec": f.meta.timestamp_sec, "frame_idx": float(f.meta.frame_idx)} for f in frames],
        frame_observations=frame_obs_out,
        cross_frame_observations=cross_obs_out,
        is_valid_structured=is_valid,
        validation_errors=errors,
        validation_failure_stages=list(failure_stages),
    )
    diag: Dict[str, Any] = {
        "failure_stage": failure_stages[0] if failure_stages else None,
        "failure_stages": failure_stages,
        "raw_response": raw_text,
        "extracted_json_candidate": extracted_candidate,
        "extraction_method": extraction_method,
        "json_parse_ok": json_parse_ok,
        "json_parse_error": json_parse_error,
        "repair_attempted": repair_attempted,
        "repair_succeeded": repair_succeeded,
        "repair_notes": repair_notes,
        "parsed_json": parsed if json_parse_ok else None,
        "pydantic_valid": is_valid,
        "validation_errors": list(errors),
    }
    return result, diag


def _parse_vlm_json(
    raw_text: str,
    model_id: str,
    target_class: str,
    frames: List[SelectedFramePayload],
) -> VLMAnalysisResult:
    """Parses & validates structured JSON VLM output without fabricating missing fields."""
    result, _ = _parse_vlm_json_with_diagnostics(raw_text, model_id, target_class, frames)
    return result


def _filter_events_for_frames(
    temporal_events: List[TemporalEvent],
    frames: List[SelectedFramePayload],
    pad_sec: float = 0.05,
) -> List[TemporalEvent]:
    """Strictly scopes temporal_events to those occurring within THIS chunk's [t_min, t_max] window."""
    if not temporal_events or not frames:
        return list(temporal_events)
    t_min = min(float(f.meta.timestamp_sec) for f in frames) - pad_sec
    t_max = max(float(f.meta.timestamp_sec) for f in frames) + pad_sec
    out: List[TemporalEvent] = []
    for e in temporal_events:
        obs_ts = [float(t) for t in (e.observed_timestamps_sec or [])]
        if obs_ts:
            in_chunk = [t for t in obs_ts if t_min <= t <= t_max]
            if len(in_chunk) >= 2 or (len(obs_ts) == 1 and len(in_chunk) == 1):
                out.append(e)
            continue
        if t_min <= float(e.timestamp_sec) <= t_max:
            out.append(e)
    return out


def _filter_context_summary_for_frames(
    context_summary: Optional[str],
    frames: List[SelectedFramePayload],
    pad_sec: float = 0.25,
) -> Optional[str]:
    """Scopes context_summary lines to the temporal window of `frames` so chunks do not copy out-of-range times."""
    if not context_summary or not frames:
        return context_summary
    t_min = min(float(f.meta.timestamp_sec) for f in frames) - pad_sec
    t_max = max(float(f.meta.timestamp_sec) for f in frames) + pad_sec
    kept: List[str] = []
    for line in context_summary.splitlines():
        m = re.search(r"(\d+(?:\.\d+)?)s\.\.(\d+(?:\.\d+)?)s", line)
        if not m:
            kept.append(line)
            continue
        s_t, e_t = float(m.group(1)), float(m.group(2))
        if e_t >= t_min and s_t <= t_max:
            kept.append(line)
    return "\n".join(kept) if kept else None


def _prepare_selective_interaction_crops(
    frames: List[SelectedFramePayload],
    temporal_events: List[TemporalEvent],
    crop_max_side: int = 672,
    max_crops: int = 1,
) -> List[Any]:
    """Extracts up to `max_crops` higher-res center crops for interaction/pickup anchor frames when enabled."""
    if max_crops <= 0 or not frames:
        return []
    from PIL import Image  # type: ignore
    interaction_roles = {"onset", "transition_interval", "post_event"}
    interaction_evt_ids = {
        e.event_id for e in temporal_events
        if e.event_type in ("POSSIBLE_INTERACTION", "POSSIBLE_PICKUP", "POSSIBLE_CARRIED", "POSSIBLE_INTERACTION_LOSS")
    }
    candidates = [
        f for f in frames
        if (f.meta.selection_role in interaction_roles) or (set(f.meta.event_ids) & interaction_evt_ids)
    ]
    if not candidates:
        return []
    crops: List[Any] = []
    for f in candidates[:max_crops]:
        h, w = f.frame_bgr.shape[:2]
        if max(h, w) <= 448:
            continue
        # Center-weighted 60% crop preserving fine interaction detail without resizing all frames
        y1, y2 = int(h * 0.15), int(h * 0.85)
        x1, x2 = int(w * 0.10), int(w * 0.90)
        sub_bgr = _resize_for_vlm(f.frame_bgr[y1:y2, x1:x2], max_side=crop_max_side)
        crops.append(Image.fromarray(cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGB)))
    return crops


class BaseVLMService(ABC):
    """Abstract VLM interface allowing swappable models (e.g. Qwen2.5-VL or MockVLM)."""

    is_mock: bool

    @abstractmethod
    def load(self) -> None:
        """Loads model & processor onto configured device."""

    @abstractmethod
    def analyze_segments(
        self,
        target_class: str,
        temporal_events: List[TemporalEvent],
        segments: List[SelectedClipSegment],
        frames: List[SelectedFramePayload],
        context_summary: Optional[str] = None,
    ) -> VLMAnalysisResult:
        """Analyzes selected timestamped frames + tracking evidence."""

    @abstractmethod
    def unload(self) -> None:
        """Releases GPU/CPU memory."""


class QwenVLMService(BaseVLMService):
    """Qwen2.5-VL-7B-Instruct integration using official HuggingFace Transformers interfaces."""

    is_mock = False

    def __init__(self, config: Phase2Config) -> None:
        self.config = config
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self.load_count: int = 0
        self.last_run_stats: Dict[str, Any] = {"retry_count": 0, "oom_retry_count": 0, "validation_retry_count": 0, "total_retry_count": 0}
        self.last_chunk_diagnostics: List[Dict[str, Any]] = []
        self._latest_chunk_diag: Optional[Dict[str, Any]] = None

    def _cleanup_cuda_memory(self) -> None:
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            try:
                self._torch.cuda.synchronize()
            except Exception:
                pass
            self._torch.cuda.empty_cache()

    def _get_input_device(self) -> Any:
        if self._model is None:
            return None
        try:
            emb = self._model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
                return emb.weight.device
        except Exception:
            pass
        dev = getattr(self._model, "device", None)
        if dev is not None:
            return dev
        try:
            return next(self._model.parameters()).device
        except Exception:
            return None

    def get_device_map_summary(self) -> Dict[str, Any]:
        if self._model is None:
            return {
                "loaded": False,
                "model_device": None,
                "embedding_device": None,
                "input_device": None,
                "first_hf_device_map_device": None,
                "hf_device_map": {},
                "device_counts": {},
            }
        dev_map = dict(getattr(self._model, "hf_device_map", {}) or {})
        counts: Dict[str, int] = {}
        for _, dev in dev_map.items():
            key = str(dev)
            counts[key] = counts.get(key, 0) + 1
        emb_dev = None
        try:
            emb = self._model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
                emb_dev = str(emb.weight.device)
        except Exception:
            emb_dev = None
        first_map_dev = str(next(iter(dev_map.values()))) if dev_map else None
        return {
            "loaded": True,
            "model_device": str(getattr(self._model, "device", "")),
            "embedding_device": emb_dev,
            "input_device": str(self._get_input_device()),
            "first_hf_device_map_device": first_map_dev,
            "hf_device_map": {str(k): str(v) for k, v in dev_map.items()},
            "device_counts": counts,
        }

    def _build_max_memory(self, torch_mod: Any) -> Optional[Dict[Any, str]]:
        if not torch_mod.cuda.is_available():
            return None
        frac = min(0.95, max(0.50, float(getattr(self.config, "vlm_gpu_max_memory_fraction", 0.80))))
        max_mem: Dict[Any, str] = {}
        for idx in range(torch_mod.cuda.device_count()):
            props = torch_mod.cuda.get_device_properties(idx)
            total_mib = int(props.total_memory / (1024 ** 2))
            budget_mib = max(1024, int(total_mib * frac))
            max_mem[idx] = f"{budget_mib}MiB"
        return max_mem

    def _is_oom_error(self, exc: BaseException) -> bool:
        if self._torch is not None and hasattr(self._torch, "cuda"):
            oom_cls = getattr(self._torch.cuda, "OutOfMemoryError", None)
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
        msg = str(exc).lower()
        return "out of memory" in msg or "cudaerrormemoryallocation" in msg

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore
            import transformers  # type: ignore
            from transformers import AutoProcessor  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for QwenVLMService."
            ) from exc

        self._torch = torch
        t0 = time.perf_counter()
        logger.info(
            f"Loading VLM '{self.config.vlm_model_id}' "
            f"(transformers={transformers.__version__}, quant={self.config.vlm_quantization})..."
        )

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if self.config.vlm_torch_dtype in dtype_map:
            torch_dtype = dtype_map[self.config.vlm_torch_dtype]
        elif torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            torch_dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            torch_dtype = torch.float32

        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            model_kwargs["attn_implementation"] = "sdpa"
            max_mem = self._build_max_memory(torch)
            if max_mem:
                model_kwargs["max_memory"] = max_mem

        if self.config.vlm_quantization in ("4bit", "8bit") and torch.cuda.is_available():
            try:
                import bitsandbytes  # type: ignore  # noqa: F401
                from transformers import BitsAndBytesConfig  # type: ignore
                if self.config.vlm_quantization == "4bit":
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch_dtype,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                else:
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            except ImportError as exc:
                if not self.config.allow_mock_vlm_fallback:
                    raise RuntimeError(
                        f"bitsandbytes is required for {self.config.vlm_quantization} VLM quantization "
                        "and allow_mock_vlm_fallback=False."
                    ) from exc
                logger.warning("bitsandbytes not available; loading VLM without quantization.")

        model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
        if model_cls is None:
            model_cls = getattr(transformers, "AutoModelForImageTextToText")

        proc_kwargs: Dict[str, Any] = {}
        min_px = getattr(self.config, "vlm_min_pixels", None)
        max_px = getattr(self.config, "vlm_max_pixels", None)
        if min_px and max_px:
            proc_kwargs["min_pixels"] = int(min_px)
            proc_kwargs["max_pixels"] = int(max_px)

        try:
            self._processor = AutoProcessor.from_pretrained(self.config.vlm_model_id, **proc_kwargs)
        except TypeError:
            self._processor = AutoProcessor.from_pretrained(self.config.vlm_model_id)

        self._model = model_cls.from_pretrained(self.config.vlm_model_id, **model_kwargs)
        self._model.eval()
        self.load_count += 1
        dmap_summary = self.get_device_map_summary()
        logger.info(
            f"Loaded VLM '{self.config.vlm_model_id}' in {(time.perf_counter() - t0):.2f}s "
            f"(dtype={torch_dtype}, input_device={dmap_summary['input_device']}, "
            f"device_counts={dmap_summary['device_counts']})."
        )

    def _run_model_generation(
        self,
        messages: List[Dict[str, Any]],
        pil_images: List[Any],
        greedy: bool = False,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        text_input = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text_input],
            images=pil_images,
            padding=True,
            return_tensors="pt",
        )
        input_tokens = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else None
        input_device = self._get_input_device()
        if input_device is not None:
            inputs = inputs.to(input_device)

        output_ids = None
        generated_tokens: Optional[int] = None
        raw_text = ""
        use_sample = (not greedy) and (self.config.vlm_temperature > 0.0)
        try:
            with self._torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.config.vlm_max_new_tokens,
                    use_cache=True,
                    do_sample=use_sample,
                    temperature=self.config.vlm_temperature if use_sample else None,
                )
            gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            generated_tokens = int(gen_ids.shape[1])
            raw_text = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        finally:
            del inputs
            if output_ids is not None:
                del output_ids
            self._cleanup_cuda_memory()
        return raw_text, input_tokens, generated_tokens

    def _infer_single_chunk(
        self,
        target_class: str,
        temporal_events: List[TemporalEvent],
        chunk_frames: List[SelectedFramePayload],
        context_summary: Optional[str],
        max_side: int,
    ) -> VLMAnalysisResult:
        t0 = time.perf_counter()
        pil_images, _ = prepare_image_payloads(chunk_frames, max_side=max_side)
        messages = _build_qwen_messages(
            target_class, temporal_events, chunk_frames, pil_images, context_summary=context_summary
        )

        raw_text, input_tokens, generated_tokens = self._run_model_generation(messages, pil_images, greedy=False)
        res, diag = _parse_vlm_json_with_diagnostics(raw_text, self.config.vlm_model_id, target_class, chunk_frames)
        attempt_diags: List[Dict[str, Any]] = [dict(diag, attempt=0, generated_tokens=generated_tokens)]

        max_val_retries = max(0, int(getattr(self.config, "vlm_max_validation_retries", 1)))
        val_retries_used = 0
        while not res.is_valid_structured and val_retries_used < max_val_retries:
            val_retries_used += 1
            err_summary = "; ".join(res.validation_errors[:5])
            c_min_r = min((float(f.meta.timestamp_sec) for f in chunk_frames), default=0.0)
            c_max_r = max((float(f.meta.timestamp_sec) for f in chunk_frames), default=0.0)
            c_fidxs_r = [int(f.meta.frame_idx) for f in chunk_frames]
            c_ts_r = [round(float(f.meta.timestamp_sec), 2) for f in chunk_frames]
            retry_note = (
                f"CORRECTION REQUIRED: Your previous output failed validation: {err_summary}. "
                f"CURRENT CHUNK BOUNDS: start={c_min_r:.2f}s, end={c_max_r:.2f}s, "
                f"valid frame_indices={c_fidxs_r}, timestamps={c_ts_r}. "
                f"Remove or correct any cross_frame_observation outside [{c_min_r:.2f}s .. {c_max_r:.2f}s]. "
                "DO NOT reference timestamps from earlier chunks. "
                "Set first_seen_sec = min(observed_timestamps_sec) and last_seen_sec = max(observed_timestamps_sec) from THIS chunk only, "
                "or set cross_frame_observations to [] if no transition occurred within this chunk. "
                "REQUIRED TYPES: top-level 6 fields must be strings; frame_observations[].visible_objects and "
                "frame_observations[].uncertainties MUST be JSON arrays of strings (e.g. [] or [\"note\"]), NEVER \"none\". "
                "Output ONLY one valid JSON object."
            )
            retry_messages = [
                {
                    "role": "user",
                    "content": [
                        *messages[0]["content"],
                        {"type": "text", "text": retry_note},
                    ],
                }
            ]
            logger.warning(
                f"VLM output failed validation (stages={res.validation_failure_stages}); "
                f"running validation-aware regeneration {val_retries_used}/{max_val_retries}."
            )
            raw_text_r, in_tok_r, gen_tok_r = self._run_model_generation(retry_messages, pil_images, greedy=True)
            res_r, diag_r = _parse_vlm_json_with_diagnostics(
                raw_text_r, self.config.vlm_model_id, target_class, chunk_frames
            )
            attempt_diags.append(dict(diag_r, attempt=val_retries_used, generated_tokens=gen_tok_r))
            res, diag = res_r, diag_r
            input_tokens = in_tok_r if in_tok_r is not None else input_tokens
            generated_tokens = gen_tok_r if gen_tok_r is not None else generated_tokens

        gen_sec = round(time.perf_counter() - t0, 4)
        diag.update({
            "input_frame_count": len(chunk_frames),
            "input_frame_indices": [int(f.meta.frame_idx) for f in chunk_frames],
            "omitted_frame_indices": sorted(
                {int(f.meta.frame_idx) for f in chunk_frames} - {int(fo.raw_frame_idx) for fo in res.frame_observations}
            ),
            "input_timestamps_sec": [float(f.meta.timestamp_sec) for f in chunk_frames],
            "max_side": max_side,
            "input_tokens": input_tokens,
            "generated_tokens": generated_tokens,
            "max_new_tokens": int(self.config.vlm_max_new_tokens),
            "truncated_at_max_new_tokens": (
                generated_tokens is not None and generated_tokens >= int(self.config.vlm_max_new_tokens)
            ),
            "generation_sec": gen_sec,
            "validation_retries_used": val_retries_used,
            "attempt_diagnostics": attempt_diags,
        })
        self._latest_chunk_diag = diag
        return res

    def _infer_chunk_with_oom_retry(
        self,
        target_class: str,
        temporal_events: List[TemporalEvent],
        chunk_frames: List[SelectedFramePayload],
        context_summary: Optional[str],
        attempted_configs: List[Dict[str, Any]],
    ) -> Tuple[List[VLMAnalysisResult], int]:
        max_retries = max(0, int(getattr(self.config, "vlm_max_oom_retries", 3)))
        min_chunk = max(1, int(getattr(self.config, "vlm_min_chunk_size", 1)))
        cur_chunk_size = len(chunk_frames)
        cur_max_side = int(self.config.vlm_max_image_side)
        retries_used = 0

        while True:
            sub_chunks = [
                chunk_frames[i:i + cur_chunk_size]
                for i in range(0, len(chunk_frames), cur_chunk_size)
            ]
            try:
                results: List[VLMAnalysisResult] = []
                sub_diags: List[Dict[str, Any]] = []
                prior_notes: List[str] = []
                for sub in sub_chunks:
                    sub_events = _filter_events_for_frames(temporal_events, sub)
                    scoped_ctx = _filter_context_summary_for_frames(context_summary, sub)
                    if prior_notes:
                        notes_str = "\n".join(prior_notes[-3:])
                        rolling_ctx = f"{scoped_ctx}\n{notes_str}" if scoped_ctx else notes_str
                    else:
                        rolling_ctx = scoped_ctx
                    self._latest_chunk_diag = None
                    res = self._infer_single_chunk(
                        target_class=target_class,
                        temporal_events=sub_events,
                        chunk_frames=sub,
                        context_summary=rolling_ctx,
                        max_side=cur_max_side,
                    )
                    results.append(res)
                    if self._latest_chunk_diag is not None:
                        sub_diags.append(self._latest_chunk_diag)
                    else:
                        _, fallback_diag = _parse_vlm_json_with_diagnostics(
                            res.raw_response, self.config.vlm_model_id, target_class, sub
                        )
                        fallback_diag["input_frame_count"] = len(sub)
                        fallback_diag["input_frame_indices"] = [int(f.meta.frame_idx) for f in sub]
                        fallback_diag["max_side"] = cur_max_side
                        sub_diags.append(fallback_diag)
                    if res.is_valid_structured:
                        prior_notes.append(
                            f"Prior chunk ({sub[0].meta.timestamp_sec:.2f}s..{sub[-1].meta.timestamp_sec:.2f}s): "
                            f"{res.movement_summary}"
                        )
                self.last_chunk_diagnostics.extend(sub_diags)
                attempted_configs.append({
                    "sub_chunk_size": cur_chunk_size,
                    "max_side": cur_max_side,
                    "status": "success",
                    "attempt": retries_used,
                    "timestamps_covered": [float(f.meta.timestamp_sec) for f in chunk_frames],
                    "event_ids_covered": sorted({eid for f in chunk_frames for eid in (f.meta.event_ids or [])}),
                })
                return results, retries_used
            except Exception as exc:
                if not self._is_oom_error(exc):
                    raise
                attempted_configs.append({
                    "sub_chunk_size": cur_chunk_size,
                    "max_side": cur_max_side,
                    "status": "oom",
                    "attempt": retries_used,
                    "error": str(exc)[:300],
                })
                self._cleanup_cuda_memory()
                if retries_used >= max_retries:
                    raise RuntimeError(
                        f"Qwen CUDA OOM persisted after {retries_used} retry attempt(s). "
                        f"Attempted configs: {attempted_configs}"
                    ) from exc
                retries_used += 1
                if cur_chunk_size > min_chunk:
                    cur_chunk_size = max(min_chunk, cur_chunk_size // 2)
                elif cur_max_side > 256:
                    cur_max_side = max(256, cur_max_side // 2)
                else:
                    raise RuntimeError(
                        f"Qwen CUDA OOM at minimum chunk_size={cur_chunk_size}, max_side={cur_max_side}. "
                        f"Attempted configs: {attempted_configs}"
                    ) from exc
                logger.warning(
                    f"Qwen CUDA OOM on retry {retries_used}/{max_retries}; "
                    f"retrying with sub_chunk_size={cur_chunk_size}, max_side={cur_max_side}."
                )

    def _derive_final_state(
        self,
        last_res: VLMAnalysisResult,
        is_complete_coverage: bool,
        tail_uncovered_sec: float,
    ) -> Tuple[str, str, str]:
        last_obs = last_res.last_visible_state
        if not is_complete_coverage:
            return (
                "UNKNOWN",
                f"INCOMPLETE_TEMPORAL_COVERAGE (tail_uncovered_sec={tail_uncovered_sec:.2f}s)",
                "UNKNOWN",
            )
        if not last_res.is_valid_structured:
            return ("UNKNOWN", "VLM_VALIDATION_FAILED", "UNKNOWN")
        txt = f"{last_res.pickup_or_placement_assessment} {last_res.last_visible_state} {last_res.movement_summary}".lower()
        if any(w in txt for w in ("carries", "carried", "carries it", "carrying", "walking away", "leaves with")):
            return ("CARRIED", "CONFIRMED_BY_LATE_FRAMES", "OBJECT_CARRIED")
        if any(w in txt for w in ("picked up", "picks up", "lifted", "lifts")) and not any(
            n in txt for n in ("no pickup", "not picked up", "cannot be confirmed")
        ):
            return ("PICKED_UP", "CONFIRMED_BY_LATE_FRAMES", "OBJECT_CARRIED")
        if any(w in txt for w in ("no longer visible", "not visible", "empty", "absent", "left the scene")):
            return ("ABSENT", "CONFIRMED_BY_LATE_FRAMES", "OBJECT_DISAPPEARED")
        if any(w in txt for w in ("placed", "put down", "set down")) and "not placed" not in txt:
            return ("PLACED", "CONFIRMED_BY_LATE_FRAMES", "OBJECT_VISIBLE")
        if any(w in txt for w in ("remains on", "on the desk", "on the table", "still visible", "remained visible")):
            return ("ON_SURFACE", "CONFIRMED_BY_LATE_FRAMES", "OBJECT_VISIBLE")
        return ("UNKNOWN", "INSUFFICIENT_FINAL_STATE_EVIDENCE", "UNKNOWN")

    def _reconstruct_global_cross_frame_observations(
        self,
        chunk_results: List[VLMAnalysisResult],
    ) -> List[CrossFrameObservation]:
        """Reconstructs global multi-chunk events from validated chunk-local cross_frame_observations."""
        valid_obs: List[CrossFrameObservation] = []
        for r in chunk_results:
            if r.is_valid_structured:
                valid_obs.extend(r.cross_frame_observations)
        if not valid_obs:
            return []
        valid_obs.sort(key=lambda o: (o.first_seen_sec, o.last_seen_sec, o.observation_type))
        merged: List[CrossFrameObservation] = []
        for obs in valid_obs:
            if not merged:
                merged.append(obs.copy(deep=True))
                continue
            prev = merged[-1]
            same_type = prev.observation_type.strip().upper() == obs.observation_type.strip().upper()
            close_in_time = obs.first_seen_sec <= (prev.last_seen_sec + 1.5)
            if same_type and close_in_time:
                merged_idxs = sorted(set([*prev.observed_frame_indices, *obs.observed_frame_indices]))
                merged_ts = sorted(set([*prev.observed_timestamps_sec, *obs.observed_timestamps_sec]))
                merged[-1] = CrossFrameObservation(
                    observation_type=prev.observation_type,
                    first_seen_sec=min(prev.first_seen_sec, obs.first_seen_sec),
                    last_seen_sec=max(prev.last_seen_sec, obs.last_seen_sec),
                    observed_frame_indices=merged_idxs,
                    observed_timestamps_sec=merged_ts,
                    description=prev.description if prev.description == obs.description else f"{prev.description} -> {obs.description}",
                    uncertainty=obs.uncertainty if obs.uncertainty in ("observed", "strongly_supported") else prev.uncertainty,
                )
            else:
                merged.append(obs.copy(deep=True))
        return merged

    def _consolidate_chunk_results(
        self,
        target_class: str,
        frames: List[SelectedFramePayload],
        chunk_results: List[VLMAnalysisResult],
        timeline_coverage_ratio: float = 1.0,
        is_complete_coverage: bool = True,
        tail_uncovered_sec: float = 0.0,
    ) -> VLMAnalysisResult:
        if len(chunk_results) == 1:
            single = chunk_results[0]
            f_state, f_reason, v_state = self._derive_final_state(single, is_complete_coverage, tail_uncovered_sec)
            return single.copy(update={
                "last_observed_state": single.last_visible_state,
                "final_video_state": f_state,
                "final_state_reason": f_reason,
                "visibility_state": v_state,
                "timeline_coverage_ratio": timeline_coverage_ratio,
                "is_complete_coverage": is_complete_coverage,
                "global_cross_frame_observations": self._reconstruct_global_cross_frame_observations([single]),
                "valid_chunk_count": 1 if single.is_valid_structured else 0,
                "total_chunk_count": 1,
            })

        def _join_unique(vals: List[str], fallback: str) -> str:
            seen: Set[str] = set()
            out: List[str] = []
            for v in vals:
                s = (v or "").strip()
                if s and not s.startswith("Validation failed:") and s not in seen:
                    seen.add(s)
                    out.append(s)
            return " ".join(out) if out else fallback

        seen_fobs: Set[Tuple[int, float]] = set()
        merged_fobs: List[FrameLevelObservation] = []
        for r in chunk_results:
            for fo in r.frame_observations:
                key = (int(fo.raw_frame_idx), round(float(fo.timestamp_sec), 3))
                if key not in seen_fobs:
                    seen_fobs.add(key)
                    merged_fobs.append(fo)

        seen_cobs: Set[Tuple[str, float, float, str]] = set()
        merged_cobs: List[CrossFrameObservation] = []
        for r in chunk_results:
            for co in r.cross_frame_observations:
                key = (co.observation_type, round(co.first_seen_sec, 3), round(co.last_seen_sec, 3), co.description)
                if key not in seen_cobs:
                    seen_cobs.add(key)
                    merged_cobs.append(co)

        all_errors: List[str] = []
        for idx, r in enumerate(chunk_results, start=1):
            for err in r.validation_errors:
                all_errors.append(f"[chunk {idx}] {err}")

        first_chunk = chunk_results[0]
        last_chunk = chunk_results[-1]
        valid_chunks = [r for r in chunk_results if r.is_valid_structured]
        final_ref_chunk = valid_chunks[-1] if valid_chunks else last_chunk
        f_state, f_reason, v_state = self._derive_final_state(final_ref_chunk, is_complete_coverage, tail_uncovered_sec)

        return VLMAnalysisResult(
            model_id=self.config.vlm_model_id,
            is_mock_vlm=False,
            target_class=target_class,
            initial_visible_state=first_chunk.initial_visible_state,
            important_interactions=_join_unique(
                [r.important_interactions for r in chunk_results],
                "No confirmed interactions observed across chunks.",
            ),
            movement_summary=_join_unique(
                [r.movement_summary for r in chunk_results],
                "No movement summary available.",
            ),
            pickup_or_placement_assessment=_join_unique(
                [r.pickup_or_placement_assessment for r in chunk_results],
                "Unobservable across inspected chunks.",
            ),
            last_visible_state=last_chunk.last_visible_state,
            uncertain_periods=_join_unique(
                [r.uncertain_periods for r in chunk_results],
                "None noted.",
            ),
            raw_response="\n---\n".join(r.raw_response for r in chunk_results if r.raw_response),
            segment_timestamps=[{"timestamp_sec": f.meta.timestamp_sec, "frame_idx": float(f.meta.frame_idx)} for f in frames],
            frame_observations=merged_fobs,
            cross_frame_observations=merged_cobs,
            global_cross_frame_observations=self._reconstruct_global_cross_frame_observations(chunk_results),
            is_valid_structured=all(r.is_valid_structured for r in chunk_results),
            validation_errors=all_errors,
            last_observed_state=last_chunk.last_visible_state,
            final_video_state=f_state,
            final_state_reason=f_reason,
            visibility_state=v_state,
            timeline_coverage_ratio=timeline_coverage_ratio,
            is_complete_coverage=is_complete_coverage,
            valid_chunk_count=sum(1 for r in chunk_results if r.is_valid_structured),
            total_chunk_count=len(chunk_results),
        )

    def analyze_segments(
        self,
        target_class: str,
        temporal_events: List[TemporalEvent],
        segments: List[SelectedClipSegment],
        frames: List[SelectedFramePayload],
        context_summary: Optional[str] = None,
    ) -> VLMAnalysisResult:
        if self._model is None or self._processor is None:
            self.load()

        if not frames:
            return VLMAnalysisResult(
                model_id=self.config.vlm_model_id,
                is_mock_vlm=False,
                target_class=target_class,
                initial_visible_state="No frames were available for visual inspection.",
                important_interactions="None observed.",
                movement_summary="No visual frames available.",
                pickup_or_placement_assessment="Unobservable.",
                last_visible_state="Unobservable.",
                uncertain_periods="Entire video unobservable due to missing sampled frames.",
                is_valid_structured=True,
            )

        t0 = time.perf_counter()
        self.last_chunk_diagnostics = []
        ordered_frames = sorted(frames, key=lambda f: (float(f.meta.timestamp_sec), int(f.meta.frame_idx)))
        chunk_size = max(1, int(getattr(self.config, "vlm_chunk_size", 4)))
        chunks = [ordered_frames[i:i + chunk_size] for i in range(0, len(ordered_frames), chunk_size)]

        all_chunk_results: List[VLMAnalysisResult] = []
        attempted_configs: List[Dict[str, Any]] = []
        total_retries = 0
        rolling_ctx = context_summary

        for c_idx, chunk in enumerate(chunks, start=1):
            c_results, c_retries = self._infer_chunk_with_oom_retry(
                target_class=target_class,
                temporal_events=temporal_events,
                chunk_frames=chunk,
                context_summary=rolling_ctx,
                attempted_configs=attempted_configs,
            )
            total_retries += c_retries
            all_chunk_results.extend(c_results)
            last_res = c_results[-1]
            if last_res.is_valid_structured:
                note = (
                    f"Chunk {c_idx}/{len(chunks)} ({chunk[0].meta.timestamp_sec:.2f}s..{chunk[-1].meta.timestamp_sec:.2f}s): "
                    f"{last_res.movement_summary}"
                )
                rolling_ctx = f"{context_summary}\n{note}" if context_summary else note

        max_seg_end = max((float(s.end_sec) for s in segments), default=0.0)
        max_evt_ts = max((float(e.possible_transition_end_sec or e.timestamp_sec) for e in temporal_events), default=0.0)
        last_frame_ts = float(ordered_frames[-1].meta.timestamp_sec)
        first_frame_ts = float(ordered_frames[0].meta.timestamp_sec)
        est_duration = max(max_seg_end, max_evt_ts, last_frame_ts)
        tail_uncovered = max(0.0, est_duration - last_frame_ts)
        max_tail_gap = float(getattr(self.config, "complete_coverage_max_tail_gap_sec", 2.5))
        is_complete_cov = tail_uncovered <= max_tail_gap
        cov_ratio = round((last_frame_ts - first_frame_ts) / est_duration, 4) if est_duration > 0.0 else 1.0

        consolidated = self._consolidate_chunk_results(
            target_class,
            ordered_frames,
            all_chunk_results,
            timeline_coverage_ratio=cov_ratio,
            is_complete_coverage=is_complete_cov,
            tail_uncovered_sec=tail_uncovered,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        gen_tokens_list = [
            d["generated_tokens"] for d in self.last_chunk_diagnostics if d.get("generated_tokens") is not None
        ]
        self.last_run_stats = {
            "total_frames": len(ordered_frames),
            "configured_chunk_size": chunk_size,
            "num_sub_chunks_executed": len(all_chunk_results),
            "retry_count": total_retries,
            "oom_retry_count": total_retries,
            "validation_retry_count": sum(
                int(d.get("validation_retries_used", 0)) for d in self.last_chunk_diagnostics
            ),
            "total_retry_count": total_retries + sum(
                int(d.get("validation_retries_used", 0)) for d in self.last_chunk_diagnostics
            ),
            "attempted_configs": attempted_configs,
            "total_qwen_sec": elapsed,
            "total_generated_tokens": sum(gen_tokens_list) if gen_tokens_list else None,
            "any_truncated_at_max_new_tokens": any(
                bool(d.get("truncated_at_max_new_tokens")) for d in self.last_chunk_diagnostics
            ),
            "json_parse_all_ok": all(bool(d.get("json_parse_ok")) for d in self.last_chunk_diagnostics),
            "pydantic_all_valid": consolidated.is_valid_structured,
            "failure_stages": [
                d.get("failure_stage") for d in self.last_chunk_diagnostics if d.get("failure_stage")
            ],
            "validation_errors": list(consolidated.validation_errors),
            "chunk_diagnostics": list(self.last_chunk_diagnostics),
            "device_map_summary": self.get_device_map_summary(),
        }
        logger.info(
            f"Qwen2.5-VL inference completed in {elapsed:.2f}s "
            f"(frames={len(ordered_frames)}, sub_chunks={len(all_chunk_results)}, retries={total_retries})."
        )
        return consolidated

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        self._cleanup_cuda_memory()
        logger.info("Unloaded VLM and cleared CUDA cache.")


class MockVLMService(BaseVLMService):
    """Temporary test-only VLM service used when `transformers`/GPU weights are unavailable."""

    is_mock = True

    def __init__(self, config: Phase2Config) -> None:
        self.config = config
        logger.warning(
            "MockVLMService active (TEST-ONLY). Output is a conservative tracking-based mock "
            "and does NOT represent real Qwen2.5-VL-7B-Instruct inference."
        )

    def load(self) -> None:
        return

    def analyze_segments(
        self,
        target_class: str,
        temporal_events: List[TemporalEvent],
        segments: List[SelectedClipSegment],
        frames: List[SelectedFramePayload],
        context_summary: Optional[str] = None,
    ) -> VLMAnalysisResult:
        first_evts = [e for e in temporal_events if e.event_type == "FIRST_APPEARANCE"]
        move_evts = [e for e in temporal_events if e.event_type == "MOVEMENT"]
        dis_evts = [e for e in temporal_events if e.event_type in ("DISAPPEARANCE", "POSSIBLE_DISAPPEARANCE")]
        reapp_evts = [e for e in temporal_events if e.event_type == "REAPPEARANCE"]
        uncertain_evts = [e for e in temporal_events if e.uncertainty == "uncertain"]

        if first_evts:
            t0 = first_evts[0].timestamp_sec
            init_state = f"The {target_class} was initially visible in the camera view at {t0:.2f}s."
        elif frames:
            init_state = f"No confirmed {target_class} track was detected at the start of the inspected frames."
        else:
            init_state = f"Initial state of the {target_class} could not be observed."

        interactions = "Human or object interactions could not be visually verified in mock-VLM test mode."
        movement = (
            f"Tracking recorded {len(move_evts)} movement event(s) for the {target_class}."
            if move_evts
            else f"No significant displacement was recorded for the {target_class}."
        )
        pickup_assess = "Pickup, carrying, or placement cannot be confirmed without real VLM visual inspection."

        if dis_evts:
            last_t = dis_evts[-1].timestamp_sec
            last_state = f"The {target_class} was no longer detected after {last_t:.2f}s."
        elif reapp_evts:
            last_t = reapp_evts[-1].timestamp_sec
            last_state = f"The {target_class} reappeared and remained visible around {last_t:.2f}s."
        elif frames:
            last_state = f"The {target_class} remained within the sampled frames through {frames[-1].meta.timestamp_sec:.2f}s."
        else:
            last_state = f"Last visible state of the {target_class} is unknown."

        uncertain_str = (
            f"{len(uncertain_evts)} candidate event(s) require real VLM visual confirmation."
            if uncertain_evts
            else "No additional uncertain periods flagged."
        )

        return VLMAnalysisResult(
            model_id=f"mock:{self.config.vlm_model_id}",
            is_mock_vlm=True,
            target_class=target_class,
            initial_visible_state=init_state,
            important_interactions=interactions,
            movement_summary=movement,
            pickup_or_placement_assessment=pickup_assess,
            last_visible_state=last_state,
            uncertain_periods=uncertain_str,
            raw_response="[MOCK_VLM_OUTPUT]",
            segment_timestamps=[{"timestamp_sec": f.meta.timestamp_sec, "frame_idx": float(f.meta.frame_idx)} for f in frames],
            is_valid_structured=True,
        )

    def unload(self) -> None:
        return


def build_vlm_service(config: Phase2Config) -> BaseVLMService:
    """Builds `QwenVLMService`, or `MockVLMService` only if `allow_mock_vlm_fallback=True`."""
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return QwenVLMService(config)
    except ImportError as exc:
        if not config.allow_mock_vlm_fallback:
            raise RuntimeError(
                "transformers/torch unavailable for QwenVLMService and allow_mock_vlm_fallback=False."
            ) from exc
        logger.warning(f"Falling back to MockVLMService: {exc}")
        return MockVLMService(config)
