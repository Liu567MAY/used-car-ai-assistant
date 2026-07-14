"""
Unified intent routing pipeline for the v1.2 layered router.

The pipeline is intentionally thin: L0 handles high-confidence rules, L1
handles short semantic matches, L2 handles LLM classification for the
remaining queries, and L3 normalizes any uncertain or incomplete output into
clarification. The final output is always validated.
"""

from __future__ import annotations

from dataclasses import replace
import logging
import re

from services.router_clarify import build_clarification, needs_clarification
from services.router_l0 import (
    _has_business_signal,
    _has_chitchat_signal,
    _has_multi_intent_signal,
    _load_spec,
    _matched_business_intents,
    route_l0,
)
from services.router_l1 import L1Result
from services.router_l2 import route_l2
from services.router_schema import RouterOutput, validate


logger = logging.getLogger(__name__)

_L1_INTENTS = frozenset({"recommend", "knowledge", "detail", "compare"})
_L1_OUT_OF_SCOPE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        _load_spec().get("intents", {}).get("out_of_scope", {}).get("trigger", {}).get("regex") or []
    )
)


def _ordinal_index(car_ref: str) -> int | None:
    patterns = (
        (r"第(?:一|1)(?:辆|款|台)", 0),
        (r"第(?:二|两|2)(?:辆|款|台)", 1),
        (r"第(?:三|3)(?:辆|款|台)", 2),
    )
    for pattern, index in patterns:
        if re.search(pattern, car_ref):
            return index
    return None


def _car_id_from_recommendation(recommendation: object) -> str:
    if isinstance(recommendation, str):
        return recommendation.strip()
    if not isinstance(recommendation, dict):
        return ""

    car = recommendation.get("car", recommendation)
    if isinstance(car, dict):
        candidate = car.get("id")
    else:
        candidate = getattr(car, "id", "")
    return candidate.strip() if isinstance(candidate, str) else ""


def _extract_current_car_id(current_slots: dict | None, car_ref: str = "") -> str:
    if not current_slots:
        return ""

    recommendations = current_slots.get("recommendations") or current_slots.get("cars") or []
    ordinal_index = _ordinal_index(car_ref)
    if ordinal_index is not None:
        if not isinstance(recommendations, list) or ordinal_index >= len(recommendations):
            return ""
        return _car_id_from_recommendation(recommendations[ordinal_index])

    direct_id = current_slots.get("current_car_id")
    if isinstance(direct_id, str) and direct_id.strip():
        return direct_id.strip()

    if recommendations and isinstance(recommendations, list):
        return _car_id_from_recommendation(recommendations[0])
    return ""


def _apply_detail_context(output: RouterOutput, current_slots: dict | None) -> RouterOutput:
    if output.intent != "detail":
        return output

    current_car_id = _extract_current_car_id(current_slots, str(output.slots.get("car_ref", "")))
    if not current_car_id:
        return output

    slots = dict(output.slots)
    slots["current_car_id"] = current_car_id
    missing_slots = [slot for slot in output.missing_slots if slot != "current_car_id"]
    return replace(
        output,
        slots=slots,
        missing_slots=missing_slots,
        need_clarify=bool(missing_slots),
        clarify_question="" if not missing_slots else output.clarify_question,
        clarify_options=[] if not missing_slots else output.clarify_options,
        next_node=("react" if output.is_complex else "detail") if not missing_slots else "clarify",
    )


def _apply_tool_context(output: RouterOutput, current_slots: dict | None) -> RouterOutput:
    if output.intent != "tool_call":
        return output

    slots = dict(output.slots)
    missing_params = list(slots.get("missing_params") or [])
    car_id = slots.get("car_id")
    if not car_id and "car_id" in missing_params:
        car_id = _extract_current_car_id(current_slots, str(slots.get("car_ref", "")))
        if car_id:
            slots["car_id"] = car_id
            missing_params = [param for param in missing_params if param != "car_id"]

    tool_params = slots.get("tool_params")
    if isinstance(tool_params, dict):
        normalized_tool_params = dict(tool_params)
        if car_id:
            normalized_tool_params["car_id"] = car_id
        slots["tool_params"] = normalized_tool_params

    slots["missing_params"] = missing_params
    has_missing = bool(missing_params)
    return replace(
        output,
        slots=slots,
        missing_slots=list(missing_params),
        need_clarify=has_missing,
        clarify_question=output.clarify_question if has_missing else "",
        clarify_options=output.clarify_options if has_missing else [],
        next_node="clarify" if has_missing else "tool",
    )


def _apply_runtime_context(output: RouterOutput, current_slots: dict | None) -> RouterOutput:
    output = _apply_detail_context(output, current_slots)
    return _apply_tool_context(output, current_slots)


def _guard_unsupported_nodes(output: RouterOutput) -> RouterOutput:
    """Keep the compatibility hook now that tool/react execution is available."""
    return output


def _is_normalized_l2_clarification(output: RouterOutput) -> bool:
    return (
        output.route_layer in {"L2", "L3"}
        and output.need_clarify
        and output.next_node == "clarify"
        and isinstance(output.clarify_question, str)
        and bool(output.clarify_question.strip())
        and isinstance(output.clarify_options, list)
        and bool(output.clarify_options)
    )


def _finalize(output: RouterOutput, current_slots: dict | None = None) -> RouterOutput:
    output = _apply_runtime_context(output, current_slots)
    output = _guard_unsupported_nodes(output)
    if _is_normalized_l2_clarification(output):
        validate(output)
    elif needs_clarification(output):
        output = build_clarification(output)
    else:
        validate(output)
    return output


def _is_l1_excluded(query: str) -> bool:
    """Keep pure chitchat, explicit OOS, and multi-intent queries out of L1."""
    normalized_query = (query or "").strip()
    if not normalized_query:
        return True

    has_business = _has_business_signal(normalized_query)
    if _has_chitchat_signal(normalized_query) and not has_business:
        return True
    if not has_business and any(
        pattern.search(normalized_query) for pattern in _L1_OUT_OF_SCOPE_PATTERNS
    ):
        return True
    return (
        _has_multi_intent_signal(normalized_query)
        and len(_matched_business_intents(normalized_query)) >= 2
    )


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        return not value
    return False


def _l1_required_slots(intent: str, intent_spec: dict) -> list[str]:
    if intent == "recommend":
        policy = intent_spec.get("clarification_policy") or {}
        return list(policy.get("clarify_if_missing") or [])
    return list(intent_spec.get("required_slots") or [])


def _l1_to_router_output(
    l1_result: L1Result,
    query: str,
    current_slots: dict | None = None,
) -> RouterOutput | None:
    """Convert a trusted L1 match into the 16-field RouterOutput contract."""
    spec = _load_spec()
    if l1_result.intent not in _L1_INTENTS:
        return None
    intent_spec = spec.get("intents", {}).get(l1_result.intent)
    if not isinstance(intent_spec, dict):
        return None
    if not isinstance(l1_result.slots, dict):
        return None

    required_slots = _l1_required_slots(l1_result.intent, intent_spec)
    allowed_slots = set(required_slots)
    allowed_slots.update(intent_spec.get("optional_slots") or [])
    slots = {
        key: value
        for key, value in dict(current_slots or {}).items()
        if key in allowed_slots and not _is_missing(value)
    }
    slots.update(
        {
            key: value
            for key, value in l1_result.slots.items()
            if key in allowed_slots and not _is_missing(value)
        }
    )

    missing_slots = [slot for slot in required_slots if _is_missing(slots.get(slot))]
    complex_patterns = intent_spec.get("complex_triggers", {}).get("regex") or []
    is_complex = bool(intent_spec.get("is_complex_default", False)) or any(
        re.search(pattern, query, re.IGNORECASE) for pattern in complex_patterns
    )
    next_node = intent_spec.get("next_node")
    if not isinstance(next_node, str) or not next_node:
        return None
    if missing_slots:
        next_node = "clarify"
    elif is_complex:
        next_node = "react"

    confidence = float(l1_result.confidence)
    return RouterOutput(
        original_query=query,
        resolved_query=query,
        intent=l1_result.intent,
        confidence=confidence,
        slots=slots,
        missing_slots=missing_slots,
        is_complex=is_complex,
        route_layer="L1",
        route_prob=confidence,
        candidate_intents=[
            {
                "intent": l1_result.intent,
                "confidence": confidence,
                "matched_query": l1_result.matched_query,
            }
        ],
        failure_reason="",
        need_clarify=bool(missing_slots),
        clarify_question="",
        clarify_options=[],
        next_node=next_node,
        action="",
    )


def route_intent(
    query: str,
    llm_client=None,
    history: list | None = None,
    current_slots: dict | None = None,
    l1_service=None,
) -> RouterOutput:
    """Route a query through L0 -> L1 -> L2 -> L3 -> validate.

    L0 and L1 hits return immediately. Semantic misses and failures are
    delegated to L2. Clarification is normalized by L3 before return.
    """
    normalized_query = (query or "").strip()

    l0_output = route_l0(normalized_query, current_slots=current_slots)
    if l0_output is not None:
        output = _finalize(l0_output, current_slots)
        logger.info(
            "router pipeline L0 hit query=%r intent=%s next_node=%s",
            normalized_query,
            output.intent,
            output.next_node,
        )
        return output

    if l1_service is not None and not _is_l1_excluded(normalized_query):
        try:
            l1_result = l1_service.route(normalized_query)
            if l1_result is not None:
                l1_output = _l1_to_router_output(
                    l1_result,
                    normalized_query,
                    current_slots=current_slots,
                )
                if l1_output is not None:
                    output = _finalize(l1_output, current_slots)
                    logger.info(
                        "router pipeline L1 hit query=%r intent=%s next_node=%s",
                        normalized_query,
                        output.intent,
                        output.next_node,
                    )
                    return output
        except Exception as exc:
            logger.warning(
                "L1 failed, falling back to L2 query=%r error=%s:%s",
                normalized_query,
                type(exc).__name__,
                exc,
            )

    l2_output = route_l2(
        normalized_query,
        llm_client=llm_client,
        history=history,
        current_slots=current_slots,
    )
    output = _finalize(l2_output, current_slots)
    logger.info(
        "router pipeline L2 route query=%r intent=%s next_node=%s",
        normalized_query,
        output.intent,
        output.next_node,
    )
    return output
