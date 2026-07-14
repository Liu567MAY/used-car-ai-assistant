"""L2 LLM intent classifier for the v1.2 layered router."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import replace
from json import JSONDecoder
from pathlib import Path
from typing import Any

import yaml

from services.router_clarify import build_clarification, needs_clarification
from services.router_schema import RouterOutput, build_unknown, validate


logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[1]
_INTENT_SPEC_PATH = _ROOT_DIR / "design" / "intent_spec.yaml"


def _load_spec() -> dict[str, Any]:
    with _INTENT_SPEC_PATH.open("r", encoding="utf-8-sig") as f:
        spec = yaml.safe_load(f) or {}
    if not isinstance(spec, dict):
        raise ValueError("intent spec must be a mapping")
    return spec


def _build_prompt(
    query: str,
    history: list | None,
    current_slots: dict | None,
    spec: dict[str, Any],
) -> str:
    spec_context = {
        "intent_enum": spec.get("intent_enum") or [],
        "intent_priority": spec.get("intent_priority") or [],
        "intents": spec.get("intents") or {},
        "business_signals": spec.get("business_signals") or {},
        "boundary_rules": spec.get("boundary_rules") or {},
        "router_output_contract": spec.get("router_output_contract") or {},
    }
    required_fields = spec_context["router_output_contract"].get("required_fields") or []
    output_template = {field: None for field in required_fields}

    return (
        "你是二手车 RAG 系统的 L2 意图路由器。只输出一个 JSON 对象，不要解释，"
        "不要输出 Markdown。必须遵守给定意图枚举、优先级、边界和槽位规则。\n"
        "缺槽位时保留业务 intent，并设置 missing_slots、need_clarify=true、"
        "next_node=clarify。不要把失败或不确定请求默认成 recommend。\n"
        "recommend 按动态 clarification_policy 判断是否澄清；detail 缺 "
        "current_car_id 时需要澄清；compare 缺 car_ref_1/car_ref_2 时需要澄清；"
        "tool_call 的 slots.missing_params 必须同步到 missing_slots。"
        "multi_intent 必须 is_complex=true,next_node=react。\n"
        f"动态规约:\n{json.dumps(spec_context, ensure_ascii=False, default=str)}\n"
        f"必须输出的 16 字段模板:\n{json.dumps(output_template, ensure_ascii=False)}\n"
        f"history:\n{json.dumps(history or [], ensure_ascii=False, default=str)}\n"
        f"current_slots:\n{json.dumps(current_slots or {}, ensure_ascii=False, default=str)}\n"
        f"query:\n{query}"
    )


def _default_llm_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")

    from config import rag_conf as config
    from langchain_deepseek import ChatDeepSeek

    return ChatDeepSeek(
        model=config.chat_model_name,
        api_key=api_key,
        temperature=0,
    )


def _call_llm(llm_client, prompt: str):
    client = _default_llm_client() if llm_client is None else llm_client
    invoke = getattr(client, "invoke", None)
    if callable(invoke):
        return invoke(prompt)

    inner_client = getattr(client, "llm", None)
    inner_invoke = getattr(inner_client, "invoke", None)
    if callable(inner_invoke):
        return inner_invoke(prompt)

    if callable(client):
        return client(prompt)
    raise TypeError("llm_client must be callable or provide invoke()")


def _parse_llm_output(raw: Any) -> dict[str, Any]:
    value = getattr(raw, "content", raw)
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str):
        raise TypeError("LLM output must be dict, string, or have string content")

    text = value.strip().lstrip("\ufeff")
    if not text:
        raise ValueError("LLM output is empty")

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    decoder = JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM output does not contain a valid JSON object")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        return not value
    return False


def _unique_strings(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be list[str]")

    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} must contain non-empty strings")
        item = item.strip()
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _coerce_bool(value: Any, field_name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be bool")
    return value


def _coerce_confidence(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("confidence must be a number")
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be a number") from exc
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return confidence


def _normalize_budget_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        return value
    match = re.search(r"(\d+(?:\.\d+)?)\s*万", text)
    if match:
        return int(float(match.group(1)) * 10000)
    match = re.search(r"^\d+(?:\.\d+)?$", text)
    if match:
        number = float(text)
        return int(number * 10000) if number < 1000 else int(number)
    return value


def _normalize_slot_value(key: str, value: Any) -> Any:
    if key in {"budget_max", "budget_min"}:
        return _normalize_budget_value(value)
    return value


def _merge_slots(current_slots: dict | None, extracted_slots: Any) -> dict[str, Any]:
    if current_slots is not None and not isinstance(current_slots, dict):
        raise ValueError("current_slots must be a dict")
    if extracted_slots is None:
        extracted_slots = {}
    if not isinstance(extracted_slots, dict):
        raise ValueError("slots must be a dict")

    merged = {key: _normalize_slot_value(key, value) for key, value in dict(current_slots or {}).items()}
    for key, value in extracted_slots.items():
        value = _normalize_slot_value(key, value)
        if _is_missing(value) and key in merged and not _is_missing(merged[key]):
            continue
        if key in merged and key in {"budget_max", "budget_min"} and isinstance(merged[key], int) and not isinstance(value, int):
            continue
        merged[key] = value
    return merged


def _required_slots(intent: str, spec: dict[str, Any]) -> list[str]:
    if intent == "recommend":
        policy = spec.get("intents", {}).get(intent, {}).get("clarification_policy") or {}
        return _unique_strings(
            policy.get("clarify_if_missing") or [],
            "intents.recommend.clarification_policy.clarify_if_missing",
        )
    required = spec.get("intents", {}).get(intent, {}).get("required_slots") or []
    if intent == "tool_call":
        return [slot for slot in required if slot != "tool_params"]
    return _unique_strings(required, f"intents.{intent}.required_slots")


def _normalize_tool_slots(
    slots: dict[str, Any],
    missing_slots: list[str],
    spec: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    tool_name = slots.get("tool_name")
    tools = spec.get("intents", {}).get("tool_call", {}).get("tools") or {}
    tool_name_enum = spec.get("intents", {}).get("tool_call", {}).get("tool_name_enum") or []
    if not isinstance(tool_name, str) or tool_name not in tool_name_enum or tool_name not in tools:
        raise ValueError(f"invalid tool_name: {tool_name}")

    required_params = _unique_strings(
        tools[tool_name].get("required_params") or [],
        f"tools.{tool_name}.required_params",
    )
    optional_params = _unique_strings(
        tools[tool_name].get("optional_params") or [],
        f"tools.{tool_name}.optional_params",
    )
    known_params = _merge_unique(required_params, optional_params)

    tool_params = slots.get("tool_params")
    if tool_params is None:
        tool_params = {}
    if not isinstance(tool_params, dict):
        raise ValueError("slots.tool_params must be a dict")
    unknown_nested = [param for param in tool_params if param not in known_params]
    if unknown_nested:
        raise ValueError("slots.tool_params contains unknown params: " + ",".join(unknown_nested))

    normalized_slots = dict(slots)
    for param, value in tool_params.items():
        if _is_missing(normalized_slots.get(param)):
            normalized_slots[param] = value

    declared_missing = _unique_strings(normalized_slots.get("missing_params"), "slots.missing_params")
    unknown_missing = [param for param in declared_missing if param not in known_params]
    if unknown_missing:
        raise ValueError("slots.missing_params contains unknown params: " + ",".join(unknown_missing))

    derived_missing = [param for param in required_params if _is_missing(normalized_slots.get(param))]
    missing_params = derived_missing

    normalized_slots["tool_params"] = {
        param: normalized_slots[param]
        for param in known_params
        if param in normalized_slots
    }
    normalized_slots["missing_params"] = missing_params
    allowed_missing_slots = {"tool_name", *known_params}
    unknown_slots = [slot for slot in missing_slots if slot not in allowed_missing_slots]
    if unknown_slots:
        raise ValueError("missing_slots contains unknown tool params: " + ",".join(unknown_slots))
    return normalized_slots, missing_params


def _merge_unique(*groups: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            if item not in seen:
                seen.add(item)
                result.append(item)
    return result


def _normalize_missing_slots(
    intent: str,
    slots: dict[str, Any],
    raw_missing_slots: Any,
    spec: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    declared_missing = _unique_strings(raw_missing_slots, "missing_slots")
    derived_missing = [slot for slot in _required_slots(intent, spec) if _is_missing(slots.get(slot))]

    if intent == "tool_call":
        return _normalize_tool_slots(slots, declared_missing, spec)
    return slots, derived_missing


def _l2_low_threshold(spec: dict[str, Any]) -> float:
    value = spec.get("confidence_thresholds", {}).get("l2_low")
    threshold = _coerce_confidence(value)
    return threshold


def _is_complex(intent: str, query: str, raw_value: Any, spec: dict[str, Any]) -> bool:
    default = bool(spec.get("intents", {}).get(intent, {}).get("is_complex_default", False))
    is_complex = _coerce_bool(raw_value, "is_complex", default=default)
    complex_patterns = spec.get("intents", {}).get(intent, {}).get("complex_triggers", {}).get("regex") or []
    if any(re.search(pattern, query, re.IGNORECASE) for pattern in complex_patterns):
        return True
    return is_complex


def _normalize_next_node(
    intent: str,
    missing_slots: list[str],
    is_complex: bool,
    spec: dict[str, Any],
) -> str:
    if missing_slots or intent == "unknown":
        return "clarify"
    if intent == "multi_intent" or is_complex:
        return "react"
    next_node = spec.get("intents", {}).get(intent, {}).get("next_node")
    if not isinstance(next_node, str) or not next_node:
        raise ValueError(f"missing next_node for intent: {intent}")
    return next_node


def _normalize_candidate_intents(value: Any) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("candidate_intents must be a list")
    return list(value)


def _coerce_router_output(
    data: dict[str, Any],
    query: str,
    current_slots: dict | None,
    spec: dict[str, Any],
) -> RouterOutput:
    if not isinstance(data, dict):
        raise ValueError("parsed LLM output must be a dict")

    intent = data.get("intent")
    intent_enum = spec.get("intent_enum") or []
    if not isinstance(intent, str) or intent not in intent_enum:
        raise ValueError(f"invalid intent: {intent}")

    confidence = _coerce_confidence(data.get("confidence"))
    slots = _merge_slots(current_slots, data.get("slots"))
    slots, missing_slots = _normalize_missing_slots(
        intent,
        slots,
        data.get("missing_slots"),
        spec,
    )
    is_complex = _is_complex(intent, query, data.get("is_complex"), spec)
    need_clarify = _coerce_bool(data.get("need_clarify"), "need_clarify") or bool(missing_slots)
    next_node = _normalize_next_node(intent, missing_slots, is_complex, spec)

    clarify_question = data.get("clarify_question") or ""
    if not isinstance(clarify_question, str):
        raise ValueError("clarify_question must be a string")
    clarify_options = _unique_strings(data.get("clarify_options"), "clarify_options")

    failure_reason = data.get("failure_reason") or ""
    if not isinstance(failure_reason, str):
        raise ValueError("failure_reason must be a string")

    action = data.get("action") or ""
    if intent == "tool_call":
        action = slots["tool_name"]
    if not isinstance(action, str):
        raise ValueError("action must be a string")

    return RouterOutput(
        original_query=query,
        resolved_query=query,
        intent=intent,
        confidence=confidence,
        slots=slots,
        missing_slots=missing_slots,
        is_complex=is_complex,
        route_layer="L2",
        route_prob=0.0,
        candidate_intents=_normalize_candidate_intents(data.get("candidate_intents")),
        failure_reason=failure_reason,
        need_clarify=need_clarify,
        clarify_question=clarify_question,
        clarify_options=clarify_options,
        next_node=next_node,
        action=action,
    )


def _is_recommend_continuation(current_slots: dict | None) -> bool:
    """上一轮是 recommend 且仍有待澄清槽位时,视为 recommend 续接上下文。"""
    if not isinstance(current_slots, dict):
        return False
    if current_slots.get("last_intent") == "recommend":
        return True
    missing = current_slots.get("missing_slots")
    if isinstance(missing, list) and any(
        slot in {"budget_max", "usage", "car_type"} for slot in missing
    ):
        return True
    return False


def _l2_fallback_for_continuation(
    query: str,
    current_slots: dict | None,
    spec: dict[str, Any],
) -> RouterOutput | None:
    """recommend 续接上下文内 L2 失败时,离线退回跨轮合并,而非平抛 unknown。

    避免网络抖动把已收集的 budget_max 等槽位清零——v1.2 §3 要求低置信/失败
    安全降级必须保留跨轮已识别意图。
    """
    if not _is_recommend_continuation(current_slots):
        return None
    from services.router_l0 import _build_recommend_output  # 局部导入避免循环依赖

    next_node = spec.get("intents", {}).get("recommend", {}).get("next_node", "recommend")
    output = _build_recommend_output(query, next_node, current_slots=current_slots)
    output = replace(output, route_layer="L0", failure_reason="L2_FAILURE_L0_FALLBACK")
    logger.info(
        "L2 failure -> L0 recommend continuation fallback query=%r missing_slots=%s",
        query,
        output.missing_slots,
    )
    return output


def _fallback_unknown(query: str, reason: str) -> RouterOutput:
    logger.warning("L2 fallback query=%r reason=%s", query, reason)
    output = replace(
        build_unknown(reason),
        original_query=query,
        resolved_query=query,
    )
    return build_clarification(output)


def route_l2(
    query: str,
    llm_client=None,
    history: list | None = None,
    current_slots: dict | None = None,
) -> RouterOutput:
    """Classify a query with L2 and safely hand uncertain output to L3."""
    normalized_query = (query or "").strip()
    try:
        spec = _load_spec()
        prompt = _build_prompt(normalized_query, history, current_slots, spec)
    except Exception as exc:
        return _fallback_unknown(normalized_query, f"SPEC_ERROR:{type(exc).__name__}:{exc}")

    try:
        raw = _call_llm(llm_client, prompt)
    except Exception as exc:
        fallback = _l2_fallback_for_continuation(normalized_query, current_slots, spec)
        if fallback is not None:
            return fallback
        return _fallback_unknown(normalized_query, f"LLM_FAILURE:{type(exc).__name__}:{exc}")

    try:
        data = _parse_llm_output(raw)
    except Exception as exc:
        fallback = _l2_fallback_for_continuation(normalized_query, current_slots, spec)
        if fallback is not None:
            return fallback
        return _fallback_unknown(normalized_query, f"PARSE_ERROR:{type(exc).__name__}:{exc}")

    try:
        output = _coerce_router_output(data, normalized_query, current_slots, spec)
        if output.confidence < _l2_low_threshold(spec):
            fallback = _l2_fallback_for_continuation(normalized_query, current_slots, spec)
            if fallback is not None:
                return fallback
            return _fallback_unknown(
                normalized_query,
                f"LOW_CONFIDENCE:{output.confidence:.3f}",
            )
        if output.intent == "unknown":
            fallback = _l2_fallback_for_continuation(normalized_query, current_slots, spec)
            if fallback is not None:
                return fallback
            return _fallback_unknown(normalized_query, "MODEL_UNCERTAIN:unknown")

        if needs_clarification(output):
            output = build_clarification(output)
        else:
            validate(output)
        logger.info(
            "L2 route query=%r intent=%s confidence=%.3f next_node=%s",
            normalized_query,
            output.intent,
            output.confidence,
            output.next_node,
        )
        return output
    except Exception as exc:
        fallback = _l2_fallback_for_continuation(normalized_query, current_slots, spec)
        if fallback is not None:
            return fallback
        return _fallback_unknown(normalized_query, f"INVALID_OUTPUT:{type(exc).__name__}:{exc}")
