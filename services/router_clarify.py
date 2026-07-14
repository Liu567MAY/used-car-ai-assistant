"""
L3 clarification layer for the v1.2 intent router.

L3 is the safe exit for uncertain routing and missing slots. It never guesses
business intent and never executes business logic. It only normalizes a
RouterOutput into a clarify action with a clear question and options.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Iterable

from services.router_schema import RouterOutput, validate


logger = logging.getLogger(__name__)


DEFAULT_UNKNOWN_QUESTION = "我没判断清楚您的需求,是想找车、看某辆车详情,还是咨询二手车知识?"
DEFAULT_UNKNOWN_OPTIONS = ["帮我推荐车", "看某辆车详情", "咨询二手车知识"]

_SLOT_CLARIFY_TEMPLATES = {
    "budget_max": (
        "方便告诉我您的预算上限吗?",
        ["10万以内", "10-15万", "15-20万", "20万以上"],
    ),
    "usage": (
        "这辆车主要用于什么场景?可参考家用、通勤、商务接待等用途。",
        ["家用", "上下班通勤", "商务接待", "其他用途"],
    ),
    "car_type": (
        "您更偏向哪种车型?",
        ["轿车", "SUV", "MPV", "暂时没有偏好"],
    ),
    "current_car_id": (
        "您说的是哪一辆车?可以发车源链接,或选择推荐列表里的序号。",
        ["第一辆", "第二辆", "我发车源链接"],
    ),
    "car_ref_1": (
        "您想对比哪两辆车?可以告诉我第一辆车的车型或推荐列表序号。",
        ["第一辆", "第二辆", "我输入车型"],
    ),
    "car_ref_2": (
        "还需要另一辆车才能对比,您想和哪一辆车对比?",
        ["第一辆", "第二辆", "我输入车型"],
    ),
    "appointment_time": (
        "您想预约什么时间看车?",
        ["今天下午", "明天上午", "周末", "我指定时间"],
    ),
    "contact_phone": (
        "请留下您的联系电话,方便工作人员确认预约。",
        ["稍后填写", "人工联系我"],
    ),
}

_INTENT_DEFAULTS = {
    "recommend": (
        "想帮您推荐更合适的车,还需要了解预算、用途或品牌偏好。您可以先告诉我预算上限吗?",
        ["10万以内", "10-15万", "15-20万", "20万以上"],
    ),
    "detail": (
        "您想了解哪一辆车?可以发车源链接,或选择推荐列表里的序号。",
        ["第一辆", "第二辆", "我发车源链接"],
    ),
    "compare": (
        "您想对比哪两辆车?可以告诉我车型名或推荐列表里的序号。",
        ["第一辆和第二辆", "第一辆和第三辆", "我输入车型"],
    ),
    "tool_call": (
        "执行这个操作还缺少必要信息,请补充一下。",
        ["补充时间", "补充车源", "取消操作"],
    ),
    "unknown": (DEFAULT_UNKNOWN_QUESTION, DEFAULT_UNKNOWN_OPTIONS),
}

_UNKNOWN_FAILURE_PREFIXES = ("LLM_FAILURE", "PARSE_ERROR")


def _is_blank_string(value: Any) -> bool:
    return isinstance(value, str) and not value.strip()


def _is_missing_value(value: Any) -> bool:
    return value is None or _is_blank_string(value)


def _unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        value = str(value).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _normalize_string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be list[str]")

    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} must be list[str]")
        stripped = item.strip()
        if stripped:
            normalized.append(stripped)
    return _unique(normalized)


def _sync_tool_missing_slots(output: RouterOutput, missing_slots: list[str]) -> list[str]:
    if output.intent != "tool_call":
        return missing_slots

    missing_params = _normalize_string_list(
        output.slots.get("missing_params"),
        "slots.missing_params",
    )
    return _unique([*missing_slots, *missing_params])


def _missing_slots_for(output: RouterOutput) -> list[str]:
    missing_slots = _normalize_string_list(output.missing_slots, "missing_slots")

    if output.intent == "detail" and _is_missing_value(output.slots.get("current_car_id")):
        missing_slots.append("current_car_id")

    return _sync_tool_missing_slots(output, _unique(missing_slots))


def _needs_unknown_question(output: RouterOutput) -> bool:
    if output.intent == "unknown":
        return True
    failure_reason = output.failure_reason or ""
    return any(failure_reason.startswith(prefix) for prefix in _UNKNOWN_FAILURE_PREFIXES)


def _question_for(output: RouterOutput, missing_slots: list[str]) -> tuple[str, list[str]]:
    for slot in missing_slots:
        if slot in _SLOT_CLARIFY_TEMPLATES:
            return _SLOT_CLARIFY_TEMPLATES[slot]

    if output.intent in _INTENT_DEFAULTS and not _needs_unknown_question(output):
        return _INTENT_DEFAULTS[output.intent]

    if _needs_unknown_question(output):
        return DEFAULT_UNKNOWN_QUESTION, DEFAULT_UNKNOWN_OPTIONS

    return DEFAULT_UNKNOWN_QUESTION, DEFAULT_UNKNOWN_OPTIONS


def _valid_question(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_options(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(item, str) and bool(item.strip()) for item in value)


def build_clarification(output: RouterOutput) -> RouterOutput:
    """Normalize a RouterOutput into an L3 clarify action when needed.

    Normal outputs are validated and returned unchanged. Outputs that need
    clarification keep their business intent/slots, receive a non-empty
    clarification question/options, and are forced to next_node="clarify".
    """
    if not needs_clarification(output):
        validate(output)
        return output

    missing_slots = _missing_slots_for(output)
    question, options = _question_for(output, missing_slots)

    prefer_slot_template = output.intent == "tool_call" and bool(missing_slots)
    final_question = (
        output.clarify_question
        if _valid_question(output.clarify_question) and not prefer_slot_template
        else question
    )
    final_options = (
        _unique(output.clarify_options)
        if _valid_options(output.clarify_options) and not prefer_slot_template
        else list(options)
    )
    final_route_layer = output.route_layer or "L3"
    final_confidence = 0.0 if output.intent == "unknown" else output.confidence

    clarified = replace(
        output,
        confidence=final_confidence,
        missing_slots=missing_slots,
        need_clarify=True,
        clarify_question=final_question.strip(),
        clarify_options=final_options,
        next_node="clarify",
        route_layer=final_route_layer,
    )

    validate(clarified)
    logger.info(
        "L3 clarify intent=%s missing_slots=%s question=%r route_layer=%s",
        clarified.intent,
        clarified.missing_slots,
        clarified.clarify_question,
        clarified.route_layer,
    )
    return clarified


def needs_clarification(output: RouterOutput) -> bool:
    """Return whether this output should enter L3 clarification."""
    if output.intent == "unknown":
        return True
    if output.need_clarify:
        return True
    if output.missing_slots:
        return True
    if output.failure_reason:
        return True
    if output.intent == "detail" and _is_missing_value(output.slots.get("current_car_id")):
        return True
    if output.intent == "tool_call":
        missing_params = output.slots.get("missing_params")
        if missing_params is None:
            return False
        if not isinstance(missing_params, list):
            return True
        return bool(missing_params)
    return False
