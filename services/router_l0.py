"""
L0 regex pre-router for the v1.2 intent router.

L0 only handles explicit, cheap signals. Ambiguous business, knowledge,
multi-intent, and out-of-scope routing is left to L1/L2.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Pattern

import yaml

from services.router_schema import RouterOutput


logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[1]
_INTENT_SPEC_PATH = _ROOT_DIR / "design" / "intent_spec.yaml"
_L0_EXCLUDED_INTENTS = {"multi_intent", "knowledge", "out_of_scope", "unknown"}
_BUSINESS_COUNT_EXCLUDED_INTENTS = {"multi_intent", "chitchat", "out_of_scope", "unknown"}
_USAGE_KEYWORDS = {
    "家用": "家用",
    "家庭": "家用",
    "通勤": "通勤",
    "上下班": "通勤",
    "代步": "通勤",
    "商务": "商务",
    "接待": "商务",
}
_CAR_TYPE_KEYWORDS = {
    "SUV": "SUV",
    "suv": "SUV",
    "轿车": "轿车",
    "MPV": "MPV",
    "mpv": "MPV",
}
_BUDGET_NUMBER_PATTERN = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十]{1,4})"
_STANDALONE_BUDGET_PATTERN = re.compile(
    rf"^(?:预算(?:是|大概|就)?\s*)?"
    rf"(?:{_BUDGET_NUMBER_PATTERN}\s*[-~到至]\s*)?"
    rf"{_BUDGET_NUMBER_PATTERN}\s*(?:万元?|万块)"
    r"(?:左右|上下|以内|以下|封顶|都行|可以|吧|左右吧)?[，,。.!！?？]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class L0Rule:
    intent: str
    pattern: Pattern[str]
    next_node: str
    raw_pattern: str


def _load_spec() -> dict[str, Any]:
    with _INTENT_SPEC_PATH.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _compile_patterns(patterns: list[str]) -> list[Pattern[str]]:
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


def _intent_next_node(spec: dict[str, Any], intent: str) -> str:
    return spec.get("intents", {}).get(intent, {}).get("next_node", intent)


def _build_l0_rules(spec: dict[str, Any]) -> list[L0Rule]:
    intents = spec.get("intents", {})
    priority = spec.get("intent_priority", [])
    rules: list[L0Rule] = []
    for intent in priority:
        if intent in _L0_EXCLUDED_INTENTS:
            continue
        trigger = intents.get(intent, {}).get("trigger", {})
        for raw_pattern in trigger.get("regex") or []:
            rules.append(
                L0Rule(
                    intent=intent,
                    pattern=re.compile(raw_pattern, re.IGNORECASE),
                    next_node=_intent_next_node(spec, intent),
                    raw_pattern=raw_pattern,
                )
            )
    return rules


def _build_business_intent_rules(spec: dict[str, Any]) -> dict[str, list[Pattern[str]]]:
    result: dict[str, list[Pattern[str]]] = {}
    intents = spec.get("intents", {})
    for intent, intent_spec in intents.items():
        if intent in _BUSINESS_COUNT_EXCLUDED_INTENTS:
            continue
        patterns = intent_spec.get("trigger", {}).get("regex") or []
        result[intent] = _compile_patterns(patterns)
    return result


def _build_tool_patterns(spec: dict[str, Any]) -> list[tuple[str, Pattern[str]]]:
    tools = spec.get("intents", {}).get("tool_call", {}).get("tools", {})
    result: list[tuple[str, Pattern[str]]] = []
    for tool_name, tool_spec in tools.items():
        trigger = tool_spec.get("trigger")
        if trigger:
            result.append((tool_name, re.compile(trigger, re.IGNORECASE)))
    return result


def _build_complex_signal_rules(spec: dict[str, Any]) -> dict[str, list[Pattern[str]]]:
    result: dict[str, list[Pattern[str]]] = {}
    for intent, intent_spec in spec.get("intents", {}).items():
        patterns = intent_spec.get("complex_triggers", {}).get("regex") or []
        if patterns:
            result[intent] = _compile_patterns(patterns)
    return result


def _load_rules() -> tuple[
    list[L0Rule],
    list[Pattern[str]],
    list[Pattern[str]],
    list[str],
    list[tuple[str, Pattern[str]]],
    dict[str, list[Pattern[str]]],
    dict[str, list[Pattern[str]]],
    dict[str, dict[str, Any]],
    list[str],
    list[Pattern[str]],
    dict[str, Any],
]:
    spec = _load_spec()
    intents = spec.get("intents", {})
    business_patterns = _compile_patterns(spec.get("business_signals", {}).get("regex") or [])
    multi_intent_patterns = _compile_patterns(spec.get("multi_intent_signals", {}).get("regex") or [])
    chitchat_keywords = intents.get("chitchat", {}).get("trigger", {}).get("keywords") or []
    tool_specs = intents.get("tool_call", {}).get("tools", {}) or {}
    recommend_clarify_slots = (
        intents.get("recommend", {}).get("clarification_policy", {}).get("clarify_if_missing") or []
    )
    detail_dimension_patterns = _compile_patterns(
        intents.get("detail", {}).get("detail_dimensions", {}).get("regex") or []
    )
    compare_clarification = intents.get("compare", {}).get("clarification", {}) or {}
    return (
        _build_l0_rules(spec),
        business_patterns,
        multi_intent_patterns,
        chitchat_keywords,
        _build_tool_patterns(spec),
        _build_business_intent_rules(spec),
        _build_complex_signal_rules(spec),
        tool_specs,
        recommend_clarify_slots,
        detail_dimension_patterns,
        compare_clarification,
    )


(
    L0_RULES,
    BUSINESS_SIGNAL_RULES,
    MULTI_INTENT_SIGNAL_RULES,
    CHITCHAT_KEYWORDS,
    TOOL_RULES,
    BUSINESS_INTENT_RULES,
    COMPLEX_SIGNAL_RULES,
    TOOL_SPECS,
    RECOMMEND_CLARIFY_SLOTS,
    DETAIL_DIMENSION_RULES,
    COMPARE_CLARIFICATION,
) = _load_rules()


def _has_business_signal(query: str) -> bool:
    return any(pattern.search(query) for pattern in BUSINESS_SIGNAL_RULES)


def _has_multi_intent_signal(query: str) -> bool:
    return any(pattern.search(query) for pattern in MULTI_INTENT_SIGNAL_RULES)


def _has_chitchat_signal(query: str) -> bool:
    lower_query = query.lower()
    return any(keyword and keyword.lower() in lower_query for keyword in CHITCHAT_KEYWORDS)


def _matched_business_intents(query: str) -> set[str]:
    matches: set[str] = set()
    for intent, patterns in BUSINESS_INTENT_RULES.items():
        if any(pattern.search(query) for pattern in patterns):
            matches.add(intent)

    # A car reference inside compare/tool_call is not an independent detail
    # request. Without this, "谢谢,顺便对比第一辆和第二辆" looks like
    # compare+detail and gets incorrectly treated as multi-intent.
    if "detail" in matches and ({"compare", "tool_call"} & matches):
        matches.remove("detail")
    return matches


def _tool_name_for(query: str) -> str:
    for tool_name, pattern in TOOL_RULES:
        if pattern.search(query):
            return tool_name
    return ""


def _has_knowledge_signal(query: str) -> bool:
    return any(pattern.search(query) for pattern in BUSINESS_INTENT_RULES.get("knowledge", []))


def _is_complex_signal(intent: str, query: str) -> bool:
    return any(pattern.search(query) for pattern in COMPLEX_SIGNAL_RULES.get(intent, []))


def _matches_business_intent(intent: str, query: str) -> bool:
    return any(pattern.search(query) for pattern in BUSINESS_INTENT_RULES.get(intent, []))


def _extract_car_ref(query: str) -> str:
    for pattern in BUSINESS_INTENT_RULES.get("detail", []):
        match = pattern.search(query)
        if match:
            return match.group(0)
    return ""


def _has_detail_dimension(query: str) -> bool:
    return any(pattern.search(query) for pattern in DETAIL_DIMENSION_RULES)


def _context_car_ids(current_slots: dict[str, Any] | None) -> list[str]:
    if not isinstance(current_slots, dict):
        return []

    recommendations = current_slots.get("recommendations") or current_slots.get("cars") or []
    ids: list[str] = []
    if isinstance(recommendations, list):
        for recommendation in recommendations:
            if isinstance(recommendation, str):
                candidate = recommendation
            elif isinstance(recommendation, dict):
                car = recommendation.get("car", recommendation)
                candidate = car.get("id", "") if isinstance(car, dict) else getattr(car, "id", "")
            else:
                candidate = ""
            if isinstance(candidate, str) and candidate.strip():
                ids.append(candidate.strip())
    return ids


def _ordinal_ref_index(car_ref: str) -> int | None:
    ordinal_tokens = (
        (("第一", "第1"), 0),
        (("第二", "第2"), 1),
        (("第三", "第3"), 2),
        (("第四", "第4"), 3),
        (("第五", "第5"), 4),
    )
    for tokens, index in ordinal_tokens:
        if any(token in car_ref for token in tokens):
            return index
    return None


def _append_unique(values: list[str], value: str) -> None:
    normalized = value.strip()
    if normalized and normalized not in values:
        values.append(normalized)


def _extract_compare_refs(
    query: str,
    current_slots: dict[str, Any] | None,
) -> tuple[list[str], int]:
    context_ids = _context_car_ids(current_slots)
    refs: list[str] = []

    ordinal_pattern = re.compile(r"第[一二两三四五六七八九十1-9](?:辆|款|台)")
    for car_ref in ordinal_pattern.findall(query):
        index = _ordinal_ref_index(car_ref)
        resolved = context_ids[index] if index is not None and index < len(context_ids) else car_ref
        _append_unique(refs, resolved)

    demonstrative_pattern = re.compile(r"这辆|那辆|这台|那台|这款|那款|这车|那车|该车")
    current_car_id = current_slots.get("current_car_id") if isinstance(current_slots, dict) else None
    for car_ref in demonstrative_pattern.findall(query):
        resolved = current_car_id if isinstance(current_car_id, str) and current_car_id.strip() else car_ref
        _append_unique(refs, resolved)

    plural_match = re.search(r"(?:这|那)?两(?:辆|台|款)(?:车)?|这两个|那两个", query)
    if plural_match:
        last_compare_ids = current_slots.get("last_compare_ids") if isinstance(current_slots, dict) else None
        if isinstance(last_compare_ids, list) and len(last_compare_ids) >= 2:
            return [str(last_compare_ids[0]), str(last_compare_ids[1])], 2
        if len(context_ids) >= 2:
            return context_ids[:2], 2
        return [plural_match.group(0)], 2

    if len(refs) < 2:
        cleaned = re.sub(r"^(?:请|帮我|给我)?(?:对比一下|比较一下|对比)\s*", "", query)
        connector_match = re.search(r"(.+?)\s*(?:和|跟|与|VS|vs)\s*(.+)", cleaned)
        if connector_match:
            _append_unique(refs, connector_match.group(1))
            _append_unique(refs, connector_match.group(2))

    if not refs:
        last_compare_ids = current_slots.get("last_compare_ids") if isinstance(current_slots, dict) else None
        if isinstance(last_compare_ids, list) and len(last_compare_ids) >= 2 and re.search(r"继续|上次|之前", query):
            return [str(last_compare_ids[0]), str(last_compare_ids[1])], 2

        tail = re.sub(r"^(?:请|帮我|给我)?(?:对比一下|比较一下|对比)\s*", "", query).strip()
        if tail:
            _append_unique(refs, tail)

    return refs, len(refs)


def _extract_appointment_time(query: str) -> str:
    pattern = re.compile(
        r"(?:今天|明天|后天|大后天|周[一二三四五六日天]|星期[一二三四五六日天])"
        r"(?:\s*(?:上午|中午|下午|晚上|早上|傍晚|\d{1,2}(?::\d{2})?点?))?"
    )
    match = pattern.search(query)
    return match.group(0).strip() if match else ""


def _parse_chinese_number(text: str) -> int | None:
    digits = {
        "零": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if not text:
        return None
    if text == "十":
        return 10
    if "十" in text:
        left, _, right = text.partition("十")
        tens = digits.get(left, 1 if left == "" else None)
        ones = digits.get(right, 0 if right == "" else None)
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    total = 0
    for char in text:
        if char not in digits:
            return None
        total = total * 10 + digits[char]
    return total


def _extract_budget_max(query: str) -> int | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*万", query)
    if match:
        return int(float(match.group(1)) * 10000)

    chinese_match = re.search(r"([零一二两三四五六七八九十]{1,4})\s*万", query)
    if not chinese_match:
        return None
    value = _parse_chinese_number(chinese_match.group(1))
    if value is None:
        return None
    return value * 10000


def _is_standalone_budget_answer(query: str) -> bool:
    return bool(_STANDALONE_BUDGET_PATTERN.fullmatch(query.strip()))


# 推荐续接上下文中允许从 current_slots 继承的推荐业务槽位。控制字段
# (last_intent/missing_slots/recommendations 等) 绝不混入业务 slots。
_RECOMMEND_INHERITABLE_SLOTS = ("budget_max", "budget_min", "usage", "car_type",
                                "brand", "fuel_type", "color", "year_min", "mileage_max")

# 短回答允许的尾部语气词，例如 "家用吧" / "SUV的话" / "轿车也行"。
_SHORT_ANSWER_TAILS = (
    "吧", "也行", "也可以", "的话", "的话吧", "的呀", "啊",
    "就", "就是", "就好", "就行", "都可以", "都行",
    "哦", "噢", "嗯", "嘛",
    "吧，", "吧,",
    "。", ".", "？", "?",
    " ", "  ",
)

_USAGE_SHORT_ANSWERS = {
    "家用": "家用",
    "通勤": "通勤",
    "代步": "通勤",
    "商务": "商务",
    "上下班": "通勤",
    "家用代步": "家用",
}

_CAR_TYPE_SHORT_ANSWERS = {
    "suv": "SUV",
    "轿车": "轿车",
    "mpv": "MPV",
    "越野": "SUV",
}


def _strip_all_short_answer_tails(query: str) -> str:
    """最多递归三层剥离短回答尾缀。"""
    text = query.strip()
    for _ in range(3):
        stripped = text.rstrip()
        changed = False
        for tail in _SHORT_ANSWER_TAILS:
            if stripped.endswith(tail) and len(stripped) > len(tail):
                stripped = stripped[: -len(tail)].rstrip()
                changed = True
                break
        if not changed:
            break
        text = stripped
    return text


def _is_short_answer_query(query: str) -> bool:
    """判断 query 是否是一个独立短回答(用途/车型)。

    不在此处排除 business signal——是否作为推荐槽位续接由外层
    `_is_recommend_continuation` 守卫决定,避免误把领域外短句当推荐槽位。
    """
    if len(query) > 12:
        return False
    if _is_standalone_budget_answer(query):
        return False
    if _extract_budget_max(query) is not None:
        return False
    return True


def _extract_short_answer(query: str) -> dict[str, str]:
    """从极短回答中离线识别 usage / car_type。

    只匹配以候选词开头或整词相等的短句,避免把普通领域外短句误判。
    """
    if not _is_short_answer_query(query):
        return {}
    text = _strip_all_short_answer_tails(query)
    slots: dict[str, str] = {}
    for keyword, usage in _USAGE_SHORT_ANSWERS.items():
        if text == keyword or text.startswith(keyword):
            slots["usage"] = usage
            break
    for keyword, car_type in _CAR_TYPE_SHORT_ANSWERS.items():
        if text == keyword or text.lower() == keyword:
            slots["car_type"] = car_type
            break
    return slots


def _is_recommend_continuation(current_slots: dict[str, Any] | None) -> bool:
    """只有上一轮是 recommend 且仍有待澄清槽位时,短回答才作为推荐续接。"""
    if not isinstance(current_slots, dict):
        return False
    if current_slots.get("last_intent") != "recommend":
        missing = current_slots.get("missing_slots")
        if not isinstance(missing, list):
            return False
        if not any(slot in {"budget_max", "usage", "car_type"} for slot in missing):
            return False
    return True


def _inherited_recommend_slots(current_slots: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(current_slots, dict):
        return {}
    return {
        key: value
        for key, value in current_slots.items()
        if key in _RECOMMEND_INHERITABLE_SLOTS
        and value not in (None, "", [], {})
    }


def _extract_recommend_slots(query: str) -> dict[str, Any]:
    slots: dict[str, Any] = {}
    budget_max = _extract_budget_max(query)
    if budget_max is not None:
        slots["budget_max"] = budget_max

    for keyword, usage in _USAGE_KEYWORDS.items():
        if keyword in query:
            slots["usage"] = usage
            break

    for keyword, car_type in _CAR_TYPE_KEYWORDS.items():
        if keyword in query:
            slots["car_type"] = car_type
            break

    return slots


def _build_recommend_output(
    query: str,
    next_node: str,
    current_slots: dict[str, Any] | None = None,
) -> RouterOutput:
    inherited = _inherited_recommend_slots(current_slots)
    extracted = _extract_recommend_slots(query)
    # 短回答只在前序是 recommend 续接上下文时才识别为 usage/car_type 槽位,
    # 避免把普通领域外短句误当推荐槽位。
    if _is_recommend_continuation(current_slots):
        extracted = {**_extract_short_answer(query), **extracted}
    # 当前 query 新抽取的槽位覆盖继承值。
    slots = {**inherited, **extracted}

    missing_slots = [slot for slot in RECOMMEND_CLARIFY_SLOTS if not slots.get(slot)]
    output = _build_output(
        query,
        "recommend",
        "clarify" if missing_slots else next_node,
        slots=slots,
    )
    if missing_slots:
        output.missing_slots = missing_slots
        output.need_clarify = True
        # 澄清顺序固定: budget_max → usage → car_type
        if "budget_max" in missing_slots:
            output.clarify_question = "方便告诉我预算上限吗?"
            output.clarify_options = ["10万以内", "10-15万", "15-20万", "20万以上"]
        elif "usage" in missing_slots:
            output.clarify_question = "这辆车主要用于什么场景?可参考家用、通勤、商务接待等用途。"
            output.clarify_options = ["家用", "上下班通勤", "商务接待", "其他用途"]
        else:
            output.clarify_question = "您更偏向哪种车型?"
            output.clarify_options = ["轿车", "SUV", "MPV", "暂时没有偏好"]
    return output


def _build_detail_output(query: str, car_ref: str) -> RouterOutput:
    output = _build_output(
        query,
        "detail",
        "clarify",
        slots={"car_ref": car_ref, "current_car_id": None},
    )
    output.missing_slots = ["current_car_id"]
    output.is_complex = _is_complex_signal("detail", query)
    output.need_clarify = True
    output.clarify_question = "您说的是哪一辆车?可以发车源链接,或选择推荐列表里的序号。"
    output.clarify_options = ["第一辆", "第二辆", "我发车源链接"]
    return output


def _build_compare_output(
    query: str,
    next_node: str,
    current_slots: dict[str, Any] | None,
) -> RouterOutput:
    refs, ref_count = _extract_compare_refs(query, current_slots)
    slots: dict[str, Any] = {}
    if refs:
        slots["car_ref_1"] = refs[0]
    if len(refs) >= 2:
        slots["car_ref_2"] = refs[1]
    elif ref_count >= 2:
        slots["car_refs"] = refs

    if ref_count >= 2:
        return _build_output(query, "compare", next_node, slots=slots)

    missing_slots = ["car_ref_2"] if ref_count == 1 else ["car_ref_1", "car_ref_2"]
    output = _build_output(query, "compare", "clarify", slots=slots)
    output.missing_slots = missing_slots
    output.need_clarify = True
    output.clarify_question = str(COMPARE_CLARIFICATION.get("question") or "您还想和哪一辆车对比?")
    options = COMPARE_CLARIFICATION.get("options") or ["第一辆", "第二辆", "我输入车型"]
    output.clarify_options = [str(option) for option in options]
    return output


def _build_tool_output(query: str, next_node: str) -> RouterOutput | None:
    tool_name = _tool_name_for(query)
    if not tool_name:
        return None

    tool_spec = TOOL_SPECS.get(tool_name, {})
    required_params = tool_spec.get("required_params") or []
    optional_params = tool_spec.get("optional_params") or []
    known_params = set(required_params) | set(optional_params)

    slots: dict[str, Any] = {"tool_name": tool_name}
    car_ref = _extract_car_ref(query)
    if car_ref:
        slots["car_ref"] = car_ref
    if "car_id" in known_params:
        slots["car_id"] = None

    appointment_time = _extract_appointment_time(query)
    if appointment_time:
        slots["appointment_time"] = appointment_time

    tool_params = {
        param: slots[param]
        for param in known_params
        if param in slots and slots[param] not in (None, "", [], {})
    }
    missing_params = [
        param
        for param in required_params
        if slots.get(param) in (None, "", [], {})
    ]
    slots["tool_params"] = tool_params
    slots["missing_params"] = missing_params

    output = _build_output(
        query,
        "tool_call",
        "clarify" if missing_params else next_node,
        slots=slots,
        action=tool_name,
    )
    if not missing_params:
        return output

    output.missing_slots = list(missing_params)
    output.need_clarify = True
    if "appointment_time" in missing_params:
        output.clarify_question = "想预约什么时间看车?"
        output.clarify_options = ["今天下午", "明天上午", "周末"]
    elif "car_ref" in missing_params or "car_id" in missing_params:
        output.clarify_question = "想预约查看哪一辆车?"
        output.clarify_options = ["第一辆", "第二辆", "我发车源链接"]
    else:
        output.clarify_question = "请补充执行该操作所需的信息。"
        output.clarify_options = ["补充信息", "取消操作"]
    return output


def _build_output(
    resolved_query: str,
    intent: str,
    next_node: str,
    slots: dict[str, Any] | None = None,
    action: str = "",
) -> RouterOutput:
    output = RouterOutput(
        original_query=resolved_query,
        resolved_query=resolved_query,
        intent=intent,
        confidence=1.0,
        slots=slots or {},
        missing_slots=[],
        is_complex=False,
        route_layer="L0",
        route_prob=1.0,
        candidate_intents=[(intent, 1.0)],
        failure_reason="",
        need_clarify=False,
        clarify_question="",
        clarify_options=[],
        next_node=next_node,
        action=action,
    )
    logger.info("L0 route hit query=%r intent=%s", resolved_query, intent)
    return output


def route_l0(
    resolved_query: str,
    current_slots: dict[str, Any] | None = None,
) -> RouterOutput | None:
    query = (resolved_query or "").strip()
    if not query:
        return None

    if _is_recommend_continuation(current_slots):
        short_slots = _extract_short_answer(query)
        if short_slots:
            return _build_recommend_output(
                query,
                _intent_next_node(_load_spec(), "recommend"),
                current_slots=current_slots,
            )

    if _is_standalone_budget_answer(query):
        return _build_recommend_output(
            query,
            _intent_next_node(_load_spec(), "recommend"),
            current_slots=current_slots,
        )

    if _has_multi_intent_signal(query):
        matched_intents = _matched_business_intents(query)
        if len(matched_intents) >= 2:
            logger.info(
                "L0 multi-intent candidate query=%r intents=%s",
                query,
                sorted(matched_intents),
            )
            return None

    # A greeting token plus any business signal must not be swallowed by L0.
    # Let L1/L2 decide the actual business intent.
    has_chitchat_signal = _has_chitchat_signal(query)
    has_business_signal = _has_business_signal(query)
    if has_chitchat_signal and has_business_signal:
        return None
    if has_chitchat_signal and not has_business_signal:
        return _build_output(query, "chitchat", _intent_next_node(_load_spec(), "chitchat"))

    car_ref = _extract_car_ref(query)
    if car_ref and _has_detail_dimension(query) and not _matches_business_intent("compare", query):
        return _build_detail_output(query, car_ref)

    for rule in L0_RULES:
        match = rule.pattern.search(query)
        if not match:
            continue

        if rule.intent == "chitchat":
            if _has_business_signal(query):
                return None
            return _build_output(query, "chitchat", rule.next_node)

        if rule.intent == "tool_call":
            return _build_tool_output(query, rule.next_node)

        if rule.intent == "compare":
            return _build_compare_output(query, rule.next_node, current_slots)

        if rule.intent == "detail":
            return _build_detail_output(query, _extract_car_ref(query) or match.group(0))

        if rule.intent == "recommend":
            return _build_recommend_output(query, rule.next_node, current_slots=current_slots)

        return _build_output(query, rule.intent, rule.next_node)

    # Knowledge is deliberately checked after explicit detail/tool/compare rules.
    # For example, "这辆还有质保吗" is a concrete-car detail request.
    if _has_knowledge_signal(query):
        return _build_output(query, "knowledge", _intent_next_node(_load_spec(), "knowledge"))

    return None
