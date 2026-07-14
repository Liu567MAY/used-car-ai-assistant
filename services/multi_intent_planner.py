"""Serial planner-executor for L4 multi-intent requests."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable


logger = logging.getLogger(__name__)


@dataclass
class SubIntentPlan:
    intent: str
    slots: dict
    executor: Callable[[dict, dict], dict] | None


def plan_sub_intents(
    router_output,
    executors: dict[str, Callable] | None = None,
) -> list[SubIntentPlan]:
    """Build an ordered plan from L2's slots.sub_intents list."""
    if isinstance(router_output, dict):
        slots = router_output.get("slots") or {}
    else:
        slots = getattr(router_output, "slots", {}) or {}
    if not isinstance(slots, dict):
        return []

    sub_intents = slots.get("sub_intents") or []
    if not isinstance(sub_intents, list):
        return []
    per_intent_slots = slots.get("sub_intent_slots") or {}
    if not isinstance(per_intent_slots, dict):
        per_intent_slots = {}
    common_slots = {
        key: value
        for key, value in slots.items()
        if key not in {"sub_intents", "sub_intent_slots"}
    }
    executors = executors or {}

    plan: list[SubIntentPlan] = []
    for item in sub_intents:
        item_slots: dict[str, Any] = {}
        if isinstance(item, str):
            intent = item.strip()
        elif isinstance(item, dict):
            intent = str(item.get("intent", "")).strip()
            if isinstance(item.get("slots"), dict):
                item_slots = dict(item["slots"])
        else:
            continue
        if not intent:
            continue
        intent_slots = per_intent_slots.get(intent)
        if isinstance(intent_slots, dict):
            item_slots = {**intent_slots, **item_slots}
        plan.append(
            SubIntentPlan(
                intent=intent,
                slots={**common_slots, **item_slots},
                executor=executors.get(intent),
            )
        )
    return plan


def execute_plan(plan: list[SubIntentPlan], state: dict | None = None) -> dict:
    """Execute sub-intents in order and stop with partial results on failure."""
    if not plan:
        return {
            "success": False,
            "answer": "",
            "results": [],
            "state_updates": {},
            "failure_reason": "EMPTY_PLAN",
        }

    working_state = dict(state or {})
    state_updates: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    answers: list[str] = []

    for item in plan:
        if not callable(item.executor):
            failure_reason = f"EXECUTOR_NOT_FOUND:{item.intent}"
            results.append({"intent": item.intent, "success": False, "error": failure_reason})
            return _failed_result(answers, results, state_updates, failure_reason)
        try:
            execution = item.executor(dict(item.slots), working_state)
        except Exception as exc:
            failure_reason = f"EXECUTOR_ERROR:{item.intent}:{type(exc).__name__}:{exc}"
            results.append({"intent": item.intent, "success": False, "error": failure_reason})
            logger.warning("multi-intent execution failed: %s", failure_reason)
            return _failed_result(answers, results, state_updates, failure_reason)

        if not isinstance(execution, dict):
            failure_reason = f"INVALID_EXECUTOR_RESULT:{item.intent}"
            results.append({"intent": item.intent, "success": False, "error": failure_reason})
            return _failed_result(answers, results, state_updates, failure_reason)

        success = execution.get("success", True) is True
        answer = execution.get("answer", "")
        answer = answer if isinstance(answer, str) else str(answer)
        if not success:
            failure_reason = str(execution.get("error") or f"SUB_INTENT_FAILED:{item.intent}")
            results.append(
                {"intent": item.intent, "success": False, "answer": answer, "error": failure_reason}
            )
            return _failed_result(answers, results, state_updates, failure_reason)

        updates = execution.get("state_updates") or {}
        if not isinstance(updates, dict):
            updates = {}
        state_updates.update(updates)
        working_state.update(updates)
        if answer:
            answers.append(answer)
        results.append({"intent": item.intent, "success": True, "answer": answer})

    return {
        "success": True,
        "answer": "\n".join(answers),
        "results": results,
        "state_updates": state_updates,
        "failure_reason": "",
    }


def _failed_result(
    answers: list[str],
    results: list[dict[str, Any]],
    state_updates: dict[str, Any],
    failure_reason: str,
) -> dict:
    return {
        "success": False,
        "answer": "\n".join(answers),
        "results": results,
        "state_updates": state_updates,
        "failure_reason": failure_reason,
    }
