"""Replaceable mock-backed tool executors for the L4 ReAct layer."""

from __future__ import annotations

from typing import Any

from services.react_engine import ToolResult, ToolSpec, validate_tool_input


_MOCK_APPOINTMENTS: dict[str, dict[str, Any]] = {}
_MOCK_ORDERS: dict[str, dict[str, Any]] = {}
_MOCK_REFUNDS: dict[str, dict[str, Any]] = {}
_MOCK_INVENTORY: dict[str, dict[str, Any]] = {
    "car_001": {"id": "car_001", "brand": "本田", "model": "思域", "year": 2022},
    "car_002": {"id": "car_002", "brand": "大众", "model": "迈腾", "year": 2021},
    "car_003": {"id": "car_003", "brand": "丰田", "model": "凯美瑞", "year": 2022},
}


def _validate(tool_name: str, params: Any) -> ToolResult | None:
    ok, error = validate_tool_input(TOOL_SPECS[tool_name], params)
    return None if ok else ToolResult(False, {}, error)


def execute_book_viewing(params: dict) -> ToolResult:
    error = _validate("book_viewing", params)
    if error:
        return error
    appointment_id = f"apt_{len(_MOCK_APPOINTMENTS) + 1:03d}"
    appointment = {"appointment_id": appointment_id, **params, "status": "pending"}
    _MOCK_APPOINTMENTS[appointment_id] = appointment
    return ToolResult(True, dict(appointment))


def execute_compare_cars(params: dict) -> ToolResult:
    error = _validate("compare_cars", params)
    if error:
        return error
    refs = [params["car_ref_1"], params["car_ref_2"]]
    return ToolResult(
        True,
        {
            "car_refs": refs,
            "comparison": {"price": "待业务数据接入", "condition": "待业务数据接入"},
        },
    )


def execute_check_inventory(params: dict) -> ToolResult:
    error = _validate("check_inventory", params)
    if error:
        return error
    brand = params["brand"].strip().lower()
    model = str(params.get("model", "")).strip().lower()
    year = params.get("year")
    cars = [
        dict(car)
        for car in _MOCK_INVENTORY.values()
        if car["brand"].lower() == brand
        and (not model or car["model"].lower() == model)
        and (year is None or car["year"] == year)
    ]
    return ToolResult(True, {"brand": params["brand"], "cars": cars, "count": len(cars)})


def execute_place_order(params: dict) -> ToolResult:
    error = _validate("place_order", params)
    if error:
        return error
    order_id = f"order_{len(_MOCK_ORDERS) + 1:03d}"
    order = {"order_id": order_id, **params, "status": "pending"}
    _MOCK_ORDERS[order_id] = order
    return ToolResult(True, dict(order))


def execute_refund_request(params: dict) -> ToolResult:
    error = _validate("refund_request", params)
    if error:
        return error
    order_id = params["order_id"]
    if order_id not in _MOCK_ORDERS:
        return ToolResult(False, {}, f"订单不存在: {order_id}")
    refund_id = f"refund_{len(_MOCK_REFUNDS) + 1:03d}"
    refund = {"refund_id": refund_id, "order_id": order_id, "status": "pending"}
    _MOCK_REFUNDS[refund_id] = refund
    return ToolResult(True, dict(refund))


TOOL_SPECS: dict[str, ToolSpec] = {
    "book_viewing": ToolSpec(
        name="book_viewing",
        description="预约看车",
        required_params=["car_id", "appointment_time", "contact_phone"],
        param_types={
            "car_id": str,
            "appointment_time": str,
            "contact_phone": str,
        },
        executor=execute_book_viewing,
    ),
    "compare_cars": ToolSpec(
        name="compare_cars",
        description="对比两辆车",
        required_params=["car_ref_1", "car_ref_2"],
        param_types={"car_ref_1": str, "car_ref_2": str},
        executor=execute_compare_cars,
    ),
    "check_inventory": ToolSpec(
        name="check_inventory",
        description="查询库存",
        required_params=["brand"],
        optional_params=["model", "year"],
        param_types={"brand": str, "model": str, "year": int},
        executor=execute_check_inventory,
    ),
    "place_order": ToolSpec(
        name="place_order",
        description="提交购车订单",
        required_params=["car_id", "contact_name", "contact_phone"],
        param_types={"car_id": str, "contact_name": str, "contact_phone": str},
        executor=execute_place_order,
    ),
    "refund_request": ToolSpec(
        name="refund_request",
        description="提交退款申请",
        required_params=["order_id"],
        param_types={"order_id": str},
        executor=execute_refund_request,
    ),
}
