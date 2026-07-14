"""Unit tests for the five L4 tool stubs."""

import unittest

from services.tools import (
    _MOCK_APPOINTMENTS,
    _MOCK_ORDERS,
    _MOCK_REFUNDS,
    execute_book_viewing,
    execute_check_inventory,
    execute_compare_cars,
    execute_place_order,
    execute_refund_request,
)


class ToolCallTests(unittest.TestCase):
    def setUp(self):
        _MOCK_APPOINTMENTS.clear()
        _MOCK_ORDERS.clear()
        _MOCK_REFUNDS.clear()

    def test_book_viewing_succeeds_with_required_params(self):
        # 预约看车参数齐全时写入 mock DB。
        result = execute_book_viewing(
            {
                "car_id": "car_002",
                "appointment_time": "明天下午",
                "contact_phone": "13800000000",
            }
        )

        self.assertTrue(result.success)
        self.assertIn(result.data["appointment_id"], _MOCK_APPOINTMENTS)

    def test_compare_cars_succeeds_with_required_params(self):
        # 两个车辆引用齐全时返回结构化对比结果。
        result = execute_compare_cars(
            {"car_ref_1": "思域", "car_ref_2": "迈腾"}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data["car_refs"], ["思域", "迈腾"])

    def test_check_inventory_succeeds_with_required_params(self):
        # 品牌参数齐全时可以查询可替换的 mock 库存。
        result = execute_check_inventory({"brand": "本田"})

        self.assertTrue(result.success)
        self.assertEqual(result.data["brand"], "本田")
        self.assertIsInstance(result.data["cars"], list)

    def test_place_order_succeeds_with_required_params(self):
        # 下单参数齐全时写入 mock 订单库。
        result = execute_place_order(
            {
                "car_id": "car_001",
                "contact_name": "张先生",
                "contact_phone": "13800000000",
            }
        )

        self.assertTrue(result.success)
        self.assertIn(result.data["order_id"], _MOCK_ORDERS)

    def test_refund_request_succeeds_with_required_params(self):
        # 已存在订单可提交退款，并写入 mock 退款库。
        order = execute_place_order(
            {
                "car_id": "car_001",
                "contact_name": "张先生",
                "contact_phone": "13800000000",
            }
        )

        result = execute_refund_request({"order_id": order.data["order_id"]})

        self.assertTrue(result.success)
        self.assertIn(result.data["refund_id"], _MOCK_REFUNDS)

    def test_book_viewing_rejects_empty_required_param(self):
        # 预约时间为空时必须拒绝执行。
        result = execute_book_viewing(
            {
                "car_id": "car_002",
                "appointment_time": " ",
                "contact_phone": "13800000000",
            }
        )

        self.assertFalse(result.success)
        self.assertIn("appointment_time", result.error)

    def test_compare_cars_rejects_missing_required_param(self):
        # 缺第二辆车引用时必须拒绝执行。
        result = execute_compare_cars({"car_ref_1": "思域"})

        self.assertFalse(result.success)
        self.assertIn("car_ref_2", result.error)

    def test_check_inventory_rejects_wrong_param_type(self):
        # 品牌不是字符串时必须通过同一 schema 拒绝。
        result = execute_check_inventory({"brand": ["本田"]})

        self.assertFalse(result.success)
        self.assertIn("brand", result.error)

    def test_place_order_rejects_missing_required_param(self):
        # 缺联系人姓名时必须拒绝下单。
        result = execute_place_order(
            {"car_id": "car_001", "contact_phone": "13800000000"}
        )

        self.assertFalse(result.success)
        self.assertIn("contact_name", result.error)

    def test_refund_request_rejects_empty_required_param(self):
        # 订单号为空时必须拒绝退款。
        result = execute_refund_request({"order_id": ""})

        self.assertFalse(result.success)
        self.assertIn("order_id", result.error)


if __name__ == "__main__":
    unittest.main()
