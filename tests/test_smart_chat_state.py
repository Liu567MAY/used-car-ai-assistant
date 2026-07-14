"""续聊状态构建单测:证明常规续聊不覆盖 checkpoint 中已积累的跨轮状态。"""

import unittest

from langchain_core.messages import HumanMessage

from routers.smart_chat_routers import _build_continuation_state


class ContinuationStateTests(unittest.TestCase):
    def test_continuation_state_does_not_reset_slot_fields(self):
        # 常规续聊只应携带本轮新消息,绝不重置 preference/slot_memory/missing_slots。
        # 否则 LangGraph checkpoint 中上一轮积累的预算/用途/车型会被空字典覆盖,
        # 导致多轮槽位续接丢失。
        state = _build_continuation_state(
            [HumanMessage(content="家用")],
            session_id="demo_001",
        )

        self.assertEqual(state["session_id"], "demo_001")
        self.assertFalse(state["is_first_turn"])
        self.assertEqual(state["stage"], "needs")
        self.assertEqual([m.content for m in state["messages"]], ["家用"])
        # 不显式重置跨轮业务状态;交给 checkpoint 恢复。
        self.assertNotIn("preference", state)
        self.assertNotIn("slot_memory", state)
        self.assertNotIn("missing_slots", state)
        self.assertNotIn("recommendations", state)


if __name__ == "__main__":
    unittest.main()