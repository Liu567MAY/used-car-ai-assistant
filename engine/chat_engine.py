"""
AI 会话引擎
职责：意图识别、槽位填充、对话策略决策、粘性话术生成
"""

import json
import re
from typing import Dict, List, Optional, Tuple, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from prompts.chat import (
    GREETING_TEMPLATE,
    build_intent_extraction_prompt,
    CLARIFY_QUESTIONS,
    CLARIFY_FALLBACK_TEMPLATE,
    CLARIFY_COMPLETE_REPLY,
    CLARIFY_QUESTION_SEPARATOR,
    STICKY_PREFIX_EARLY,
    STICKY_PREFIX_MID,
    STICKY_PREFIX_LATE,
    DETAIL_REPLY_TEMPLATE,
    COMPARE_INSUFFICIENT_REPLY,
    COMPARE_SUCCESS_REPLY,
    CHITCHAT_HELLO_REPLY,
    CHITCHAT_THANKS_REPLY,
    CHITCHAT_BYE_REPLY,
    CHITCHAT_DEFAULT_REPLY,
    RECOMMEND_NO_MATCH_WITH_CLARIFY_TEMPLATE,
    RECOMMEND_NO_MATCH_DEFAULT_REPLY,
    RECOMMEND_HEADER,
    RECOMMEND_CARD_TITLE_TEMPLATE,
    RECOMMEND_CARD_PRICE_TEMPLATE,
    RECOMMEND_CARD_REASON_TEMPLATE,
    RECOMMEND_CARD_COLOR_FALLBACK,
    RECOMMEND_CARD_REASON_FALLBACK,
    RECOMMEND_CARD_DIVIDER,
    RECOMMEND_CTA_LINES,
)


class ChatEngine:
    """
    会话引擎：负责理解用户意图、管理对话流程、生成回复策略
    不直接操作 LangGraph State，只返回决策结果供 nodes.py 使用
    """

    # 必须收集的槽位（按优先级排序）
    REQUIRED_SLOTS = ["budget_max", "usage", "car_type", "brand", "fuel_type"]

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self.llm = ChatOpenAI(
            model="deepseek-v4-flash",
            temperature=0.3,
            api_key=api_key,
            base_url=base_url
        )
        self.llm_creative = ChatOpenAI(
            model="deepseek-v4-flash",
            temperature=0.7,
            api_key=api_key,
            base_url=base_url
        )

    # ==================== 核心方法 ====================
    def first_greeting(self) -> str:
        """首轮自动接待"""
        return GREETING_TEMPLATE

    def extract_intent_and_slots(self, user_message: str, history: List,
                                 current_preference: Dict, current_missing_slots: List) -> Tuple[str, Dict, List, Dict]:
        """
        意图识别 + 槽位填充（核心方法）
        返回: (intent, new_preference, new_missing_slots, meta)
        """
        extract_prompt = build_intent_extraction_prompt(
            user_message=user_message,
            current_preference=current_preference,
            current_missing_slots=current_missing_slots,
        )

        messages = [SystemMessage(content=extract_prompt)]
        # 加入最近2轮历史作为上下文
        for msg in history[-4:]:
            messages.append(msg)

        response = self.llm.invoke(messages)

        # 解析 JSON
        parsed = self._safe_parse_json(response.content)

        intent = parsed.get("intent", "recommend")
        extracted = parsed.get("extracted_slots", {})
        new_missing = parsed.get("new_missing_slots", current_missing_slots)
        confidence = parsed.get("confidence", 0.8)

        # 合并偏好（只更新非空值）
        new_pref = {**current_preference}
        for k, v in extracted.items():
            if v is not None and v != "":
                new_pref[k] = v

        return intent, new_pref, new_missing, {
            "extracted_slots": extracted,
            "confidence": confidence
        }

    def decide_next_action(self, intent: str, missing_slots: List[str]) -> str:
        """
        对话策略决策：根据意图决定下一步做什么
        返回: "recommend" | "detail" | "compare" | "rag" | "chitchat" | "out_of_scope"
        """
        # 意图到节点的直接映射
        intent_to_node = {
            "recommend": "recommend",
            "detail": "detail",
            "compare": "compare",
            "knowledge": "rag",
            "chitchat": "chitchat",
            "out_of_scope": "out_of_scope"
        }

        # 如果是推荐意图但信息不完整，仍然走 recommend 节点，由节点内部判断是否追问
        if intent == "recommend" and missing_slots:
            return "recommend"

        return intent_to_node.get(intent, "recommend")

    def generate_clarify_question(self, missing_slots: List[str], turn_count: int = 0) -> str:
        """生成追问话术（动态根据缺失槽位）"""
        if not missing_slots:
            return CLARIFY_COMPLETE_REPLY

        # 组合追问（最多问2个，避免压迫感）
        q_list = [
            CLARIFY_QUESTIONS.get(m, CLARIFY_FALLBACK_TEMPLATE.format(slot=m))
            for m in missing_slots[:2]
        ]

        # 加入粘性话术
        prefix = self._sticky_prefix(turn_count)

        return f"{prefix}{CLARIFY_QUESTION_SEPARATOR.join(q_list)}"

    def generate_detail_reply(self, user_message: str, car_id: Optional[str]) -> str:
        """生成车辆详情回复"""
        return DETAIL_REPLY_TEMPLATE.format(car_id=car_id)

    def generate_compare_reply(self, user_message: str, recommendations: List[Dict]) -> str:
        """生成车辆对比回复"""
        if len(recommendations) < 2:
            return COMPARE_INSUFFICIENT_REPLY

        return COMPARE_SUCCESS_REPLY

    def generate_chitchat_reply(self, user_message: str) -> str:
        """生成闲聊回复"""
        msg = user_message.lower()

        if "你好" in msg or "hi" in msg or "hello" in msg:
            return CHITCHAT_HELLO_REPLY

        if "谢谢" in msg or "感谢" in msg:
            return CHITCHAT_THANKS_REPLY

        if "再见" in msg or "拜拜" in msg:
            return CHITCHAT_BYE_REPLY

        # 默认闲聊回复
        return CHITCHAT_DEFAULT_REPLY

    def format_recommendation_reply(self, cars: List[Dict], state: Dict) -> str:
        """组装推荐话术 + 卡片"""
        if not cars:
            # 如果信息不完整，追问
            missing = state.get("missing_slots", [])
            if missing:
                clarify = self.generate_clarify_question(missing, state.get("turn_count", 0))
                return RECOMMEND_NO_MATCH_WITH_CLARIFY_TEMPLATE.format(clarify=clarify)
            return RECOMMEND_NO_MATCH_DEFAULT_REPLY

        # 开场
        lines = [
            RECOMMEND_HEADER,
            "",
        ]

        # 卡片
        for i, car in enumerate(cars[:3], 1):
            lines.append(RECOMMEND_CARD_TITLE_TEMPLATE.format(
                index=i, brand=car["brand"], model=car["model"]
            ))
            lines.append(RECOMMEND_CARD_PRICE_TEMPLATE.format(
                price_wan=f"{car['price'] / 10000:.1f}",
                year=car["year"],
                color=car.get("color", RECOMMEND_CARD_COLOR_FALLBACK),
            ))
            lines.append(RECOMMEND_CARD_REASON_TEMPLATE.format(
                reason=car.get("match_reason", RECOMMEND_CARD_REASON_FALLBACK)
            ))
            lines.append(RECOMMEND_CARD_DIVIDER)

        # 行动引导（CTA，提升粘性）
        lines.append("")
        lines.extend(RECOMMEND_CTA_LINES)

        return "\n".join(lines)

    # ==================== 内部工具方法 ====================

    def _safe_parse_json(self, text: str) -> Dict:
        """安全解析 LLM 返回的 JSON"""
        try:
            # 尝试直接解析
            return json.loads(text)
        except:
            # 提取 JSON 块
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except:
                    pass
        # 兜底：返回空结构
        return {"intent": "recommend", "extracted_slots": {}, "new_missing_slots": [], "confidence": 0.5}

    def _sticky_prefix(self, turn_count: int) -> str:
        """根据轮次生成粘性话术前缀"""
        if turn_count <= 2:
            return STICKY_PREFIX_EARLY
        elif turn_count <= 4:
            return STICKY_PREFIX_MID
        else:
            return STICKY_PREFIX_LATE
