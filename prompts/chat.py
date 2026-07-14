"""
会话引擎相关的提示词与回复文案。

涉及的源码：
- engine/chat_engine.py
- routers/smart_chat_routers.py（首条 AI 消息缺失时的兜底）
"""

import json
from typing import Dict, List


# ============ 首轮开场白 ============

GREETING_TEMPLATE = """您好！👋 欢迎来到智慧二手车商城～我是您的专属购车顾问 **小智**，可以帮您：
                    • 🎯 根据预算精准匹配车源
                    • 📊 分析车型性价比
                    • 📝 解答购车流程疑问
                    为了快速为您找到合适的车，请问您的**购车预算上限**大概是多少？（例如：15万）"""


# ============ 意图识别 / 槽位填充 Prompt（送入 LLM） ============

#: 槽位字段说明（字段名 → 中文描述）
SLOT_DESCRIPTIONS: Dict[str, str] = {
    "budget_min": "预算下限（数字，单位元）",
    "budget_max": "预算上限（数字，单位元）",
    "brand": "品牌偏好（如：大众、丰田）",
    "car_type": "车型（轿车/SUV/MPV）",
    "fuel_type": "能源类型（汽油/混动/纯电）",
    "usage": "用途（家用/通勤/商务）",
    "color": "颜色偏好",
    "year_min": "最早年份要求",
}

#: 意图标签说明（明确边界）
INTENT_DESCRIPTIONS: Dict[str, str] = {
    "recommend": "用户在描述购车需求（预算/品牌/车型/用途等）",
    "detail": "用户想看某款车的详细信息（怎么样/详情/车况/价格）",
    "compare": "用户想对比多款车",
    "knowledge": "用户问二手车相关知识（流程/费用/注意事项/政策）",
    "chitchat": "闲聊、寒暄、打招呼（你好/谢谢/今天天气不错）",
    "out_of_scope": "与二手车完全无关的话题（问其他行业问题）",
}

#: Few-shot 示例
INTENT_FEW_SHOT_EXAMPLES = """
        示例：
        用户："15万左右的SUV" → intent: recommend, slots: {budget_max: 150000, car_type: SUV}
        用户："有没有丰田的车" → intent: recommend, slots: {brand: 丰田}
        用户："这辆车怎么样" → intent: detail
        用户："第一款车况怎么样" → intent: detail
        用户："对比一下第一款和第二款" → intent: compare
        用户："宝马维修贵吗" → intent: knowledge
        用户："过户需要什么手续" → intent: knowledge
        用户："你好" → intent: chitchat
        用户："谢谢" → intent: chitchat
        用户："今天天气不错" → intent: out_of_scope
        用户："帮我写个代码" → intent: out_of_scope
        """

#: 意图识别 + 槽位抽取的完整 Prompt 模板。
#: 占位符：{current_preference} {current_missing_slots} {intent_desc}
#: {few_shot_examples} {slot_desc} {user_message}
INTENT_EXTRACTION_PROMPT_TEMPLATE = """你是一个二手车购车顾问的意图识别模块。

                当前已知的用户偏好：{current_preference}
                待确认的字段：{current_missing_slots}

                意图说明：
                {intent_desc}

                {few_shot_examples}

                字段说明：
                {slot_desc}

                用户输入："{user_message}"

                请只返回如下格式的 JSON，不要其他文字：{{
                            "intent": "recommend|detail|compare|knowledge|chitchat|out_of_scope",
                            "extracted_slots": {{
                                        "budget_max": null或数字,
                                        "usage": null或字符串,
                                        ...
                                }},
                            "new_missing_slots": ["还缺的字段名"],
                            "confidence": 0-1
                        }}"""


def build_intent_extraction_prompt(
    user_message: str,
    current_preference: Dict,
    current_missing_slots: List,
) -> str:
    """构造意图识别 + 槽位抽取的完整 Prompt 字符串"""
    return INTENT_EXTRACTION_PROMPT_TEMPLATE.format(
        current_preference=json.dumps(current_preference, ensure_ascii=False),
        current_missing_slots=current_missing_slots,
        intent_desc=json.dumps(INTENT_DESCRIPTIONS, ensure_ascii=False, indent=2),
        few_shot_examples=INTENT_FEW_SHOT_EXAMPLES,
        slot_desc=json.dumps(SLOT_DESCRIPTIONS, ensure_ascii=False, indent=2),
        user_message=user_message,
    )


# ============ 槽位追问话术（不调用 LLM） ============

CLARIFY_QUESTIONS: Dict[str, str] = {
    "budget_max": "方便告诉我您的购车预算上限吗？（比如15万、20万）",
    "usage": "这辆车主要是什么用途呢？家用、通勤还是商务？",
    "car_type": "您偏好轿车、SUV 还是 MPV？",
    "brand": "有特别偏好的品牌吗？（大众、丰田、比亚迪等）",
    "fuel_type": "对能源类型有要求吗？汽油、混动还是纯电？",
    "color": "有颜色偏好吗？",
    "year_min": "对车龄有要求吗？（比如3年内）",
}

#: 未匹配到具体槽位时的追问兜底（{slot} = 字段名）
CLARIFY_FALLBACK_TEMPLATE = "还想确认一下您的{slot}偏好？"

#: 没有待追问字段时的提示
CLARIFY_COMPLETE_REPLY = "信息已经收集完整了，我立刻为您推荐！"

#: 多个追问问题之间的分隔符
CLARIFY_QUESTION_SEPARATOR = "；"

#: 粘性话术前缀（按轮次切换）
STICKY_PREFIX_EARLY = ""
STICKY_PREFIX_MID = "越来越了解您的需求了！"
STICKY_PREFIX_LATE = "马上就能为您找到最合适的车！"


# ============ 车辆详情回复模板（不调用 LLM） ============

DETAIL_REPLY_TEMPLATE = """📋 **车辆详情** (ID: {car_id})

🏷️ **车况检测**：已通过第三方检测，无重大事故/水泡/火烧
📋 **保养记录**：4S店完整保养记录，可查
💳 **金融方案**：支持首付30%，月供低至2,100元
🎁 **限时优惠**：本月购车赠送1年延保

需要我帮您 **预约看车** 或 **申请试驾** 吗？"""


# ============ 对比回复 ============

COMPARE_INSUFFICIENT_REPLY = "需要至少两款车才能对比，请先推荐更多车辆。"
COMPARE_SUCCESS_REPLY = "已为您生成对比表格，请查看下方卡片。"


# ============ 闲聊回复 ============

CHITCHAT_HELLO_REPLY = "您好！我是二手车购车顾问小智，很高兴为您服务！请问有什么可以帮您的？"
CHITCHAT_THANKS_REPLY = "不客气！如果您还有其他问题，随时告诉我。"
CHITCHAT_BYE_REPLY = "再见！祝您购车愉快！如有需要随时找我。"
CHITCHAT_DEFAULT_REPLY = "收到！如果您有购车需求，随时告诉我，我帮您找到合适的车源。"


# ============ 推荐结果文案 ============

#: 命中为空 + 有缺失槽位时的回复模板（{clarify} = 追问话术）
RECOMMEND_NO_MATCH_WITH_CLARIFY_TEMPLATE = "抱歉，根据您的条件暂时没找到完全匹配的车源。{clarify}"

#: 命中为空 + 无缺失槽位时的回复
RECOMMEND_NO_MATCH_DEFAULT_REPLY = "抱歉，根据您的条件暂时没找到完全匹配的车源。我帮您放宽条件再找找？"

#: 推荐卡片开场文案
RECOMMEND_HEADER = "🎉 为您找到以下精选车源："

#: 单卡片标题（{index}=序号，{brand}=品牌，{model}=车型）
RECOMMEND_CARD_TITLE_TEMPLATE = "**第{index}款** {brand} {model}"

#: 单卡片价格行（{price_wan}=价格 字符串，{year}=年款，{color}=颜色）
RECOMMEND_CARD_PRICE_TEMPLATE = "💰 **{price_wan}万** | 📅 {year}款 | 🎨 {color}"

#: 单卡片匹配理由行（{reason}=匹配理由）
RECOMMEND_CARD_REASON_TEMPLATE = "🏷️ 匹配理由：{reason}"

#: 颜色字段缺失时的占位
RECOMMEND_CARD_COLOR_FALLBACK = "多色可选"

#: 匹配理由缺失时的占位
RECOMMEND_CARD_REASON_FALLBACK = "综合推荐"

#: 卡片分隔线
RECOMMEND_CARD_DIVIDER = "─" * 30

#: CTA（行动引导）模板
RECOMMEND_CTA_LINES: List[str] = [
    "💡 **下一步您可以：**",
    '• 回复 **"看第1款详情"** 了解具体车况',
    '• 回复 **"换一批"** 查看更多车源',
    '• 回复 **"对比第1款和第2款"** 生成对比表',
    '• 回复 **"预约试驾"** 锁定线下看车',
]


# ============ Router 层兜底 ============

#: smart_chat_routers 在 LangGraph 没有产生 AIMessage 时的兜底
ROUTER_NO_AI_REPLY = "抱歉，我没听懂"
