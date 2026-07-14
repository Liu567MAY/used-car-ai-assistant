"""
推荐引擎的文案与模板。

涉及的源码：
- engine/recommend_engine.py
"""

# ============ 匹配理由 ============

#: 品牌命中模板（{brand} = 品牌名）
MATCH_REASON_BRAND_TEMPLATE = "符合您偏好的{brand}品牌"

#: 价格低于预算 80% 时附加的理由
MATCH_REASON_PRICE_BELOW_BUDGET = "价格低于预算，性价比突出"

#: 里程低于 3 万公里时附加的理由
MATCH_REASON_LOW_MILEAGE = "低里程准新车"

#: 没有任何具体理由时的兜底
MATCH_REASON_DEFAULT = "综合条件匹配"

#: 多个匹配理由之间的连接符
MATCH_REASON_SEPARATOR = "；"


# ============ 卡片文案 ============

#: 推荐卡片模板，参数：
#: brand / model / year / price_wan / fuel_type / color / mileage_wan / tags / match_reason / divider
CARD_TEMPLATE = """
🚗 **{brand} {model}** | {year}款
💰 **{price_wan}万** | 🔋 {fuel_type} | 🎨 {color}
📏 里程：{mileage_wan}万公里 | 🏷️ {tags}
✨ {match_reason}
{divider}
"""

#: 卡片底部分隔线
CARD_DIVIDER = "─" * 40

#: 多个 tag 之间的连接符
CARD_TAGS_SEPARATOR = " "
