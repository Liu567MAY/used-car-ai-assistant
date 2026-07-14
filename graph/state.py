from typing import Any, TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages

class CarPreference(TypedDict):
    budget_min: Optional[int]       # 预算下限
    budget_max: Optional[int]       # 预算上限
    brand: Optional[str]            # 品牌偏好
    car_type: Optional[str]         # 轿车/SUV/MPV等
    fuel_type: Optional[str]        # 燃油/混动/纯电
    usage: Optional[str]             # 用途：家用/通勤/商务
    color: Optional[str]           # 颜色偏好
    year_min: Optional[int]        # 车龄要求

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史
    original_query: str                      # 用户原始问题
    resolved_query: str                      # 指代消解后的问题
    intent: str                              # 当前路由意图
    confidence: float                        # 路由置信度
    slots: dict[str, Any]                    # 当前轮路由槽位
    is_complex: bool                         # 是否进入复杂推理
    preference: CarPreference                # 提取的用户偏好
    missing_slots: List[str]                 # 待澄清的字段
    recommendations: List[dict]              # 推荐结果
    recommendation_ids: List[str]            # 上一轮推荐车源ID
    selected_car_ids: List[str]              # 用户已选择车源ID
    last_compare_ids: List[str]               # 上一次对比车源ID
    slot_memory: dict[str, Any]               # 跨轮槽位记忆
    last_intent: str                          # 上一轮路由意图
    last_rag_answer: str                      # 上一轮RAG答案
    stage: str                               # 当前阶段：greeting/needs/recommend/confirm
    is_first_turn: bool                      # 是否首轮
    session_id: str                          # 会话ID
    current_car_id: Optional[str]            # 当前讨论的车辆ID
    turn_count: int                          # 轮次计数
    router_output: dict[str, Any]             # v1.2 分层路由结果
    clarify_question: str                     # 澄清问题
    clarify_options: List[str]                # 澄清选项
