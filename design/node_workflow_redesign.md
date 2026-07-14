# 节点和工作流重新设计文档

## 1. 当前问题分析

### 1.1 意图和节点不匹配
- **问题**：有 `chitchat` 意图但没有对应节点
- **位置**：`chat_engine.py:87-93` 定义意图，`nodes.py:165-173` 定义节点
- **影响**：`chitchat` 意图被映射到 `clarify` 节点，逻辑混乱

### 1.2 节点功能重叠
- **问题**：`followup` 节点处理多种场景（详情/对比/预约/RAG后追问）
- **位置**：`nodes.py:97-118` 和 `chat_engine.py:219-239`
- **影响**：逻辑复杂，难以维护

### 1.3 循环边问题
- **问题**：`clarify → extract` 和 `out_of_scope → extract` 形成循环
- **位置**：`__init__.py:70,74`
- **影响**：RAG 链路重复执行多次

### 1.4 状态管理问题
- **问题**：`_dialogue_state` 隐式状态，`is_first_turn` 逻辑混乱
- **位置**：`state.py:14-21` 和 `nodes.py:33`
- **影响**：状态丢失风险，类型不安全

---

## 2. 设计目标

1. ✅ 意图和节点一一对应
2. ✅ 没有循环边
3. ✅ 每次用户提问独立处理
4. ✅ 逻辑清晰，易于维护

---

## 3. 新设计方案

### 3.1 意图分类（重新定义）

| 意图 | 说明 | 对应节点 | 触发条件 |
|------|------|----------|----------|
| `greeting` | 首次问候 | `greeting` | 首轮对话 |
| `recommend` | 用户描述购车需求 | `recommend` | 预算/品牌/车型/用途等 |
| `detail` | 用户想看某款车的详细信息 | `detail` | "怎么样/详情/车况" |
| `compare` | 用户想对比多款车 | `compare` | "对比/比较" |
| `knowledge` | 用户问二手车相关知识 | `rag` | "流程/费用/注意事项/政策" |
| `chitchat` | 闲聊/寒暄 | `chitchat` | "你好/谢谢/今天天气" |
| `out_of_scope` | 与二手车无关的话题 | `out_of_scope` | 与业务无关的内容 |

### 3.2 节点设计（重新定义）

| 节点 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `greeting` | 首次接待 | `is_first_turn=True` | 问候语 + 初始化状态 |
| `extract` | 意图识别 + 槽位填充 | 用户消息 | 意图 + 更新后的偏好 |
| `recommend` | 生成推荐 | 偏好信息 | 推荐结果 |
| `detail` | 车辆详情 | 车辆ID | 详情信息 |
| `compare` | 车辆对比 | 车辆列表 | 对比表格 |
| `rag` | 知识问答 | 用户问题 | 知识回答 |
| `chitchat` | 闲聊回应 | 用户消息 | 寒暄回复 |
| `out_of_scope` | 超出范围提醒 | 用户消息 | 引导回正题 |

### 3.3 工作流设计（重新设计）

```
START
  ↓
[is_first_turn?] ──True──→ greeting ──→ extract
  ↓False
extract ──→ [intent路由]
              ↓
    ┌─────────┼─────────┬─────────┬─────────┬─────────┐
    ↓         ↓         ↓         ↓         ↓         ↓
recommend   detail    compare    rag    chitchat  out_of_scope
    ↓         ↓         ↓         ↓         ↓         ↓
   END       END       END       END       END       END
```

**关键改进**：
1. ✅ 消除循环边：每个节点直接结束
2. ✅ `extract` 只负责意图识别，不处理业务逻辑
3. ✅ 新增 `chitchat` 节点处理闲聊
4. ✅ 拆分 `followup` 为 `detail` 和 `compare`

### 3.4 状态管理（统一设计）

**移除 `_dialogue_state`，统一使用 `AgentState`**：

```python
class CarPreference(TypedDict):
    budget_min: Optional[int]
    budget_max: Optional[int]
    brand: Optional[str]
    car_type: Optional[str]
    fuel_type: Optional[str]
    usage: Optional[str]
    color: Optional[str]
    year_min: Optional[int]

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史
    preference: CarPreference                # 用户偏好
    missing_slots: List[str]                 # 待澄清的字段
    recommendations: List[dict]              # 推荐结果
    stage: str                               # 当前阶段
    is_first_turn: bool                      # 是否首轮
    session_id: str                          # 会话ID
    current_car_id: Optional[str]            # 当前讨论的车辆ID
    turn_count: int                          # 轮次计数
```

**改进点**：
1. ✅ 移除 `_dialogue_state` 隐式状态
2. ✅ 将 `current_car_id` 和 `turn_count` 纳入 `AgentState`
3. ✅ 类型安全，易于维护

### 3.5 决策逻辑（简化设计）

**`decide_next_action` 简化为直接映射**：

```python
def decide_next_action(intent: str, state: AgentState) -> str:
    """根据意图直接返回对应节点名"""
    intent_to_node = {
        "recommend": "recommend",
        "detail": "detail",
        "compare": "compare",
        "knowledge": "rag",
        "chitchat": "chitchat",
        "out_of_scope": "out_of_scope"
    }
    return intent_to_node.get(intent, "recommend")  # 默认推荐
```

**改进点**：
1. ✅ 逻辑清晰，易于理解
2. ✅ 易于扩展新意图
3. ✅ 避免复杂的条件判断

---

## 4. 实现计划

### 4.1 修改文件列表

1. **`graph/state.py`**：统一状态定义
2. **`graph/nodes.py`**：重新定义节点
3. **`graph/__init__.py`**：重新设计工作流
4. **`engine/chat_engine.py`**：简化决策逻辑

### 4.2 修改步骤

1. **第一步**：更新 `state.py`，统一状态定义
2. **第二步**：更新 `nodes.py`，重新定义节点
3. **第三步**：更新 `__init__.py`，重新设计工作流
4. **第四步**：更新 `chat_engine.py`，简化决策逻辑
5. **第五步**：测试验证

---

## 5. 预期效果

1. ✅ 意图和节点一一对应，逻辑清晰
2. ✅ 没有循环边，避免重复执行
3. ✅ 状态统一管理，避免丢失
4. ✅ 易于维护和扩展
