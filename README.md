# 二手车AI助手

> 基于 LangGraph + FastAPI 的二手车 RAG 与多轮对话智能体

## 项目简介

这是一个面向二手车选购场景的 AI 智能体，实现了完整的 **5 层意图路由** + **L4 ReAct Agent** 框架。用户可以与系统进行多轮对话，从推荐、详情查询、知识问答到工具调用，全部由 LLM Agent 自动决策执行。

**核心特性**：
- 5 层分层意图路由（L0 规则 / L1 Embedding KNN / L2 LLM 分类 / L3 澄清 / L4 ReAct Agent）
- 多轮槽位续接（推荐前自动收齐 3 个阻塞槽位：预算 / 用途 / 车型）
- L4 ReAct Agent 真 LLM 循环（不依赖 LangChain Agent 抽象），含 5 步熔断 + 4000 token 预算 + schema 校验 + 审计日志
- 5 个 tool_call 工具（预约看车 / 对比车源 / 查库存 / 下单 / 退款）
- multi_intent planner-executor 串行执行
- L2 失败时保留跨轮已识别意图（不抹掉用户已填预算）
- LangGraph thread_id checkpoint 跨会话状态管理
- 182 单元 / 集成测试全绿

**实测数据**：
- L0 + L1 双层协同真实命中率：A 类口语变体 10/10 = 100%
- L0 + L1 真实不命中率：C 类领域外 4/4 = 100%（不误判）

## 架构总览

```
用户输入 → HTTP 入口 → route_intent → 业务节点 → 回复用户
                          ↓
                  L0 (离线规则) → 命中 return
                          ↓ 未命中
                  L1 (Embedding KNN) → 命中 return
                          ↓ 未命中
                  L2 (DeepSeek LLM) → 分类输出
                          ↓ 不确定
                  L3 (澄清) → 问清楚
                          ↓ 失败兜底
                  L2 失败 → recommend 续接上下文时回退 L0 跨轮合并
```

详细架构见 `plan/第一次框架设计_v1.2.md`，L4 ReAct 实现见 `plan/ReActPlan.md`。

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填入你的 API Key：

```bash
DEEPSEEK_API_KEY=your_deepseek_key
DASHSCOPE_API_KEY=your_dashscope_key
PG_PASSWORD=your_postgres_password
```

### 3. 启动服务

```bash
python main.py
```

服务启动后访问 `http://localhost:8000/docs` 查看 API 文档。

### 4. 运行测试

```bash
python -m unittest discover -s tests -p "test_*.py"
```

**当前基线：182 tests OK**

## 项目结构

```
├── main.py                    # FastAPI 入口
├── plan/                      # 架构设计文档
│   ├── 第一次框架设计_v1.2.md
│   └── ReActPlan.md
├── design/                    # 单一事实源
│   └── intent_spec.yaml       # 9 intent 枚举 + 5 tool 规格
├── services/                  # 核心服务层
│   ├── router_l0.py          # L0 离线规则路由
│   ├── router_l1.py          # L1 Embedding KNN 语义匹配
│   ├── router_l2.py          # L2 LLM 意图分类
│   ├── router_clarify.py     # L3 澄清层
│   ├── router_pipeline.py    # 5 层 pipeline 串联
│   ├── router_schema.py      # RouterOutput 16 字段契约
│   ├── react_engine.py       # L4 ReAct 引擎本体
│   ├── tools.py              # 5 个 tool_call 工具 stub
│   ├── multi_intent_planner.py
│   ├── rag_service.py        # RAG chain 装配
│   ├── vector_stores.py      # Chroma + PG 混合检索
│   ├── rerank.py             # DashScope gte-rerank
│   └── query_rewriter.py     # HyDE 重写
├── graph/                     # LangGraph 编排
│   ├── __init__.py
│   ├── state.py
│   └── nodes.py
├── engine/                    # 业务执行引擎
│   ├── chat_engine.py
│   ├── recommend_engine.py
│   └── rag_engine.py
├── routers/                   # HTTP 路由
│   ├── smart_chat_routers.py
│   └── rag_routers.py
├── prompts/                   # 提示词模板
├── data/                      # 训练样本 / 评测集
│   ├── l1_train_samples.json
│   └── intent_eval.csv
├── tests/                     # 单元 + 集成测试
├── output/                    # 构建产物 (git ignored)
├── logs/                      # 运行日志 (git ignored)
└── 我的checkpoint/             # v1 反思与复盘
    ├── v1反思checkpoint.md
    └── v1_复盘.md
```

## 核心设计决策

### 为什么分 5 层而不是直接 LLM 一把梭？
- **L0 离线规则**：< 1ms 处理 60% 流量，不依赖网络，可控性最高
- **L1 Embedding KNN**：语义匹配层，命中率 100%，填补 L0 keyword 字典兜不住的口语变体
- **L2 LLM**：处理 L0/L1 都没命中的长尾 query
- **L3 澄清**：规范化所有缺槽位 / 不确定 / 失败的输出
- **L4 ReAct Agent**：处理 multi_intent 拆解和 tool_call 多步执行

### 为什么 L4 ReAct 与 multi_intent 分流？
- multi_intent → **planner-executor** 模式（L2 拆解 sub_intent 列表 → 依次执行）
- tool_call → **agent ReAct** 模式（LLM 现场决定下一步工具）
- 两种推理范式职责清晰，不混用

### 为什么 L2 失败时保留跨轮意图？
- 网络抖动是外部不可控因素，不应惩罚用户的输入
- 当 current_slots 是 recommend 续接上下文时，失败兜底回退 L0 跨轮合并，**保留已收集的 budget_max**
- 实现见 `services/router_l2.py:_l2_fallback_for_continuation`

## 测试

```bash
# 全量
python -m unittest discover -s tests -p "test_*.py"

# 单独跑某个模块
python -m unittest tests.test_router_l0
python -m unittest tests.test_router_l1
python -m unittest tests.test_react
python -m unittest tests.test_graph_router_integration
```

**当前测试矩阵**：
- 单元测试：router_l0 / l1 / l2 / schema / pipeline / clarify / react / tool_call / multi_intent_planner
- 集成测试：graph_router_integration / smart_chat_state
- RAG 链路：plan02 / vector_fallback / file_parser_images

## 安全与配置说明

⚠️ **本项目为开发 / 演示版本**，生产部署前请注意：

1. **CORS**：`main.py` 当前 `allow_origins=["*"]`，生产请改为白名单
2. **鉴权 / 限流**：`/api/smartchat/ask` 暂无任何鉴权，生产请加 API Key 校验和频率限制
3. **数据库密码**：`config/rag_conf.py` 的 `pg_password` 默认占位，请通过环境变量覆盖
4. **API Key**：所有 LLM Key 通过环境变量读取（`DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY`），**绝不可硬编码**

## License

MIT
