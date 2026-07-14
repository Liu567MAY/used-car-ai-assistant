"""
集中管理项目中所有写死的提示词 / 文案 / LLM 模板。

按模块拆分：

- ``prompts.rag``        : RAG 服务相关的 LLM 提示词与回复文案
- ``prompts.chat``       : 会话引擎（意图识别、追问、推荐回复、闲聊等）
- ``prompts.recommend``  : 推荐引擎的匹配理由与卡片文案
- ``prompts.graph_nodes``: LangGraph 节点层的兜底回复

修改这些文件即可统一调整全项目的话术，无需改动业务代码。
"""
