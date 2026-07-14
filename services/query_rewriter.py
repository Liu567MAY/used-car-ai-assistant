import json
import logging
import os
import re
from typing import Any

import config.rag_conf as config
from prompts.query_rewrite import (
    CONTEXTUAL_REWRITE_PROMPT,
    HYDE_DECISION_PROMPT,
    HYDE_GENERATE_PROMPT,
)

logger = logging.getLogger(__name__)


REFERENCE_WORDS = {"它", "这辆", "那辆", "这款车", "那款车", "这个", "那个", "其", "该车", "此车"}
BRAND_WORDS = {
    "宝马", "奔驰", "奥迪", "大众", "丰田", "本田", "日产", "比亚迪",
    "特斯拉", "别克", "福特", "吉利", "长安", "理想", "蔚来", "小鹏",
}
TECHNICAL_TERMS = {"烧机油", "变速箱", "发动机", "过户", "年检", "质保", "保养", "油耗"}


def has_reference(query: str) -> bool:
    return any(word in query for word in query and REFERENCE_WORDS)


def rule_based_hyde_decision(query: str) -> str:
    if any(word in query for word in ["咋办", "咋整", "怎么回事", "什么情况"]):
        return "need"
    if any(word in query for word in ["什么", "为什么", "怎么", "如何", "咋", "为啥"]):
        return "need"
    if any(word in query for word in ["原因", "解决", "处理", "维修", "保养", "检查"]):
        return "need"
    if re.search(r"\d{4}款", query) and any(brand in query for brand in BRAND_WORDS):
        return "skip"
    if re.search(r"\d+(\.\d+)?\s*[TL]|\d+\s*(马力|匹|扭矩|kW)", query, flags=re.I):
        return "skip"
    if len(query) <= 6 and any(term in query for term in TECHNICAL_TERMS):
        return "skip"
    return "uncertain"


SYNONYM_MAP = {
    "质保": ["保修", "售后保障", "质量保证"],
    "保修": ["质保", "售后保障"],
    "过户": ["转移登记", "车辆过户"],
    "油耗": ["燃油经济性", "百公里油耗", "油费"],
    "首付": ["首付款", "首付比例"],
    "月供": ["月还款", "分期还款"],
    "车况": ["车辆状况", "车况检测"],
    "退车": ["退款", "退订", "退货"],
    "维修": ["修理", "检修", "保养"],
    "保养": ["养护", "维护", "维修"],
    "延保": ["延长保修", "延长质保"],
    "优惠": ["折扣", "促销", "降价", "直降"],
    "分期": ["贷款", "按揭", "分期付款"],
    "发动机": ["引擎", "动力总成"],
    "变速箱": ["变速器", "传动系统"],
    "电池": ["动力电池", "蓄电池"],
    "三电": ["电池", "电机", "电控"],
    "新能源": ["电动车", "纯电", "混动"],
    "召回": ["车辆召回", "缺陷召回"],
    "事故": ["碰撞", "事故车", "泡水车"],
    "年检": ["年审", "车辆检验"],
    "保险": ["车险", "交强险", "商业险"],
}

EXPAND_TEMPLATES = {
    "咋办": "解决方案 处理方法",
    "咋整": "解决方案 处理方法",
    "怎么办": "解决方案 处理方法",
    "怎么回事": "原因分析 故障原因",
    "什么情况": "原因分析 现状描述",
    "能买吗": "购买建议 性价比分析",
    "靠谱不": "质量评估 可靠性分析",
    "省油": "油耗对比 燃油经济性",
    "能赔吗": "理赔条件 理赔流程",
    "多少钱": "价格 费用",
}


def rule_based_expand(query: str) -> dict:
    import jieba
    tokens = list(jieba.cut(query))
    keyword_parts = []
    vector_parts = []
    expanded_tokens = set()
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        keyword_parts.append(token)
        vector_parts.append(token)
        for key, synonyms in SYNONYM_MAP.items():
            if key in token or token in key:
                if key not in expanded_tokens:
                    keyword_parts.extend(synonyms[:2])
                    vector_parts.extend(synonyms[:1])
                    expanded_tokens.add(key)
                break
    for pattern, expansion in EXPAND_TEMPLATES.items():
        if pattern in query:
            vector_parts.append(expansion)
            break
    def dedup(parts):
        seen = set()
        result = []
        for p in parts:
            p = p.strip()
            if p and p not in seen:
                seen.add(p)
                result.append(p)
        return result
    keyword_query = " ".join(dedup(keyword_parts))
    vector_query = " ".join(dedup(vector_parts))
    return {
        "keyword_query": keyword_query if keyword_query else query,
        "vector_query": vector_query if vector_query else query,
    }


class QueryRewriter:
    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def rewrite(self, query: str, chat_history: list | None = None) -> dict:
        query = (query or "").strip()
        result = {
            "original_query": query,
            "contextual_query": query,
            "contextual_changed": False,
            "hyde_query": None,
            "hyde_applied": False,
            "hyde_reason": "",
            "search_query": query,
            "keyword_query": query,
            "vector_query": query,
        }
        if chat_history and has_reference(query):
            rewritten, changed = self._contextual_rewrite(query, chat_history)
            if changed:
                result["contextual_query"] = rewritten
                result["contextual_changed"] = True
                result["keyword_query"] = rewritten
        contextual_query = result["contextual_query"]
        result["search_query"] = contextual_query
        expanded = rule_based_expand(contextual_query)
        result["keyword_query"] = expanded["keyword_query"]
        result["vector_query"] = expanded["vector_query"]
        result["search_query"] = expanded["vector_query"]
        if not getattr(config, "hyde_enabled", True):
            result["hyde_reason"] = "HyDE 已关闭"
            return result
        decision = rule_based_hyde_decision(contextual_query)
        if decision == "skip":
            result["hyde_reason"] = "规则判断：精确查询，跳过 HyDE"
            return result
        if decision == "uncertain":
            try:
                llm_decision = self._llm_hyde_decision(contextual_query)
                result["hyde_reason"] = f"LLM判断：{llm_decision['reason']}"
                if not llm_decision["need_hyde"]:
                    return result
            except Exception as exc:
                logger.warning("[HyDE decision] failed, fallback to rule expansion: %s", exc)
                result["hyde_reason"] = "LLM判断失败，使用规则扩展结果"
                return result
        else:
            result["hyde_reason"] = "规则判断：需要 HyDE"
        try:
            hyde_answer = self._generate_hyde(contextual_query)
            if hyde_answer:
                result["hyde_query"] = hyde_answer
                result["hyde_applied"] = True
                result["vector_query"] = f"{expanded['vector_query']} {hyde_answer}"
        except Exception as exc:
            logger.warning("[HyDE] generation failed, fallback to rule expansion: %s", exc)
            result["hyde_reason"] = f"{result['hyde_reason']}；HyDE 生成失败，使用规则扩展结果"
        return result

    def _contextual_rewrite(self, query: str, chat_history: list) -> tuple:
        try:
            history_text = "\n".join(self._format_history(chat_history[-6:]))
            prompt = CONTEXTUAL_REWRITE_PROMPT.format(chat_history=history_text, query=query)
            rewritten = self._invoke_text(prompt)
        except Exception as exc:
            logger.warning("[contextual_rewrite] failed, fallback: %s", exc)
            return query, False
        rewritten = (rewritten or "").strip()
        return (rewritten or query), bool(rewritten and rewritten != query)

    def _llm_hyde_decision(self, query: str) -> dict:
        try:
            raw = self._invoke_text(HYDE_DECISION_PROMPT.format(query=query))
            payload = json.loads(_extract_json(raw))
            return {
                "need_hyde": bool(payload.get("need_hyde")),
                "reason": payload.get("reason") or "无",
            }
        except Exception as exc:
            logger.warning("[HyDE decision] failed, fallback to no HyDE: %s", exc)
            return {"need_hyde": False, "reason": "LLM 判断失败，降级跳过 HyDE"}

    def _generate_hyde(self, query: str) -> str:
        return self._invoke_text(HYDE_GENERATE_PROMPT.format(query=query)).strip()

    def _invoke_text(self, prompt: str) -> str:
        llm = self._get_llm()
        response = llm.invoke(prompt)
        return getattr(response, "content", str(response))

    def _get_llm(self):
        if self.llm is None:
            from langchain_deepseek import ChatDeepSeek
            self.llm = ChatDeepSeek(
                model=config.chat_model_name,
                api_key=os.getenv("DEEPSEEK_API_KEY"),
            )
        return self.llm

    @staticmethod
    def _format_history(messages: list) -> list:
        formatted = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role") or msg.get("type") or "user"
                content = msg.get("content") or ""
            else:
                role = getattr(msg, "type", getattr(msg, "role", "user"))
                content = getattr(msg, "content", "")
            role_text = "用户" if role in ("user", "human") else "助手"
            if content:
                formatted.append(f"{role_text}：{content}")
        return formatted


def _extract_json(text: str) -> str:
    text = (text or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        return text[start : end + 1]
    return text