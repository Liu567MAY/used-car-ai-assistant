"""L1 embedding KNN router tests without external services."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from services.router_l1 import L1Result, RouterL1Service
from services.router_pipeline import _is_l1_excluded, route_intent
from services.router_schema import validate


SAMPLES_PATH = Path(__file__).resolve().parents[1] / "data" / "l1_train_samples.json"


class FakeEmbedding:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def embed_query(self, query):
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding unavailable")
        return [1.0, 0.0]

    def embed_documents(self, texts):
        if self.fail:
            raise RuntimeError("embedding unavailable")
        return [[1.0, 0.0] for _ in texts]


class FakeCollection:
    def __init__(self, response):
        self.response = response
        self.query_calls = 0

    def count(self):
        return 1

    def query(self, **kwargs):
        self.query_calls += 1
        return self.response


class FakeVectorStore:
    def __init__(self, collection):
        self._collection = collection


class FakeChromaClient:
    def __init__(self, collection):
        self.collection = collection
        self.requested_name = ""

    def get_or_create_collection(self, name, metadata):
        self.requested_name = name
        return self.collection


class FakeExistingChroma:
    def __init__(self, client):
        self._client = client


class FakeL1Service:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def route(self, query):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        return json.dumps(self.payload, ensure_ascii=False)


def _response(intent="recommend", distance=0.2, query="通勤", slots=None):
    return {
        "documents": [[query]],
        "metadatas": [[{
            "intent": intent,
            "slots": json.dumps(slots or {}, ensure_ascii=False),
            "source": "test",
        }]],
        "distances": [[distance]],
    }


def _service(response, embedding=None, threshold=0.65):
    collection = FakeCollection(response)
    store = FakeVectorStore(collection)
    with patch("services.router_l1.Chroma", return_value=store):
        service = RouterL1Service(
            embedding_model=embedding or FakeEmbedding(),
            index_collection="test_l1",
            threshold=threshold,
        )
    return service, collection


class RouterL1Tests(unittest.TestCase):
    def test_l1_reuses_injected_chroma_store(self):
        # graph 注入已有 Chroma 时不得再创建包装器,只创建独立 collection。
        collection = FakeCollection(_response())
        client = FakeChromaClient(collection)
        existing_store = FakeExistingChroma(client)

        with patch("services.router_l1.Chroma") as chroma_class:
            service = RouterL1Service(
                embedding_model=FakeEmbedding(),
                index_collection="intent_router_l1",
                chroma_store=existing_store,
            )

        chroma_class.assert_not_called()
        self.assertIs(service.collection, collection)
        self.assertEqual(client.requested_name, "intent_router_l1")

    def test_l1_hits_on_spoken_usage_variants(self):
        # 口语化通勤表达应命中 recommend 并带回训练样本槽位。
        service, _ = _service(
            _response(query="通勤为主", slots={"usage": "通勤"})
        )

        result = service.route("上下通勤吧")

        self.assertIsNotNone(result)
        self.assertEqual(result.intent, "recommend")
        self.assertEqual(result.slots, {"usage": "通勤"})
        self.assertEqual(result.matched_query, "通勤为主")

    def test_l1_misses_low_similarity(self):
        # 低于阈值的领域外表达必须返回 None。
        service, _ = _service(_response(distance=0.7, query="通勤"))

        self.assertIsNone(service.route("今天天气不错"))

    def test_l1_embedding_failure_returns_none(self):
        # Embedding API 异常必须在 L1 内部降级为 None。
        service, collection = _service(
            _response(),
            embedding=FakeEmbedding(fail=True),
        )

        self.assertIsNone(service.route("上下通勤吧"))
        self.assertEqual(collection.query_calls, 0)

    def test_l1_threshold_boundary(self):
        # 相似度恰好 0.65 命中,0.64 不命中。
        hit, _ = _service(_response(distance=0.35))
        miss, _ = _service(_response(distance=0.36))

        self.assertIsNotNone(hit.route("上下通勤吧"))
        self.assertIsNone(miss.route("上下通勤吧"))

    def test_pipeline_l1_hit_skips_l2(self):
        # L0 未命中后,L1 命中应合并上下文并直接返回,不调用 L2。
        l1 = FakeL1Service(
            L1Result("recommend", 0.88, {"usage": "通勤"}, "通勤为主")
        )
        llm = FakeLLM({
            "intent": "knowledge",
            "confidence": 0.9,
            "slots": {},
            "missing_slots": [],
        })

        output = route_intent(
            "上下通勤吧",
            llm_client=llm,
            current_slots={"budget_max": 160000, "car_type": "SUV"},
            l1_service=l1,
        )

        self.assertEqual(l1.calls, 1)
        self.assertEqual(llm.calls, 0)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.route_layer, "L1")
        self.assertEqual(output.next_node, "recommend")
        self.assertEqual(output.slots["usage"], "通勤")
        self.assertEqual(output.candidate_intents[0]["matched_query"], "通勤为主")
        validate(output)

    def test_l1_failure_falls_back_to_l2(self):
        # L1 异常不外抛,由 pipeline 继续执行 L2。
        l1 = FakeL1Service(error=RuntimeError("chroma unavailable"))
        llm = FakeLLM({
            "intent": "knowledge",
            "confidence": 0.9,
            "slots": {},
            "missing_slots": [],
        })

        output = route_intent(
            "二手车这方面有啥门道",
            llm_client=llm,
            l1_service=l1,
        )

        self.assertEqual(l1.calls, 1)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.route_layer, "L2")
        validate(output)

    def test_l1_excludes_chitchat_and_out_of_scope(self):
        # 纯寒暄和明确领域外问题不得进入 embedding 层。
        self.assertTrue(_is_l1_excluded("你好"))
        self.assertTrue(_is_l1_excluded("今天天气不错"))

    def test_l1_excludes_multi_intent(self):
        # 明确多意图请求交给 L2,不由单标签 KNN 吞掉。
        self.assertTrue(_is_l1_excluded("15万SUV,过户麻烦吗"))

    def test_pipeline_priority_l0_beats_l1(self):
        # L0 推荐续接命中时,L1 不应被调用。
        l1 = FakeL1Service(
            L1Result("recommend", 0.9, {"usage": "家用"}, "家用为主")
        )

        output = route_intent(
            "家用",
            current_slots={
                "budget_max": 160000,
                "car_type": "SUV",
                "last_intent": "recommend",
                "missing_slots": ["usage"],
            },
            l1_service=l1,
        )

        self.assertEqual(l1.calls, 0)
        self.assertEqual(output.route_layer, "L0")
        self.assertEqual(output.next_node, "recommend")
        validate(output)

    def test_training_samples_cover_core_intents(self):
        # 训练集不少于 50 条并覆盖四个核心 intent。
        samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))

        self.assertGreaterEqual(len(samples), 50)
        self.assertEqual(
            {sample["intent"] for sample in samples},
            {"recommend", "knowledge", "detail", "compare"},
        )
        queries = {sample["query"] for sample in samples}
        for query in ("上下通勤吧", "平时上下班", "上班代步", "通勤为主", "家用为主"):
            self.assertIn(query, queries)


if __name__ == "__main__":
    unittest.main()
