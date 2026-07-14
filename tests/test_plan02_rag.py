import unittest

from langchain_core.documents import Document


class Plan02ChunkBuilderTests(unittest.TestCase):
    def test_structural_chunk_keeps_heading_page_and_images(self):
        from services.chunk_builder import structural_chunk

        blocks = [
            {"type": "heading", "text": "Engine", "page": 1, "level": 1, "images": []},
            {"type": "heading", "text": "Oil burning", "page": 2, "level": 2, "images": []},
            {
                "type": "paragraph",
                "text": "Piston rings and valve seals should be checked.",
                "page": 2,
                "level": 0,
                "images": [{"path": "./uploaded_images/doc/page2_img0.png", "caption": ""}],
            },
            {"type": "table", "text": "Item | Standard\nOil | Normal", "page": 2, "level": 0, "images": []},
        ]

        chunks = structural_chunk(blocks, max_chunk_size=200, small_chunk_size=40)

        self.assertEqual(chunks[0]["chunk_type"], "big")
        self.assertEqual(chunks[0]["heading_path"], ["Engine", "Oil burning"])
        self.assertEqual(chunks[0]["page"], 2)
        self.assertTrue(chunks[0]["images"])
        self.assertIn("Engine > Oil burning", chunks[0]["content"])
        self.assertTrue(any(chunk["chunk_type"] == "small" for chunk in chunks))
        small = next(chunk for chunk in chunks if chunk["chunk_type"] == "small")
        self.assertEqual(small["parent_idx"], 0)


class Plan02QueryRewriteTests(unittest.TestCase):
    def test_rule_based_hyde_decision_skips_exact_model_query(self):
        from services.query_rewriter import rule_based_hyde_decision

        self.assertEqual(rule_based_hyde_decision("2023款宝马325Li"), "skip")

    def test_rule_based_hyde_decision_needs_for_colloquial_repair_query(self):
        from services.query_rewriter import rule_based_hyde_decision

        self.assertEqual(rule_based_hyde_decision("烧机油咋办"), "need")

    def test_rewrite_falls_back_when_hyde_generation_fails(self):
        from services.query_rewriter import QueryRewriter

        class FailingLLM:
            def invoke(self, prompt):
                raise RuntimeError("llm unavailable")

        rewriter = QueryRewriter(llm=FailingLLM())
        result = rewriter.rewrite("烧机油咋办")

        self.assertFalse(result["hyde_applied"])
        # HyDE 生成失败时回退到规则扩展结果,检索串被扩展(优于裸 query),不是原样返回。
        self.assertNotEqual(result["search_query"], "烧机油咋办")
        self.assertIn("烧", result["search_query"])
        self.assertIn("失败", result["hyde_reason"])


class Plan02VectorStoreTests(unittest.TestCase):
    def test_hybrid_retrieve_uses_vector_query_only_for_vector_search(self):
        from services.vector_stores import VectorStoreService

        service = object.__new__(VectorStoreService)
        service.k = 60
        calls = []

        def vector_search(query, k):
            calls.append(("vector", query, k))
            return [
                {
                    "doc_id": "doc1",
                    "chunk_id": "doc1_small_0",
                    "content": "vector content",
                    "source": "a.txt",
                    "score": 0.1,
                    "rank": 1,
                    "chunk_type": "small",
                    "parent_id": "",
                }
            ]

        def keyword_search(query, k):
            calls.append(("keyword", query, k))
            return []

        service._vector_search = vector_search
        service._keyword_search = keyword_search
        service._expand_to_parent_chunks = lambda results: results

        docs = service.hybrid_retrieve("original query", vector_query="hyde query")

        self.assertEqual(calls[0][0:2], ("vector", "hyde query"))
        self.assertEqual(calls[1][0:2], ("keyword", "original query"))
        self.assertIsInstance(docs[0], Document)


if __name__ == "__main__":
    unittest.main()
