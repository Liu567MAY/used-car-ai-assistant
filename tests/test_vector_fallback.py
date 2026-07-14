import unittest

from langchain_core.documents import Document


class VectorFallbackTests(unittest.TestCase):
    def test_hybrid_retrieve_uses_keyword_results_when_vector_search_fails(self):
        from services.vector_stores import VectorStoreService

        service = object.__new__(VectorStoreService)
        service.k = 60

        def vector_search(query, k):
            raise RuntimeError("embedding api unavailable")

        def keyword_search(query, k):
            return [
                {
                    "doc_id": "doc1",
                    "chunk_id": "doc1_big_0",
                    "content": "新能源二手车要重点检查电池 SOH 和三电质保。",
                    "source": "new-energy.pdf",
                    "score": 1.0,
                    "rank": 1,
                    "chunk_type": "big",
                    "parent_id": "",
                    "category": "maintenance",
                    "images": [],
                    "heading_path": "新能源检测",
                    "page": 1,
                }
            ]

        service._vector_search = vector_search
        service._keyword_search = keyword_search
        service._expand_to_parent_chunks = lambda results: results

        docs = service.hybrid_retrieve("新能源二手车看什么")

        self.assertEqual(len(docs), 1)
        self.assertIsInstance(docs[0], Document)
        self.assertIn("电池 SOH", docs[0].page_content)
        self.assertEqual(docs[0].metadata["source"], "new-energy.pdf")

    def test_keyword_fallback_orders_by_match_score(self):
        from services.vector_stores import VectorStoreService

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, sql, params):
                self.sql = sql
                self.params = params

            def fetchall(self):
                return []

        class FakeConn:
            def __init__(self):
                self.cursor_obj = FakeCursor()

            def cursor(self):
                return self.cursor_obj

        service = object.__new__(VectorStoreService)
        service.pg_conn = FakeConn()

        service._keyword_search_fallback("新能源二手车最应该看什么", 10)

        cursor = service.pg_conn.cursor_obj
        self.assertIn("ORDER BY score DESC", cursor.sql)
        self.assertIn("CASE WHEN", cursor.sql)
        self.assertIn("regexp_replace(content", cursor.sql)
        self.assertGreater(cursor.params.count("新能源"), 1)
        self.assertGreater(cursor.params.count("二手车"), 1)


if __name__ == "__main__":
    unittest.main()
