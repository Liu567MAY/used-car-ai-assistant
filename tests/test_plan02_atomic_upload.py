import unittest


class Plan02AtomicUploadTests(unittest.TestCase):
    def test_structured_upload_rolls_back_chroma_when_pg_fails(self):
        from services.knowledge_base_plan02 import Plan02KnowledgeBaseService, UploadIndexingError

        service = object.__new__(Plan02KnowledgeBaseService)
        service.embedding = _Embedding()
        service.chroma = _Chroma()
        service._assign_structured_chunk_ids = Plan02KnowledgeBaseService._assign_structured_chunk_ids.__get__(service)

        def pg_insert(*args, **kwargs):
            raise RuntimeError("pg failed")

        service._pg_insert_structured_chunks = pg_insert

        chunks = [
            {
                "content": "new energy battery SOH",
                "chunk_type": "big",
                "heading_path": ["battery"],
                "page": 1,
                "images": [],
                "parent_idx": None,
            }
        ]

        with self.assertRaises(UploadIndexingError):
            service._store_structured_chunks(chunks, "test.pdf", "doc1", "maintenance")

        self.assertEqual(service.chroma._collection.added_ids, ["doc1_big_0"])
        self.assertEqual(service.chroma._collection.deleted_ids, ["doc1_big_0"])

    def test_embedding_failure_happens_before_pg_write(self):
        from services.knowledge_base_plan02 import Plan02KnowledgeBaseService, UploadIndexingError

        service = object.__new__(Plan02KnowledgeBaseService)
        service.embedding = _FailingEmbedding()
        service.chroma = _Chroma()
        service._assign_structured_chunk_ids = Plan02KnowledgeBaseService._assign_structured_chunk_ids.__get__(service)
        service.pg_called = False

        def pg_insert(*args, **kwargs):
            service.pg_called = True

        service._pg_insert_structured_chunks = pg_insert

        chunks = [
            {
                "content": "new energy battery SOH",
                "chunk_type": "big",
                "heading_path": ["battery"],
                "page": 1,
                "images": [],
                "parent_idx": None,
            }
        ]

        with self.assertRaises(UploadIndexingError):
            service._store_structured_chunks(chunks, "test.pdf", "doc1", "maintenance")

        self.assertFalse(service.pg_called)
        self.assertEqual(service.chroma._collection.added_ids, [])


class _Embedding:
    def embed_documents(self, documents):
        return [[0.1, 0.2] for _ in documents]


class _FailingEmbedding:
    def embed_documents(self, documents):
        raise RuntimeError("embedding failed")


class _Collection:
    def __init__(self):
        self.added_ids = []
        self.deleted_ids = []

    def add(self, ids, documents, embeddings, metadatas):
        self.added_ids.extend(ids)

    def delete(self, ids):
        self.deleted_ids.extend(ids)


class _Chroma:
    def __init__(self):
        self._collection = _Collection()


if __name__ == "__main__":
    unittest.main()
