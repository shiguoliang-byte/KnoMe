"""Offline regression tests. Run with: python -B -m unittest discover -s tests -v."""

import copy
import os
from pathlib import Path
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.vectorstores import InMemoryVectorStore

from retrieval_graph import graph, index_graph, retrieval
from retrieval_graph.configuration import Configuration, IndexConfiguration
from retrieval_graph.state import reduce_docs


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class StateTests(unittest.TestCase):
    def test_sequence_inputs_and_delete(self):
        doc = Document(id="stable", page_content="existing")
        for values in ([doc, "text", {"page_content": "dict"}],
                       (doc, "text", {"page_content": "dict"})):
            with self.subTest(sequence=type(values).__name__):
                result = reduce_docs([], values)
                self.assertEqual([d.page_content for d in result], ["existing", "text", "dict"])
                self.assertEqual(result[0].id, "stable")
        self.assertEqual(reduce_docs([doc], "delete"), [])

    def test_stamping_preserves_identity_for_upserts(self):
        store = InMemoryVectorStore(FakeEmbeddings())
        original = Document(id="stable", page_content="v1", metadata={"source": "file"})
        stamped = index_graph.ensure_docs_have_user_id([original])[0]
        self.assertEqual(stamped.metadata, {"source": "file", "user_id": "default-user"})
        self.assertEqual(original.metadata, {"source": "file"})
        store.add_documents([stamped])
        updated = Document(id="stable", page_content="v2")
        store.add_documents(index_graph.ensure_docs_have_user_id([updated]))
        self.assertEqual(len(store.store), 1)
        self.assertEqual(store.get_by_ids(["stable"])[0].page_content, "v2")


class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_uses_context_and_preserves_legacy_config(self):
        settings = dict(user_id="alice", retriever_provider="pinecone",
                        embedding_model="openai/test-embedding", query_model="openai/test-query",
                        response_model="openai/test-response", search_kwargs={"k": 2},
                        query_system_prompt="CUSTOM_QUERY {queries}",
                        response_system_prompt="CUSTOM_RESPONSE {retrieved_docs}")
        variants = [
            {"context": settings},
            {"context": Configuration(**settings)},
            {"config": {"configurable": settings}},
            {"context": settings, "config": {"configurable": {"user_id": "bob"}}},
        ]
        for kwargs in variants:
            with self.subTest(kwargs=kwargs):
                configurations, models, prompts, queries = [], [], [], []

                class Retriever:
                    async def ainvoke(self, query, config):
                        queries.append(query)
                        return [Document(page_content="UNIQUE_EVIDENCE")]

                @contextmanager
                def provider(configuration, embedding):
                    configurations.append(configuration)
                    yield Retriever()

                class Model:
                    structured = False

                    def with_structured_output(self, schema):
                        self.structured = True
                        return self

                    async def ainvoke(self, prompt, config):
                        prompts.append(prompt.to_string())
                        if self.structured:
                            return graph.SearchQuery(query="rewritten query")
                        return AIMessage(content="answer")

                def load_model(name):
                    models.append(name)
                    return Model()

                with patch.object(retrieval, "make_pinecone_retriever", provider), \
                     patch.object(retrieval, "make_text_encoder", return_value=None) as encoder, \
                     patch.object(graph, "load_chat_model", load_model):
                    result = await graph.graph.ainvoke(
                        {"messages": [("human", "first"), ("ai", "prior answer"),
                                      ("human", "follow-up")]}, **kwargs)
                self.assertEqual(configurations[0].user_id, "alice")
                self.assertEqual(configurations[0].search_kwargs, {"k": 2})
                encoder.assert_called_once_with("openai/test-embedding")
                self.assertEqual(models, ["openai/test-query", "openai/test-response"])
                self.assertEqual(queries, ["rewritten query"])
                self.assertIn("CUSTOM_QUERY", prompts[0])
                self.assertIn("CUSTOM_RESPONSE", prompts[1])
                self.assertIn("UNIQUE_EVIDENCE", prompts[1])
                self.assertEqual(result["retrieved_docs"][0].page_content, "UNIQUE_EVIDENCE")

    async def test_index_defaults_context_and_legacy_with_tuple_documents(self):
        variants = [
            ({}, "default-user"),
            ({"context": {"user_id": "alice"}}, "alice"),
            ({"context": IndexConfiguration(user_id="alice")}, "alice"),
            ({"config": {"configurable": {"user_id": "bob"}}}, "bob"),
            ({"context": {"user_id": "alice"},
              "config": {"configurable": {"user_id": "bob"}}}, "alice"),
        ]
        for kwargs, expected_user in variants:
            with self.subTest(kwargs=kwargs):
                configurations, written = [], []

                class Retriever:
                    async def aadd_documents(self, docs):
                        written.extend(docs)
                        return [d.id for d in docs]

                @contextmanager
                def provider(configuration, embedding):
                    configurations.append(configuration)
                    yield Retriever()

                with patch.object(retrieval, "make_elastic_retriever", provider), \
                     patch.object(retrieval, "make_text_encoder", return_value=None):
                    result = await index_graph.graph.ainvoke(
                        {"docs": (Document(id="stable", page_content="content"),)}, **kwargs)
                self.assertEqual(configurations[0].user_id, expected_user)
                self.assertEqual(len(written), 1)
                self.assertEqual(written[0].metadata["user_id"], expected_user)
                self.assertEqual(written[0].id, "stable")
                self.assertEqual(result["docs"], [])


class RetrieverTests(unittest.TestCase):
    def test_invalid_provider_is_reported_before_initializing_embeddings(self):
        with patch.object(retrieval, "make_text_encoder") as encoder:
            with self.assertRaisesRegex(ValueError, "Expected one of:.*") as error:
                with retrieval.make_retriever({"configurable": {"retriever_provider": "invalid"}}):
                    self.fail("invalid provider was accepted")
            self.assertIn("Got: invalid", str(error.exception))
            encoder.assert_not_called()

    def test_search_filters_are_isolated_between_users(self):
        class Store:
            def __init__(self, *args, **kwargs):
                pass

            @classmethod
            def from_connection_string(cls, *args, **kwargs):
                return cls()

            from_existing_index = from_connection_string
            from_existing_collection = from_connection_string

            def as_retriever(self, search_kwargs):
                return search_kwargs

        modules = {
            "langchain_elasticsearch": types.SimpleNamespace(ElasticsearchStore=Store),
            "langchain_qdrant": types.SimpleNamespace(QdrantVectorStore=Store),
            "langchain_pinecone": types.SimpleNamespace(PineconeVectorStore=Store),
            "langchain_mongodb": types.ModuleType("langchain_mongodb"),
            "langchain_mongodb.vectorstores": types.SimpleNamespace(MongoDBAtlasVectorSearch=Store),
        }
        env = dict.fromkeys(["ELASTICSEARCH_USER", "ELASTICSEARCH_PASSWORD", "ELASTICSEARCH_URL",
                             "QDRANT_URL", "PINECONE_INDEX_NAME", "MONGODB_URI"], "test")
        cases = [
            (retrieval.make_elastic_retriever, {"filter": [{"term": {"source": "file"}}]}),
            (retrieval.make_qdrant_retriever,
             {"filter": {"must": [{"key": "source", "match": {"value": "file"}}]}}),
            (retrieval.make_pinecone_retriever, {"filter": {"source": "file"}}),
            (retrieval.make_mongodb_retriever, {"pre_filter": {"source": {"$eq": "file"}}}),
        ]
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
            for factory, shared in cases:
                with self.subTest(provider=factory.__name__):
                    original = copy.deepcopy(shared)
                    with factory(IndexConfiguration(user_id="alice", search_kwargs=shared), None) as first:
                        first_snapshot = copy.deepcopy(first)
                    with factory(IndexConfiguration(user_id="bob", search_kwargs=shared), None) as second:
                        self.assertIn("bob", str(second))
                        self.assertNotIn("alice", str(second))
                        self.assertIn("file", str(second))
                    self.assertEqual(shared, original)
                    self.assertEqual(first, first_snapshot)
                    self.assertIn("alice", str(first))


if __name__ == "__main__":
    unittest.main()
