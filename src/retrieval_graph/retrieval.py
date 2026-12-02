import os
from contextlib import contextmanager
from copy import deepcopy
from typing import Generator, get_args

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langchain_core.vectorstores import VectorStoreRetriever

from retrieval_graph.configuration import IndexConfiguration, RetrieverProvider

def make_text_encoder(model: str) -> Embeddings:
    """Connect to configured text encoder"""
    provider, model = model.split('/', maxsplit=1)

    match provider:
        case "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model=model, check_embedding_ctx_length=False)
        case "cohere":
            from langchain_cohere import CohereEmbeddings

            return CohereEmbeddings(model=model)
        case _:
            raise ValueError(f"Unknown provider: {provider}")

@contextmanager
def make_mongodb_retriever(
    configuration: IndexConfiguration, embedding_model: Embeddings
) -> Generator[VectorStoreRetriever, None, None]:
    """Configure this agent to connect to a specific MongoDB Atlas index & namespaces."""
    from langchain_mongodb.vectorstores import MongoDBAtlasVectorSearch

    vstore = MongoDBAtlasVectorSearch.from_connection_string(
        os.environ["MONGODB_URI"],
        namespace="langgraph_retrieval_agent.default",
        embedding=embedding_model,
    )
    search_kwargs = deepcopy(configuration.search_kwargs)
    pre_filter = search_kwargs.setdefault("pre_filter", {})
    pre_filter["user_id"] = {"$eq": configuration.user_id}
    yield vstore.as_retriever(search_kwargs=search_kwargs)


@contextmanager
def make_elastic_retriever(
    configuration: IndexConfiguration, embedding_model: Embeddings
) -> Generator[VectorStoreRetriever, None, None]:
    """Configure this agent to connect to a specific elastic index."""
    from langchain_elasticsearch import ElasticsearchStore

    connection_options = {}
    if configuration.retriever_provider == "elastic-local":
        connection_options = {
            "es_user": os.environ["ELASTICSEARCH_USER"],
            "es_password": os.environ["ELASTICSEARCH_PASSWORD"],
        }

    else:
        connection_options = {"es_api_key": os.environ["ELASTICSEARCH_API_KEY"]}

    vstore = ElasticsearchStore(
        **connection_options,  # type: ignore
        es_url=os.environ["ELASTICSEARCH_URL"],
        index_name="langchain_index",
        embedding=embedding_model,
    )

    search_kwargs = deepcopy(configuration.search_kwargs)
    search_filter = search_kwargs.setdefault("filter", [])
    search_filter.append({"term": {"metadata.user_id.keyword": configuration.user_id}})
    yield vstore.as_retriever(search_kwargs=search_kwargs)


@contextmanager
def make_pinecone_retriever(
    configuration: IndexConfiguration, embedding_model: Embeddings
) -> Generator[VectorStoreRetriever, None, None]:
    """Configure this agent to connect to a specific pinecone index."""
    from langchain_pinecone import PineconeVectorStore

    search_kwargs = deepcopy(configuration.search_kwargs)

    search_filter = search_kwargs.setdefault("filter", {})
    search_filter.update({"user_id": configuration.user_id})
    vstore = PineconeVectorStore.from_existing_index(
        os.environ["PINECONE_INDEX_NAME"], embedding=embedding_model
    )
    yield vstore.as_retriever(search_kwargs=search_kwargs)


@contextmanager
def make_qdrant_retriever(
    configuration: IndexConfiguration, embedding_model: Embeddings
) -> Generator[VectorStoreRetriever, None, None]:
    """Configure this agent to connect to a specific Qdrant collection.

    Works with both a local Qdrant instance (no API key) and Qdrant Cloud
    (API key required).
    """
    from langchain_qdrant import QdrantVectorStore

    vstore = QdrantVectorStore.from_existing_collection(
        embedding=embedding_model,
        collection_name="langchain_index",
        url=os.environ["QDRANT_URL"],
        api_key=os.environ.get("QDRANT_API_KEY"),
    )

    search_kwargs = deepcopy(configuration.search_kwargs)
    search_filter = search_kwargs.setdefault("filter", {})
    search_filter.setdefault("must", []).append(
        {"key": "metadata.user_id", "match": {"value": configuration.user_id}}
    )
    yield vstore.as_retriever(search_kwargs=search_kwargs)


@contextmanager
def make_retriever(
    config: RunnableConfig | None = None,
    *,
    context: IndexConfiguration | None = None,
) -> Generator[VectorStoreRetriever, None, None]:
    """Configure this agent to connect to a specific vector store."""
    configuration = IndexConfiguration.from_runnable_config(config, context=context)
    if configuration.retriever_provider not in get_args(RetrieverProvider):
        raise ValueError(
            "Unrecognized retriever_provider in configuration. "
            f"Expected one of: {', '.join(get_args(RetrieverProvider))}\n"
            f"Got: {configuration.retriever_provider}"
        )
    user_id = configuration.user_id
    if not user_id:
        raise ValueError("Please provide a valid user_id in the configuration.")
    embedding_model = make_text_encoder(configuration.embedding_model)
    match configuration.retriever_provider:
        case "elastic" | "elastic-local":
            with make_elastic_retriever(configuration, embedding_model) as retriever:
                yield retriever

        case "pinecone":
            with make_pinecone_retriever(configuration, embedding_model) as retriever:
                yield retriever

        case "mongodb":
            with make_mongodb_retriever(configuration, embedding_model) as retriever:
                yield retriever

        case "qdrant":
            with make_qdrant_retriever(configuration, embedding_model) as retriever:
                yield retriever

