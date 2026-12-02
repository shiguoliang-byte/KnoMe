from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Annotated, Any, Literal, Type, TypeVar

from langchain_core.runnables import RunnableConfig, ensure_config

from retrieval_graph import prompts


RetrieverProvider = Literal["elastic", "elastic-local", "pinecone", "mongodb", "qdrant"]


@dataclass(kw_only=True)
class IndexConfiguration:
    """Configuration class for indexing and retrieval operations.

    This class defines the parameters needed for configuring the indexing and
    retrieval processes, including user identification, embedding model selection,
    retriever provider choice, and search parameters.
    """

    user_id: str = field(
        default="default-user",
        metadata={"description": "The unique identifier for the user."},
    )

    embedding_model: Annotated[
        str,
        {"__template_metadata__": {"kind": "embedding"}},
    ] = field(
        default="openai/text-embedding-v3",
        metadata={
            "description": "Name of the embedding model to use. Must be a valid embedding model name.",
        }
    )

    retriever_provider: Annotated[
        RetrieverProvider,
        {"__template_metadata__": {"kind": "retriever"}},
        
    ] = field(
        default="elastic-local",
        metadata={
            "description": "The provider to use for retrieving documents. Must be one of: elastic, elastic-local, pinecone, mongodb, qdrant.",
        },
    )

    search_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={
            "description": "Additional keyword arguments to pass to the search function of the retriever."
        },
    )

    @classmethod
    def from_runnable_config(
        cls: Type[T],
        config: RunnableConfig | None = None,
        *,
        context: IndexConfiguration | Mapping[str, Any] | None = None,
    ) -> T:
        """Use runtime context when supplied, otherwise legacy configurable values."""
        if context is None:
            config = ensure_config(config)
            configurable = config.get("configurable") or {}
        elif isinstance(context, Mapping):
            configurable = context
        else:
            configurable = {f.name: getattr(context, f.name) for f in fields(context)}
        _fields = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in configurable.items() if k in _fields})


T = TypeVar("T", bound=IndexConfiguration)


@dataclass(kw_only=True)
class Configuration(IndexConfiguration):
    """Configuration class for the agent.
    """
    response_system_prompt: str = field(
        default=prompts.RESPONSE_SYSTEM_PROMPT,
        metadata={"description": "The system prompt used for generating responses."},
    )

    response_model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="openai/qwen-plus",
        metadata={
            "description": "The language model used for generating responses. Should be in the form: provider/model-name."
        }
    )

    query_system_prompt: str = field(
        default=prompts.QUERY_SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt used for processing and refining queries."
        },
    )

    query_model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="openai/qwen-plus",
        metadata={
            "description": "The language model used for processing and refining queries. Should be in the form: provider/model-name."
        }
    )
