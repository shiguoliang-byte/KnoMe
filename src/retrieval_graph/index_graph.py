from typing import Sequence

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime

from retrieval_graph import retrieval
from retrieval_graph.configuration import IndexConfiguration
from retrieval_graph.state import IndexState


def ensure_docs_have_user_id(
    docs: Sequence[Document],
    config: RunnableConfig | None = None,
    *,
    context: IndexConfiguration | None = None,
) -> list[Document]:
    user_id = IndexConfiguration.from_runnable_config(config, context=context).user_id
    return [
        Document(
            id=doc.id,
            page_content=doc.page_content,
            metadata={**doc.metadata, "user_id": user_id},
        ) for doc in docs
    ]

async def index_docs(
    state: IndexState,
    runtime: Runtime[IndexConfiguration],
    *,
    config: RunnableConfig | None = None,
) -> dict[str, str]:
    with retrieval.make_retriever(config, context=runtime.context) as retriever:
        stamped_docs = ensure_docs_have_user_id(state.docs, config, context=runtime.context)

        await retriever.aadd_documents(stamped_docs)
    return {"docs": "delete"}

builder = StateGraph(IndexState, context_schema=IndexConfiguration)
builder.add_node(index_docs)
builder.add_edge("__start__", "index_docs")
# Finally, we compile it!
# This compiles it into a graph you can invoke and deploy.
graph = builder.compile()
graph.name = "IndexGraph"
