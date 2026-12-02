from datetime import UTC, datetime
from typing import cast

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from retrieval_graph import retrieval
from retrieval_graph.configuration import Configuration
from retrieval_graph.state import InputState, State
from retrieval_graph.utils import format_docs, get_message_text, load_chat_model


class SearchQuery(BaseModel):
    """Search the indexed documents for a query."""
    query: str

async def generate_query(
    state: State, runtime: Runtime[Configuration], *, config: RunnableConfig
) -> dict[str, list[str]]:
    messages = state.messages
    if len(messages) == 1:
        human_input = get_message_text(messages[-1])
        return {"queries": [human_input]}
    else:
        configuration = Configuration.from_runnable_config(config, context=runtime.context)
        prompt = ChatPromptTemplate.from_messages([
            ("system", configuration.query_system_prompt),
            ("placeholder", "{messages}"),
        ])

        model = load_chat_model(configuration.query_model).with_structured_output(SearchQuery)

        message_value = await prompt.ainvoke({
            "messages": state.messages,
            "queries": "\n- ".join(state.queries),
            "system_time": datetime.now(tz=UTC).isoformat(),
        },config,
        )
        generated = cast(SearchQuery, await model.ainvoke(message_value, config))
        return {
            "queries": [generated.query],
        }
    
async def retrieve(
    state: State, runtime: Runtime[Configuration], *, config: RunnableConfig
) -> dict[str, list[Document]]:
    """Retrieve the documents that match the query."""
    with retrieval.make_retriever(config, context=runtime.context) as retriever:
        response = await retriever.ainvoke(state.queries[-1], config)
        return {"retrieved_docs": response}

async def response(
    state: State, runtime: Runtime[Configuration], *, config: RunnableConfig
) -> dict[str, list[BaseMessage]]:
    """Generate a response to the query."""
    configuration = Configuration.from_runnable_config(config, context=runtime.context)
    prompt = ChatPromptTemplate.from_messages([
        ("system", configuration.response_system_prompt),
        ("placeholder", "{messages}"),
    ])
    model = load_chat_model(configuration.response_model)

    retrieved_docs = format_docs(state.retrieved_docs)
    message_value = await prompt.ainvoke({
        "messages": state.messages,
        "retrieved_docs": retrieved_docs,
        "system_time": datetime.now(tz=UTC).isoformat(),
    },config,
    )
    response = await model.ainvoke(message_value, config)
    return {"messages": [response]}


builder = StateGraph(State, input_schema=InputState, context_schema=Configuration)

builder.add_node(generate_query)
builder.add_node(retrieve)
builder.add_node(response)

builder.add_edge("__start__", "generate_query")
builder.add_edge("generate_query", "retrieve")
builder.add_edge("retrieve", "response")

graph = builder.compile(
    interrupt_before=[],
    interrupt_after=[]
)
graph.name = "RetrievalGraph"
