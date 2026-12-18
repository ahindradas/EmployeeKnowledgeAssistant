from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class ConversationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    sources: list


_CHECKPOINTER = InMemorySaver()


def _persist_messages(_state):
    return {}


_memory_builder = StateGraph(ConversationState)
_memory_builder.add_node("persist", _persist_messages)
_memory_builder.add_edge(START, "persist")
_memory_builder.add_edge("persist", END)
_MEMORY_GRAPH = _memory_builder.compile(checkpointer=_CHECKPOINTER)


def _config(session_id):
    return {"configurable": {"thread_id": session_id}}


def get_checkpointer():
    return _CHECKPOINTER


def get_session_history(session_id: str):
    snapshot = _MEMORY_GRAPH.get_state(_config(session_id))
    return snapshot.values.get("messages", [])


def clear_session_history(session_id: str) -> None:
    messages = get_session_history(session_id)
    if messages:
        _MEMORY_GRAPH.invoke(
            {"messages": [RemoveMessage(id=message.id) for message in messages]},
            config=_config(session_id),
        )


def record_turn(session_id: str, user_text: str, assistant_text: str) -> None:
    _MEMORY_GRAPH.invoke(
        {"messages": [HumanMessage(content=user_text), AIMessage(content=assistant_text)]},
        config=_config(session_id),
    )


def history_to_dicts(messages, max_messages=10):
    result = []
    for message in messages[-max_messages:]:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        result.append({"role": role, "content": str(message.content)})
    return result


def format_history(messages, max_turns=5):
    recent = messages[-(max_turns * 2):]
    if not recent:
        return "No earlier conversation."
    return "\n".join(f"{message['role'].title()}: {message['content']}" for message in recent)
