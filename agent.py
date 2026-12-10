from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    message: str
    response: str


def respond(state: AgentState) -> dict[str, str]:
    """A deterministic smoke-test agent that needs no model-provider key."""
    message = state["message"].strip()
    return {"response": f"test-agent-1 received: {message}"}


_builder = StateGraph(AgentState)
_builder.add_node("respond", respond)
_builder.add_edge(START, "respond")
_builder.add_edge("respond", END)
graph = _builder.compile()
