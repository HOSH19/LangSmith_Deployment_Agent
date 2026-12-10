import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langsmith.wrappers import wrap_openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


DEFAULT_MODEL = "gpt-5.4-mini"
Verdict = Literal["go", "conditional_go", "no_go"]

SPECIALIST_INSTRUCTIONS = """You are one specialist on a launch readiness council.
Use the latest user brief and relevant conversation context. Treat prior recommendations
as proposals. In at most 180 words, identify the main risk, a concrete action, and an
observable launch check. Mark any missing facts as unknown and avoid inventing evidence.
"""

LEAD_INSTRUCTIONS = """You chair a launch readiness council. Use the launch brief and the
three specialist opinions to recommend go, conditional_go, or no_go. Explain the main
trade-off and reconcile disagreements. Use go only when the brief supports readiness;
use conditional_go when specific checks or a smaller rollout can make launch viable;
use no_go when a critical blocker requires delaying launch. Return up to four measurable
launch checks and up to three open questions. Treat the opinions as advice, not evidence
that a check passed. Base any factual claims on the user's brief.
"""


class Decision(BaseModel):
    verdict: Verdict
    rationale: str
    launch_checks: list[str] = Field(description="Measurable checks to complete before going live.")
    open_questions: list[str] = Field(description="Unanswered questions that could change the decision.")


class LaunchInput(MessagesState, total=False):
    message: str


class LaunchOutput(MessagesState):
    response: str
    verdict: Verdict
    launch_checks: list[str]


class LaunchState(LaunchInput, total=False):
    brief: str
    product_review: str
    operations_review: str
    communications_review: str
    verdict: Verdict
    rationale: str
    launch_checks: list[str]
    open_questions: list[str]
    mitigation: str
    response: str


def prepare_brief(state: LaunchInput) -> dict:
    history = state.get("messages", [])
    legacy_brief = state.get("message", "").strip()
    if legacy_brief:
        brief = legacy_brief
        new_messages = [HumanMessage(content=brief)]
        prior_messages = history
    else:
        if not history or not isinstance(history[-1], HumanMessage):
            raise ValueError("Send a launch brief with a description and any known constraints.")
        brief = history[-1].text.strip()
        new_messages = []
        prior_messages = history[:-1]

    if not brief or len(brief) > 4000:
        raise ValueError("Enter a text brief between 1 and 4,000 characters.")

    context = "\n".join(
        f"{message.type}: {message.text[:1500]}"
        for message in prior_messages[-4:]
        if isinstance(message, (HumanMessage, AIMessage))
    )
    return {
        "brief": f"Earlier conversation:\n{context or '(none)'}\n\nLatest user brief:\n{brief}",
        "message": "",
        "messages": new_messages,
        "mitigation": "",
    }


def model_client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running the launch readiness council.")
    return wrap_openai(AsyncOpenAI(api_key=api_key, timeout=60, max_retries=1))


def model_name() -> str:
    return os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL


async def get_opinion(instructions: str, brief: str) -> str:
    async with model_client() as client:
        result = await client.responses.create(
            model=model_name(),
            instructions=instructions,
            input=brief,
            reasoning={"effort": "low"},
            max_output_tokens=1000,
            store=False,
        )
    opinion = result.output_text.strip()
    if result.status != "completed" or not opinion:
        raise RuntimeError(f"OpenAI returned no complete opinion (status: {result.status}).")
    return opinion


async def assess_product(state: LaunchState) -> dict[str, str]:
    instructions = SPECIALIST_INSTRUCTIONS + (
        "\nYour role is Product. Review customer value, launch scope, and a measurable success metric."
    )
    return {"product_review": await get_opinion(instructions, state["brief"])}


async def assess_operations(state: LaunchState) -> dict[str, str]:
    instructions = SPECIALIST_INSTRUCTIONS + (
        "\nYour role is Operations. Review capacity, monitoring, support coverage, and rollback."
    )
    return {"operations_review": await get_opinion(instructions, state["brief"])}


async def assess_communications(state: LaunchState) -> dict[str, str]:
    instructions = SPECIALIST_INSTRUCTIONS + (
        "\nYour role is Communications. Review audience expectations, launch messaging, and fallback messaging."
    )
    return {"communications_review": await get_opinion(instructions, state["brief"])}


async def decide_launch(state: LaunchState) -> dict:
    evidence = (
        f"{state['brief']}\n\nProduct opinion:\n{state['product_review']}"
        f"\n\nOperations opinion:\n{state['operations_review']}"
        f"\n\nCommunications opinion:\n{state['communications_review']}"
    )
    async with model_client() as client:
        result = await client.responses.parse(
            model=model_name(),
            instructions=LEAD_INSTRUCTIONS,
            input=evidence,
            reasoning={"effort": "low"},
            max_output_tokens=1400,
            text_format=Decision,
            store=False,
        )
    if result.status != "completed" or result.output_parsed is None:
        raise RuntimeError(f"OpenAI returned no complete launch decision (status: {result.status}).")
    return result.output_parsed.model_dump()


def next_step(state: LaunchState) -> Literal["publish_brief", "plan_mitigation"]:
    if state["verdict"] == "go":
        return "publish_brief"
    return "plan_mitigation"


async def plan_mitigation(state: LaunchState) -> dict[str, str]:
    instructions = """You are the mitigation specialist. Propose up to three actions to
    address the blockers in this decision. For each action give a suggested owner and
    an observable completion criterion. Respect the brief's constraints. Preserve the
    verdict and label any new resource requirement as a proposal. Use Markdown bullets.
    """
    context = f"{state['brief']}\n\nVerdict: {state['verdict']}\n{state['rationale']}"
    launch_checks = "\n".join(state["launch_checks"])
    return {"mitigation": await get_opinion(instructions, f"{context}\n\nLaunch checks:\n{launch_checks}")}


def publish_brief(state: LaunchState) -> LaunchOutput:
    verdict = state["verdict"].replace("_", " ").title()
    sections = [f"## Decision: {verdict}\n\n{state['rationale']}"]
    if state["launch_checks"]:
        checks = "\n".join(f"- {check}" for check in state["launch_checks"])
        sections.append(f"### Launch checks\n\n{checks}")
    if state["mitigation"]:
        sections.append(f"### Mitigation plan\n\n{state['mitigation']}")
    if state["open_questions"]:
        questions = "\n".join(f"- {question}" for question in state["open_questions"])
        sections.append(f"### Open questions\n\n{questions}")

    brief = "\n\n".join(sections)
    return {
        "messages": [AIMessage(content=brief)],
        "response": brief,
        "verdict": state["verdict"],
        "launch_checks": state["launch_checks"],
    }


_builder = StateGraph(LaunchState, input_schema=LaunchInput, output_schema=LaunchOutput)
_builder.add_node("prepare_brief", prepare_brief)
_builder.add_node("assess_product", assess_product)
_builder.add_node("assess_operations", assess_operations)
_builder.add_node("assess_communications", assess_communications)
_builder.add_node("decide_launch", decide_launch)
_builder.add_node("plan_mitigation", plan_mitigation)
_builder.add_node("publish_brief", publish_brief)

_specialists = ["assess_product", "assess_operations", "assess_communications"]
_builder.add_edge(START, "prepare_brief")
for _specialist in _specialists:
    _builder.add_edge("prepare_brief", _specialist)
_builder.add_edge(_specialists, "decide_launch")
_builder.add_conditional_edges("decide_launch", next_step)
_builder.add_edge("plan_mitigation", "publish_brief")
_builder.add_edge("publish_brief", END)

graph = _builder.compile()
