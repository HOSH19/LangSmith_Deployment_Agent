# test-agent-1 — Research Council

A LangGraph research agent with three independent LLM judges. One researcher gathers public web evidence. The judges examine source quality, counterarguments, and relevance in parallel. An editor reconciles their reviews and writes a brief. The publisher attaches links from the search response's citation metadata and omits findings with missing or invalid source IDs. If the search yields no cited evidence, the graph skips the council and explains the gap.

The judges share a model and an evidence packet, but have separate prompts and calls. Their reviews help surface disagreements; they are not independent fact checks.

## Try it in LangSmith Studio

Open **Chat** on `test-agent-1` and ask:

> What does the evidence say about four-day workweek trials and productivity? Compare the strongest findings with the main study limitations, and cite primary sources.

Open **Graph → Trace** to inspect the evidence search, three judge opinions, and editor output. Existing API callers can send a `message` string or use the Studio `messages` format. The final output contains `response` and `sources`.

The same `OPENAI_API_KEY` works for every node. The default model is `gpt-5.4-mini`. Any `OPENAI_MODEL` override must support Responses API web search, structured outputs, and low reasoning effort. A full run makes five model calls and requests at most four search tool calls. OpenAI usage is billed separately.

## Update the existing Agent Server

The graph ID remains `test-agent-1`, with `langgraph.json` as the config path. If the server tracks `main` and auto-update is enabled, the push queues a revision. Otherwise, go to **Agent Servers → your existing server → Revisions → + New Revision**. Reopen Studio after it becomes active.

See the [LangSmith deployment docs](https://docs.langchain.com/langsmith/deploy-to-cloud).

## Run locally

Use Python 3.11 or newer. In a virtual environment, install `pip install -r requirements.txt "langgraph-cli[inmem]"`. Copy `.env.example` to `.env`, fill in your OpenAI and LangSmith keys, and run `langgraph dev`. Open the Studio URL printed by the server. The template sends traces to the APAC LangSmith endpoint and the `local` environment for `test-agent-1`.
