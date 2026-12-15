# test-agent-1 — Research Council

A LangGraph research agent with five independent LLM judges. One researcher gathers public web evidence. The judges examine source quality, methods, counterarguments, scope, and the strongest affirmative case in parallel. An editor reconciles their reviews and writes a brief. The publisher attaches links from the search response's citation metadata and omits findings with missing or invalid source IDs. If the search yields no cited evidence, the graph skips the council and explains the gap.

The judges share a model and an evidence packet, but have separate prompts and calls. Their reviews help surface disagreements; they are not independent fact checks.

## What each judge sees

All five get the **same user question, bounded recent chat context, research notes, and numbered citation titles and URLs**. Each makes a separate model call with a different role instruction. No judge sees another judge's report. Every report starts with a stance (`endorse`, `qualify`, `reject`, or `insufficient_evidence`) and includes an argument, source IDs, and a specific request to the editor.

| Judge | Context added to the shared packet | What the judge must say |
| --- | --- | --- |
| **Source Auditor** (`judge_sources`) | Provenance checklist covering original sources, conflicts of interest, freshness, and duplicate coverage. | Name the strongest original source and a source to exclude or downgrade. Flag provenance the packet can't establish. |
| **Methods Examiner** (`judge_methods`) | Study design checklist covering controls, selection bias, sample size, and how outcomes were measured. | Say what the design supports and explicitly challenge causal claims that go beyond it. |
| **Red Team Skeptic** (`judge_counterarguments`) | Adversarial mandate to find the strongest documented contradiction or alternative explanation. | Lead with the hardest objection, name a claim to strike, and say what evidence would change the judgment. |
| **Scope Gatekeeper** (`judge_relevance`) | Scope checklist covering population, place, time, outcome, and fit to the exact question. | Call out a leap beyond the evidence and propose narrower wording that still answers the question. |
| **Evidence Advocate** (`judge_best_case`) | Affirmative mandate to find the best-supported conclusion and look for independent corroboration. | Pick the strongest finding worth leading with and state the biggest caveat. Say so if nothing merits endorsement. |

The editor sees **all five named reports** alongside the original evidence. It weighs their reasons and source IDs, rather than counting votes, and surfaces material disagreements that the evidence cannot resolve.

## Try it in LangSmith Studio

Open **Chat** on `test-agent-1` and ask:

> What does the evidence say about four-day workweek trials and productivity? Compare the strongest findings with the main study limitations, and cite primary sources.

Open **Graph → Trace** to inspect the evidence search, five judge reports, and editor output. Existing API callers can send a `message` string or use the Studio `messages` format. The final output contains `response` and `sources`.

The same `OPENAI_API_KEY` works for every node. The default model is `gpt-5.4-mini`. Any `OPENAI_MODEL` override must support Responses API web search, structured outputs, and low reasoning effort. A full run makes seven model calls and requests at most four search tool calls. OpenAI usage is billed separately.

## Update the existing Agent Server

The graph ID remains `test-agent-1`, with `langgraph.json` as the config path. If the server tracks `main` and auto-update is enabled, the push queues a revision. Otherwise, go to **Agent Servers → your existing server → Revisions → + New Revision**. Reopen Studio after it becomes active.

See the [LangSmith deployment docs](https://docs.langchain.com/langsmith/deploy-to-cloud).

## Run locally

Use Python 3.11 or newer. In a virtual environment, install `pip install -r requirements.txt "langgraph-cli[inmem]"`. Copy `.env.example` to `.env`, fill in your OpenAI and LangSmith keys, and run `langgraph dev`. Open the Studio URL printed by the server. The template sends traces to the APAC LangSmith endpoint and the `local` environment for `test-agent-1`.
