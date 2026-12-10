# test-agent-1

Give this launch readiness council a launch brief and it will recommend **Go**, **Conditional Go**, or **No Go**, with concrete checks to complete before launch.

1. `prepare_brief` reads the current brief and recent chat history.
2. `assess_product`, `assess_operations`, and `assess_communications` run in parallel. Each specialist makes a separate model call and records its own recommendation.
3. `decide_launch` waits for all three reviews and returns a structured verdict, launch checks, and open questions.
4. `plan_mitigation` runs when the verdict is Conditional Go or No Go. It suggests actions, owners, and completion criteria.
5. `publish_brief` returns the final decision as a Studio chat message. The graph output also includes `response`, `verdict`, and `launch_checks`.

The default model is `gpt-5.4-mini`. The existing `OPENAI_API_KEY` secret works for all roles. To override the default, set `OPENAI_MODEL` to a Responses API model that supports structured outputs and low reasoning effort. A run makes four model calls, plus one when it needs mitigations. OpenAI API usage is billed separately from LangSmith hosting.

## Try it in Studio

Open `test-agent-1` in **Chat** mode and paste this sample brief:

> We plan to launch self-service returns for 10,000 customers next Friday. Two support agents will be on duty. The returns workflow passed functional testing but has never been load tested. We can switch it off in five minutes. Marketing wants to email all 10,000 customers on day one. Decide whether we should launch and what conditions we should set.

Open **Graph** → **Trace** to inspect each specialist's recommendation and see whether the mitigation branch ran. In Chat, follow up with a change such as “We can start with 500 customers, and the load test just passed at twice expected peak traffic. Reassess.” The council uses recent messages in the same thread. Existing Graph and API callers can still submit `{"message": "<launch brief>"}` and read the result in `response`.

## Update an existing Agent Server

Under **Agent Servers** → your server → **Settings**, check whether **Automatically update Agent Server on push to branch** is on for `main`. If it is, a push to `main` queues a revision. Open the server's **Revisions** section to see the build status. If automatic updates are off, use **+ New Revision** on the existing server. Once the new revision is active, reopen Studio to see the updated graph and Chat mode.

See the [Agent Server setup guide](https://docs.langchain.com/langsmith/deploy-to-cloud) and [revision guide](https://docs.langchain.com/langsmith/agent-server-revisions).

## Deploy from GitHub to LangSmith

1. Create an [OpenAI API key](https://platform.openai.com/api-keys) in a project with API billing and access to the model.
2. In your APAC LangSmith workspace, open **Agent Servers** → **+ Agent Server**. Choose **GitHub repository** and authorize the `hosted-langserve` app for `HOSH19/LangSmith_Deployment_Agent` if prompted.
3. Select the repository, set the Git ref to `main`, and enter `langgraph.json` as the configuration path. Select **Serverless** if available for your workspace.
4. Add the OpenAI key as the `OPENAI_API_KEY` secret and submit. LangSmith Cloud configures the trace destination for this Agent Server. The LangSmith settings in `.env.example` are for local runs.
5. Once the Agent Server is ready, open **Studio** and try the sample brief above.

## Run locally with tracing

1. Install Python 3.11 or newer. Create and activate a virtual environment, then install the dependencies and local server:

   ```bash
   python -m venv .venv
   # macOS/Linux: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt "langgraph-cli[inmem]"
   ```

2. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` and `LANGSMITH_API_KEY`. The template targets the APAC endpoint and the `local` environment of `test-agent-1`. Register that agent through **Connect an existing agent** if it isn't already in your workspace. Keep `.env` private.
3. Run `langgraph dev`. Open the Studio URL from the terminal, select `test-agent-1`, and submit a launch brief. The trace should appear under the agent's `local` environment.
