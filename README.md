# test-agent-1

A LangGraph research agent that takes a question, searches the public web, and returns a brief with citations. The graph validates the question before calling OpenAI's Responses API. The `response` field contains the brief, and `sources` contains unique titles and URLs from the API's citation annotations.

The default model is `gpt-5.4-mini`. Set `OPENAI_MODEL` to change it to another Responses API model that supports web search and low reasoning effort. Each model response is limited to four built-in tool calls and 2,000 output tokens. OpenAI bills model and search usage separately from LangSmith hosting.

## Deploy from GitHub to LangSmith

1. Create an [OpenAI API key](https://platform.openai.com/api-keys) in a project with API billing and access to the model.
2. In your APAC LangSmith workspace, open **Agent Servers** → **+ Agent Server**. Choose **GitHub repository** and authorize the `hosted-langserve` app for `HOSH19/LangSmith_Deployment_Agent` if prompted.
3. Select the repository, set the Git ref to `main`, and enter `langgraph.json` as the configuration path. Select **Serverless** if available for your workspace.
4. Add the OpenAI key as the `OPENAI_API_KEY` secret and submit. LangSmith Cloud configures the trace destination for this Agent Server. The LangSmith settings in `.env.example` are for local runs.
5. Once the Agent Server is ready, open **Studio**, select `test-agent-1`, and submit a question in the `message` field. For example:

   ```json
   {"message": "What is Singapore's current solar deployment target, and how much capacity has been installed? Use official sources."}
   ```

   Look for a brief and source links in the result. Open the run's trace to inspect the graph steps and OpenAI call. Check the environment assigned to the Agent Server in LangSmith.

See [LangSmith's Agent Server setup guide](https://docs.langchain.com/langsmith/deploy-to-cloud).

## Run locally with tracing

1. Install Python 3.11 or newer. Create and activate a virtual environment, then install the dependencies and local server:

   ```bash
   python -m venv .venv
   # macOS/Linux: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt "langgraph-cli[inmem]"
   ```

2. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` and `LANGSMITH_API_KEY`. The template targets the APAC endpoint and the `local` environment of `test-agent-1`. Register that agent through **Connect an existing agent** if it isn't already in your workspace. Keep `.env` private.
3. Run `langgraph dev`. Open the Studio URL from the terminal, select `test-agent-1`, and submit your question. The trace should appear under the agent's `local` environment.
