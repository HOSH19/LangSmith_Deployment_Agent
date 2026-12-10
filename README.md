# test-agent-1

A tiny, deterministic LangGraph agent for verifying a LangSmith connection. It needs no model-provider API key: each invocation returns a response derived from the input, and LangGraph's LangSmith integration records the run when tracing is enabled.

## Configure locally

1. Install Python 3.11 or newer.
2. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and replace `lsv2_your_key_here` with the LangSmith API key. Never commit `.env` or paste the key into chat.
4. Run `langgraph dev`, open the local Studio URL, and invoke graph `test-agent-1` with:

   ```json
   {"message": "hello from my first trace"}
   ```

The result should include `test-agent-1 received: hello from my first trace`. Check the `local` environment for the trace in LangSmith.

## Deploy from GitHub to LangSmith

1. Push this repository to GitHub.
2. In LangSmith, choose **Deployments** / **New Deployment** and connect this GitHub repository.
3. Set the graph to `test-agent-1` and add the environment variables from `.env.example` in the deployment settings. Set `LANGSMITH_API_KEY` as a secret. Keep agent ID and environment settings in the LangSmith deployment configuration, not in the repository.
4. Deploy, invoke the agent once, and confirm the trace appears in the LangSmith agent view.

For deployment, use the environment assigned by LangSmith if it overrides `LANGSMITH_AGENT_ENVIRONMENT`; use `local` for the local smoke test above.
