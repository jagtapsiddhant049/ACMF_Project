# Adaptive Context Management Framework for Generative AI Systems

A local Streamlit chat app that keeps complete conversations in MySQL while selecting a small, query-relevant set of persistent memories for each response. It detects a few common intents, recognizes Indian six-digit PIN codes, scores memories by relevance, frequency, recency, and usefulness, and can compare adaptive context with the full transcript.

## Features

- Multiple persistent chat sessions and continuous conversation history.
- MySQL tables for users, sessions, messages, and scored memories. Excluded context is never deleted from the message history.
- Deterministic lightweight feature-hash embeddings and lexical matching; no model download is needed for context selection.
- PIN-aware selection: a query containing a PIN excludes memories for other locations and location-independent memories.
- Configurable approximate token budget, selected/excluded memory explanations, and a context-size/relevance comparison.
- Local response mode with no API key; optional OpenAI-compatible chat completions API integration.
- Automatic database and table initialization on app start.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- MySQL Server 8.0 (running locally or reachable from this machine)

## Windows Setup and Run

Open PowerShell in this project folder. Install and start MySQL Server first, and have a MySQL account with permission to create a database.

```powershell
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Configure the local MySQL connection in the same PowerShell window. Replace the password with the password configured for your MySQL account:

```powershell
$env:MYSQL_HOST = "127.0.0.1"
$env:MYSQL_PORT = "3306"
$env:MYSQL_USER = "root"
$env:MYSQL_PASSWORD = "your-mysql-password"
$env:MYSQL_DATABASE = "adaptive_context_db"
```

Start the app:

```powershell
streamlit run app.py --server.address 127.0.0.1
```

Streamlit prints the local URL, usually `http://localhost:8501`. The app binds to loopback because it has no authentication. On first start, the application creates the configured database and applies `schema.sql`. If initialization fails, check that the MySQL service is running and that the account can create databases and tables.

## Optional LLM API

Local context selection and local-mode responses work without an API key. To enable an OpenAI-compatible API, set these variables in PowerShell before starting Streamlit:

```powershell
$env:LLM_API_KEY = "your-api-key"
$env:LLM_BASE_URL = "https://api.openai.com/v1"
$env:LLM_MODEL = "gpt-4o-mini"
streamlit run app.py --server.address 127.0.0.1
```

The API receives only the current question and selected memories, not the full saved transcript. No live weather provider is included; the app explicitly avoids claiming current conditions.

## Run Tests

With the virtual environment active:

```powershell
python -m unittest discover -s tests -v
```

The tests verify PIN-scoped memory selection, budget exclusion, and the adaptive/full-history evaluation without requiring a MySQL server or API key.

## Scoring and Evaluation

Each candidate memory receives a score composed of query relevance (58%), frequency (18%), recency (14%), and usefulness (10%). Relevance combines direct token coverage with cosine similarity over a small deterministic feature-hash vector. Selected items are packed in score order until the approximate token budget is exhausted. Exact PIN queries are additionally restricted to memories containing the requested PIN. When more than 500 memories exist for a user, the least useful, least frequent, and oldest items are pruned; all chat messages remain available in their sessions.

The comparison reports approximate token counts and mean item relevance for the selected memories versus every message in the current conversation. Token counts are estimates intended for relative evaluation, not model-tokenizer accounting.

## Project Files

- `app.py`: Streamlit interface and chat workflow.
- `database.py`, `schema.sql`: MySQL initialization and persistence.
- `context_manager.py`: intent detection, embeddings, ranking, budgeting, and evaluation.
- `llm_client.py`: optional API client and local fallback.
- `tests/test_context_manager.py`: offline behavior tests.