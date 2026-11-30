# Apollo Chat

A self-evaluating Streamlit chatbot powered by the **Groq API** (free tier) and **DuckDuckGo** web search (`ddgs`). Instead of returning the first LLM draft blindly, Apollo analyzes what a complete answer requires, searches the web when up-to-date information is needed, and iteratively evaluates and refines its response up to `k` loops.

```mermaid
flowchart TD
    A["User Query"] --> B["1. Analyze Query<br/>(simple_direct? | search_query? | expected_output)"]
    B -->|"If search_query"| S["DuckDuckGo Search"]
    S --> C["2. Generate Answer (Groq)"]
    B -->|"No search needed"| C
    C -->|"If simple_direct = true"| F["Return Answer Directly"]
    C -->|"If simple_direct = false"| D["3. Evaluate vs. expected_output"]
    D -->|"Gap found & loop < k"| E["Refine Answer with Feedback"]
    E --> D
    D -->|"Perfect OR loop == k"| F["Return Final Answer"]
```

---

## How It Works

1. **Fast-Path for Greetings**: Simple greetings and acknowledgments (`hi`, `hello`, `thanks`, etc.) bypass analysis and respond in a single fast call.
2. **Query Analyzer (`analyze_query`)**: Uses the Critic model to determine:
   - Whether the query can be answered directly (`simple_direct`) or needs iterative refinement.
   - Whether live web search is required (`search_query`, automatically appending the current year for time-sensitive queries).
   - What a complete, accurate answer should cover (`expected_output`).
3. **Web Search (`search_web`)**: Runs free DuckDuckGo search via `ddgs` (no extra API key required) when `search_query` is set, and appends clickable **Sources** to the final answer.
4. **Generate → Evaluate Loop**:
   - The **Generator Model** (default: `openai/gpt-oss-20b`) drafts or refines the response.
   - The **Critic / Evaluator Model** (default: `openai/gpt-oss-120b`) compares the draft against `expected_output` and checks for fabricated URLs.
   - Repeats up to `Max Loops (k)` times until `is_perfect` is `true` or `k` is reached.

---

## Features

- **ChatGPT-Style Sidebar**: Create new chats, switch between conversations, and delete chats with a confirmation modal.
- **Auto-Generated Chat Titles**: New conversations are automatically named with a concise 3–5 word LLM-generated title on the first message.
- **Per-User Browser Storage**: Chat history is saved in each user's browser `localStorage` (`streamlit-local-storage`), keeping conversations isolated per browser.
- **Hybrid Context Memory**: Summarizes up to 10 older messages (100–150 words) while keeping the last 4 messages verbatim for token-efficient multi-turn context.
- **Live Timer & Thinking Trace**: Displays a live elapsed-time counter while running and a collapsible `Thought for X.Xs` trace showing expected output, web search results, loop drafts, evaluator feedback, and token/latency metrics.
- **Configurable Models & Loops**: Switch Generator/Critic models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`) and `Max Loops (k)` (1–5) in **⚙️ Settings**.

---

## Setup & Run

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Groq API key**:
   Copy `.env.example` to `.env` and add your free-tier key from [console.groq.com](https://console.groq.com):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
   *(Alternatively, you can paste your key directly into **⚙️ Settings** in the app sidebar.)*

4. **Start the app**:
   ```powershell
   streamlit run app.py
   ```

---

## Project Structure

- `app.py` — Streamlit UI, ChatGPT-style sidebar, live timer, and collapsible trace.
- `agent.py` — Groq client, DuckDuckGo search (`ddgs`), hybrid context builder, query analyzer, generator, evaluator loop, and title generator.
- `storage.py` — Browser `localStorage` persistence (`apollo_chats`).
- `requirements.txt` — Python dependencies (`streamlit`, `groq`, `python-dotenv`, `ddgs`, `streamlit-local-storage`).
- `.env.example` — Environment variable template for `GROQ_API_KEY`.
