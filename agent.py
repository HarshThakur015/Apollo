"""Core Groq LLM + DuckDuckGo self-evaluating loop for the chatbot."""

import json
import re
import time
from datetime import date
from typing import Any

from ddgs import DDGS
from groq import Groq, RateLimitError


def _call_groq(
    client: Groq,
    model: str,
    messages: list[dict[str, str]],
    json_mode: bool = False,
    temperature: float = 0.3,
) -> tuple[str, dict[str, Any]]:
    """Call Groq chat completions with simple rate-limit retry and usage/latency tracking."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            start = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            elapsed = round(time.perf_counter() - start, 2)
            usage = getattr(resp, "usage", None)
            metrics = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                "elapsed_s": elapsed,
            }
            return resp.choices[0].message.content or "", metrics
        except RateLimitError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception as exc:
            error_text = str(exc)
            is_tool_failure = (
                "tool_use_failed" in error_text
                or "Tool choice is none, but model called a tool" in error_text
            )
            is_model_not_found = (
                "model_not_found" in error_text
                or "does not exist or you do not have access" in error_text
            )

            if is_tool_failure or is_model_not_found:
                try:
                    available = [m.id for m in client.models.list().data]
                    preferences = (
                        "llama-3.1-8b-instant",
                        "llama-3.3-70b-versatile",
                        "openai/gpt-oss-20b",
                        "openai/gpt-oss-120b",
                        "qwen/qwen3-32b",
                        "moonshotai/kimi-k2-instruct-0905",
                        "meta-llama/llama-4-scout-17b-16e-instruct",
                        "gemma2-9b-it",
                    )
                    replacement = next(
                        (name for name in preferences if name in available),
                        next((name for name in available if "whisper" not in name.lower()), None),
                    )
                    if replacement and replacement != kwargs["model"]:
                        kwargs["model"] = replacement
                        continue
                except Exception:
                    pass
            is_json_failure = (
                "json_validate_failed" in error_text
                or "invalid_request_error" in error_text and "json" in error_text.lower()
            )
            if json_mode and is_json_failure:
                kwargs.pop("response_format", None)
                continue
            raise
    return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "elapsed_s": 0.0}


def _parse_json(raw: str, fallback: dict[str, Any]) -> dict[str, Any]:
    """Parse JSON from model output, including fenced or surrounded JSON."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
    candidates = [cleaned]
    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return fallback


def search_web(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Fetch top DuckDuckGo text results without requiring any API key."""
    for attempt in range(3):
        try:
            with DDGS(timeout=10) as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            if results:
                return [
                    {
                        "title": r.get("title", ""),
                        "href": r.get("href", ""),
                        "body": r.get("body", ""),
                    }
                    for r in results
                ]
        except Exception:
            if attempt < 2:
                time.sleep(1.5)
    return []


def _is_trivial_query(query: str) -> bool:
    """Fast local check for greetings/acknowledgments that need no analysis or loop."""
    normalized = re.sub(r"[^\w\s]", "", query.lower()).strip()
    trivial_phrases = {
        "hi", "hello", "hey", "hii", "hiii", "yo", "sup",
        "good morning", "good afternoon", "good evening", "good night",
        "thanks", "thank you", "thx", "ty", "ok", "okay", "cool",
        "bye", "goodbye", "see you", "how are you", "whats up",
    }
    return normalized in trivial_phrases


def _format_history(history: list[dict[str, str]], limit: int = 4) -> str:
    """Format recent chat turns as compact context."""
    recent = history[-limit:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent)


def _build_context(
    client: Groq, model: str, history: list[dict[str, str]]
) -> tuple[str, list[dict[str, str]]]:
    """Hybrid context: summarize up to 10 older messages (100-150 words) + last 4 verbatim."""
    if len(history) <= 4:
        return "", history

    recent = history[-4:]
    older = history[-14:-4]
    older_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in older)
    try:
        summary, _ = _call_groq(
            client,
            model,
            [
                {
                    "role": "user",
                    "content": (
                        "Summarize this conversation excerpt in 100-150 words, preserving key facts, "
                        "user preferences, decisions, and entities:\n\n"
                        f"{older_text}"
                    ),
                }
            ],
            json_mode=False,
            temperature=0.2,
        )
        return summary.strip(), recent
    except Exception:
        return "", recent


def analyze_query(
    client: Groq,
    model: str,
    query: str,
    history: list[dict[str, str]],
    summary: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Determine intent, whether direct answer suffices, and if web search is needed."""
    history_text = _format_history(history)
    summary_block = f"Earlier summary:\n{summary}\n\n" if summary else ""
    today = date.today().strftime("%B %d, %Y")
    prompt = (
        f"Today's date is {today}.\n"
        "Analyze the user's latest query and return ONLY a JSON object with:\n"
        '1. "simple_direct" (boolean): true ONLY for trivial greetings or simple, '
        "definite factual questions that need no reasoning or multi-step explanation; "
        "false for anything requiring reasoning, explanation, comparison, coding, or synthesis.\n"
        '2. "search_query" (string or null): a short web search query ONLY if up-to-date '
        "or external live information is required; otherwise null. "
        f"If the query is about recent events, listings, prices, news, or anything time-sensitive "
        f"and the user has NOT specified a past date or historical event, always append '{date.today().year}' "
        "to the search query so results are as current as possible.\n"
        '3. "expected_output" (string): 1-2 sentences describing what the user is asking '
        "for and what a complete, accurate answer must cover.\n\n"
        f"{summary_block}"
        f"Recent conversation:\n{history_text or 'None'}\n\n"
        f"User query: {query}"
    )
    raw, metrics = _call_groq(
        client,
        model,
        [{"role": "user", "content": prompt}],
        json_mode=False,
        temperature=0.1,
    )
    parsed = _parse_json(
        raw,
        {
            "simple_direct": False,
            "search_query": None,
            "expected_output": f"A clear, accurate, and complete answer to: {query}",
        },
    )
    return parsed, metrics


def generate_answer(
    client: Groq,
    model: str,
    query: str,
    history: list[dict[str, str]],
    expected_output: str,
    search_results: list[dict[str, str]],
    previous_draft: str | None = None,
    feedback: str | None = None,
    summary: str = "",
) -> tuple[str, dict[str, Any]]:
    """Generate an initial answer or refine a previous draft using evaluator feedback."""
    summary_note = f" Earlier conversation summary: {summary}" if summary else ""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful, accurate assistant. "
                f"Today's date is {date.today().strftime('%B %d, %Y')}. "
                "NEVER invent, guess, or fabricate URLs or links. "
                "Only use exact URLs provided in the Web search context; "
                "if no Web search context is provided, do not include any URLs. "
                f"Target output criteria: {expected_output}{summary_note}"
            ),
        }
    ]
    messages.extend(history[-4:])

    search_block = ""
    if search_results:
        snippets = "\n".join(
            f"- {r['title']}: {r['body']} ({r['href']})" for r in search_results
        )
        search_block = f"\n\nWeb search context:\n{snippets}"

    if previous_draft and feedback:
        user_content = (
            f"Original query: {query}{search_block}\n\n"
            f"Previous draft:\n{previous_draft}\n\n"
            f"Gaps / feedback to fix:\n{feedback}\n\n"
            "Write an improved, complete final response that resolves all gaps."
        )
    else:
        user_content = f"{query}{search_block}"

    messages.append({"role": "user", "content": user_content})
    return _call_groq(client, model, messages, json_mode=False, temperature=0.4)


def evaluate_answer(
    client: Groq,
    model: str,
    query: str,
    expected_output: str,
    draft: str,
    search_results: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare the generated draft against expected_output and identify any gaps."""
    search_note = ""
    if search_results:
        snippets = "\n".join(f"- {r['title']}: {r['body']}" for r in search_results)
        search_note = f"\nWeb search context:\n{snippets}\n"

    prompt = (
        "Evaluate the assistant's draft against the user's query and expected output.\n"
        "Return ONLY a JSON object with:\n"
        '1. "is_perfect" (boolean): true if the draft fully satisfies the expected output '
        "with no meaningful gaps or errors. If the draft contains any URLs not present "
        "in the Web search context, set is_perfect to false.\n"
        '2. "feedback" (string): if is_perfect is false, list the exact gaps, fabricated '
        "URLs, or fixes needed; if true, briefly confirm why it is complete.\n\n"
        f"User query: {query}\n"
        f"Expected output: {expected_output}\n"
        f"{search_note}\n"
        f"Draft response:\n{draft}"
    )
    raw, metrics = _call_groq(
        client,
        model,
        [{"role": "user", "content": prompt}],
        json_mode=False,
        temperature=0.1,
    )
    return _parse_json(raw, {"is_perfect": True, "feedback": "Evaluation fallback."}), metrics


def generate_chat_title(api_key: str, model: str, query: str) -> str:
    """Generate a concise 3-5 word ChatGPT-style title for a new conversation."""
    fallback = (query[:35] + "...") if len(query) > 35 else query
    try:
        client = Groq(api_key=api_key)
        raw, _ = _call_groq(
            client,
            model,
            [
                {
                    "role": "user",
                    "content": (
                        "Summarize this user message into a concise 3 to 5 word chat title. "
                        "Return ONLY the title, no quotes or punctuation.\n\n"
                        f"Message: {query}"
                    ),
                }
            ],
            json_mode=False,
            temperature=0.2,
        )
        title = raw.strip().strip('"\'')
        return title[:50] if title else fallback
    except Exception:
        return fallback


def _append_sources(answer: str, search_results: list[dict[str, str]]) -> str:
    """Append clickable source citations when web search results were used."""
    valid = [r for r in search_results if r.get("href")]
    if not valid:
        return answer
    lines = ["\n\n---\n**Sources:**"]
    for r in valid:
        title = r.get("title") or r["href"]
        lines.append(f"- [{title}]({r['href']})")
    return answer + "\n".join(lines)


def run_chat_turn(
    api_key: str,
    model: str,
    query: str,
    history: list[dict[str, str]],
    max_loop: int = 3,
    critic_model: str | None = None,
    on_progress: Any = None,
) -> tuple[str, dict[str, Any] | None]:
    """Run Analyze -> (Optional Search) -> Generate -> Evaluate/Refine loop."""
    turn_start = time.perf_counter()

    def _notify(stage: str) -> None:
        if on_progress:
            on_progress(stage, round(time.perf_counter() - turn_start, 1))

    client = Groq(api_key=api_key)
    critic = critic_model or model

    # Immediate fast-path for greetings/chitchat: 1 direct LLM call, no trace
    if _is_trivial_query(query):
        _notify("Replying...")
        answer, _ = generate_answer(
            client, model, query, history, "Respond naturally and concisely.", []
        )
        return answer, None

    _notify("Analyzing query...")
    summary, recent_history = _build_context(client, model, history)
    analysis, analyze_metrics = analyze_query(client, critic, query, recent_history, summary=summary)

    search_query = analysis.get("search_query")
    search_results: list[dict[str, str]] = []
    if search_query:
        _notify(f"Searching web: {search_query}...")
        search_results = search_web(search_query)
    expected_output = analysis.get("expected_output", query)

    # Fast-path for simple/definite queries determined by analyzer
    if analysis.get("simple_direct"):
        _notify("Generating direct answer...")
        answer, gen_metrics = generate_answer(
            client, model, query, recent_history, expected_output, search_results, summary=summary
        )
        total_elapsed = round(time.perf_counter() - turn_start, 2)
        direct_trace: dict[str, Any] = {
            "analysis": analysis,
            "search_results": search_results,
            "iterations": [
                {
                    "loop": 1,
                    "draft": answer,
                    "is_perfect": True,
                    "feedback": "Simple/direct query — answered directly.",
                    "tokens": gen_metrics["total_tokens"],
                    "elapsed_s": gen_metrics["elapsed_s"],
                }
            ],
            "metrics": {
                "total_tokens": analyze_metrics["total_tokens"] + gen_metrics["total_tokens"],
                "total_elapsed_s": total_elapsed,
            },
        }
        return _append_sources(answer, search_results), direct_trace

    total_tokens = analyze_metrics["total_tokens"]

    trace: dict[str, Any] = {
        "analysis": analysis,
        "search_results": search_results,
        "iterations": [],
        "metrics": {"total_tokens": 0, "total_elapsed_s": 0.0},
    }

    draft = ""
    feedback: str | None = None
    for loop_idx in range(1, max_loop + 1):
        _notify(f"Drafting (loop {loop_idx}/{max_loop})...")
        draft, gen_metrics = generate_answer(
            client,
            model,
            query,
            recent_history,
            expected_output,
            search_results,
            previous_draft=draft or None,
            feedback=feedback,
            summary=summary,
        )
        _notify(f"Evaluating (loop {loop_idx}/{max_loop})...")
        evaluation, eval_metrics = evaluate_answer(
            client, critic, query, expected_output, draft, search_results
        )
        is_perfect = bool(evaluation.get("is_perfect", False))
        feedback = str(evaluation.get("feedback", ""))

        loop_tokens = gen_metrics["total_tokens"] + eval_metrics["total_tokens"]
        loop_elapsed = round(gen_metrics["elapsed_s"] + eval_metrics["elapsed_s"], 2)
        total_tokens += loop_tokens

        trace["iterations"].append(
            {
                "loop": loop_idx,
                "draft": draft,
                "is_perfect": is_perfect,
                "feedback": feedback,
                "tokens": loop_tokens,
                "elapsed_s": loop_elapsed,
            }
        )
        if is_perfect:
            break

    trace["metrics"] = {
        "total_tokens": total_tokens,
        "total_elapsed_s": round(time.perf_counter() - turn_start, 2),
    }
    return _append_sources(draft, search_results), trace

