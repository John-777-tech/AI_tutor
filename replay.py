"""Run matched transcript-replay conditions with V0 or V3."""

import argparse
import json
import time
from pathlib import Path

from tutor import GeminiTutor


CONTEXT_KEYS = {
    1: "one_context",
    5: "five_context",
    10: "ten_context",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", choices=["v0", "v3"], required=True)
    parser.add_argument(
        "--context-utterances", type=int, choices=sorted(CONTEXT_KEYS), required=True
    )
    parser.add_argument("--ticks-dir", type=Path, default=Path("ticks"))
    parser.add_argument(
        "--catalog", type=Path, default=Path("ticks.example.json")
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def build_message(context, student_turn):
    transcript = "\n".join(
        f"{turn['speaker']}: {turn['content']}" for turn in context
    )
    return f"""This is an excerpt from a supervision transcript.

Earlier transcript turns, in chronological order:
{transcript}

Latest student turn:
{student_turn}

Please respond to the student."""


def usage_value(usage, field):
    value = getattr(usage, field, None) if usage is not None else None
    return int(value) if value is not None else None


def finish_reason(response):
    candidates = getattr(response, "candidates", None) or []
    value = getattr(candidates[0], "finish_reason", None) if candidates else None
    return getattr(value, "name", None) or str(value or "")


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    args = parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    rows = source["rows"]
    if args.limit is not None:
        rows = rows[: max(args.limit, 0)]

    tutor = GeminiTutor(
        ticks_dir=args.ticks_dir,
        catalog_path=args.catalog,
        prompt_version=args.prompt,
    )
    context_key = CONTEXT_KEYS[args.context_utterances]
    payload = {
        "protocol": {
            "prompt_version": args.prompt,
            "context_utterances": args.context_utterances,
            "model": tutor.model,
            "temperature": 0,
            "noise_and_fillers_retained": True,
            "target_human_reply_sent_to_gemini": False,
            "independent_sessions": True,
        },
        "results": [],
    }

    for position, row in enumerate(rows, start=1):
        result = {
            "comparison_id": row["comparison_id"],
            "source_file": row["source_file"],
            "tick_id": row["tick_id"],
            "tick_title": row["tick_title"],
            "student_turn": row["student_turn"],
            "human_demonstrator_reply": row["human_reply"],
            "context_turns": row[context_key],
            "gemini_reply": "",
            "model": tutor.model,
            "prompt_version": args.prompt,
            "latency_seconds": None,
            "prompt_tokens": None,
            "response_tokens": None,
            "total_tokens": None,
            "finish_reason": "",
            "api_error": "",
        }
        print(f"[{position}/{len(rows)}] {result['comparison_id']}", flush=True)
        for attempt in range(1, 4):
            started = time.perf_counter()
            try:
                numeric_tick = str(row["tick_id"]).replace("T", "").lstrip("0")
                chat, _ = tutor.create_chat(numeric_tick)
                response = chat.send_message(
                    build_message(row[context_key], row["student_turn"])
                )
                result["gemini_reply"] = response.text or ""
                result["latency_seconds"] = round(
                    time.perf_counter() - started, 3
                )
                usage = getattr(response, "usage_metadata", None)
                result["prompt_tokens"] = usage_value(usage, "prompt_token_count")
                result["response_tokens"] = usage_value(
                    usage, "candidates_token_count"
                )
                result["total_tokens"] = usage_value(usage, "total_token_count")
                result["finish_reason"] = finish_reason(response)
                break
            except Exception as error:
                result["latency_seconds"] = round(
                    time.perf_counter() - started, 3
                )
                result["api_error"] = f"{type(error).__name__}: {error}"
                if attempt < 3:
                    time.sleep(2**attempt)
        payload["results"].append(result)
        save(args.output, payload)

    failures = sum(not row["gemini_reply"] for row in payload["results"])
    print(f"Complete: {len(payload['results'])} results, {failures} failures")


if __name__ == "__main__":
    main()

