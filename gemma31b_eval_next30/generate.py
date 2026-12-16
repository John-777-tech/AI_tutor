#!/usr/bin/env python3
"""Generate matched Gemma ICL/SFT responses without reusing generated history."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def load_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Case manifest is empty or contains duplicate IDs")
    for case in cases:
        history_messages = [
            {"role": "user" if t["speaker"] == "Student" else "assistant", "content": t["content"]}
            for t in case["gold_history"]
        ]
        if (not case["teacher_forced_history"] or case["model_outputs_used_in_later_history"]
                or case["messages"][0]["role"] != "system"
                or case["messages"][1:] != history_messages
                or case["messages"][-1] != {"role": "user", "content": case["current_student_turn"]}
                or "<CURRENT_TICK>" not in case["messages"][0]["content"]
                or any(max(t["source_rows"]) >= min(case["target_source_rows"]) for t in case["gold_history"])):
            raise ValueError(f"Invalid full-human-history case: {case['case_id']}")
    return cases


def generate(model, processor, messages: list[dict], max_input_tokens: int, max_new_tokens: int) -> dict:
    import torch
    started = time.perf_counter()
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )
    tokens = int(inputs["input_ids"].shape[-1])
    if tokens > max_input_tokens:
        raise ValueError(f"Full human history has {tokens} tokens; limit={max_input_tokens}; no truncation")
    text_config = getattr(model.config, "text_config", model.config)
    context_limit = int(getattr(text_config, "max_position_embeddings", 0) or 0)
    if context_limit and tokens + max_new_tokens > context_limit:
        raise ValueError(f"Prompt plus output exceeds native context: {tokens}+{max_new_tokens}>{context_limit}")
    inputs = inputs.to("cuda:0")
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
        )[0, tokens:]
    response = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
    raw = processor.tokenizer.decode(generated, skip_special_tokens=False)
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[-1].strip()
    if not response:
        raise ValueError("Model produced an empty response")
    return {
        "response": response, "raw_generation": raw,
        "prompt_tokens": tokens, "generation_tokens": int(generated.shape[0]),
        "hit_token_limit": int(generated.shape[0]) >= max_new_tokens,
        "latency_seconds": round(time.perf_counter() - started, 3),
        "input_truncated": False, "generation_error": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-manifest", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--condition", choices=["both", "icl", "sft"], default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-input-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    conditions = ("prompt_only", "response_only_sft") if args.condition == "both" else (("prompt_only",) if args.condition == "icl" else ("response_only_sft",))
    if "response_only_sft" in conditions and args.adapter is None:
        parser.error("--adapter is required for SFT. For ICL without an adapter, use --condition icl.")
    cases = load_cases(args.case_manifest)
    metadata = {
        "protocol": "complete human history through current student; two matched next-response conditions",
        "case_manifest_sha256": sha256(args.case_manifest),
        "model_path": str(args.model_path), "adapter": str(args.adapter) if args.adapter else None,
        "source_files": list(dict.fromkeys(c["source_file"] for c in cases)),
        "case_count": len(cases), "teacher_forced_history": True,
        "model_outputs_used_in_later_history": False,
        "current_human_target_sent_to_model": False,
        "icl_definition": "existing V3 prompt-only baseline with Tick handout; no added few-shot examples",
        "conditions": ["Gemma 31B ICL" if c == "prompt_only" else "Gemma 31B SFT" for c in conditions],
        "do_sample": False, "thinking_disabled": True,
        "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens,
    }
    if args.validate_only:
        print(json.dumps(metadata, indent=2), flush=True)
        return
    required_paths = [args.model_path / "config.json"]
    if "response_only_sft" in conditions:
        required_paths.extend([args.adapter / "adapter_config.json", args.adapter / "adapter_model.safetensors"])
    for path in required_paths:
        if not path.is_file():
            raise ValueError(f"Missing model artifact: {path}")
    metadata["model_config_sha256"] = sha256(args.model_path / "config.json")
    metadata["adapter_config_sha256"] = sha256(args.adapter / "adapter_config.json") if "response_only_sft" in conditions else None
    metadata["adapter_weights_sha256"] = sha256(args.adapter / "adapter_model.safetensors") if "response_only_sft" in conditions else None
    payload = {"metadata": metadata, "results": cases}
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous["metadata"] != metadata or [r["case_id"] for r in previous["results"]] != [r["case_id"] for r in cases]:
            raise ValueError("Existing output has different cases, models, or generation controls")
        payload = previous

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # Tokenize all full prefixes first, so an overlong input never silently loses history.
    for case in cases:
        encoded = processor.apply_chat_template(
            case["messages"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True,
        )
        ids = encoded["input_ids"]
        count = len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)
        if count > args.max_input_tokens:
            raise ValueError(f"{case['case_id']}: {count} input tokens; no truncation permitted")
    print(f"INPUT_AUDIT_COMPLETE {len(cases)} full-history inputs; transformers={transformers.__version__}", flush=True)

    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", low_cpu_mem_usage=True, local_files_only=True,
    )
    model.eval()
    for condition in conditions:
        if condition == "response_only_sft":
            model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
            model.eval()
        for index, (case, row) in enumerate(zip(cases, payload["results"]), 1):
            old = row.get(condition, {})
            if old.get("response") and not old.get("generation_error"):
                continue
            try:
                row[condition] = generate(model, processor, case["messages"], args.max_input_tokens, args.max_new_tokens)
            except Exception as exc:
                row[condition] = {"response": "", "generation_error": f"{type(exc).__name__}: {exc}", "input_truncated": False}
                torch.cuda.empty_cache()
            atomic_json(args.output, payload)
            print(f"{condition} [{index}/{len(cases)}] {row['case_id']} {row[condition].get('generation_error', '')}", flush=True)
    failures = [
        (r["case_id"], c, r.get(c, {}).get("generation_error", "missing response"))
        for r in payload["results"] for c in conditions
        if not r.get(c, {}).get("response") or r.get(c, {}).get("generation_error")
    ]
    if failures:
        raise RuntimeError(f"Incomplete results: {failures}")
    print(f"COMPLETE {len(cases)} matched turns, {len(conditions) * len(cases)} responses: {args.output}", flush=True)


if __name__ == "__main__":
    main()
