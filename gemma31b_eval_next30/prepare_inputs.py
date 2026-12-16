#!/usr/bin/env python3
"""Rebuild the 753 teacher-forced cases from the 30 supplied source workbooks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from openpyxl import load_workbook
from policy import V3_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent
TICK_RE = re.compile(r"^T(?:0[1-9]|1[0-2])$")


def unique(values):
    return list(dict.fromkeys(v for v in values if v))


def tick_ids(value):
    return unique(v.strip().upper() for v in re.split(r"[;,|]", str(value or "")) if TICK_RE.fullmatch(v.strip().upper()))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def system_prompt(ticks, selected):
    sections = []
    for tick in selected:
        item = ticks[tick]
        sections.append(f"Tick ID: {tick}\nTitle: {item['title']}\nSource file: {item['source_file']}\n\n{item['material']}")
    return V3_SYSTEM_PROMPT + "\n\n<CURRENT_TICK>\n" + "\n\n---\n\n".join(sections) + "\n</CURRENT_TICK>"


def read_turns(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook["Data"].iter_rows(values_only=True))
    finally:
        workbook.close()
    header = {str(v).strip(): i for i, v in enumerate(rows[0]) if v is not None}
    for required in ("Start", "End", "Content", "Role"):
        if required not in header:
            raise ValueError(f"Missing {required}: {path.name}")
    turns, ignored = [], []
    for source_row, row in enumerate(rows[2:], 3):
        role = str(row[header["Role"]] or "").strip()
        content = str(row[header["Content"]] or "").strip()
        if not content or role not in {"S", "D"}:
            if content:
                ignored.append(source_row)
            continue
        ticks = tick_ids(row[header["Tick ID"]]) if "Tick ID" in header else []
        role = "user" if role == "S" else "assistant"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += " " + content
            turns[-1]["source_rows"].append(source_row)
            turns[-1]["tick_ids"] = unique(turns[-1]["tick_ids"] + ticks)
        else:
            turns.append({"role": role, "speaker": "Student" if role == "user" else "Demonstrator", "content": content, "source_rows": [source_row], "tick_ids": ticks})
    return turns, ignored


def resolve_ticks(turns, index):
    direct = unique(turns[index - 1]["tick_ids"] + turns[index]["tick_ids"])
    if direct:
        return direct
    for turn in reversed(turns[:index]):
        if turn["tick_ids"]:
            return turn["tick_ids"]
    # Match the original protocol: only an annotated Tick ID may be backfilled;
    # future utterance text is never inserted into the model input.
    for turn in turns[index + 1:]:
        if turn["tick_ids"]:
            return turn["tick_ids"]
    raise ValueError("Cannot resolve annotated Tick ID")


def prepare(source_dir, output_dir):
    selection = json.loads((ROOT / "selection.json").read_text())
    manifest = json.loads((ROOT / "source_manifest.json").read_text())
    split = json.loads((ROOT / "sft_split.json").read_text())
    ticks = json.loads((ROOT / "tick_materials.json").read_text())["ticks"]
    names = selection["transcript_ids"]
    if len(names) != 30 or len(set(names)) != 30:
        raise ValueError("Expected exactly 30 selected transcripts")
    excluded = set(split["train"] + split["validation"])
    all_cases, reports = [], []
    for transcript_order, transcript_id in enumerate(names, 1):
        name = f"{transcript_id}.vibevoice.xlsx"
        path = source_dir / name
        if name in excluded:
            raise ValueError(f"SFT train/validation overlap: {name}")
        expected = manifest["transcripts"][transcript_order - 1]
        if expected["source_file"] != name or sha256(path) != expected["sha256"]:
            raise ValueError(f"Source checksum mismatch: {name}")
        turns, ignored = read_turns(path)
        cases = []
        for index, target in enumerate(turns):
            if target["role"] != "assistant" or index == 0 or turns[index - 1]["role"] != "user":
                continue
            selected_ticks = resolve_ticks(turns, index)
            history = [{k: copy.deepcopy(t[k]) for k in ("speaker", "content", "source_rows", "tick_ids")} for t in turns[:index]]
            messages = [{"role": "system", "content": system_prompt(ticks, selected_ticks)}]
            messages.extend({"role": t["role"], "content": t["content"]} for t in turns[:index])
            cases.append({
                "case_id": f"{name}:rows-{'-'.join(map(str, target['source_rows']))}",
                "source_file": name, "target_turn_index": index,
                "target_source_rows": target["source_rows"],
                "current_student_source_rows": turns[index - 1]["source_rows"],
                "tick_ids": selected_ticks, "messages": messages, "gold_history": history,
                "current_student_turn": turns[index - 1]["content"],
                "human_demonstrator_response": target["content"],
                "teacher_forced_history": True, "model_outputs_used_in_later_history": False,
                "selection_version": selection["version"], "screenshot_row": transcript_order + 33,
                "transcript_order": transcript_order, "rating_turn": len(cases) + 1,
            })
        if len(cases) != expected["cases"]:
            raise ValueError(f"Case count changed for {name}: {len(cases)} != {expected['cases']}")
        all_cases.extend(cases)
        reports.append({"source_file": name, "cases": len(cases), "ignored_non_dialogue_rows": ignored})
    if len(all_cases) != 753 or len({c["case_id"] for c in all_cases}) != 753:
        raise ValueError("Expected 753 unique matched turns")
    output_dir.mkdir(parents=True, exist_ok=True)
    def write(name, rows):
        (output_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write("case_manifest.jsonl", all_cases)
    for shard in range(6):
        write(f"shard_{shard:02d}.jsonl", [r for r in all_cases if (r["transcript_order"] - 1) // 5 == shard])
    report = {"transcripts": 30, "cases": 753, "expected_responses": 1506, "sources": reports,
              "teacher_forced_history": True, "model_outputs_used_in_later_history": False}
    (output_dir / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Prepared 30 transcripts, {len(all_cases)} matched turns, 1,506 expected responses.")
    return all_cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data" / "transcripts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "inputs")
    args = parser.parse_args()
    prepare(args.source_dir, args.output_dir)
