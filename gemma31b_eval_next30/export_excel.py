#!/usr/bin/env python3
"""Validate matched outputs and export separate ICL/SFT transcript workbooks."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

ROOT = Path(__file__).resolve().parent
CONDITIONS = (("prompt_only", "Gemma 31B ICL", "gemma31b_icl_ai_transcripts.xlsx"),
              ("response_only_sft", "Gemma 31B SFT", "gemma31b_sft_ai_transcripts.xlsx"))


def literal(value):
    if isinstance(value, str) and len(value) > 32767:
        raise ValueError("A transcript cell exceeds Excel's text limit; refusing silent truncation")
    return value


def table(sheet, headers, rows, widths):
    sheet.append(headers)
    for row in rows:
        sheet.append([literal(v) for v in row])
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for cell in sheet[1]:
        cell.font = Font(name="Helvetica Neue", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="233B50")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[sheet.cell(1, index).column_letter].width = width
    sheet.row_dimensions[1].height = 30
    for row in sheet.iter_rows(min_row=2):
        lines = 1
        for index, cell in enumerate(row):
            # Treat source text as text even when it starts with =, +, - or @.
            if isinstance(cell.value, str):
                cell.data_type = "s"
            cell.font = Font(name="Helvetica Neue", size=10)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            width = widths[index] if index < len(widths) else 30
            text = str(cell.value or "")
            lines = max(lines, sum(max(1, math.ceil(len(part) / max(1, width))) for part in text.split("\n")))
        sheet.row_dimensions[row[0].row].height = min(409, max(18, lines * 14 + 6))
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0


def load_results(manifest_path, paths, conditions):
    cases = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    expected = {c["case_id"]: c for c in cases}
    found = {}
    provenance = []
    for path in paths:
        payload = json.loads(path.read_text())
        provenance.append({"file": path.name, "metadata": payload["metadata"]})
        for row in payload["results"]:
            case_id = row["case_id"]
            if case_id not in expected:
                raise ValueError(f"Unexpected result: {case_id}")
            original = expected[case_id]
            for field in ("messages", "current_student_turn", "human_demonstrator_response", "target_source_rows"):
                if row.get(field) != original.get(field):
                    raise ValueError(f"Input/reference mismatch: {case_id}, {field}")
            if case_id not in found:
                found[case_id] = dict(original)
            for condition, _, _ in conditions:
                if condition not in row:
                    continue
                result = row[condition]
                if not result.get("response", "").strip() or result.get("generation_error") or result.get("input_truncated"):
                    raise ValueError(f"Missing/failed/truncated generation: {case_id}, {condition}")
                if condition in found[case_id] and found[case_id][condition] != result:
                    raise ValueError(f"Conflicting duplicate generation: {case_id}, {condition}")
                found[case_id][condition] = result
    if set(found) != set(expected):
        raise ValueError(f"Missing {len(set(expected) - set(found))} cases")
    # The same base model / adapter and decoding controls must be used across shards.
    controls = ("model_path", "model_config_sha256", "max_input_tokens", "max_new_tokens", "do_sample", "thinking_disabled")
    for key in controls:
        if len({json.dumps(p["metadata"].get(key), sort_keys=True) for p in provenance}) != 1:
            raise ValueError(f"Generation provenance differs across shards: {key}")
    for key in ("adapter", "adapter_config_sha256", "adapter_weights_sha256"):
        if len({p["metadata"].get(key) for p in provenance if p["metadata"].get(key)}) > 1:
            raise ValueError(f"SFT adapter provenance differs across shards: {key}")
    ordered = [found[c["case_id"]] for c in cases]
    for row in ordered:
        for condition, _, _ in conditions:
            if not row.get(condition, {}).get("response", "").strip():
                raise ValueError(f"Missing generation: {row['case_id']}, {condition}")
    return ordered, provenance


def export(manifest_path, paths, output_dir, condition="both"):
    conditions = CONDITIONS if condition == "both" else tuple(c for c in CONDITIONS if c[0] == condition)
    ordered, provenance = load_results(manifest_path, paths, conditions)
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in ordered:
        grouped[row["source_file"]].append(row)
    outputs = []
    for key, label, filename in conditions:
        wb = Workbook()
        index = wb.active
        index.title = "Overview"
        overview_rows = []
        for position, (source, cases) in enumerate(grouped.items(), 1):
            name = source.removesuffix(".vibevoice.xlsx")[:31]
            sheet = wb.create_sheet(name)
            rows = []
            for c in cases:
                rows.extend([
                    [len(rows) + 1, c["rating_turn"], "Student", c["current_student_turn"], c["case_id"]],
                    [len(rows) + 2, c["rating_turn"], label, c[key]["response"], c["case_id"]],
                ])
            table(sheet, ["Sequence", "Rating turn", "Speaker", "Content", "Case ID"], rows, [12, 14, 23, 110, 58])
            overview_rows.append([position, source, len(cases), label, sum(bool(c[key].get("hit_token_limit")) for c in cases)])
        table(index, ["Order", "Transcript", "Turns", "Condition", "Output token limits"], overview_rows, [10, 49, 12, 24, 22])
        index.insert_rows(1, 3)
        index["A1"] = "Teacher-forced comparison: each reply uses full original human history. Later student turns were recorded in response to the human demonstrator."
        index["A1"].alignment = Alignment(wrap_text=True)
        index.row_dimensions[1].height = 40
        index.freeze_panes = "C5"
        index.auto_filter.ref = f"A4:E{4 + len(overview_rows)}"
        path = output_dir / filename
        wb.save(path)
        outputs.append(path)
    comparison = Workbook()
    sheet = comparison.active
    sheet.title = "Turn comparison"
    headers = ["Transcript", "Rating turn", "Student", "Human reference"] + [label for _, label, _ in conditions] + ["Complete human history", "Tick IDs", "Case ID"]
    rows = []
    for c in ordered:
        history = "\n\n".join(f"{t['speaker']}: {t['content']}" for t in c["gold_history"])
        rows.append([c["source_file"], c["rating_turn"], c["current_student_turn"], c["human_demonstrator_response"],
                     *[c[key]["response"] for key, _, _ in conditions], history, ", ".join(c["tick_ids"]), c["case_id"]])
    widths = [42, 12, 65, 65] + [65] * len(conditions) + [110, 14, 58]
    table(sheet, headers, rows, widths)
    path = output_dir / "gemma31b_turn_comparison.xlsx"
    comparison.save(path)
    outputs.append(path)
    aligned = {"metadata": {"teacher_forced_history": True, "model_outputs_used_in_later_history": False,
                             "case_count": len(ordered), "conditions": [c[1] for c in conditions], "shards": provenance}, "results": ordered}
    (output_dir / "aligned_results.json").write_text(json.dumps(aligned, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validated {len(ordered)} matched turns. Exported:")
    for path in outputs:
        print(path)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs" / "case_manifest.jsonl")
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exports")
    parser.add_argument("--condition", choices=["both", "prompt_only", "response_only_sft"], default="both")
    args = parser.parse_args()
    export(args.manifest, args.results, args.output_dir, args.condition)
