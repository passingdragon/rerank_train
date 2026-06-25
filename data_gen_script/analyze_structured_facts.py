#!/usr/bin/env python3
"""Analyze structured comparable facts extracted from product chunks."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "attribute" / "test_structured_facts.jsonl"
DEFAULT_JSON_OUTPUT = PROJECT_DIR / "data" / "attribute" / "fact_stats.json"
DEFAULT_MD_OUTPUT = PROJECT_DIR / "data" / "attribute" / "fact_stats.md"


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}, line {line_number}: expected JSON object")
            yield row


def clean_text(value: Any, default: str = "<EMPTY>") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def condition_signature(condition: Any) -> str:
    if not isinstance(condition, dict) or not condition:
        return "{}"
    return json.dumps(condition, ensure_ascii=False, sort_keys=True)


def top_counter(counter: Counter[str], limit: int | None) -> list[dict[str, Any]]:
    items = counter.most_common(limit)
    return [{"key": key, "count": count} for key, count in items]


def top_nested_counter(
    nested: dict[str, Counter[str]],
    limit_keys: int | None,
    limit_values: int | None,
) -> dict[str, list[dict[str, Any]]]:
    key_counts = Counter({key: sum(counter.values()) for key, counter in nested.items()})
    result: dict[str, list[dict[str, Any]]] = {}
    for key, _ in key_counts.most_common(limit_keys):
        result[key] = top_counter(nested[key], limit_values)
    return result


def analyze(path: Path, top_n: int) -> dict[str, Any]:
    normalized_attribute_counts: Counter[str] = Counter()
    raw_attribute_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    value_type_counts: Counter[str] = Counter()
    condition_counts: Counter[str] = Counter()
    normalized_object_counts: Counter[str] = Counter()
    normalized_unit_counts: Counter[str] = Counter()
    raw_under_other_counts: Counter[str] = Counter()
    object_under_other_counts: Counter[str] = Counter()
    generic_object_attribute_counts: Counter[str] = Counter()
    generic_object_raw_counts: Counter[str] = Counter()
    attribute_to_objects: dict[str, Counter[str]] = defaultdict(Counter)
    attribute_to_units: dict[str, Counter[str]] = defaultdict(Counter)
    attribute_to_raw: dict[str, Counter[str]] = defaultdict(Counter)
    attribute_to_conditions: dict[str, Counter[str]] = defaultdict(Counter)
    attribute_object_to_units: dict[str, Counter[str]] = defaultdict(Counter)

    doc_count = 0
    docs_with_facts = 0
    docs_empty_facts = 0
    fact_count = 0
    invalid_fact_count = 0

    for row in iter_jsonl(path):
        doc_count += 1
        facts = row.get("comparable_numeric_facts")
        if not isinstance(facts, list) or not facts:
            docs_empty_facts += 1
            continue
        docs_with_facts += 1

        for fact in facts:
            if not isinstance(fact, dict):
                invalid_fact_count += 1
                continue
            fact_count += 1
            normalized_attribute = clean_text(fact.get("normalized_attribute"))
            raw_attribute = clean_text(fact.get("raw_attribute"))
            obj = clean_text(fact.get("object"))
            normalized_unit = clean_text(fact.get("normalized_unit") or fact.get("unit"), "<NULL_UNIT>")
            value_type = clean_text(fact.get("value_type"))
            condition = condition_signature(fact.get("condition"))

            normalized_attribute_counts[normalized_attribute] += 1
            raw_attribute_counts[raw_attribute] += 1
            object_counts[obj] += 1
            unit_counts[normalized_unit] += 1
            value_type_counts[value_type] += 1
            condition_counts[condition] += 1
            normalized_object_counts[f"{normalized_attribute} || {obj}"] += 1
            normalized_unit_counts[f"{normalized_attribute} || {normalized_unit}"] += 1
            attribute_to_objects[normalized_attribute][obj] += 1
            attribute_to_units[normalized_attribute][normalized_unit] += 1
            attribute_to_raw[normalized_attribute][raw_attribute] += 1
            attribute_to_conditions[normalized_attribute][condition] += 1
            attribute_object_to_units[f"{normalized_attribute} || {obj}"][normalized_unit] += 1

            if normalized_attribute == "其他可比数值属性":
                raw_under_other_counts[raw_attribute] += 1
                object_under_other_counts[obj] += 1
            if obj == "商品":
                generic_object_attribute_counts[normalized_attribute] += 1
                generic_object_raw_counts[raw_attribute] += 1

    return {
        "summary": {
            "input": str(path),
            "doc_count": doc_count,
            "docs_with_facts": docs_with_facts,
            "docs_empty_facts": docs_empty_facts,
            "fact_count": fact_count,
            "invalid_fact_count": invalid_fact_count,
            "unique_normalized_attributes": len(normalized_attribute_counts),
            "unique_raw_attributes": len(raw_attribute_counts),
            "unique_objects": len(object_counts),
            "unique_units": len(unit_counts),
            "top_n": top_n,
        },
        "normalized_attribute_counts": top_counter(normalized_attribute_counts, None),
        "raw_attribute_counts": top_counter(raw_attribute_counts, top_n),
        "object_counts": top_counter(object_counts, None),
        "unit_counts": top_counter(unit_counts, None),
        "value_type_counts": top_counter(value_type_counts, None),
        "condition_counts": top_counter(condition_counts, top_n),
        "normalized_attribute_object_counts": top_counter(normalized_object_counts, top_n),
        "normalized_attribute_unit_counts": top_counter(normalized_unit_counts, top_n),
        "other_comparable_raw_attribute_counts": top_counter(raw_under_other_counts, None),
        "other_comparable_object_counts": top_counter(object_under_other_counts, None),
        "generic_object_normalized_attribute_counts": top_counter(
            generic_object_attribute_counts, None
        ),
        "generic_object_raw_attribute_counts": top_counter(generic_object_raw_counts, top_n),
        "attribute_to_objects": top_nested_counter(attribute_to_objects, None, top_n),
        "attribute_to_units": top_nested_counter(attribute_to_units, None, top_n),
        "attribute_to_raw_attributes": top_nested_counter(attribute_to_raw, None, top_n),
        "attribute_to_conditions": top_nested_counter(attribute_to_conditions, None, top_n),
        "attribute_object_to_units": top_nested_counter(attribute_object_to_units, top_n, top_n),
    }


def md_table(rows: Iterable[dict[str, Any]], key_name: str = "Key") -> str:
    lines = [f"| {key_name} | Count |", "|---|---:|"]
    for row in rows:
        key = str(row["key"]).replace("|", "\\|")
        lines.append(f"| {key} | {row['count']} |")
    return "\n".join(lines)


def nested_md_section(title: str, nested: dict[str, list[dict[str, Any]]], limit_keys: int) -> str:
    parts = [f"## {title}"]
    for index, (key, rows) in enumerate(nested.items(), start=1):
        if index > limit_keys:
            break
        parts.append(f"### {key}")
        parts.append(md_table(rows))
    return "\n\n".join(parts)


def write_markdown_report(stats: dict[str, Any], path: Path, nested_limit: int) -> None:
    summary = stats["summary"]
    parts = [
        "# Structured Fact Statistics",
        "## Summary",
        md_table([{"key": key, "count": value} for key, value in summary.items()]),
        "## Normalized Attribute Counts",
        md_table(stats["normalized_attribute_counts"], "Normalized Attribute"),
        "## Object Counts",
        md_table(stats["object_counts"], "Object"),
        "## Unit Counts",
        md_table(stats["unit_counts"], "Unit"),
        "## Value Type Counts",
        md_table(stats["value_type_counts"], "Value Type"),
        "## Other Comparable Raw Attribute Counts",
        md_table(stats["other_comparable_raw_attribute_counts"], "Raw Attribute"),
        "## Other Comparable Object Counts",
        md_table(stats["other_comparable_object_counts"], "Object"),
        "## Generic Object Normalized Attribute Counts",
        md_table(
            stats["generic_object_normalized_attribute_counts"],
            "Normalized Attribute",
        ),
        "## Generic Object Raw Attribute Counts",
        md_table(stats["generic_object_raw_attribute_counts"], "Raw Attribute"),
        "## Top Normalized Attribute + Object",
        md_table(
            stats["normalized_attribute_object_counts"],
            "Normalized Attribute || Object",
        ),
        "## Top Normalized Attribute + Unit",
        md_table(
            stats["normalized_attribute_unit_counts"],
            "Normalized Attribute || Unit",
        ),
        nested_md_section(
            "Attribute To Objects",
            stats["attribute_to_objects"],
            nested_limit,
        ),
        nested_md_section(
            "Attribute To Units",
            stats["attribute_to_units"],
            nested_limit,
        ),
        nested_md_section(
            "Attribute To Raw Attributes",
            stats["attribute_to_raw_attributes"],
            nested_limit,
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze normalized attributes, raw attributes, objects, units, and conditions."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--md-output", type=Path, default=DEFAULT_MD_OUTPUT)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--nested-md-limit", type=int, default=50)
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top-n must be at least 1")
    if args.nested_md_limit < 1:
        parser.error("--nested-md-limit must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    try:
        stats = analyze(args.input, args.top_n)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        write_markdown_report(stats, args.md_output, args.nested_md_limit)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(
        json.dumps(
            {
                "json_output": str(args.json_output),
                "md_output": str(args.md_output),
                **stats["summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
