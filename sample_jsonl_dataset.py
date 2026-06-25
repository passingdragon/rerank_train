#!/usr/bin/env python3
"""Sample a fixed number of rows from a JSONL dataset while preserving ratios."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "rerank_pointwise_numeric_soft_score" / "test.jsonl"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "rerank_pointwise_numeric_soft_score_sample" / "test.jsonl"
DEFAULT_NUM = 1000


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for row in rows:
            output_file.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def random_sample(
    rows: list[dict[str, Any]],
    sample_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if sample_size > len(rows):
        raise ValueError(
            f"sample size {sample_size} exceeds available rows {len(rows)}"
        )
    indexes = rng.sample(range(len(rows)), sample_size)
    indexes.sort()
    return [rows[index] for index in indexes]


def sample_kind(row: dict[str, Any]) -> str:
    """Return the default sampling stratum.

    Positive samples are one group. Negative samples are separated by
    negative_type, so boundary/object/condition/partial negatives keep their
    original proportions as much as possible.
    """
    if row.get("label") == 1 or row.get("sample_type") == "positive":
        return "positive"
    negative_type = row.get("negative_type")
    if isinstance(negative_type, str) and negative_type.strip():
        return negative_type.strip()
    sample_type = row.get("sample_type")
    if isinstance(sample_type, str) and sample_type.strip():
        return sample_type.strip()
    return "negative"


def score_value(row: dict[str, Any]) -> str:
    value = row.get("relevance_score", row.get("label"))
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return "<MISSING>"


def get_stratify_value(row: dict[str, Any], key: str) -> str:
    if key == "sample_kind":
        return sample_kind(row)
    if key == "label_negative_type":
        return sample_kind(row)
    if key == "score":
        return score_value(row)
    if key == "score_sample_kind":
        return f"{score_value(row)}|{sample_kind(row)}"
    if key == "score_sample_type_negative_type":
        sample_type = row.get("sample_type")
        negative_type = row.get("negative_type")
        sample_type_text = sample_type.strip() if isinstance(sample_type, str) and sample_type.strip() else "<MISSING>"
        negative_type_text = (
            negative_type.strip()
            if isinstance(negative_type, str) and negative_type.strip()
            else "<NONE>"
        )
        return f"{score_value(row)}|{sample_type_text}|{negative_type_text}"
    return str(row.get(key, "<MISSING>"))


def allocate_counts(
    group_sizes: dict[str, int],
    sample_size: int,
) -> dict[str, int]:
    total = sum(group_sizes.values())
    if sample_size > total:
        raise ValueError(f"sample size {sample_size} exceeds available rows {total}")

    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    remaining = sample_size
    non_empty_groups = [key for key, size in group_sizes.items() if size > 0]

    for group_key in non_empty_groups:
        exact = sample_size * group_sizes[group_key] / total
        count = int(exact)
        allocations[group_key] = count
        remaining -= count
        remainders.append((exact - count, group_key))

    # If sample_size is large enough, keep at least one example from each
    # existing group to avoid silently dropping rare negative types.
    if sample_size >= len(non_empty_groups):
        for group_key in non_empty_groups:
            if allocations[group_key] == 0:
                allocations[group_key] = 1
                remaining -= 1

    if remaining < 0:
        for _, group_key in sorted(remainders):
            if remaining == 0:
                break
            if allocations[group_key] > 0:
                allocations[group_key] -= 1
                remaining += 1

    for _, group_key in sorted(remainders, reverse=True):
        if remaining <= 0:
            break
        if allocations[group_key] < group_sizes[group_key]:
            allocations[group_key] += 1
            remaining -= 1

    return allocations


def stratified_sample(
    rows: list[dict[str, Any]],
    sample_size: int,
    rng: random.Random,
    key: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[get_stratify_value(row, key)].append((index, row))

    allocations = allocate_counts(
        {group_key: len(group_rows) for group_key, group_rows in groups.items()},
        sample_size,
    )
    sampled: list[tuple[int, dict[str, Any]]] = []
    for group_key, count in allocations.items():
        if count <= 0:
            continue
        group_rows = groups[group_key]
        if count > len(group_rows):
            count = len(group_rows)
        sampled.extend(rng.sample(group_rows, count))

    sampled.sort(key=lambda item: item[0])
    return [row for _, row in sampled], allocations


def distribution(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, float | int]]:
    counts = Counter(get_stratify_value(row, key) for row in rows)
    total = sum(counts.values())
    return {
        group_key: {
            "count": count,
            "ratio": round(count / total, 6) if total else 0.0,
        }
        for group_key, count in sorted(counts.items())
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample N rows from a JSONL train/test dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stratify-key",
        default="score_sample_kind",
        help=(
            "field used for stratified sampling. default: score_sample_kind, "
            "which preserves score ratios and positive/negative_type ratios. "
            "Useful built-ins: score, sample_kind, score_sample_kind, "
            "score_sample_type_negative_type"
        ),
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="disable stratified sampling and sample uniformly",
    )
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    try:
        rows = list(iter_jsonl(args.input))
        rng = random.Random(args.seed)
        if args.no_stratify:
            sampled = random_sample(rows, args.num_samples, rng)
            allocations = {}
        else:
            sampled, allocations = stratified_sample(
                rows,
                args.num_samples,
                rng,
                args.stratify_key,
            )
        write_jsonl(args.output, sampled)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "input_rows": len(rows),
                "sampled_rows": len(sampled),
                "seed": args.seed,
                "stratified": not args.no_stratify,
                "stratify_key": None if args.no_stratify else args.stratify_key,
                "allocations": allocations,
                "input_distribution": (
                    None if args.no_stratify else distribution(rows, args.stratify_key)
                ),
                "sample_distribution": (
                    None if args.no_stratify else distribution(sampled, args.stratify_key)
                ),
                "input_score_distribution": distribution(rows, "score"),
                "sample_score_distribution": distribution(sampled, "score"),
                "input_sample_kind_distribution": distribution(rows, "sample_kind"),
                "sample_sample_kind_distribution": distribution(sampled, "sample_kind"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
