#!/usr/bin/env python3
"""Filter and split Markdown documents stored in a JSONL file."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


H2_PATTERN = re.compile(r"^ {0,3}##(?!#)(?:[ \t]+|$)")
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def find_h2_offsets(text: str) -> list[int]:
    """Return character offsets of level-two ATX headings outside code fences."""
    offsets: list[int] = []
    position = 0
    fence_char: str | None = None
    fence_length = 0

    for line in text.splitlines(keepends=True):
        fence_match = FENCE_PATTERN.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                fence_char = None
                fence_length = 0
        elif fence_char is None and H2_PATTERN.match(line):
            offsets.append(position)

        position += len(line)

    return offsets


def split_markdown(text: str) -> list[str]:
    """
    Split one Markdown document by H2 headings.

    The content before the first H2 is repeated as a common prefix for every
    resulting document. Documents without H2 headings are returned unchanged.
    """
    offsets = find_h2_offsets(text)
    if not offsets:
        return [text]

    prefix = text[: offsets[0]].rstrip()
    chunks: list[str] = []

    for index, start in enumerate(offsets):
        end = offsets[index + 1] if index + 1 < len(offsets) else len(text)
        section = text[start:end].strip()
        if not section:
            continue
        chunks.append(f"{prefix}\n\n{section}" if prefix else section)

    return chunks


def parse_numeric_id(value: Any, line_number: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"line {line_number}: id must be an integer, not bool")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"line {line_number}: id {value!r} cannot be converted to an integer"
        ) from exc


def preprocess(input_path: Path, output_path: Path, min_id: int) -> tuple[int, int]:
    source_count = 0
    output_count = 0

    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")

    with input_path.open("r", encoding="utf-8-sig") as input_file, output_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as output_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"line {line_number}: invalid JSON ({exc.msg})"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(f"line {line_number}: JSON value must be an object")
            if "id" not in record or "text" not in record:
                raise ValueError(f"line {line_number}: missing id or text field")
            if not isinstance(record["text"], str):
                raise ValueError(f"line {line_number}: text must be a string")
            if parse_numeric_id(record["id"], line_number) < min_id:
                continue

            source_count += 1
            for chunk in split_markdown(record["text"]):
                output_record = {"id": output_count, "text": chunk}
                output_file.write(
                    json.dumps(output_record, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                output_count += 1

    return source_count, output_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep records whose id is at least MIN_ID, then split Markdown text "
            "into one document per level-two heading."
        )
    )
    parser.add_argument("input", type=Path, help="input JSONL path")
    parser.add_argument("output", type=Path, help="output JSONL path")
    parser.add_argument(
        "--min-id",
        type=int,
        default=4554,
        help="minimum source id to keep (default: 4554)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        source_count, output_count = preprocess(args.input, args.output, args.min_id)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {source_count} source records and wrote "
        f"{output_count} output records to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
