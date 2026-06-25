#!/usr/bin/env python3
"""Build a rule-based numeric attribute inverted index from Markdown JSONL."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterator, TextIO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "processed_markdown_content.jsonl"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "numeric_inverted_index.jsonl"

# A field is normally written as: **attribute**: value
INLINE_FIELD_PATTERN = re.compile(
    r"\*\*(?P<attribute>[^*\n]{1,120}?)\*\*\s*[：:]\s*"
)
PLAIN_FIELD_PATTERN = re.compile(
    r"^\s*(?:[-*+]\s+)?(?P<attribute>[^#*：:\n]{1,40})[：:]\s*(?P<value>.+?)\s*$"
)
HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}(?:\s+|$)")
FENCE_PATTERN = re.compile(r"^\s{0,3}(`{3,}|~{3,})")

NUMBER_SOURCE = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

# Put longer units before their prefixes. Matching is case-insensitive.
UNIT_SOURCE = (
    r"mAh|kWh|Wh|mW|kW|W|mV|kV|V|mA|A|"
    r"GHz|MHz|kHz|Hz|Gbps|Mbps|Kbps|bps|"
    r"TB|GB|MB|KB|KiB|B|bit|bits|位|"
    r"km²|m²|cm²|mm²|平方米|平方厘米|"
    r"km³|m³|cm³|mm³|立方米|立方厘米|"
    r"kg|mg|g|千克|公斤|克|毫克|"
    r"km|cm|mm|μm|um|nm|m|千米|公里|厘米|毫米|微米|纳米|米|"
    r"ms|μs|us|ns|秒|分钟|小时|天|日|周|月|年|"
    r"℃|°C|℉|°F|K|"
    r"dB|dBA|lm|流明|nit|nits|尼特|lux|lx|"
    r"dpi|ppi|px|像素|"
    r"rpm|转/分钟|次/分钟|"
    r"mL|ml|L|升|毫升|"
    r"Pa|kPa|MPa|bar|"
    r"J|kJ|cal|kcal|"
    r"Ω|ohm|"
    r"°|度|"
    r"%|％|"
    r"元|万元|"
    r"页|张|枚|颗|核|线程|个|只|台|套|根|口|档|级|倍"
)

RANGE_PATTERN = re.compile(
    rf"(?P<left>{NUMBER_SOURCE})\s*(?P<left_unit>{UNIT_SOURCE})?"
    rf"\s*(?:~|～|—|–|-|至|到)\s*"
    rf"(?P<right>{NUMBER_SOURCE})\s*(?P<right_unit>{UNIT_SOURCE})?",
    re.IGNORECASE,
)
PLUS_MINUS_PATTERN = re.compile(
    rf"(?P<value>{NUMBER_SOURCE})\s*(?P<unit>{UNIT_SOURCE})?"
    rf"\s*(?:±|\+/-)\s*"
    rf"(?P<tolerance>{NUMBER_SOURCE})\s*(?P<tolerance_unit>{UNIT_SOURCE})?",
    re.IGNORECASE,
)
NUMBER_WITH_OPTIONAL_UNIT_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9_.])(?P<number>{NUMBER_SOURCE})\s*"
    rf"(?P<unit>{UNIT_SOURCE})?(?![A-Za-z0-9_.])",
    re.IGNORECASE,
)
DIMENSION_PATTERN = re.compile(
    rf"(?P<first>{NUMBER_SOURCE})\s*(?P<unit1>{UNIT_SOURCE})?\s*"
    rf"(?:x|X|×|\*)\s*"
    rf"(?P<second>{NUMBER_SOURCE})\s*(?P<unit2>{UNIT_SOURCE})?"
    rf"(?:\s*(?:x|X|×|\*)\s*"
    rf"(?P<third>{NUMBER_SOURCE})\s*(?P<unit3>{UNIT_SOURCE})?)?",
    re.IGNORECASE,
)
SUBATTRIBUTE_PATTERN = re.compile(
    r"(?P<label>[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9"
    r"（）()/_+\-\s]{0,35})[：:]"
)


UNIT_ALIASES = {
    "％": "%",
    "°c": "℃",
    "°f": "℉",
    "mah": "mAh",
    "kwh": "kWh",
    "wh": "Wh",
    "mw": "mW",
    "kw": "kW",
    "w": "W",
    "mv": "mV",
    "kv": "kV",
    "v": "V",
    "ma": "mA",
    "a": "A",
    "ghz": "GHz",
    "mhz": "MHz",
    "khz": "kHz",
    "hz": "Hz",
    "gbps": "Gbps",
    "mbps": "Mbps",
    "kbps": "Kbps",
    "tb": "TB",
    "gb": "GB",
    "mb": "MB",
    "kb": "KB",
    "kib": "KiB",
    "b": "B",
    "kg": "kg",
    "mg": "mg",
    "cm": "cm",
    "mm": "mm",
    "um": "μm",
    "ml": "mL",
    "ms": "ms",
    "us": "μs",
    "ns": "ns",
    "db": "dB",
    "dba": "dBA",
    "nit": "nit",
    "nits": "nit",
    "lux": "lux",
    "lx": "lux",
    "dpi": "dpi",
    "ppi": "ppi",
    "px": "px",
    "rpm": "rpm",
    "kpa": "kPa",
    "mpa": "MPa",
    "pa": "Pa",
    "ohm": "Ω",
}

# These fields commonly contain digits that are identifiers, dates, or versions
# rather than quantities useful for numeric filtering.
EXCLUDED_ATTRIBUTE_PARTS = (
    "唯一编码",
    "产品编码",
    "商品编码",
    "物料编码",
    "序列号",
    "条码",
    "69码",
    "ean",
    "isbn",
    "型号",
    "标题",
    "名称",
    "网址",
    "链接",
    "电话",
    "版本",
    "上市时间",
    "上市日期",
    "生产日期",
    "发布日期",
    "软件名称",
    "适用机型",
)

# Unitless values are accepted only when the attribute strongly implies a unit.
# Rules are checked from top to bottom.
ATTRIBUTE_UNIT_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"分辨率|像素尺寸", re.IGNORECASE), "px"),
    (re.compile(r"页数"), "页"),
    (re.compile(r"核芯数|核心数|核数"), "核"),
    (re.compile(r"线程数"), "线程"),
    (re.compile(r"插槽数量|接口数量|接口数|数量|个数"), "个"),
    (re.compile(r"能效等级"), "级"),
    (re.compile(r"放大倍数|倍率"), "倍"),
)

DIMENSION_LABELS = ("长度", "宽度", "高度")
DIMENSION_HINT_PATTERN = re.compile(
    r"尺寸|长宽高|长[×xX*]宽|宽[×xX*]高|规格", re.IGNORECASE
)
RESOLUTION_HINT_PATTERN = re.compile(r"分辨率|像素", re.IGNORECASE)


@dataclass(frozen=True, order=True)
class IndexKey:
    attribute: str
    value: str
    unit: str


@dataclass(frozen=True)
class MarkdownField:
    attribute: str
    value: str


@dataclass(frozen=True)
class NumericFact:
    key: IndexKey
    operator: str
    raw_value: str
    source_attribute: str


def clean_attribute(value: str) -> str:
    value = re.sub(r"[`*_~]", "", value)
    value = re.sub(r"\s+", " ", value).strip(" \t:：,，;；。")
    return value


def clean_field_value(value: str) -> str:
    value = value.replace("\u00a0", " ")
    value = re.sub(r"<br\s*/?>", "\n", value, flags=re.IGNORECASE)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def is_excluded_attribute(attribute: str) -> bool:
    lowered = attribute.lower()
    return any(part.lower() in lowered for part in EXCLUDED_ATTRIBUTE_PARTS)


def normalize_number(raw: str) -> str:
    raw = raw.replace(",", "").strip()
    try:
        number = Decimal(raw)
    except InvalidOperation:
        return raw

    if number == 0:
        return "0"
    normalized = format(number.normalize(), "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


def normalize_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    stripped = raw.strip()
    return UNIT_ALIASES.get(stripped.lower(), stripped)


def infer_unit(attribute: str) -> str | None:
    for pattern, unit in ATTRIBUTE_UNIT_HINTS:
        if pattern.search(attribute):
            return unit
    return None


def merge_attribute(parent: str, child: str | None) -> str:
    if not child:
        return parent
    child = clean_attribute(child)
    if not child or child == parent or child in parent:
        return parent
    return f"{parent}.{child}"


def nearest_subattribute(value: str, offset: int) -> str | None:
    """Find the nearest explicit nested label before a numeric expression."""
    prefix = value[max(0, offset - 80) : offset]
    matches = list(SUBATTRIBUTE_PATTERN.finditer(prefix))
    if not matches:
        return None

    label = matches[-1].group("label")
    # Keep only text after the last clause separator.
    label = re.split(r"[\n,，;；。]", label)[-1]
    return clean_attribute(label)


def mark_span(occupied: list[tuple[int, int]], start: int, end: int) -> None:
    occupied.append((start, end))


def overlaps(occupied: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(start < used_end and end > used_start for used_start, used_end in occupied)


def make_fact(
    attribute: str,
    value: str,
    unit: str,
    operator: str,
    raw_value: str,
    source_attribute: str,
) -> NumericFact:
    return NumericFact(
        key=IndexKey(attribute=attribute, value=value, unit=unit),
        operator=operator,
        raw_value=raw_value,
        source_attribute=source_attribute,
    )


def extract_dimensions(field: MarkdownField) -> tuple[list[NumericFact], list[tuple[int, int]]]:
    facts: list[NumericFact] = []
    occupied: list[tuple[int, int]] = []

    for match in DIMENSION_PATTERN.finditer(field.value):
        units = [
            normalize_unit(match.group("unit1")),
            normalize_unit(match.group("unit2")),
            normalize_unit(match.group("unit3")),
        ]
        values = [match.group("first"), match.group("second"), match.group("third")]
        values = [value for value in values if value is not None]
        units = units[: len(values)]

        shared_unit = next((unit for unit in reversed(units) if unit), None)
        if shared_unit is None:
            if RESOLUTION_HINT_PATTERN.search(field.attribute):
                shared_unit = "px"
            elif not DIMENSION_HINT_PATTERN.search(field.attribute):
                continue
            else:
                shared_unit = infer_unit(field.attribute)
        if shared_unit is None:
            continue

        # Avoid interpreting voltage/current strings such as 5V2A as dimensions.
        if any(unit and unit not in {shared_unit, "px"} for unit in units):
            continue

        subattribute = nearest_subattribute(field.value, match.start())
        parent = merge_attribute(field.attribute, subattribute)
        for index, raw_number in enumerate(values):
            if len(values) == 2 and RESOLUTION_HINT_PATTERN.search(field.attribute):
                label = ("水平", "垂直")[index]
            else:
                label = DIMENSION_LABELS[index]
            facts.append(
                make_fact(
                    attribute=f"{parent}.{label}",
                    value=normalize_number(raw_number),
                    unit=units[index] or shared_unit,
                    operator="eq",
                    raw_value=match.group(0),
                    source_attribute=field.attribute,
                )
            )
        mark_span(occupied, match.start(), match.end())

    return facts, occupied


def extract_numeric_facts(
    field: MarkdownField,
    include_unitless: bool = False,
) -> list[NumericFact]:
    attribute = clean_attribute(field.attribute)
    if not attribute or is_excluded_attribute(attribute):
        return []

    facts, occupied = extract_dimensions(field)

    for match in RANGE_PATTERN.finditer(field.value):
        if overlaps(occupied, match.start(), match.end()):
            continue
        left_unit = normalize_unit(match.group("left_unit"))
        right_unit = normalize_unit(match.group("right_unit"))
        unit = right_unit or left_unit or infer_unit(attribute)
        if unit is None and not include_unitless:
            continue
        unit = unit or "无单位"
        child = nearest_subattribute(field.value, match.start())
        facts.append(
            make_fact(
                attribute=merge_attribute(attribute, child),
                value=(
                    f"{normalize_number(match.group('left'))}"
                    f"~{normalize_number(match.group('right'))}"
                ),
                unit=unit,
                operator="range",
                raw_value=match.group(0),
                source_attribute=attribute,
            )
        )
        mark_span(occupied, match.start(), match.end())

    for match in PLUS_MINUS_PATTERN.finditer(field.value):
        if overlaps(occupied, match.start(), match.end()):
            continue
        value_unit = normalize_unit(match.group("unit"))
        tolerance_unit = normalize_unit(match.group("tolerance_unit"))
        unit = value_unit or tolerance_unit or infer_unit(attribute)
        if unit is None and not include_unitless:
            continue
        unit = unit or "无单位"
        child = nearest_subattribute(field.value, match.start())
        merged_attribute = merge_attribute(attribute, child)
        facts.append(
            make_fact(
                attribute=merged_attribute,
                value=normalize_number(match.group("value")),
                unit=unit,
                operator="approx",
                raw_value=match.group(0),
                source_attribute=attribute,
            )
        )
        facts.append(
            make_fact(
                attribute=f"{merged_attribute}.允许误差",
                value=normalize_number(match.group("tolerance")),
                unit=tolerance_unit or unit,
                operator="plus_minus",
                raw_value=match.group(0),
                source_attribute=attribute,
            )
        )
        mark_span(occupied, match.start(), match.end())

    for match in NUMBER_WITH_OPTIONAL_UNIT_PATTERN.finditer(field.value):
        if overlaps(occupied, match.start(), match.end()):
            continue
        unit = normalize_unit(match.group("unit")) or infer_unit(attribute)
        if unit is None and not include_unitless:
            continue
        unit = unit or "无单位"
        child = nearest_subattribute(field.value, match.start())
        raw_value = match.group(0).strip()
        prefix = field.value[max(0, match.start() - 6) : match.start()]
        if "约" in prefix or "大约" in prefix or "左右" in field.value[match.end() : match.end() + 4]:
            operator = "approx"
        elif re.search(r"至少|最低|不低于|大于等于|≥", prefix):
            operator = "gte"
        elif re.search(r"最多|最高|不高于|不超过|小于等于|≤", prefix):
            operator = "lte"
        elif re.search(r"大于|超过|>", prefix):
            operator = "gt"
        elif re.search(r"小于|低于|<", prefix):
            operator = "lt"
        else:
            operator = "eq"
        facts.append(
            make_fact(
                attribute=merge_attribute(attribute, child),
                value=normalize_number(match.group("number")),
                unit=unit,
                operator=operator,
                raw_value=raw_value,
                source_attribute=attribute,
            )
        )

    # A document contributes at most once to the same logical key.
    unique: dict[IndexKey, NumericFact] = {}
    for fact in facts:
        unique.setdefault(fact.key, fact)
    return list(unique.values())


def split_inline_fields(line: str) -> list[MarkdownField]:
    matches = list(INLINE_FIELD_PATTERN.finditer(line))
    fields: list[MarkdownField] = []
    for index, match in enumerate(matches):
        value_start = match.end()
        value_end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        attribute = clean_attribute(match.group("attribute"))
        value = clean_field_value(line[value_start:value_end])
        fields.append(MarkdownField(attribute=attribute, value=value))
    return fields


def iter_markdown_fields(text: str, include_plain_fields: bool) -> Iterator[MarkdownField]:
    """
    Yield Markdown fields and attach continuation lines to the preceding field.

    Blank lines, headings, and fenced code blocks end the current field. A line
    containing several bold fields is split into independent fields.
    """
    current_attribute: str | None = None
    current_value_lines: list[str] = []
    fence_char: str | None = None
    fence_length = 0

    def flush() -> MarkdownField | None:
        nonlocal current_attribute, current_value_lines
        if current_attribute is None:
            return None
        field = MarkdownField(
            attribute=current_attribute,
            value=clean_field_value("\n".join(current_value_lines)),
        )
        current_attribute = None
        current_value_lines = []
        return field

    for raw_line in text.splitlines():
        fence_match = FENCE_PATTERN.match(raw_line)
        if fence_match:
            pending = flush()
            if pending:
                yield pending
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                fence_char = None
                fence_length = 0
            continue
        if fence_char is not None:
            continue

        if not raw_line.strip() or HEADING_PATTERN.match(raw_line):
            pending = flush()
            if pending:
                yield pending
            continue

        inline_fields = split_inline_fields(raw_line)
        if inline_fields:
            pending = flush()
            if pending:
                yield pending
            for field in inline_fields[:-1]:
                yield field
            current_attribute = inline_fields[-1].attribute
            current_value_lines = [inline_fields[-1].value]
            continue

        if current_attribute is not None:
            current_value_lines.append(raw_line.strip())
            continue

        if include_plain_fields:
            plain_match = PLAIN_FIELD_PATTERN.match(raw_line)
            if plain_match and re.search(r"\d", plain_match.group("value")):
                yield MarkdownField(
                    attribute=clean_attribute(plain_match.group("attribute")),
                    value=clean_field_value(plain_match.group("value")),
                )
                continue

    pending = flush()
    if pending:
        yield pending


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}, line {line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}, line {line_number}: expected a JSON object")
            if "id" not in record or not isinstance(record.get("text"), str):
                raise ValueError(
                    f"{path}, line {line_number}: expected id and string text fields"
                )
            yield line_number, record


def write_evidence(
    output_file: TextIO,
    document_id: Any,
    fact: NumericFact,
) -> None:
    output_file.write(
        json.dumps(
            {
                "document_id": document_id,
                "key": [fact.key.attribute, fact.key.value, fact.key.unit],
                "operator": fact.operator,
                "source_attribute": fact.source_attribute,
                "raw_value": fact.raw_value,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )


def build_inverted_index(
    input_path: Path,
    output_path: Path,
    evidence_path: Path | None,
    include_plain_fields: bool,
    include_unitless: bool,
    max_evidence_per_key: int,
) -> tuple[int, int, int]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and index output paths must be different")
    if evidence_path and input_path.resolve() == evidence_path.resolve():
        raise ValueError("input and evidence output paths must be different")

    postings: dict[IndexKey, set[Any]] = defaultdict(set)
    examples: dict[IndexKey, list[dict[str, Any]]] = defaultdict(list)
    document_count = 0
    fact_count = 0

    evidence_file: TextIO | None = None
    try:
        if evidence_path:
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_file = evidence_path.open("w", encoding="utf-8", newline="\n")

        for _, record in iter_jsonl(input_path):
            document_count += 1
            document_id = record["id"]
            document_keys: set[IndexKey] = set()

            for field in iter_markdown_fields(
                record["text"], include_plain_fields=include_plain_fields
            ):
                for fact in extract_numeric_facts(
                    field, include_unitless=include_unitless
                ):
                    if fact.key in document_keys:
                        continue
                    document_keys.add(fact.key)
                    postings[fact.key].add(document_id)
                    fact_count += 1

                    if len(examples[fact.key]) < max_evidence_per_key:
                        examples[fact.key].append(
                            {
                                "document_id": document_id,
                                "operator": fact.operator,
                                "raw_value": fact.raw_value,
                            }
                        )
                    if evidence_file:
                        write_evidence(evidence_file, document_id, fact)
    finally:
        if evidence_file:
            evidence_file.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for key in sorted(postings):
            document_ids = sorted(postings[key], key=lambda item: (str(type(item)), item))
            output_file.write(
                json.dumps(
                    {
                        "key": [key.attribute, key.value, key.unit],
                        "attribute": key.attribute,
                        "value": key.value,
                        "unit": key.unit,
                        "document_frequency": len(document_ids),
                        "document_ids": document_ids,
                        "examples": examples[key],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

    return document_count, fact_count, len(postings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract numeric facts from semi-structured Markdown fields and build "
            "an inverted index whose logical key is (attribute, value, unit)."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"input JSONL path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"index JSONL path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--evidence-output",
        type=Path,
        help="optional JSONL containing every extracted fact for auditing",
    )
    parser.add_argument(
        "--no-plain-fields",
        action="store_true",
        help="only parse **attribute**: value fields",
    )
    parser.add_argument(
        "--include-unitless",
        action="store_true",
        help=(
            "index numbers without explicit or inferred units as unit='无单位'; "
            "disabled by default to reduce false positives"
        ),
    )
    parser.add_argument(
        "--max-evidence-per-key",
        type=int,
        default=3,
        help="maximum evidence examples stored in each index entry (default: 3)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_evidence_per_key < 0:
        print("error: --max-evidence-per-key must be non-negative", file=sys.stderr)
        return 2

    try:
        document_count, fact_count, key_count = build_inverted_index(
            input_path=args.input,
            output_path=args.output,
            evidence_path=args.evidence_output,
            include_plain_fields=not args.no_plain_fields,
            include_unitless=args.include_unitless,
            max_evidence_per_key=args.max_evidence_per_key,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {document_count} documents, extracted {fact_count} document "
        f"facts, and wrote {key_count} index keys to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
