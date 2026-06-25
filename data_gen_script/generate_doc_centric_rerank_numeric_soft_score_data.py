#!/usr/bin/env python3
"""Generate numeric-focused soft-score rerank data from structured facts.

Data generation logic:
- Positive samples, score 1.0: the product category matches the query and all
  numeric constraints are satisfied by the current document.
- Numeric mismatch samples, score 0.7: the product category still matches, but
  at least one numeric constraint is not satisfied.
- Unit-conversion mismatch samples, score 0.7: the query uses a converted user
  unit such as kg/cm/TB, and the converted numeric requirement is not satisfied.
- Multi-condition samples: generate both fully satisfied multi-condition queries
  scored 1.0 and partially satisfied multi-condition queries scored 0.7.
- Category-mismatch samples, score 0.0: the query is generated from one product
  category but paired with a document from a different category.

This script intentionally does not construct object-mismatch samples. It also
does not emit the old "boundary_negative" sample type; numeric failures are
written as numeric_mismatch_negative, unit_conversion_mismatch_negative, or
partial_numeric_mismatch_negative.

The generator keeps the natural query number/unit behavior from V2:
- prefer user-facing units such as kg/cm/TB when they are easier to read;
- avoid tiny artificial offsets such as 1200.25g or 20.1mm;
- round query thresholds in a label-preserving direction;
- support common storage conversion such as 1024GB = 1TB.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_FACTS = PROJECT_DIR / "data" / "attribute" / "test_structured_facts.jsonl"
DEFAULT_DOCS = PROJECT_DIR / "data" / "processed_markdown_content.jsonl"
DEFAULT_TRAIN = PROJECT_DIR / "data" / "rerank_pointwise_numeric_soft_score" / "train.jsonl"
DEFAULT_TEST = PROJECT_DIR / "data" / "rerank_pointwise_numeric_soft_score" / "test.jsonl"
DEFAULT_STATS = PROJECT_DIR / "data" / "rerank_pointwise_numeric_soft_score" / "stats.json"

FULL_MATCH_SCORE = 1.0
PARTIAL_MATCH_SCORE = 0.7
NO_MATCH_SCORE = 0.0
NO_MATCH_NEGATIVE_TYPES = {"category_mismatch_negative"}
DEFAULT_SCORE_RATIOS = "1:0.30,0.7:0.50,0:0.20"
DEFAULT_PARTIAL_TYPE_RATIOS = (
    "numeric_mismatch_negative:0.45,"
    "partial_numeric_mismatch_negative:0.35,"
    "unit_conversion_mismatch_negative:0.20"
)

HIGHER_IS_BETTER = {
    "打印页数",
    "续航时间",
    "电池容量",
    "蓝牙版本",
    "质保期限",
    "保质期",
    "积分",
    "内存容量",
    "硬盘存储",
    "屏幕刷新率",
    "分辨率",
}
LOWER_IS_BETTER = {
    "重量",
    "碳粉重量",
    "长度",
    "宽度",
    "高度",
    "厚度",
    "直径",
    "深度",
    "蓝牙游戏时延",
    "时延",
}
RANGE_ATTRIBUTES = {
    "工作温度范围",
    "存放温度范围",
    "工作湿度范围",
    "存放湿度范围",
}
DATE_ATTRIBUTES = {"上市日期", "生产日期", "使用终止日期"}

OBJECT_MISMATCH_CANDIDATES = {
    "重量": ["包装", "整机含包装", "单耳机", "耳机", "充电盒"],
    "电池容量": ["单耳机", "耳机", "充电盒"],
    "续航时间": ["单耳机", "耳机", "配合充电盒"],
    "长度": ["包装", "机身"],
    "宽度": ["包装", "机身"],
    "高度": ["包装", "机身"],
    "厚度": ["包装", "机身"],
}


ValueType = Literal["number", "range", "date"]


@dataclass(frozen=True)
class Fact:
    raw_attribute: str
    normalized_attribute: str
    object: str
    value_type: ValueType
    value: int | float | str | None
    min_value: int | float | str | None
    max_value: int | float | str | None
    unit: str | None
    normalized_value: int | float | str | None
    normalized_min_value: int | float | str | None
    normalized_max_value: int | float | str | None
    normalized_unit: str | None
    modifier: str | None
    condition: dict[str, Any]
    evidence: str


@dataclass(frozen=True)
class DocumentFacts:
    doc_id: str
    title: str | None
    doc_text: str
    category: str
    facts: list[Fact]


@dataclass(frozen=True)
class Constraint:
    raw_attribute: str
    normalized_attribute: str
    object: str
    operator: str
    value: int | float | str | None
    min_value: int | float | str | None
    max_value: int | float | str | None
    unit: str | None
    condition: dict[str, Any]
    value_type: ValueType

    def to_json(self) -> dict[str, Any]:
        payload = {
            "raw_attribute": self.raw_attribute,
            "normalized_attribute": self.normalized_attribute,
            "object": self.object,
            "operator": self.operator,
            "unit": self.unit,
            "condition": self.condition,
            "value_type": self.value_type,
        }
        if self.value_type == "range":
            payload["min_value"] = self.min_value
            payload["max_value"] = self.max_value
        else:
            payload["value"] = self.value
        return payload


@dataclass(frozen=True)
class CandidateSample:
    query: str
    doc_id: str
    label: int
    sample_type: str
    negative_type: str | None
    constraints: list[Constraint]
    reason: str
    source_fact_indices: tuple[int, ...]


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}, line {line_number}: expected JSON object")
            yield value


def parse_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            number = float(stripped)
        except ValueError:
            return None
        return int(number) if number.is_integer() else number
    return None


def to_fact(raw: dict[str, Any]) -> Fact | None:
    value_type = raw.get("value_type")
    if value_type not in {"number", "range", "date"}:
        return None
    normalized_attribute = str(raw.get("normalized_attribute") or "").strip()
    if not normalized_attribute:
        return None
    normalized_unit = raw.get("normalized_unit") or raw.get("unit")
    if value_type != "date" and not normalized_unit:
        return None

    condition = raw.get("condition")
    if not isinstance(condition, dict):
        condition = {}

    return Fact(
        raw_attribute=str(raw.get("raw_attribute") or normalized_attribute),
        normalized_attribute=normalized_attribute,
        object=str(raw.get("object") or "商品").strip() or "商品",
        value_type=value_type,
        value=raw.get("value"),
        min_value=raw.get("min_value"),
        max_value=raw.get("max_value"),
        unit=raw.get("unit"),
        normalized_value=raw.get("normalized_value"),
        normalized_min_value=raw.get("normalized_min_value"),
        normalized_max_value=raw.get("normalized_max_value"),
        normalized_unit=normalized_unit,
        modifier=raw.get("modifier"),
        condition={str(k): v for k, v in condition.items()},
        evidence=str(raw.get("evidence") or ""),
    )


def load_fact_documents(path: Path) -> tuple[list[dict[str, Any]], set[str], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    doc_ids: set[str] = set()
    stats = {
        "input_fact_rows": 0,
        "rows_missing_doc_id": 0,
        "rows_empty_facts": 0,
    }
    for row in iter_jsonl(path):
        stats["input_fact_rows"] += 1
        if row.get("doc_id") is None:
            stats["rows_missing_doc_id"] += 1
            continue
        doc_id = str(row["doc_id"])
        facts = row.get("comparable_numeric_facts")
        if not isinstance(facts, list) or not facts:
            stats["rows_empty_facts"] += 1
            continue
        rows.append(row)
        doc_ids.add(doc_id)
    return rows, doc_ids, stats


def load_doc_texts(path: Path, wanted_doc_ids: set[str]) -> dict[str, str]:
    doc_texts: dict[str, str] = {}
    if not wanted_doc_ids:
        return doc_texts
    for row in iter_jsonl(path):
        doc_id = row.get("id")
        if doc_id is None:
            continue
        key = str(doc_id)
        if key in wanted_doc_ids and isinstance(row.get("text"), str):
            doc_texts[key] = row["text"]
            if len(doc_texts) == len(wanted_doc_ids):
                break
    return doc_texts


def infer_category(title: str | None, doc_text: str) -> str:
    text = f"{title or ''}\n{doc_text[:300]}"
    rules = [
        ("耳机", "耳机"),
        ("硒鼓", "硒鼓"),
        ("粉盒", "硒鼓"),
        ("墨盒", "墨盒"),
        ("碳粉", "耗材"),
        ("平板", "平板电脑"),
        ("笔记本", "笔记本电脑"),
        ("台式机", "台式电脑"),
        ("显示器", "显示器"),
        ("打印机", "打印机"),
        ("路由器", "路由器"),
        ("手机", "手机"),
        ("充电器", "充电器"),
        ("移动电源", "移动电源"),
        ("手表", "智能手表"),
        ("手环", "智能手环"),
        ("键盘", "键盘"),
        ("鼠标", "鼠标"),
    ]
    for needle, category in rules:
        if needle in text:
            return category
    return "商品"


def build_documents(
    fact_rows: list[dict[str, Any]],
    doc_texts: dict[str, str],
) -> tuple[list[DocumentFacts], dict[str, int]]:
    docs: list[DocumentFacts] = []
    stats = {
        "rows_missing_doc_text": 0,
        "rows_no_valid_facts": 0,
        "facts_skipped_generic_object": 0,
        "rows_skipped_generic_category": 0,
    }
    for row in fact_rows:
        doc_id = str(row["doc_id"])
        doc_text = row.get("doc_text")
        if not isinstance(doc_text, str):
            doc_text = doc_texts.get(doc_id)
        if not doc_text:
            stats["rows_missing_doc_text"] += 1
            continue

        parsed_facts = [
            fact
            for raw_fact in row.get("comparable_numeric_facts", [])
            if isinstance(raw_fact, dict)
            for fact in [to_fact(raw_fact)]
            if fact is not None
        ]
        stats["facts_skipped_generic_object"] += sum(
            1 for fact in parsed_facts if fact.object == "商品"
        )
        facts = [fact for fact in parsed_facts if fact.object != "商品"]
        if not facts:
            stats["rows_no_valid_facts"] += 1
            continue
        title = row.get("title") if isinstance(row.get("title"), str) else None
        category = infer_category(title, doc_text)
        if category == "商品":
            stats["rows_skipped_generic_category"] += 1
            continue
        docs.append(
            DocumentFacts(
                doc_id=doc_id,
                title=title,
                doc_text=doc_text,
                category=category,
                facts=facts,
            )
        )
    return docs, stats


def format_value(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def display_value(value: Any, unit: str | None) -> str:
    if unit:
        return f"{format_value(value)}{unit}"
    return format_value(value)


UNIT_ALIASES = {
    "克": "g",
    "千克": "kg",
    "公斤": "kg",
    "毫米": "mm",
    "厘米": "cm",
    "米": "m",
    "mins": "分钟",
    "min": "分钟",
    "minutes": "分钟",
    "minute": "分钟",
    "h": "小时",
    "hr": "小时",
    "hrs": "小时",
    "hour": "小时",
    "hours": "小时",
    "day": "天",
    "days": "天",
    "k": "KB",
    "kb": "KB",
    "K": "KB",
    "KB": "KB",
    "m": "m",
    "mb": "MB",
    "M": "MB",
    "MB": "MB",
    "gib": "GB",
    "gb": "GB",
    "G": "GB",
    "GB": "GB",
    "tib": "TB",
    "tb": "TB",
    "T": "TB",
    "TB": "TB",
    "w": "W",
    "W": "W",
    "kw": "kW",
    "KW": "kW",
    "kW": "kW",
    "mah": "mAh",
    "mAh": "mAh",
    "毫安时": "mAh",
    "wh": "Wh",
    "Wh": "Wh",
    "瓦时": "Wh",
}

UNIT_TO_BASE = {
    "g": ("weight", 1.0),
    "kg": ("weight", 1000.0),
    "mm": ("length", 1.0),
    "cm": ("length", 10.0),
    "m": ("length", 1000.0),
    "分钟": ("duration", 1.0 / 60.0),
    "小时": ("duration", 1.0),
    "天": ("duration", 24.0),
    "KB": ("storage", 1.0 / (1024.0 * 1024.0)),
    "MB": ("storage", 1.0 / 1024.0),
    "GB": ("storage", 1.0),
    "TB": ("storage", 1024.0),
    "W": ("power", 1.0),
    "kW": ("power", 1000.0),
}


def normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    stripped = str(unit).strip()
    if not stripped:
        return None
    return UNIT_ALIASES.get(stripped, stripped)


def clean_number(value: float, max_decimals: int = 6) -> int | float:
    if math.isclose(value, round(value), rel_tol=0, abs_tol=1e-9):
        return int(round(value))
    rounded = round(value, max_decimals)
    if math.isclose(rounded, round(rounded), rel_tol=0, abs_tol=1e-9):
        return int(round(rounded))
    return rounded


def decimal_places_needed(value: float, max_places: int = 2) -> int | None:
    for places in range(max_places + 1):
        if math.isclose(value, round(value, places), rel_tol=0, abs_tol=1e-9):
            return places
    return None


def is_readable_decimal(value: float, max_places: int = 2) -> bool:
    return decimal_places_needed(value, max_places=max_places) is not None


def convert_unit(value: int | float | None, from_unit: str | None, to_unit: str | None) -> float | None:
    if value is None:
        return None
    source_unit = normalize_unit(from_unit)
    target_unit = normalize_unit(to_unit)
    if source_unit == target_unit:
        return float(value)
    if not source_unit or not target_unit:
        return None

    source = UNIT_TO_BASE.get(source_unit)
    target = UNIT_TO_BASE.get(target_unit)
    if not source or not target or source[0] != target[0]:
        return None
    base_value = float(value) * source[1]
    return base_value / target[1]


def choose_user_unit(value: int | float, unit: str | None, attribute: str) -> str | None:
    normalized_unit = normalize_unit(unit)
    if not normalized_unit or normalized_unit not in UNIT_TO_BASE:
        return normalized_unit

    group = UNIT_TO_BASE[normalized_unit][0]

    def converted(target_unit: str) -> float | None:
        return convert_unit(value, normalized_unit, target_unit)

    if group == "weight":
        kg_value = converted("kg")
        if kg_value is not None and abs(kg_value) >= 1:
            return "kg"
        return "g"

    if group == "length":
        meter_value = converted("m")
        if meter_value is not None and abs(meter_value) >= 1:
            return "m"
        cm_value = converted("cm")
        if cm_value is not None and abs(cm_value) >= 1:
            return "cm"
        return "mm"

    if group == "duration":
        day_value = converted("天")
        if day_value is not None and abs(day_value) >= 2:
            return "天"
        hour_value = converted("小时")
        if hour_value is not None and abs(hour_value) >= 1:
            return "小时"
        return "分钟"

    if group == "storage":
        tb_value = converted("TB")
        if tb_value is not None and abs(tb_value) >= 1:
            return "TB"
        gb_value = converted("GB")
        if gb_value is not None and abs(gb_value) >= 1:
            return "GB"
        mb_value = converted("MB")
        if mb_value is not None and abs(mb_value) >= 1:
            return "MB"
        return "KB"

    if group == "power":
        kw_value = converted("kW")
        if kw_value is not None and abs(kw_value) >= 1:
            return "kW"
        return "W"

    return normalized_unit


def natural_round_step(value: float, unit: str | None, attribute: str) -> float:
    absolute = abs(value)
    normalized_unit = normalize_unit(unit)
    if absolute == 0:
        return 1.0

    if normalized_unit == "kg":
        if absolute < 2:
            return 0.1
        if absolute < 10:
            return 0.5
        return 1.0
    if normalized_unit == "g":
        if absolute < 100:
            return 1.0
        if absolute < 1000:
            return 10.0
        return 100.0
    if normalized_unit == "cm":
        if absolute < 10:
            return 0.5
        if absolute < 100:
            return 1.0
        return 5.0
    if normalized_unit == "mm":
        if absolute < 10:
            return 0.5
        if absolute < 100:
            return 1.0
        return 10.0
    if normalized_unit == "m":
        if absolute < 10:
            return 0.1
        return 1.0
    if normalized_unit == "小时":
        if absolute < 10:
            return 0.5
        if absolute < 100:
            return 1.0
        return 10.0
    if normalized_unit == "分钟":
        if absolute < 10:
            return 1.0
        if absolute < 60:
            return 5.0
        return 10.0
    if normalized_unit == "天":
        if absolute < 10:
            return 0.5
        return 1.0
    if normalized_unit in {"GB", "TB"}:
        if absolute < 8:
            return 0.5
        if absolute < 128:
            return 1.0
        if absolute < 1024:
            return 16.0
        return 128.0
    if normalized_unit in {"MB", "KB"}:
        if absolute < 128:
            return 1.0
        if absolute < 1024:
            return 16.0
        return 128.0
    if normalized_unit == "mAh" or attribute == "电池容量":
        if absolute < 100:
            return 10.0
        if absolute < 1000:
            return 50.0
        return 100.0
    if normalized_unit == "Wh":
        if absolute < 10:
            return 0.5
        if absolute < 100:
            return 5.0
        return 10.0
    if normalized_unit in {"W", "kW"}:
        if absolute < 10:
            return 0.5
        if absolute < 100:
            return 5.0
        if absolute < 1000:
            return 10.0
        return 100.0
    if normalized_unit in {"%", "％"}:
        if absolute < 10:
            return 0.5
        return 1.0
    if attribute in {"打印页数", "积分"} or normalized_unit in {"页", "张", "次"}:
        if absolute < 100:
            return 1.0
        if absolute < 1000:
            return 10.0
        if absolute < 10000:
            return 100.0
        return 1000.0
    if absolute < 10:
        return 0.5
    if absolute < 100:
        return 1.0
    if absolute < 1000:
        return 10.0
    return 100.0


def round_threshold(value: float, operator: str, unit: str | None, attribute: str) -> int | float:
    if operator == "=":
        return clean_number(value)
    step = natural_round_step(value, unit, attribute)
    quotient = value / step
    if operator in {">=", "<"}:
        rounded = math.floor(quotient + 1e-12) * step
    elif operator in {">", "<="}:
        rounded = math.ceil(quotient - 1e-12) * step
    else:
        rounded = value
    if value > 0 and rounded <= 0:
        rounded = value
    return clean_number(rounded)


def make_query_number(
    value: int | float,
    unit: str | None,
    attribute: str,
    operator: str,
) -> tuple[int | float, str | None]:
    display_unit = choose_user_unit(value, unit, attribute)
    converted = convert_unit(value, unit, display_unit) if display_unit else float(value)
    if converted is None:
        display_unit = normalize_unit(unit)
        converted = float(value)
    return round_threshold(converted, operator, display_unit, attribute), display_unit


def date_key(value: str) -> tuple[int, int, int]:
    match = re.match(r"^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?$", value)
    if not match:
        return (0, 0, 0)
    year = int(match.group(1))
    month = int(match.group(2) or 1)
    day = int(match.group(3) or 1)
    return (year, month, day)


def compare_values(left: Any, operator: str, right: Any, value_type: ValueType) -> bool:
    if value_type == "date":
        left_key = date_key(str(left))
        right_key = date_key(str(right))
        if operator == "=":
            return left_key == right_key
        if operator == ">=":
            return left_key >= right_key
        if operator == ">":
            return left_key > right_key
        if operator == "<=":
            return left_key <= right_key
        if operator == "<":
            return left_key < right_key
        return False

    left_number = parse_number(left)
    right_number = parse_number(right)
    if left_number is None or right_number is None:
        return False
    if operator == "=":
        return float(left_number) == float(right_number)
    if operator == ">=":
        return float(left_number) >= float(right_number)
    if operator == ">":
        return float(left_number) > float(right_number)
    if operator == "<=":
        return float(left_number) <= float(right_number)
    if operator == "<":
        return float(left_number) < float(right_number)
    return False


def condition_matches(fact_condition: dict[str, Any], query_condition: dict[str, Any]) -> bool:
    return fact_condition == query_condition


def fact_matches_constraint(fact: Fact, constraint: Constraint) -> bool:
    if fact.normalized_attribute != constraint.normalized_attribute:
        return False
    if fact.object != constraint.object:
        return False
    if not condition_matches(fact.condition, constraint.condition):
        return False

    if constraint.value_type == "range":
        fact_min = parse_number(fact.normalized_min_value)
        fact_max = parse_number(fact.normalized_max_value)
        query_min = parse_number(constraint.min_value)
        query_max = parse_number(constraint.max_value)
        if None in {fact_min, fact_max, query_min, query_max}:
            return False
        fact_min = convert_unit(fact_min, fact.normalized_unit, constraint.unit)
        fact_max = convert_unit(fact_max, fact.normalized_unit, constraint.unit)
        if fact_min is None or fact_max is None:
            return False
        if constraint.operator == "covers":
            return float(fact_min) <= float(query_min) and float(fact_max) >= float(query_max)
        if constraint.operator == "inside":
            return float(fact_min) >= float(query_min) and float(fact_max) <= float(query_max)
        return False

    value = fact.normalized_value if fact.value_type != "range" else None
    if value is None:
        return False
    if fact.value_type == "number":
        number = parse_number(value)
        converted = convert_unit(number, fact.normalized_unit, constraint.unit)
        if converted is None:
            return False
        value = converted
    return compare_values(value, constraint.operator, constraint.value, constraint.value_type)


def doc_satisfies(doc: DocumentFacts, constraints: Iterable[Constraint]) -> bool:
    for constraint in constraints:
        if not any(fact_matches_constraint(fact, constraint) for fact in doc.facts):
            return False
    return True


def preferred_positive_operator(attribute: str) -> str:
    if attribute in LOWER_IS_BETTER:
        return "<="
    if attribute in DATE_ATTRIBUTES:
        return ">="
    return ">="


def boundary_negative_operator(attribute: str) -> str:
    if attribute in LOWER_IS_BETTER:
        return "<"
    if attribute in DATE_ATTRIBUTES:
        return ">"
    return ">"


def exact_positive_operator(attribute: str) -> str:
    if attribute in {"蓝牙版本"}:
        return "="
    return preferred_positive_operator(attribute)


def make_constraint(fact: Fact, operator: str) -> Constraint | None:
    if fact.value_type == "range":
        min_value = parse_number(fact.normalized_min_value)
        max_value = parse_number(fact.normalized_max_value)
        if min_value is None or max_value is None:
            return None
        max_abs = max(abs(float(min_value)), abs(float(max_value)))
        display_unit = choose_user_unit(max_abs, fact.normalized_unit, fact.normalized_attribute)
        display_min = convert_unit(min_value, fact.normalized_unit, display_unit)
        display_max = convert_unit(max_value, fact.normalized_unit, display_unit)
        if display_min is None or display_max is None:
            display_unit = normalize_unit(fact.normalized_unit)
            display_min = float(min_value)
            display_max = float(max_value)
        return Constraint(
            raw_attribute=fact.raw_attribute,
            normalized_attribute=fact.normalized_attribute,
            object=fact.object,
            operator="covers",
            value=None,
            min_value=clean_number(display_min),
            max_value=clean_number(display_max),
            unit=display_unit,
            condition=fact.condition,
            value_type="range",
        )

    value = fact.normalized_value
    if fact.value_type == "number":
        value = parse_number(value)
    if value is None:
        return None
    if fact.value_type == "number":
        value, unit = make_query_number(
            value=value,
            unit=fact.normalized_unit,
            attribute=fact.normalized_attribute,
            operator=operator,
        )
    else:
        unit = normalize_unit(fact.normalized_unit)
    return Constraint(
        raw_attribute=fact.raw_attribute,
        normalized_attribute=fact.normalized_attribute,
        object=fact.object,
        operator=operator,
        value=value,
        min_value=None,
        max_value=None,
        unit=unit,
        condition=fact.condition,
        value_type=fact.value_type,
    )


def operator_phrase(operator: str, attribute: str, after_value: bool = False) -> str:
    if after_value:
        return {
            ">=": "及以上",
            ">": "以上",
            "<=": "及以下",
            "<": "以下",
            "=": "",
        }[operator]
    if attribute in DATE_ATTRIBUTES:
        return {
            ">=": "不早于",
            ">": "晚于",
            "<=": "不晚于",
            "<": "早于",
            "=": "为",
        }[operator]
    return {
        ">=": "不少于",
        ">": "大于",
        "<=": "不超过",
        "<": "低于",
        "=": "为",
    }[operator]


def operator_phrase_variants(
    operator: str,
    attribute: str,
    after_value: bool = False,
) -> list[str]:
    if after_value:
        if attribute in DATE_ATTRIBUTES:
            return {
                ">=": ["及以后"],
                ">": ["以后"],
                "<=": ["及以前"],
                "<": ["以前"],
                "=": [""],
            }[operator]
        return {
            ">=": ["及以上"],
            ">": ["以上"],
            "<=": ["及以下", "以内"],
            "<": ["以下"],
            "=": [""],
        }[operator]
    if attribute in DATE_ATTRIBUTES:
        return {
            ">=": ["不早于", "晚于或等于"],
            ">": ["晚于"],
            "<=": ["不晚于", "早于或等于"],
            "<": ["早于"],
            "=": ["为", "等于"],
        }[operator]
    return {
        ">=": ["不少于", "不低于", "至少", "达到"],
        ">": ["大于", "超过", "高于"],
        "<=": ["不超过", "不高于", "最多", "控制在"],
        "<": ["低于", "小于", "不到"],
        "=": ["为", "等于", "是"],
    }[operator]


def condition_phrase(condition: dict[str, Any]) -> str:
    if not condition:
        return ""
    parts: list[str] = []
    mode = condition.get("模式")
    if mode:
        parts.append(f"{mode}模式下")
    noise = condition.get("降噪")
    if noise == "开":
        parts.append("降噪开启时")
    elif noise == "关":
        parts.append("降噪关闭时")
    scene = condition.get("使用场景")
    method = condition.get("使用方式")
    if method:
        parts.append(str(method))
    if scene:
        parts.append(str(scene))

    used_keys = {"模式", "降噪", "使用场景", "使用方式"}
    for key, value in sorted(condition.items()):
        if key in used_keys:
            continue
        parts.append(f"{key}{value}")
    if not parts:
        return ""
    return "，".join(parts)


def attribute_phrase(constraint: Constraint) -> str:
    attr = (
        constraint.raw_attribute
        if constraint.normalized_attribute == "其他可比数值属性"
        else constraint.normalized_attribute
    )
    normalized_attr = constraint.normalized_attribute
    obj = constraint.object
    object_prefix = "" if obj == "商品" else obj
    condition = condition_phrase(constraint.condition)

    if normalized_attr == "重量":
        phrase = f"{object_prefix}重量"
    elif normalized_attr in {"长度", "宽度", "高度", "厚度", "直径", "深度"}:
        phrase = f"{object_prefix}{attr}"
    elif normalized_attr == "续航时间":
        prefix = condition or object_prefix
        phrase = f"{prefix}续航"
    elif normalized_attr == "电池容量":
        phrase = f"{object_prefix}电池容量"
    elif normalized_attr in {"蓝牙游戏时延", "时延", "蓝牙版本"}:
        phrase = attr
    elif normalized_attr in RANGE_ATTRIBUTES:
        phrase = attr
    elif obj and obj != "商品":
        if attr.startswith(obj) or normalized_attr.startswith(obj):
            phrase = attr
        else:
            phrase = f"{obj}{attr}"
    else:
        phrase = attr

    if condition and attr != "续航时间":
        phrase = f"{condition}条件下的{phrase}"
    return phrase


def render_constraint_query_part(
    constraint: Constraint,
    rng: random.Random | None = None,
) -> str:
    attr_phrase = attribute_phrase(constraint)
    if constraint.value_type == "range":
        min_value = display_value(constraint.min_value, constraint.unit)
        max_value = display_value(constraint.max_value, constraint.unit)
        if rng is not None:
            templates = [
                f"{attr_phrase}覆盖{min_value}到{max_value}",
                f"{attr_phrase}支持{min_value}到{max_value}",
                f"{attr_phrase}范围包含{min_value}到{max_value}",
                f"{attr_phrase}在{min_value}到{max_value}之间",
            ]
            return rng.choice(templates)
        return (
            f"{attr_phrase}覆盖"
            f"{min_value}到"
            f"{max_value}"
        )
    value = display_value(constraint.value, constraint.unit)
    if (
        rng is not None
        and constraint.value_type == "number"
        and constraint.operator in {">=", "<="}
        and rng.random() < 0.35
    ):
        phrase = rng.choice(
            operator_phrase_variants(
                constraint.operator,
                constraint.normalized_attribute,
                after_value=True,
            )
        )
        return f"{attr_phrase}{value}{phrase}"
    phrase = (
        rng.choice(operator_phrase_variants(constraint.operator, constraint.normalized_attribute))
        if rng is not None
        else operator_phrase(constraint.operator, constraint.normalized_attribute)
    )
    if constraint.operator == "=":
        return f"{attr_phrase}{phrase}{value}"
    return f"{attr_phrase}{phrase}{value}"


def join_query_parts(parts: list[str], rng: random.Random) -> str:
    if len(parts) <= 1:
        return parts[0] if parts else ""
    if len(parts) == 2:
        first, second = parts
        templates = [
            f"{first}，{second}",
            f"{first}且{second}",
            f"{first}，并且{second}",
            f"{first}，同时{second}",
            f"{first}、{second}",
        ]
        return rng.choice(templates)
    separators = ["、", "，"]
    separator = rng.choice(separators)
    return separator.join(parts)


def render_query(constraints: list[Constraint], category: str, rng: random.Random) -> str:
    parts = [render_constraint_query_part(constraint, rng=rng) for constraint in constraints]
    joined = join_query_parts(parts, rng)
    if len(constraints) == 1:
        templates = [
            f"有没有{joined}的{category}？",
            f"想找一款{joined}的{category}。",
            f"帮我找{joined}的{category}。",
            f"需要{joined}的{category}。",
            f"筛选一下{joined}的{category}。",
            f"{category}里有没有{joined}的？",
            f"有没有{category}满足{joined}？",
            f"找{category}，要求{joined}。",
            f"我想要{category}，要求{joined}。",
            f"{category}要求{joined}，有合适的吗？",
        ]
    else:
        templates = [
            f"有没有同时满足{joined}的{category}？",
            f"想找一款{joined}的{category}。",
            f"帮我找{joined}的{category}。",
            f"需要同时满足{joined}的{category}。",
            f"筛选一下{joined}的{category}。",
            f"{category}里有没有同时满足{joined}的？",
            f"有没有{category}同时满足{joined}？",
            f"找{category}，要求{joined}。",
            f"我想要{category}，要求{joined}。",
            f"{category}要求{joined}，有合适的吗？",
        ]
    return rng.choice(templates)


def reason_for(label: int, constraints: list[Constraint], doc: DocumentFacts) -> str:
    rendered = "，".join(render_constraint_query_part(constraint) for constraint in constraints)
    if label == 1:
        return f"当前文档明确满足：{rendered}"
    return f"当前文档不满足全部约束：{rendered}"


def relevance_score_for(
    sample: CandidateSample,
    full_match_score: float,
    partial_match_score: float,
    no_match_score: float,
) -> float:
    if sample.label == 1:
        return full_match_score
    if sample.negative_type in NO_MATCH_NEGATIVE_TYPES:
        return no_match_score
    return partial_match_score


def label_text_for_score(score: float, full_match_score: float, no_match_score: float) -> str:
    if math.isclose(score, full_match_score, rel_tol=0, abs_tol=1e-9):
        return "yes"
    if math.isclose(score, no_match_score, rel_tol=0, abs_tol=1e-9):
        return "no"
    return "partial"


def alternate_unit(value: int | float | str | None, unit: str | None) -> tuple[int | float, str] | None:
    number = parse_number(value)
    if number is None or not unit:
        return None
    normalized_unit = normalize_unit(unit)
    candidates_by_unit = {
        "g": ["kg"],
        "kg": ["g"],
        "mm": ["cm", "m"],
        "cm": ["mm", "m"],
        "m": ["cm"],
        "分钟": ["小时"],
        "小时": ["天", "分钟"],
        "天": ["小时"],
        "MB": ["GB"],
        "GB": ["TB", "MB"],
        "TB": ["GB"],
        "W": ["kW"],
        "kW": ["W"],
    }
    for target_unit in candidates_by_unit.get(normalized_unit or "", []):
        converted = convert_unit(number, normalized_unit, target_unit)
        if converted is None:
            continue
        if not is_readable_decimal(converted, 2):
            continue
        if math.isclose(converted, float(number), rel_tol=0, abs_tol=1e-9):
            continue
        return (clean_number(converted), target_unit)
    return None


def condition_variant(condition: dict[str, Any]) -> dict[str, Any] | None:
    if not condition:
        return None
    variant = dict(condition)
    if variant.get("降噪") == "开":
        variant["降噪"] = "关"
        return variant
    if variant.get("降噪") == "关":
        variant["降噪"] = "开"
        return variant
    if variant.get("使用场景") == "聆听音乐":
        variant["使用场景"] = "语音通话"
        return variant
    if variant.get("使用场景") == "语音通话":
        variant["使用场景"] = "聆听音乐"
        return variant
    if variant.get("使用方式") == "单次充电":
        variant["使用方式"] = "配合充电盒"
        return variant
    if variant.get("使用方式") == "配合充电盒":
        variant["使用方式"] = "单次充电"
        return variant
    if variant.get("模式") == "声音质量优先":
        variant["模式"] = "连接稳定优先"
        return variant
    if variant.get("模式") == "连接稳定优先":
        variant["模式"] = "声音质量优先"
        return variant
    return None


def object_variant(fact: Fact, doc: DocumentFacts) -> str | None:
    candidates = OBJECT_MISMATCH_CANDIDATES.get(fact.normalized_attribute, [])
    existing_objects = {
        item.object
        for item in doc.facts
        if item.normalized_attribute == fact.normalized_attribute
    }
    for candidate in candidates:
        if candidate != fact.object:
            return candidate
    if existing_objects:
        for candidate in sorted(existing_objects):
            if candidate != fact.object:
                return candidate
    return None


def legacy_single_fact_candidates_disabled(
    doc: DocumentFacts,
    fact: Fact,
    fact_index: int,
    rng: random.Random,
) -> list[CandidateSample]:
    candidates: list[CandidateSample] = []

    positive_operator = exact_positive_operator(fact.normalized_attribute)
    positive_constraint = make_constraint(fact, positive_operator)
    if positive_constraint and doc_satisfies(doc, [positive_constraint]):
        candidates.append(
            CandidateSample(
                query=render_query([positive_constraint], doc.category, rng),
                doc_id=doc.doc_id,
                label=1,
                sample_type="positive",
                negative_type=None,
                constraints=[positive_constraint],
                reason=reason_for(1, [positive_constraint], doc),
                source_fact_indices=(fact_index,),
            )
        )

    negative_operator = boundary_negative_operator(fact.normalized_attribute)
    negative_constraint = make_constraint(fact, negative_operator)
    if negative_constraint and not doc_satisfies(doc, [negative_constraint]):
        candidates.append(
            CandidateSample(
                query=render_query([negative_constraint], doc.category, rng),
                doc_id=doc.doc_id,
                label=0,
                sample_type="hard_negative",
                negative_type="numeric_mismatch_negative",
                constraints=[negative_constraint],
                reason=reason_for(0, [negative_constraint], doc),
                source_fact_indices=(fact_index,),
            )
        )

    if fact.value_type == "number":
        alternate = alternate_unit(fact.normalized_value, fact.normalized_unit)
        if alternate:
            alt_value, alt_unit = alternate
            unit_constraint = Constraint(
                raw_attribute=fact.raw_attribute,
                normalized_attribute=fact.normalized_attribute,
                object=fact.object,
                operator=negative_operator,
                value=alt_value,
                min_value=None,
                max_value=None,
                unit=alt_unit,
                condition=fact.condition,
                value_type="number",
            )
            if not doc_satisfies(doc, [unit_constraint]):
                candidates.append(
                    CandidateSample(
                        query=render_query([unit_constraint], doc.category, rng),
                        doc_id=doc.doc_id,
                        label=0,
                        sample_type="hard_negative",
                        negative_type="unit_conversion_mismatch_negative",
                        constraints=[unit_constraint],
                        reason=(
                            f"当前文档对应标准化数值为"
                            f"{display_value(fact.normalized_value, fact.normalized_unit)}，"
                            f"不满足{render_constraint_query_part(unit_constraint)}"
                        ),
                        source_fact_indices=(fact_index,),
                    )
                )

    variant_object = object_variant(fact, doc)
    if positive_constraint and variant_object:
        object_constraint = Constraint(
            raw_attribute=positive_constraint.raw_attribute,
            normalized_attribute=positive_constraint.normalized_attribute,
            object=variant_object,
            operator=positive_constraint.operator,
            value=positive_constraint.value,
            min_value=positive_constraint.min_value,
            max_value=positive_constraint.max_value,
            unit=positive_constraint.unit,
            condition=positive_constraint.condition,
            value_type=positive_constraint.value_type,
        )
        if not doc_satisfies(doc, [object_constraint]):
            candidates.append(
                CandidateSample(
                    query=render_query([object_constraint], doc.category, rng),
                    doc_id=doc.doc_id,
                    label=0,
                    sample_type="hard_negative",
                    negative_type="legacy_disabled_object_mismatch_negative",
                    constraints=[object_constraint],
                    reason=(
                        f"当前文档该事实对象为{fact.object}，"
                        f"不等于查询对象{variant_object}"
                    ),
                    source_fact_indices=(fact_index,),
                )
            )

    variant_condition = condition_variant(fact.condition)
    if positive_constraint and variant_condition:
        condition_constraint = Constraint(
            raw_attribute=positive_constraint.raw_attribute,
            normalized_attribute=positive_constraint.normalized_attribute,
            object=positive_constraint.object,
            operator=positive_constraint.operator,
            value=positive_constraint.value,
            min_value=positive_constraint.min_value,
            max_value=positive_constraint.max_value,
            unit=positive_constraint.unit,
            condition=variant_condition,
            value_type=positive_constraint.value_type,
        )
        if not doc_satisfies(doc, [condition_constraint]):
            candidates.append(
                CandidateSample(
                    query=render_query([condition_constraint], doc.category, rng),
                    doc_id=doc.doc_id,
                    label=0,
                    sample_type="hard_negative",
                    negative_type="legacy_disabled_condition_mismatch_negative",
                    constraints=[condition_constraint],
                    reason="当前文档没有满足该条件组合的对应数值事实",
                    source_fact_indices=(fact_index,),
                )
            )

    return candidates


def single_fact_candidates(
    doc: DocumentFacts,
    fact: Fact,
    fact_index: int,
    rng: random.Random,
) -> list[CandidateSample]:
    candidates: list[CandidateSample] = []

    positive_operator = exact_positive_operator(fact.normalized_attribute)
    positive_constraint = make_constraint(fact, positive_operator)
    if positive_constraint and doc_satisfies(doc, [positive_constraint]):
        candidates.append(
            CandidateSample(
                query=render_query([positive_constraint], doc.category, rng),
                doc_id=doc.doc_id,
                label=1,
                sample_type="positive",
                negative_type=None,
                constraints=[positive_constraint],
                reason=reason_for(1, [positive_constraint], doc),
                source_fact_indices=(fact_index,),
            )
        )

    numeric_mismatch_operator = boundary_negative_operator(fact.normalized_attribute)
    numeric_mismatch_constraint = make_constraint(fact, numeric_mismatch_operator)
    if numeric_mismatch_constraint and not doc_satisfies(doc, [numeric_mismatch_constraint]):
        candidates.append(
            CandidateSample(
                query=render_query([numeric_mismatch_constraint], doc.category, rng),
                doc_id=doc.doc_id,
                label=0,
                sample_type="hard_negative",
                negative_type="numeric_mismatch_negative",
                constraints=[numeric_mismatch_constraint],
                reason=reason_for(0, [numeric_mismatch_constraint], doc),
                source_fact_indices=(fact_index,),
            )
        )

    if fact.value_type == "number":
        alternate = alternate_unit(fact.normalized_value, fact.normalized_unit)
        if alternate:
            alt_value, alt_unit = alternate
            unit_constraint = Constraint(
                raw_attribute=fact.raw_attribute,
                normalized_attribute=fact.normalized_attribute,
                object=fact.object,
                operator=numeric_mismatch_operator,
                value=alt_value,
                min_value=None,
                max_value=None,
                unit=alt_unit,
                condition=fact.condition,
                value_type="number",
            )
            if not doc_satisfies(doc, [unit_constraint]):
                candidates.append(
                    CandidateSample(
                        query=render_query([unit_constraint], doc.category, rng),
                        doc_id=doc.doc_id,
                        label=0,
                        sample_type="hard_negative",
                        negative_type="unit_conversion_mismatch_negative",
                        constraints=[unit_constraint],
                        reason=reason_for(0, [unit_constraint], doc),
                        source_fact_indices=(fact_index,),
                    )
                )

    return candidates


def legacy_multi_fact_candidates_disabled(
    doc: DocumentFacts,
    rng: random.Random,
    max_pairs: int,
    max_triples: int,
) -> list[CandidateSample]:
    usable: list[tuple[int, Constraint]] = []
    for index, fact in enumerate(doc.facts):
        constraint = make_constraint(fact, preferred_positive_operator(fact.normalized_attribute))
        if constraint and doc_satisfies(doc, [constraint]):
            usable.append((index, constraint))

    rng.shuffle(usable)
    candidates: list[CandidateSample] = []

    for pair in combinations_limited(usable, 2, max_pairs):
        constraints = [pair[0][1], pair[1][1]]
        if doc_satisfies(doc, constraints):
            candidates.append(
                CandidateSample(
                    query=render_query(constraints, doc.category, rng),
                    doc_id=doc.doc_id,
                    label=1,
                    sample_type="positive",
                    negative_type=None,
                    constraints=constraints,
                    reason=reason_for(1, constraints, doc),
                    source_fact_indices=(pair[0][0], pair[1][0]),
                )
            )

        negative_fact = doc.facts[pair[1][0]]
        negative_constraint = make_constraint(
            negative_fact,
            boundary_negative_operator(negative_fact.normalized_attribute),
        )
        if negative_constraint:
            mixed_constraints = [pair[0][1], negative_constraint]
            if not doc_satisfies(doc, mixed_constraints):
                candidates.append(
                    CandidateSample(
                        query=render_query(mixed_constraints, doc.category, rng),
                        doc_id=doc.doc_id,
                        label=0,
                        sample_type="hard_negative",
                        negative_type="legacy_disabled_partial_match_negative",
                        constraints=mixed_constraints,
                        reason=reason_for(0, mixed_constraints, doc),
                        source_fact_indices=(pair[0][0], pair[1][0]),
                    )
                )

    for triple in combinations_limited(usable, 3, max_triples):
        constraints = [triple[0][1], triple[1][1], triple[2][1]]
        if doc_satisfies(doc, constraints):
            candidates.append(
                CandidateSample(
                    query=render_query(constraints, doc.category, rng),
                    doc_id=doc.doc_id,
                    label=1,
                    sample_type="positive",
                    negative_type=None,
                    constraints=constraints,
                    reason=reason_for(1, constraints, doc),
                    source_fact_indices=tuple(item[0] for item in triple),
                )
            )
    return candidates


def multi_fact_candidates(
    doc: DocumentFacts,
    rng: random.Random,
    max_pairs: int,
    max_triples: int,
) -> list[CandidateSample]:
    usable: list[tuple[int, Constraint]] = []
    for index, fact in enumerate(doc.facts):
        constraint = make_constraint(fact, preferred_positive_operator(fact.normalized_attribute))
        if constraint and doc_satisfies(doc, [constraint]):
            usable.append((index, constraint))

    rng.shuffle(usable)
    candidates: list[CandidateSample] = []

    for pair in combinations_limited(usable, 2, max_pairs):
        constraints = [pair[0][1], pair[1][1]]
        if doc_satisfies(doc, constraints):
            candidates.append(
                CandidateSample(
                    query=render_query(constraints, doc.category, rng),
                    doc_id=doc.doc_id,
                    label=1,
                    sample_type="positive",
                    negative_type=None,
                    constraints=constraints,
                    reason=reason_for(1, constraints, doc),
                    source_fact_indices=(pair[0][0], pair[1][0]),
                )
            )

        negative_fact = doc.facts[pair[1][0]]
        negative_constraint = make_constraint(
            negative_fact,
            boundary_negative_operator(negative_fact.normalized_attribute),
        )
        if negative_constraint:
            mixed_constraints = [pair[0][1], negative_constraint]
            if not doc_satisfies(doc, mixed_constraints):
                candidates.append(
                    CandidateSample(
                        query=render_query(mixed_constraints, doc.category, rng),
                        doc_id=doc.doc_id,
                        label=0,
                        sample_type="hard_negative",
                        negative_type="partial_numeric_mismatch_negative",
                        constraints=mixed_constraints,
                        reason=reason_for(0, mixed_constraints, doc),
                        source_fact_indices=(pair[0][0], pair[1][0]),
                    )
                )

    for triple in combinations_limited(usable, 3, max_triples):
        constraints = [triple[0][1], triple[1][1], triple[2][1]]
        if doc_satisfies(doc, constraints):
            candidates.append(
                CandidateSample(
                    query=render_query(constraints, doc.category, rng),
                    doc_id=doc.doc_id,
                    label=1,
                    sample_type="positive",
                    negative_type=None,
                    constraints=constraints,
                    reason=reason_for(1, constraints, doc),
                    source_fact_indices=tuple(item[0] for item in triple),
                )
            )

        negative_fact = doc.facts[triple[-1][0]]
        negative_constraint = make_constraint(
            negative_fact,
            boundary_negative_operator(negative_fact.normalized_attribute),
        )
        if negative_constraint:
            mixed_constraints = [triple[0][1], triple[1][1], negative_constraint]
            if not doc_satisfies(doc, mixed_constraints):
                candidates.append(
                    CandidateSample(
                        query=render_query(mixed_constraints, doc.category, rng),
                        doc_id=doc.doc_id,
                        label=0,
                        sample_type="hard_negative",
                        negative_type="partial_numeric_mismatch_negative",
                        constraints=mixed_constraints,
                        reason=reason_for(0, mixed_constraints, doc),
                        source_fact_indices=(triple[0][0], triple[1][0], triple[-1][0]),
                    )
                )
    return candidates


def combinations_limited(
    items: list[tuple[int, Constraint]],
    size: int,
    limit: int,
) -> Iterator[tuple[tuple[int, Constraint], ...]]:
    count = 0
    length = len(items)
    if size == 2:
        for i in range(length):
            for j in range(i + 1, length):
                yield (items[i], items[j])
                count += 1
                if count >= limit:
                    return
    elif size == 3:
        for i in range(length):
            for j in range(i + 1, length):
                for k in range(j + 1, length):
                    yield (items[i], items[j], items[k])
                    count += 1
                    if count >= limit:
                        return


def dedupe_candidates(candidates: list[CandidateSample]) -> list[CandidateSample]:
    seen: set[str] = set()
    deduped: list[CandidateSample] = []
    for candidate in candidates:
        signature = json.dumps(
            {
                "query": candidate.query,
                "label": candidate.label,
                "constraints": [constraint.to_json() for constraint in candidate.constraints],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append(candidate)
    return deduped


def select_doc_samples(
    doc: DocumentFacts,
    rng: random.Random,
    min_samples_per_doc: int,
    max_samples_per_doc: int,
    max_pairs: int,
    max_triples: int,
) -> list[CandidateSample]:
    candidates: list[CandidateSample] = []
    fact_indices = list(range(len(doc.facts)))
    rng.shuffle(fact_indices)

    for fact_index in fact_indices:
        candidates.extend(single_fact_candidates(doc, doc.facts[fact_index], fact_index, rng))

    candidates.extend(multi_fact_candidates(doc, rng, max_pairs=max_pairs, max_triples=max_triples))
    candidates = dedupe_candidates(candidates)
    candidates = [
        sample
        for sample in candidates
        if "商品" not in sample.query
        and all(constraint.object != "商品" for constraint in sample.constraints)
    ]
    positives = [sample for sample in candidates if sample.label == 1]
    negatives = [sample for sample in candidates if sample.label == 0]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    if not positives and not negatives:
        return []

    target_count = min(max_samples_per_doc, len(candidates))
    target_count = max(min_samples_per_doc, target_count)
    target_count = min(target_count, len(candidates))

    positive_target = max(1, round(target_count * 0.4)) if positives else 0
    negative_target = target_count - positive_target
    selected = positives[:positive_target] + negatives[:negative_target]

    if len(selected) < target_count:
        remainder = positives[positive_target:] + negatives[negative_target:]
        selected.extend(remainder[: target_count - len(selected)])

    rng.shuffle(selected)
    return selected


def choose_easy_negative_doc(
    source_doc: DocumentFacts,
    constraints: list[Constraint],
    docs: list[DocumentFacts],
    allowed_doc_ids: set[str],
    rng: random.Random,
) -> DocumentFacts | None:
    candidates = [
        doc
        for doc in docs
        if doc.doc_id in allowed_doc_ids
        and doc.doc_id != source_doc.doc_id
        and doc.category != source_doc.category
        and not doc_satisfies(doc, constraints)
    ]
    if not candidates:
        return None
    return rng.choice(candidates)


def easy_negative_samples(
    source_doc: DocumentFacts,
    selected_samples: list[CandidateSample],
    docs: list[DocumentFacts],
    allowed_doc_ids: set[str],
    rng: random.Random,
    max_easy_negatives: int,
    easy_negative_ratio: float,
) -> list[tuple[CandidateSample, DocumentFacts]]:
    if max_easy_negatives <= 0 or easy_negative_ratio <= 0:
        return []
    positives = [sample for sample in selected_samples if sample.label == 1]
    if not positives:
        return []
    rng.shuffle(positives)
    target_count = min(max_easy_negatives, max(1, round(len(positives) * easy_negative_ratio)))
    easy_samples: list[tuple[CandidateSample, DocumentFacts]] = []
    seen_target_doc_ids: set[str] = set()
    for positive in positives:
        if len(easy_samples) >= target_count:
            break
        target_doc = choose_easy_negative_doc(
            source_doc=source_doc,
            constraints=positive.constraints,
            docs=docs,
            allowed_doc_ids=allowed_doc_ids,
            rng=rng,
        )
        if target_doc is None or target_doc.doc_id in seen_target_doc_ids:
            continue
        seen_target_doc_ids.add(target_doc.doc_id)
        easy_samples.append(
            (
                CandidateSample(
                    query=positive.query,
                    doc_id=source_doc.doc_id,
                    label=0,
                    sample_type="easy_negative",
                    negative_type="category_mismatch_negative",
                    constraints=positive.constraints,
                    reason=(
                        f"query source doc category={source_doc.category}; "
                        f"paired doc category={target_doc.category}; product category does not match"
                    ),
                    source_fact_indices=positive.source_fact_indices,
                ),
                target_doc,
            )
        )
    return easy_samples


def split_doc_ids(
    docs: list[DocumentFacts],
    test_ratio: float,
    rng: random.Random,
) -> tuple[set[str], set[str]]:
    ids = [doc.doc_id for doc in docs]
    rng.shuffle(ids)
    test_count = round(len(ids) * test_ratio)
    if len(ids) > 1 and test_ratio > 0:
        test_count = max(1, test_count)
    test_ids = set(ids[:test_count])
    train_ids = set(ids[test_count:])
    return train_ids, test_ids


def sample_to_json(
    sample: CandidateSample,
    doc: DocumentFacts,
    query_id: str,
    full_match_score: float,
    partial_match_score: float,
    no_match_score: float,
) -> dict[str, Any]:
    score = relevance_score_for(
        sample,
        full_match_score=full_match_score,
        partial_match_score=partial_match_score,
        no_match_score=no_match_score,
    )
    return {
        "query_id": query_id,
        "query": sample.query,
        "doc_id": int(doc.doc_id) if doc.doc_id.isdigit() else doc.doc_id,
        "doc_text": doc.doc_text,
        "label": score,
        "relevance_score": score,
        "binary_label": sample.label,
        "label_text": label_text_for_score(score, full_match_score, no_match_score),
        "sample_type": sample.sample_type,
        "negative_type": sample.negative_type,
        "constraints": [constraint.to_json() for constraint in sample.constraints],
        "source_doc_id": int(sample.doc_id) if sample.doc_id.isdigit() else sample.doc_id,
        "source": "doc_centric_rule_numeric_soft_score",
        "score_policy": {
            "full_match": full_match_score,
            "category_match_but_numeric_constraints_fail": partial_match_score,
            "category_mismatch": no_match_score,
        },
        "reason": sample.reason,
        "title": doc.title,
        "category": doc.category,
    }


def score_key(value: Any) -> str:
    return f"{float(value):.6g}"


def parse_ratio_spec(value: str, allowed_keys: set[str], name: str) -> dict[str, float]:
    ratios: dict[str, float] = {key: 0.0 for key in allowed_keys}
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    for item in value.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            raise ValueError(f"{name}: expected key:ratio item, got {item!r}")
        key, raw_ratio = item.split(":", 1)
        key = score_key(key.strip()) if name == "score ratios" else key.strip()
        if key not in allowed_keys:
            raise ValueError(f"{name}: unknown key {key!r}, allowed={sorted(allowed_keys)}")
        try:
            ratio = float(raw_ratio)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid ratio for {key!r}: {raw_ratio!r}") from exc
        if ratio < 0:
            raise ValueError(f"{name}: ratio for {key!r} must be non-negative")
        ratios[key] = ratio
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError(f"{name}: at least one ratio must be positive")
    return {key: ratio / total for key, ratio in ratios.items()}


def quota_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    raw_counts = {key: total * ratio for key, ratio in ratios.items()}
    counts = {key: int(math.floor(value)) for key, value in raw_counts.items()}
    remainder = total - sum(counts.values())
    if remainder > 0:
        keys_by_fraction = sorted(
            ratios,
            key=lambda key: raw_counts[key] - counts[key],
            reverse=True,
        )
        for key in keys_by_fraction[:remainder]:
            counts[key] += 1
    return counts


def select_rows_by_ratio(
    rows: list[dict[str, Any]],
    target_count: int,
    ratios: dict[str, float],
    key_fn: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if target_count <= 0 or not rows:
        return []

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = key_fn(row)
        grouped.setdefault(key, []).append(row)
    for group in grouped.values():
        rng.shuffle(group)

    selected: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    quotas = quota_counts(target_count, ratios)
    for key, quota in quotas.items():
        if quota <= 0:
            continue
        group = grouped.get(key, [])
        taken = group[:quota]
        selected.extend(taken)
        used_ids.update(id(row) for row in taken)

    if len(selected) < target_count:
        remainder = [row for row in rows if id(row) not in used_ids]
        rng.shuffle(remainder)
        selected.extend(remainder[: target_count - len(selected)])

    rng.shuffle(selected)
    return selected[:target_count]


def max_balanced_total(rows: list[dict[str, Any]], ratios: dict[str, float]) -> int:
    grouped_counts: dict[str, int] = {}
    for row in rows:
        key = score_key(row["label"])
        grouped_counts[key] = grouped_counts.get(key, 0) + 1

    limits = [
        int(grouped_counts.get(key, 0) / ratio)
        for key, ratio in ratios.items()
        if ratio > 0
    ]
    if not limits:
        return len(rows)
    return max(0, min(len(rows), min(limits)))


def balance_split_rows(
    rows: list[dict[str, Any]],
    score_ratios: dict[str, float],
    partial_type_ratios: dict[str, float],
    partial_score: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    target_total = max_balanced_total(rows, score_ratios)
    if target_total <= 0:
        return []

    rows_by_score: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_score.setdefault(score_key(row["label"]), []).append(row)

    selected: list[dict[str, Any]] = []
    score_quotas = quota_counts(target_total, score_ratios)
    partial_key = score_key(partial_score)
    for key, quota in score_quotas.items():
        if quota <= 0:
            continue
        group = rows_by_score.get(key, [])
        if key == partial_key:
            selected.extend(
                select_rows_by_ratio(
                    rows=group,
                    target_count=quota,
                    ratios=partial_type_ratios,
                    key_fn=lambda row: str(row.get("negative_type") or "unknown_negative"),
                    rng=rng,
                )
            )
        else:
            rng.shuffle(group)
            selected.extend(group[:quota])

    rng.shuffle(selected)
    return selected


def reassign_query_ids(samples_by_split: dict[str, list[dict[str, Any]]]) -> None:
    query_counter = 1
    for split in ("train", "test"):
        for row in samples_by_split[split]:
            row["query_id"] = f"q_{query_counter:08d}"
            query_counter += 1


def distribution_stats(
    samples_by_split: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    binary_label_counts = {
        "train_positive": 0,
        "train_negative": 0,
        "test_positive": 0,
        "test_negative": 0,
    }
    score_counts: dict[str, int] = {}
    negative_type_counts: dict[str, int] = {}

    for split, rows in samples_by_split.items():
        for row in rows:
            binary_key = "positive" if int(row["binary_label"]) == 1 else "negative"
            binary_label_counts[f"{split}_{binary_key}"] += 1
            key = score_key(row["label"])
            score_counts[key] = score_counts.get(key, 0) + 1
            negative_type = row.get("negative_type")
            if negative_type:
                negative_type = str(negative_type)
                negative_type_counts[negative_type] = negative_type_counts.get(negative_type, 0) + 1

    return binary_label_counts, dict(sorted(score_counts.items())), dict(sorted(negative_type_counts.items()))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for row in rows:
            output_file.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            count += 1
    return count


def generate_dataset(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    fact_rows, wanted_doc_ids, load_stats = load_fact_documents(args.facts)
    doc_texts = load_doc_texts(args.docs, wanted_doc_ids)
    docs, build_stats = build_documents(fact_rows, doc_texts)

    train_ids, test_ids = split_doc_ids(docs, args.test_ratio, rng)
    samples_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    skipped_docs_no_samples = 0

    query_counter = 1
    for doc in docs:
        selected = select_doc_samples(
            doc=doc,
            rng=rng,
            min_samples_per_doc=args.min_samples_per_doc,
            max_samples_per_doc=args.max_samples_per_doc,
            max_pairs=args.max_pairs_per_doc,
            max_triples=args.max_triples_per_doc,
        )
        if not selected:
            skipped_docs_no_samples += 1
            continue
        split = "test" if doc.doc_id in test_ids else "train"
        split_ids = test_ids if split == "test" else train_ids
        output_pairs: list[tuple[CandidateSample, DocumentFacts]] = [(sample, doc) for sample in selected]
        output_pairs.extend(
            easy_negative_samples(
                source_doc=doc,
                selected_samples=selected,
                docs=docs,
                allowed_doc_ids=split_ids,
                rng=rng,
                max_easy_negatives=args.easy_negatives_per_doc,
                easy_negative_ratio=args.easy_negative_ratio,
            )
        )
        for sample, paired_doc in output_pairs:
            query_id = f"q_{query_counter:08d}"
            query_counter += 1
            row = sample_to_json(
                sample=sample,
                doc=paired_doc,
                query_id=query_id,
                full_match_score=args.full_match_score,
                partial_match_score=args.partial_match_score,
                no_match_score=args.no_match_score,
            )
            samples_by_split[split].append(row)

    pre_balance_counts = {
        "train_samples": len(samples_by_split["train"]),
        "test_samples": len(samples_by_split["test"]),
    }
    pre_binary_label_counts, pre_score_counts, pre_negative_type_counts = distribution_stats(samples_by_split)

    if args.balance_ratios:
        samples_by_split = {
            split: balance_split_rows(
                rows=rows,
                score_ratios=args.score_ratios_map,
                partial_type_ratios=args.partial_type_ratios_map,
                partial_score=args.partial_match_score,
                rng=rng,
            )
            for split, rows in samples_by_split.items()
        }
        reassign_query_ids(samples_by_split)

    binary_label_counts, score_counts, negative_type_counts = distribution_stats(samples_by_split)

    train_count = write_jsonl(args.train_output, samples_by_split["train"])
    test_count = write_jsonl(args.test_output, samples_by_split["test"])

    stats = {
        **load_stats,
        **build_stats,
        "valid_docs": len(docs),
        "train_docs": len(train_ids),
        "test_docs": len(test_ids),
        "skipped_docs_no_samples": skipped_docs_no_samples,
        "train_samples": train_count,
        "test_samples": test_count,
        "total_samples": train_count + test_count,
        "pre_balance_samples": pre_balance_counts,
        "pre_balance_binary_label_counts": pre_binary_label_counts,
        "pre_balance_score_counts": pre_score_counts,
        "pre_balance_negative_type_counts": pre_negative_type_counts,
        "binary_label_counts": binary_label_counts,
        "score_counts": score_counts,
        "negative_type_counts": negative_type_counts,
        "balance_ratios": args.balance_ratios,
        "target_score_ratios": args.score_ratios_map,
        "target_partial_type_ratios": args.partial_type_ratios_map,
        "score_policy": {
            "full_match_score": args.full_match_score,
            "partial_match_score": args.partial_match_score,
            "no_match_score": args.no_match_score,
            "no_match_negative_types": sorted(NO_MATCH_NEGATIVE_TYPES),
        },
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "min_samples_per_doc": args.min_samples_per_doc,
        "max_samples_per_doc": args.max_samples_per_doc,
        "easy_negatives_per_doc": args.easy_negatives_per_doc,
        "easy_negative_ratio": args.easy_negative_ratio,
        "version": "numeric_soft_score_v1",
    }
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate numeric-focused Qwen rerank pointwise samples with soft "
            "relevance scores from structured comparable facts."
        )
    )
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--min-samples-per-doc", type=int, default=3)
    parser.add_argument("--max-samples-per-doc", type=int, default=10)
    parser.add_argument("--max-pairs-per-doc", type=int, default=8)
    parser.add_argument("--max-triples-per-doc", type=int, default=2)
    parser.add_argument("--full-match-score", type=float, default=FULL_MATCH_SCORE)
    parser.add_argument("--partial-match-score", type=float, default=PARTIAL_MATCH_SCORE)
    parser.add_argument("--no-match-score", type=float, default=NO_MATCH_SCORE)
    parser.add_argument(
        "--easy-negatives-per-doc",
        type=int,
        default=2,
        help="maximum category-mismatch 0-score samples to add for each source doc",
    )
    parser.add_argument(
        "--easy-negative-ratio",
        type=float,
        default=0.25,
        help="fraction of selected positive queries to reuse as category-mismatch negatives",
    )
    parser.add_argument(
        "--balance-ratios",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="globally downsample each split to the requested score and partial-type ratios",
    )
    parser.add_argument(
        "--score-ratios",
        default=DEFAULT_SCORE_RATIOS,
        help=(
            "target score ratios, default 1:0.30,0.7:0.50,0:0.20; "
            "keys are the configured full/partial/no-match scores"
        ),
    )
    parser.add_argument(
        "--partial-type-ratios",
        default=DEFAULT_PARTIAL_TYPE_RATIOS,
        help=(
            "target ratios inside 0.7 samples, e.g. "
            "numeric_mismatch_negative:0.45,"
            "partial_numeric_mismatch_negative:0.35,"
            "unit_conversion_mismatch_negative:0.20"
        ),
    )
    args = parser.parse_args()

    if not 0 <= args.test_ratio < 1:
        parser.error("--test-ratio must be in [0, 1)")
    if args.min_samples_per_doc < 0:
        parser.error("--min-samples-per-doc must be non-negative")
    if args.max_samples_per_doc < 1:
        parser.error("--max-samples-per-doc must be at least 1")
    if args.min_samples_per_doc > args.max_samples_per_doc:
        parser.error("--min-samples-per-doc must be <= --max-samples-per-doc")
    if args.max_pairs_per_doc < 0:
        parser.error("--max-pairs-per-doc must be non-negative")
    if args.max_triples_per_doc < 0:
        parser.error("--max-triples-per-doc must be non-negative")
    if args.easy_negatives_per_doc < 0:
        parser.error("--easy-negatives-per-doc must be non-negative")
    if args.easy_negative_ratio < 0:
        parser.error("--easy-negative-ratio must be non-negative")
    if not args.no_match_score <= args.partial_match_score <= args.full_match_score:
        parser.error("--no-match-score <= --partial-match-score <= --full-match-score is required")
    allowed_score_keys = {
        score_key(args.full_match_score),
        score_key(args.partial_match_score),
        score_key(args.no_match_score),
    }
    partial_type_keys = {
        "numeric_mismatch_negative",
        "partial_numeric_mismatch_negative",
        "unit_conversion_mismatch_negative",
    }
    try:
        args.score_ratios_map = parse_ratio_spec(
            args.score_ratios,
            allowed_keys=allowed_score_keys,
            name="score ratios",
        )
        args.partial_type_ratios_map = parse_ratio_spec(
            args.partial_type_ratios,
            allowed_keys=partial_type_keys,
            name="partial type ratios",
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> int:
    try:
        stats = generate_dataset(parse_args())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
