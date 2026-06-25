#!/usr/bin/env python3
"""Extract comparable product facts with Qwen through Bailian's OpenAI API."""

# 参数说明：
# 1. DEFAULT_INPUT：默认输入 JSONL 文件，每行需要包含 id 和 text 字段。
# 2. DEFAULT_OUTPUT：只写入通过结构校验和证据校验的模型抽取结果。
# 3. DEFAULT_ERRORS：写入多次重试后仍失败的样本、错误信息和最后一次原始响应。
# 4. DEFAULT_USAGE：写入每条样本的输入/输出 token、总 token 和费用；末尾追加本次运行汇总。
# 5. DEFAULT_PROMPT：提示词文件路径。脚本会读取该 Python 文件的模块级三引号字符串，并替换 {{chunk}}。
# 6. DEFAULT_ESTIMATE_DATASET：用于估算全量 token 和费用的数据集，默认是完整切分后的商品 chunk 文件。
# 7. DEFAULT_CONCURRENCY：默认并发线程数。并发越高速度越快，但更容易触发平台限流；限流时建议降低。
# 8. DEFAULT_INPUT_PRICE_PER_MILLION：输入 token 单价，单位为元/百万 token。
# 9. DEFAULT_OUTPUT_PRICE_PER_MILLION：输出 token 单价，单位为元/百万 token。
# 10. DEFAULT_RECORD_LOG_INTERVAL：每处理多少条数据打印一次累计 token 和费用；设为 0 可关闭中间日志。
# 11. .env 中的同名配置可覆盖多数默认值，命令行参数优先级最高。
# 12. 默认支持断点续跑：再次运行时会跳过 DEFAULT_OUTPUT 中已有 doc_id；使用 --overwrite 可重新生成。

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterator, Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "processed_markdown_content.jsonl"
DEFAULT_ESTIMATE_DATASET = (
    PROJECT_DIR / "data" / "processed_markdown_content.jsonl"
)
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "attribute"/ "test_structured_facts.jsonl"
DEFAULT_ERRORS = PROJECT_DIR / "data" / "attribute"/ "test_structured_facts.errors.jsonl"
DEFAULT_USAGE = PROJECT_DIR / "data" / "attribute"/ "test_structured_facts.usage.jsonl"
DEFAULT_PROMPT = PROJECT_DIR / "prompt" / "prompt2.py"
DEFAULT_ENV = PROJECT_DIR / ".env"
DEFAULT_INPUT_PRICE_PER_MILLION = 0.4
DEFAULT_OUTPUT_PRICE_PER_MILLION = 3.2
DEFAULT_RECORD_LOG_INTERVAL = 100
DEFAULT_CONCURRENCY = 8

JsonScalar = str | int | float | bool | None
ComparableValue = int | float | str | None


class ComparableNumericFact(BaseModel):
    """One validated comparable fact returned by the model."""

    model_config = ConfigDict(extra="forbid")

    raw_attribute: str = Field(min_length=1)
    normalized_attribute: str = Field(min_length=1)
    object: str = Field(min_length=1)
    value_type: Literal["number", "range", "date"]
    value: ComparableValue
    min_value: ComparableValue
    max_value: ComparableValue
    unit: str | None
    normalized_value: ComparableValue
    normalized_min_value: ComparableValue
    normalized_max_value: ComparableValue
    normalized_unit: str | None
    modifier: str | None
    condition: dict[str, JsonScalar]
    group_id: str | None
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_value_shape(self) -> "ComparableNumericFact":
        if self.value_type == "number":
            if not is_number(self.value):
                raise ValueError("number fact requires numeric value")
            if self.min_value is not None or self.max_value is not None:
                raise ValueError("number fact must not contain min_value/max_value")
            if not is_number(self.normalized_value):
                raise ValueError("number fact requires numeric normalized_value")
            if (
                self.normalized_min_value is not None
                or self.normalized_max_value is not None
            ):
                raise ValueError(
                    "number fact must not contain normalized range values"
                )
        elif self.value_type == "range":
            if self.value is not None or self.normalized_value is not None:
                raise ValueError("range fact must use range fields instead of value")
            if not is_number(self.min_value) or not is_number(self.max_value):
                raise ValueError("range fact requires numeric min_value/max_value")
            if float(self.min_value) > float(self.max_value):
                raise ValueError("range min_value must not exceed max_value")
            if not is_number(self.normalized_min_value) or not is_number(
                self.normalized_max_value
            ):
                raise ValueError(
                    "range fact requires normalized_min_value/normalized_max_value"
                )
            if float(self.normalized_min_value) > float(self.normalized_max_value):
                raise ValueError(
                    "normalized range minimum must not exceed maximum"
                )
        else:
            if not isinstance(self.value, str) or not self.value.strip():
                raise ValueError("date fact requires a non-empty string value")
            if self.min_value is not None or self.max_value is not None:
                raise ValueError("date fact must not contain numeric range fields")
            if (
                not isinstance(self.normalized_value, str)
                or not self.normalized_value.strip()
            ):
                raise ValueError("date fact requires normalized date string")
            if (
                self.normalized_min_value is not None
                or self.normalized_max_value is not None
            ):
                raise ValueError("date fact must not contain normalized range fields")
            if self.unit is not None or self.normalized_unit is not None:
                raise ValueError("date fact should use null unit fields")

        if self.value_type != "date" and (
            not self.unit or not self.normalized_unit
        ):
            raise ValueError("numeric facts require unit and normalized_unit")
        validate_finite_values(self)
        return self


class ExtractionResult(BaseModel):
    """Top-level model response."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str | int | None
    title: str | None
    comparable_numeric_facts: list[ComparableNumericFact]

    @model_validator(mode="after")
    def reject_duplicate_facts(self) -> "ExtractionResult":
        seen: set[str] = set()
        for fact in self.comparable_numeric_facts:
            signature = json.dumps(
                {
                    "normalized_attribute": fact.normalized_attribute,
                    "object": fact.object,
                    "value_type": fact.value_type,
                    "value": fact.value,
                    "min_value": fact.min_value,
                    "max_value": fact.max_value,
                    "normalized_value": fact.normalized_value,
                    "normalized_min_value": fact.normalized_min_value,
                    "normalized_max_value": fact.normalized_max_value,
                    "normalized_unit": fact.normalized_unit,
                    "condition": fact.condition,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            if signature in seen:
                raise ValueError("duplicate comparable fact")
            seen.add(signature)
        return self


class ProcessingFailure(Exception):
    """Raised when one record still fails after all retries."""

    def __init__(
        self,
        message: str,
        attempts: int,
        raw_response: str | None,
        input_tokens: int,
        output_tokens: int,
    ):
        super().__init__(message)
        self.attempts = attempts
        self.raw_response = raw_response
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class RuntimeStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.processed = 0
        self.succeeded = 0
        self.failed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def add_success(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.processed += 1
            self.succeeded += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens

    def add_failure(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.processed += 1
            self.failed += 1
            self.prompt_tokens += input_tokens
            self.completion_tokens += output_tokens

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "processed": self.processed,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "input_tokens": self.prompt_tokens,
                "output_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            }


def calculate_token_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million: float,
    output_price_per_million: float,
) -> dict[str, float]:
    input_cost = input_tokens * input_price_per_million / 1_000_000
    output_cost = output_tokens * output_price_per_million / 1_000_000
    return {
        "input_cost_rmb": input_cost,
        "output_cost_rmb": output_cost,
        "total_cost_rmb": input_cost + output_cost,
    }


def rounded_cost(cost: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 6) for key, value in cost.items()}


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_finite_values(fact: ComparableNumericFact) -> None:
    for field_name in (
        "value",
        "min_value",
        "max_value",
        "normalized_value",
        "normalized_min_value",
        "normalized_max_value",
    ):
        value = getattr(fact, field_name)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")


def normalize_for_evidence(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[*_`~]", "", text)
    text = text.replace("：", ":")
    text = re.sub(r"\s+", "", text)
    return text.strip()


def validate_against_source(
    result: ExtractionResult,
    source_record: dict[str, Any],
) -> None:
    source_id = source_record["id"]
    if str(result.doc_id) != str(source_id):
        raise ValueError(
            f"doc_id mismatch: expected {source_id!r}, got {result.doc_id!r}"
        )

    source_text = source_record["text"]
    normalized_source = normalize_for_evidence(source_text)

    if result.title:
        normalized_title = normalize_for_evidence(result.title)
        if normalized_title not in normalized_source:
            raise ValueError("title is not present in the source chunk")

    for index, fact in enumerate(result.comparable_numeric_facts):
        normalized_evidence = normalize_for_evidence(fact.evidence)
        if not normalized_evidence:
            raise ValueError(f"fact {index}: evidence is empty after normalization")
        if normalized_evidence not in normalized_source:
            raise ValueError(
                f"fact {index}: evidence is not a source-text substring"
            )


def load_prompt_template(path: Path) -> str:
    """Read a Python module docstring without executing the Python file."""
    try:
        source = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"cannot read prompt file {path}: {exc}") from exc

    try:
        module = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"prompt file is invalid Python: {exc}") from exc

    prompt = ast.get_docstring(module, clean=False)
    if not prompt:
        raise ValueError(
            f"{path} must contain the prompt as its module-level triple-quoted string"
        )
    if "{{chunk}}" not in prompt:
        raise ValueError(f"{path} does not contain the {{chunk}} placeholder")
    if "JSON" not in prompt.upper():
        raise ValueError("prompt must contain the word JSON for Bailian JSON Mode")
    return prompt


def render_prompt(template: str, record: dict[str, Any]) -> str:
    chunk = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    return template.replace("{{chunk}}", chunk, 1)


def parse_json_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model response does not contain a JSON object")
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid model JSON: {exc.msg}") from exc

    if not isinstance(value, dict):
        raise ValueError("model response JSON must be an object")
    return value


def validation_error_summary(exc: Exception, max_length: int = 3000) -> str:
    if isinstance(exc, ValidationError):
        messages = []
        for error in exc.errors(include_url=False):
            location = ".".join(str(item) for item in error["loc"])
            messages.append(f"{location}: {error['msg']}")
        summary = "; ".join(messages)
    else:
        summary = str(exc)
    return summary[:max_length]


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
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
                raise ValueError(f"{path}, line {line_number}: expected JSON object")
            if "id" not in record or not isinstance(record.get("text"), str):
                raise ValueError(
                    f"{path}, line {line_number}: expected id and string text fields"
                )
            yield record


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    completed: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as output_file:
        for line_number, line in enumerate(output_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                validated = ExtractionResult.model_validate(value)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(
                    f"{path}, line {line_number}: existing output is invalid: {exc}"
                ) from exc
            if validated.doc_id is None:
                raise ValueError(
                    f"{path}, line {line_number}: existing output has null doc_id"
                )
            normalized_id = str(validated.doc_id)
            if normalized_id in completed:
                raise ValueError(
                    f"{path}, line {line_number}: duplicate doc_id {validated.doc_id!r}"
                )
            completed.add(normalized_id)
    return completed


def count_jsonl_records(path: Path) -> int:
    """Count non-empty JSONL records without parsing or loading document text."""
    with path.open("rb") as input_file:
        return sum(1 for line in input_file if line.strip())


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def call_and_validate(
    client: OpenAI,
    record: dict[str, Any],
    prompt_template: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_attempts: int,
    enable_thinking: bool,
) -> tuple[ExtractionResult, int, int, int]:
    base_prompt = render_prompt(prompt_template, record)
    validation_feedback: str | None = None
    last_response: str | None = None
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for attempt in range(1, max_attempts + 1):
        user_prompt = base_prompt
        if validation_feedback:
            user_prompt += (
                "\n\n上一次输出未通过程序校验。请重新检查原文并输出完整 JSON。"
                f"\n校验错误：{validation_feedback}"
            )

        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "严格执行用户提供的抽取规范。只依据输入原文，"
                            "只返回一个符合要求的 JSON 对象。"
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"enable_thinking": enable_thinking},
            )
            if completion.usage:
                total_prompt_tokens += completion.usage.prompt_tokens or 0
                total_completion_tokens += completion.usage.completion_tokens or 0

            if not completion.choices:
                raise ValueError("API response contains no choices")
            message = completion.choices[0].message
            if not message.content:
                raise ValueError("model returned empty content")

            last_response = message.content
            parsed = parse_json_response(last_response)
            result = ExtractionResult.model_validate(parsed)
            validate_against_source(result, record)
            return result, total_prompt_tokens, total_completion_tokens, attempt
        except Exception as exc:
            validation_feedback = validation_error_summary(exc)
            if attempt >= max_attempts:
                raise ProcessingFailure(
                    validation_feedback,
                    attempts=attempt,
                    raw_response=last_response,
                    input_tokens=total_prompt_tokens,
                    output_tokens=total_completion_tokens,
                ) from exc
            delay = min(30.0, (2 ** (attempt - 1)) + random.uniform(0.0, 1.0))
            time.sleep(delay)

    raise AssertionError("unreachable")


def append_jsonl(output_file: Any, value: dict[str, Any]) -> None:
    output_file.write(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    output_file.flush()


def bounded_unordered_map(
    executor: ThreadPoolExecutor,
    function: Any,
    items: Iterator[dict[str, Any]],
    max_in_flight: int,
) -> Iterator[Any]:
    """Map with bounded submission and yield each result as soon as it finishes."""
    pending: set[Future[Any]] = set()
    iterator = iter(items)

    def submit_until_full() -> None:
        while len(pending) < max_in_flight:
            try:
                item = next(iterator)
            except StopIteration:
                return
            pending.add(executor.submit(function, item))

    submit_until_full()
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()
        submit_until_full()


def process_dataset(args: argparse.Namespace) -> int:
    load_dotenv(args.env_file, override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key or api_key == "replace-with-your-api-key":
        raise ValueError(f"DASHSCOPE_API_KEY is not configured in {args.env_file}")

    base_url = os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).rstrip("/")
    model = args.model or os.getenv("QWEN_MODEL", "qwen-plus")
    temperature = env_float("QWEN_TEMPERATURE", 0.0)
    max_tokens = env_int("QWEN_MAX_TOKENS", 8192)
    timeout_seconds = env_float("QWEN_TIMEOUT_SECONDS", 120.0, minimum=1.0)
    max_attempts = env_int("QWEN_MAX_ATTEMPTS", 4)
    concurrency = args.concurrency or env_int("QWEN_CONCURRENCY", DEFAULT_CONCURRENCY)
    enable_thinking = env_bool("QWEN_ENABLE_THINKING", False)
    input_price_per_million = args.input_price_per_million
    if input_price_per_million is None:
        input_price_per_million = env_float(
            "QWEN_INPUT_PRICE_PER_MILLION",
            DEFAULT_INPUT_PRICE_PER_MILLION,
        )
    output_price_per_million = args.output_price_per_million
    if output_price_per_million is None:
        output_price_per_million = env_float(
            "QWEN_OUTPUT_PRICE_PER_MILLION",
            DEFAULT_OUTPUT_PRICE_PER_MILLION,
        )
    cost_log_every = args.cost_log_every
    if cost_log_every is None:
        cost_log_every = env_int(
            "QWEN_COST_LOG_EVERY",
            DEFAULT_RECORD_LOG_INTERVAL,
            minimum=0,
        )

    resolved_paths = {
        "input": args.input.resolve(),
        "output": args.output.resolve(),
        "errors": args.errors.resolve(),
        "usage": args.usage_output.resolve(),
    }
    if len(set(resolved_paths.values())) != len(resolved_paths):
        raise ValueError("input, output, error, and usage paths must be different")

    prompt_template = load_prompt_template(args.prompt)
    completed_ids = set() if args.overwrite else load_completed_ids(args.output)
    input_record_count = count_jsonl_records(args.input)
    estimated_dataset_record_count = (
        args.estimate_record_count
        if args.estimate_record_count is not None
        else count_jsonl_records(args.estimate_dataset)
    )
    records = (
        record
        for record in iter_jsonl(args.input)
        if str(record["id"]) not in completed_ids
    )
    if args.limit is not None:
        from itertools import islice

        records = islice(records, args.limit)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.errors.parent.mkdir(parents=True, exist_ok=True)
    args.usage_output.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "w" if args.overwrite else "a"
    error_mode = "w" if args.overwrite else "a"

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=0,
    )
    stats = RuntimeStats()

    def worker(record: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        try:
            result, prompt_tokens, completion_tokens, attempts = call_and_validate(
                client=client,
                record=record,
                prompt_template=prompt_template,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                max_attempts=max_attempts,
                enable_thinking=enable_thinking,
            )
            stats.add_success(prompt_tokens, completion_tokens)
            return {
                "ok": True,
                "result": result.model_dump(mode="json"),
                "usage": {
                    "record_type": "document_usage",
                    "doc_id": record["id"],
                    "status": "success",
                    "attempts": attempts,
                    "input_tokens": prompt_tokens,
                    "output_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    **rounded_cost(
                        calculate_token_cost(
                            input_tokens=prompt_tokens,
                            output_tokens=completion_tokens,
                            input_price_per_million=input_price_per_million,
                            output_price_per_million=output_price_per_million,
                        )
                    ),
                },
            }, record["id"]
        except ProcessingFailure as exc:
            stats.add_failure(exc.input_tokens, exc.output_tokens)
            return {
                "ok": False,
                "error": {
                    "doc_id": record["id"],
                    "error": str(exc),
                    "attempts": exc.attempts,
                    "input_tokens": exc.input_tokens,
                    "output_tokens": exc.output_tokens,
                    "total_tokens": exc.input_tokens + exc.output_tokens,
                    "last_raw_response": exc.raw_response,
                },
                "usage": {
                    "record_type": "document_usage",
                    "doc_id": record["id"],
                    "status": "failed",
                    "attempts": exc.attempts,
                    "input_tokens": exc.input_tokens,
                    "output_tokens": exc.output_tokens,
                    "total_tokens": exc.input_tokens + exc.output_tokens,
                    **rounded_cost(
                        calculate_token_cost(
                            input_tokens=exc.input_tokens,
                            output_tokens=exc.output_tokens,
                            input_price_per_million=input_price_per_million,
                            output_price_per_million=output_price_per_million,
                        )
                    ),
                },
            }, record["id"]

    with (
        args.output.open(output_mode, encoding="utf-8", newline="\n") as output_file,
        args.errors.open(error_mode, encoding="utf-8", newline="\n") as error_file,
        args.usage_output.open(
            error_mode, encoding="utf-8", newline="\n"
        ) as usage_file,
        ThreadPoolExecutor(max_workers=concurrency) as executor,
    ):
        results = bounded_unordered_map(
            executor=executor,
            function=worker,
            items=iter(records),
            max_in_flight=max(concurrency, concurrency * 2),
        )
        for payload, doc_id in results:
            if payload["ok"]:
                append_jsonl(output_file, payload["result"])
            else:
                append_jsonl(error_file, payload["error"])
            append_jsonl(usage_file, payload["usage"])

            snapshot = stats.snapshot()
            current_cost = rounded_cost(
                calculate_token_cost(
                    input_tokens=snapshot["input_tokens"],
                    output_tokens=snapshot["output_tokens"],
                    input_price_per_million=input_price_per_million,
                    output_price_per_million=output_price_per_million,
                )
            )
            if cost_log_every and snapshot["processed"] % cost_log_every == 0:
                print(
                    f"cost_progress processed={snapshot['processed']} "
                    f"succeeded={snapshot['succeeded']} "
                    f"failed={snapshot['failed']} "
                    f"input_tokens={snapshot['input_tokens']} "
                    f"output_tokens={snapshot['output_tokens']} "
                    f"total_tokens={snapshot['total_tokens']} "
                    f"input_cost_rmb={current_cost['input_cost_rmb']:.6f} "
                    f"output_cost_rmb={current_cost['output_cost_rmb']:.6f} "
                    f"total_cost_rmb={current_cost['total_cost_rmb']:.6f} "
                    f"last_doc_id={doc_id}",
                    file=sys.stderr,
                )

    snapshot = stats.snapshot()
    processed = snapshot["processed"]
    average_input_tokens = (
        snapshot["input_tokens"] / processed if processed else 0.0
    )
    average_output_tokens = (
        snapshot["output_tokens"] / processed if processed else 0.0
    )
    average_total_tokens = snapshot["total_tokens"] / processed if processed else 0.0
    estimated_input_tokens = round(
        average_input_tokens * estimated_dataset_record_count
    )
    estimated_output_tokens = round(
        average_output_tokens * estimated_dataset_record_count
    )
    actual_cost = rounded_cost(
        calculate_token_cost(
            input_tokens=snapshot["input_tokens"],
            output_tokens=snapshot["output_tokens"],
            input_price_per_million=input_price_per_million,
            output_price_per_million=output_price_per_million,
        )
    )
    estimated_cost = rounded_cost(
        calculate_token_cost(
            input_tokens=estimated_input_tokens,
            output_tokens=estimated_output_tokens,
            input_price_per_million=input_price_per_million,
            output_price_per_million=output_price_per_million,
        )
    )
    summary = {
        "record_type": "run_summary",
        **snapshot,
        **actual_cost,
        "input_price_per_million_rmb": input_price_per_million,
        "output_price_per_million_rmb": output_price_per_million,
        "cost_log_every_records": cost_log_every,
        "concurrency": concurrency,
        "average_input_tokens_per_processed_record": round(
            average_input_tokens, 2
        ),
        "average_output_tokens_per_processed_record": round(
            average_output_tokens, 2
        ),
        "average_total_tokens_per_processed_record": round(
            average_total_tokens, 2
        ),
        "sample_input_record_count": input_record_count,
        "estimated_dataset_record_count": estimated_dataset_record_count,
        "estimated_dataset": (
            None
            if args.estimate_record_count is not None
            else str(args.estimate_dataset)
        ),
        "estimated_full_input_tokens": estimated_input_tokens,
        "estimated_full_output_tokens": estimated_output_tokens,
        "estimated_full_total_tokens": (
            estimated_input_tokens + estimated_output_tokens
        ),
        "estimated_full_input_cost_rmb": estimated_cost["input_cost_rmb"],
        "estimated_full_output_cost_rmb": estimated_cost["output_cost_rmb"],
        "estimated_full_total_cost_rmb": estimated_cost["total_cost_rmb"],
        "skipped_existing": len(completed_ids),
        "model": model,
        "output": str(args.output),
        "errors": str(args.errors),
        "usage_output": str(args.usage_output),
    }
    with args.usage_output.open("a", encoding="utf-8", newline="\n") as usage_file:
        append_jsonl(usage_file, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if snapshot["failed"] == 0 else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Call a Bailian Qwen model through its OpenAI-compatible endpoint, "
            "validate structured product facts, and write valid JSONL records."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--estimate-dataset",
        type=Path,
        default=DEFAULT_ESTIMATE_DATASET,
        help=(
            "JSONL dataset whose record count is used for full-run token "
            "estimation"
        ),
    )
    parser.add_argument(
        "--estimate-record-count",
        type=int,
        help=(
            "explicit full dataset record count; overrides --estimate-dataset "
            "and avoids scanning that file"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--usage-output", type=Path, default=DEFAULT_USAGE)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--model", help="override QWEN_MODEL from .env")
    parser.add_argument(
        "--concurrency",
        type=int,
        help="override QWEN_CONCURRENCY from .env",
    )
    parser.add_argument(
        "--input-price-per-million",
        type=float,
        help=(
            "input token price in RMB per 1M tokens "
            f"(default: {DEFAULT_INPUT_PRICE_PER_MILLION})"
        ),
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        help=(
            "output token price in RMB per 1M tokens "
            f"(default: {DEFAULT_OUTPUT_PRICE_PER_MILLION})"
        ),
    )
    parser.add_argument(
        "--cost-log-every",
        type=int,
        help=(
            "print cumulative token/cost progress every N processed records; "
            f"0 disables cost progress logs (default: {DEFAULT_RECORD_LOG_INTERVAL})"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="process at most this many unfinished records",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="truncate output/error files instead of resuming",
    )
    args = parser.parse_args()
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.input_price_per_million is not None and args.input_price_per_million < 0:
        parser.error("--input-price-per-million must be non-negative")
    if (
        args.output_price_per_million is not None
        and args.output_price_per_million < 0
    ):
        parser.error("--output-price-per-million must be non-negative")
    if args.cost_log_every is not None and args.cost_log_every < 0:
        parser.error("--cost-log-every must be non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.estimate_record_count is not None and args.estimate_record_count < 1:
        parser.error("--estimate-record-count must be at least 1")
    return args


def main() -> int:
    try:
        return process_dataset(parse_args())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
