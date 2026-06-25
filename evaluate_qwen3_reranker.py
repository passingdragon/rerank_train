#!/usr/bin/env python3
"""Evaluate a local Qwen3 reranker or a LoRA-finetuned adapter on JSONL data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TEST = PROJECT_DIR / "data" / "rerank_pointwise" / "test.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "reranker_eval"
DEFAULT_INSTRUCTION = (
    "Given a product search query, judge whether the product document satisfies "
    "all requirements in the query, especially numeric values, units, objects, "
    "and conditions."
)
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
CHAT_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class PointwiseEvalDataset(Dataset[dict[str, Any]]):
    def __init__(self, path: Path, max_samples: int | None = None) -> None:
        self.rows: list[dict[str, Any]] = []
        self.skipped = 0
        with path.open("r", encoding="utf-8-sig") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}, line {line_number}: invalid JSON") from exc

                query = row.get("query")
                doc_text = row.get("doc_text")
                label = row.get("label")
                if not isinstance(query, str) or not query.strip():
                    self.skipped += 1
                    continue
                if not isinstance(doc_text, str) or not doc_text.strip():
                    self.skipped += 1
                    continue
                if label not in {0, 1}:
                    self.skipped += 1
                    continue

                self.rows.append(
                    {
                        "query": query,
                        "doc_text": doc_text,
                        "label": int(label),
                        "query_id": row.get("query_id"),
                        "doc_id": row.get("doc_id"),
                        "sample_type": row.get("sample_type"),
                        "negative_type": row.get("negative_type"),
                        "label_text": row.get("label_text"),
                        "category": row.get("category"),
                        "reason": row.get("reason"),
                        "constraints": row.get("constraints"),
                    }
                )
                if max_samples is not None and len(self.rows) >= max_samples:
                    break
        if not self.rows:
            raise ValueError(f"{path}: no valid examples found")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def format_qwen3_reranker_input(query: str, doc_text: str, instruction: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc_text}"


def single_token_id(tokenizer: Any, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if isinstance(token_id, int) and token_id != tokenizer.unk_token_id:
        return token_id
    token_ids = tokenizer.encode(token, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"{token!r} must map to a single token, got ids={token_ids}")
    return int(token_ids[0])


class EvalCollator:
    def __init__(self, tokenizer: Any, max_length: int, instruction: str) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction = instruction
        self.prefix_tokens = tokenizer.encode(CHAT_PREFIX, add_special_tokens=False)
        self.suffix_tokens = tokenizer.encode(CHAT_SUFFIX, add_special_tokens=False)
        self.yes_token_id = single_token_id(tokenizer, "yes")
        self.no_token_id = single_token_id(tokenizer, "no")

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        reserved_tokens = len(self.prefix_tokens) + len(self.suffix_tokens)
        if reserved_tokens >= self.max_length:
            raise ValueError(
                f"max_length={self.max_length} is too small for Qwen3 reranker prompt "
                f"overhead ({reserved_tokens} tokens)"
            )

        input_ids: list[list[int]] = []
        score_positions: list[int] = []
        for row in batch:
            pair_text = format_qwen3_reranker_input(
                query=row["query"],
                doc_text=row["doc_text"],
                instruction=self.instruction,
            )
            pair_tokens = self.tokenizer.encode(
                pair_text,
                add_special_tokens=False,
                max_length=self.max_length - reserved_tokens,
                truncation=True,
            )
            ids = self.prefix_tokens + pair_tokens + self.suffix_tokens
            input_ids.append(ids)
            score_positions.append(len(ids) - 1)

        max_batch_length = max(len(ids) for ids in input_ids)
        pad_token_id = self.tokenizer.pad_token_id
        padded_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        padded_score_positions: list[int] = []
        for ids, score_position in zip(input_ids, score_positions):
            pad_length = max_batch_length - len(ids)
            padded_ids.append([pad_token_id] * pad_length + ids)
            attention_masks.append([0] * pad_length + [1] * len(ids))
            padded_score_positions.append(pad_length + score_position)

        encoded = {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }
        encoded["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        encoded["score_token_positions"] = torch.tensor(padded_score_positions, dtype=torch.long)
        encoded["candidate_token_ids"] = torch.tensor(
            [self.no_token_id, self.yes_token_id],
            dtype=torch.long,
        )
        encoded["meta"] = batch
        return encoded


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_tokenizer_padding(tokenizer: Any) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"


def group_key(row: dict[str, Any]) -> str:
    if row["label"] == 1:
        return "positive"
    negative_type = row.get("negative_type")
    if isinstance(negative_type, str) and negative_type.strip():
        return negative_type.strip()
    sample_type = row.get("sample_type")
    if isinstance(sample_type, str) and sample_type.strip():
        return sample_type.strip()
    return "negative"


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=not args.use_slow_tokenizer,
    )
    ensure_tokenizer_padding(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None),
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)

    return model, tokenizer


def move_tensor_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def binary_metrics(labels: list[int], probs: list[float], threshold: float) -> dict[str, Any]:
    preds = [1 if prob >= threshold else 0 for prob in probs]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0,
    )
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "count": len(labels),
        "positive_count": int(sum(labels)),
        "negative_count": int(len(labels) - sum(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc),
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "avg_probability": float(np.mean(probs)) if probs else float("nan"),
    }


def group_accuracy(labels: list[int], probs: list[float], threshold: float) -> dict[str, Any]:
    preds = [1 if prob >= threshold else 0 for prob in probs]
    return {
        "count": len(labels),
        "positive_count": int(sum(labels)),
        "negative_count": int(len(labels) - sum(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "avg_probability": float(np.mean(probs)) if probs else float("nan"),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = PointwiseEvalDataset(args.test_file, max_samples=args.max_samples)
    model, tokenizer = load_model_and_tokenizer(args)
    collator = EvalCollator(tokenizer, args.max_length, args.instruction)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device)
    model.eval()
    use_amp = (args.fp16 or args.bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16

    labels_all: list[int] = []
    probs_all: list[float] = []
    losses: list[float] = []
    prediction_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="evaluate"):
            meta = batch.pop("meta")
            batch = move_tensor_batch(batch, device)
            labels = batch.pop("labels").long()
            score_positions = batch.pop("score_token_positions")
            candidate_token_ids = batch.pop("candidate_token_ids")
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    **batch
                )
                batch_indexes = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
                next_token_logits = outputs.logits[batch_indexes, score_positions]
                candidate_logits = next_token_logits.index_select(
                    dim=-1,
                    index=candidate_token_ids,
                )
                loss = F.cross_entropy(candidate_logits.float(), labels)
                scores = candidate_logits[:, 1] - candidate_logits[:, 0]
            probs = torch.sigmoid(scores.float()).detach().cpu().numpy().tolist()
            labels_list = labels.detach().cpu().numpy().astype(int).tolist()
            losses.append(float(loss.detach().cpu()))
            labels_all.extend(labels_list)
            probs_all.extend(float(prob) for prob in probs)

            for row, label, prob in zip(meta, labels_list, probs):
                pred = 1 if prob >= args.threshold else 0
                prediction_rows.append(
                    {
                        "query_id": row.get("query_id"),
                        "doc_id": row.get("doc_id"),
                        "label": label,
                        "prediction": pred,
                        "probability": float(prob),
                        "correct": pred == label,
                        "group": group_key(row),
                        "sample_type": row.get("sample_type"),
                        "negative_type": row.get("negative_type"),
                        "category": row.get("category"),
                        "query": row.get("query"),
                        "reason": row.get("reason"),
                        "constraints": row.get("constraints"),
                    }
                )

    overall = binary_metrics(labels_all, probs_all, args.threshold)
    overall["eval_loss"] = float(np.mean(losses)) if losses else float("nan")
    overall["skipped_rows"] = dataset.skipped

    by_group: dict[str, dict[str, Any]] = {}
    grouped_indexes: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(prediction_rows):
        grouped_indexes[row["group"]].append(index)
    for group, indexes in sorted(grouped_indexes.items()):
        group_labels = [labels_all[index] for index in indexes]
        group_probs = [probs_all[index] for index in indexes]
        by_group[group] = group_accuracy(group_labels, group_probs, args.threshold)

    by_category: dict[str, dict[str, Any]] = {}
    category_indexes: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(prediction_rows):
        category_indexes[str(row.get("category") or "<UNKNOWN>")].append(index)
    for category, indexes in sorted(category_indexes.items()):
        if len(indexes) < args.min_category_count:
            continue
        category_labels = [labels_all[index] for index in indexes]
        category_probs = [probs_all[index] for index in indexes]
        by_category[category] = group_accuracy(category_labels, category_probs, args.threshold)

    summary = {
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "test_file": str(args.test_file),
        "max_length": args.max_length,
        "instruction": args.instruction,
        "threshold": args.threshold,
        "overall": overall,
        "by_group": by_group,
        "by_category": by_category,
    }

    write_outputs(args, summary, prediction_rows)
    return summary


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_group_csv(path: Path, groups: dict[str, dict[str, Any]]) -> None:
    fields = [
        "group",
        "count",
        "positive_count",
        "negative_count",
        "accuracy",
        "avg_probability",
    ]
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for group, metrics in groups.items():
            writer.writerow({"group": group, **metrics})


def write_outputs(
    args: argparse.Namespace,
    summary: dict[str, Any],
    prediction_rows: list[dict[str, Any]],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "eval_summary.json", summary)
    write_group_csv(args.output_dir / "group_metrics.csv", summary["by_group"])
    write_group_csv(args.output_dir / "category_metrics.csv", summary["by_category"])
    write_jsonl(args.output_dir / "predictions.jsonl", prediction_rows)

    mistakes = [row for row in prediction_rows if not row["correct"]]
    mistakes.sort(key=lambda row: abs(row["probability"] - 0.5), reverse=True)
    write_jsonl(args.output_dir / "mistakes.jsonl", mistakes[: args.max_mistakes])

    plot_eval_outputs(args.output_dir, summary)


def plot_eval_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    groups = summary["by_group"]
    if groups:
        names = list(groups.keys())
        accuracies = [groups[name]["accuracy"] for name in names]
        counts = [groups[name]["count"] for name in names]
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(names, accuracies)
        ax.set_ylim(0, 1.05)
        ax.set_title("Accuracy by sample type")
        ax.set_ylabel("accuracy")
        ax.tick_params(axis="x", rotation=35)
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"n={count}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.tight_layout()
        fig.savefig(output_dir / "group_accuracy.png", dpi=160)
        plt.close(fig)

    categories = summary["by_category"]
    if categories:
        sorted_items = sorted(
            categories.items(),
            key=lambda item: item[1]["count"],
            reverse=True,
        )[:30]
        names = [item[0] for item in sorted_items]
        accuracies = [item[1]["accuracy"] for item in sorted_items]
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(names, accuracies)
        ax.set_xlim(0, 1.05)
        ax.set_title("Accuracy by category")
        ax.set_xlabel("accuracy")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(output_dir / "category_accuracy.png", dpi=160)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a local Qwen3 reranker/base model, optionally with a LoRA adapter."
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--instruction",
        default=DEFAULT_INSTRUCTION,
        help="Qwen3 reranker task instruction inserted before each query/document pair.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-mistakes", type=int, default=1000)
    parser.add_argument("--min-category-count", type=int, default=20)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-slow-tokenizer", action="store_true")
    parser.add_argument("--ignore-mismatched-sizes", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.bf16 and args.fp16:
        parser.error("--bf16 and --fp16 cannot both be enabled")
    if args.cpu and (args.bf16 or args.fp16):
        parser.error("--cpu cannot be combined with --bf16/--fp16")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    summary = evaluate(args)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "overall": summary["overall"],
                "groups": summary["by_group"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
