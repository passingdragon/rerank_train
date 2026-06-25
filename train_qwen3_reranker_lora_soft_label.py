#!/usr/bin/env python3

"""

AUC 是二分类排序指标，完整叫 ROC-AUC。它不看固定阈值下对不对，而是看模型给正样本的分数是否整体高于负样本。直观理解：随机抽一个正样本和一个负样本，模型把正样本打分排在负样本前面的概率。AUC=1 完美，AUC=0.5 接近随机，低于 0.5 通常说明排序方向反了。

  你这个脚本里现在有两类 eval 指标。

  分类指标
  accuracy：先把真实 relevance_score > 0.5 当 yes，否则 no；再把模型预测分数 predicted_score > 0.5 当 yes，否则 no。两者相同就算对。

  precision：模型预测 yes 的样本里，有多少真实也是 yes。适合看“模型说满足条件时准不准”。

  recall：真实 yes 的样本里，有多少被模型预测成 yes。适合看“满足条件的商品有没有被漏掉”。

  f1：precision 和 recall 的调和平均，二者都高才高。

  auc：不固定 0.5 阈值，只看模型分数对 yes/no 的排序能力。即使 acc 一般，只要正样本分数普遍高于负样本，AUC 也可能较高。

  分数误差指标
  这些直接比较模型预测分数 predicted_score 和真实软标签 relevance_score/label：

  error = predicted_score - target_score

  MAE：平均绝对误差。

  mae = mean(abs(error))

  意义：模型平均偏离真实分数多少。比如 MAE=0.08，大致表示预测分数平均差 0.08。越小越好，最直观。

  MSE：平均平方误差。

  mse = mean(error ** 2)

  意义：会更重罚大错。比如把 1.0 预测成 0.1，惩罚比 MAE 更明显。越小越好。

  RMSE：MSE 开平方。

  rmse = sqrt(mse)

  意义：和分数本身同量纲，比 MSE 更好读，同时仍然比 MAE 更重视大错。越小越好。

  Score Bias / bias：平均有符号误差。

  bias = mean(predicted_score - target_score)

  意义：看模型整体偏高还是偏低。bias > 0 表示模型整体打分偏高，bias < 0 表示整体打分偏低，接近 0 表示没有明显系统性偏移。注意 bias 接近 0 不代表模型好，因为正负误差可能互相抵消。

  Max Abs Error：最大绝对误差。

  max_abs_error = max(abs(error))

  意义：看最坏样本错得有多离谱。越小越好，但容易受异常样本影响。

  Pearson：预测分数和真实分数的线性相关系数。

  pearson = corr(predicted_score, target_score)

  意义：看模型分数变化趋势是否跟真实分数一致。接近 1 表示高度正相关，接近 0 表示没什么线性关系，负数表示方向反了。它不直接衡量绝对误差，比如所有预测都比真实高 0.2，Pearson 仍可能很高。

"""

"""LoRA fine-tuning for a local Qwen3 reranker on soft-label pointwise JSONL data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_scheduler,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN = PROJECT_DIR / "data" / "rerank_pointwise_soft_score" / "train.jsonl"
DEFAULT_TEST = PROJECT_DIR / "data" / "rerank_pointwise_soft_score" / "test.jsonl"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "qwen3_reranker_lora_soft_label"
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
SOFT_LOSS_TYPES = {"full_vocab_soft_ce", "candidate_soft_ce", "bce_score"}


@dataclass
class TrainMetrics:
    step: int
    epoch: float
    split: str
    loss: float | None = None
    eval_loss: float | None = None
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    auc: float | None = None
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    bias: float | None = None
    max_abs_error: float | None = None
    pearson: float | None = None
    learning_rate: float | None = None
    elapsed_seconds: float | None = None


def parse_label_score(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        score = float(value)
    elif isinstance(value, str):
        try:
            score = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    if math.isnan(score) or score < 0.0 or score > 1.0:
        return None
    return score


def label_from_relevance_score(score: float) -> int:
    return 1 if score > 0.5 else 0


def prediction_from_score(score: float) -> int:
    return 1 if score > 0.5 else 0


class PointwiseRerankDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        path: Path,
        max_samples: int | None = None,
        require_doc_text: bool = True,
    ) -> None:
        self.path = path
        self.rows: list[dict[str, Any]] = []
        skipped = 0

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
                label_score = parse_label_score(row.get("label"))
                relevance_score = parse_label_score(row.get("relevance_score"))
                if not isinstance(query, str) or not query.strip():
                    skipped += 1
                    continue
                if require_doc_text and (not isinstance(doc_text, str) or not doc_text.strip()):
                    skipped += 1
                    continue
                if label_score is None and relevance_score is not None:
                    label_score = relevance_score
                if label_score is None:
                    skipped += 1
                    continue
                if relevance_score is None:
                    relevance_score = label_score
                binary_label = label_from_relevance_score(relevance_score)

                self.rows.append(
                    {
                        "query": query,
                        "doc_text": doc_text if isinstance(doc_text, str) else "",
                        "label": float(label_score),
                        "relevance_score": float(relevance_score),
                        "binary_label": int(binary_label),
                        "query_id": row.get("query_id"),
                        "doc_id": row.get("doc_id"),
                        "sample_type": row.get("sample_type"),
                        "negative_type": row.get("negative_type"),
                        "label_text": row.get("label_text"),
                        "category": row.get("category"),
                    }
                )
                if max_samples is not None and len(self.rows) >= max_samples:
                    break

        if not self.rows:
            raise ValueError(f"{path}: no valid training examples found")
        self.skipped = skipped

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


class PairCollator:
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
        for item in batch:
            pair_text = format_qwen3_reranker_input(
                query=item["query"],
                doc_text=item["doc_text"],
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
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float)
        encoded["binary_labels"] = torch.tensor([item["binary_label"] for item in batch], dtype=torch.long)
        encoded["score_token_positions"] = torch.tensor(padded_score_positions, dtype=torch.long)
        encoded["candidate_token_ids"] = torch.tensor(
            [self.no_token_id, self.yes_token_id],
            dtype=torch.long,
        )
        encoded["group_keys"] = [sample_group_key(item) for item in batch]
        encoded["score_keys"] = [score_group_key(item) for item in batch]
        encoded["category_keys"] = [category_group_key(item) for item in batch]
        return encoded


def sample_group_key(row: dict[str, Any]) -> str:
    if row.get("binary_label") == 1:
        return "positive"
    negative_type = row.get("negative_type")
    if isinstance(negative_type, str) and negative_type.strip():
        return negative_type.strip()
    sample_type = row.get("sample_type")
    if isinstance(sample_type, str) and sample_type.strip():
        return sample_type.strip()
    return "negative"


def score_group_key(row: dict[str, Any]) -> str:
    return f"score={float(row['label']):.6g}"


def category_group_key(row: dict[str, Any]) -> str:
    category = row.get("category")
    if isinstance(category, str) and category.strip():
        return category.strip()
    return "unknown_category"


def group_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = sample_group_key(row)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def score_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{float(row['label']):.6g}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: float(item[0])))


def category_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = category_group_key(row)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def metric_lower_is_better(metric_name: str) -> bool:
    return metric_name in {"eval_loss", "mae", "mse", "rmse", "max_abs_error"}


def is_better_metric(current: float, best: float, metric_name: str) -> bool:
    if math.isnan(current):
        return False
    if metric_lower_is_better(metric_name):
        return current < best
    return current > best


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def ensure_tokenizer_padding(tokenizer: Any) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"


def find_modules_to_save(model: torch.nn.Module) -> list[str]:
    suffixes = ("score", "classifier", "classification_head")
    names: set[str] = set()
    for name, module in model.named_modules():
        if any(name.endswith(suffix) for suffix in suffixes):
            leaf = name.split(".")[-1]
            # Save only trainable heads, not every nested linear under the head.
            if isinstance(module, torch.nn.Module) and leaf in suffixes:
                names.add(leaf)
    return sorted(names)


def parse_lora_targets(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=not args.use_slow_tokenizer,
    )
    ensure_tokenizer_padding(tokenizer)

    quantization_config = None
    if args.load_in_4bit or args.load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None),
        quantization_config=quantization_config,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if args.load_in_4bit or args.load_in_8bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )

    if args.resume_from_checkpoint:
        checkpoint_dir = resolve_checkpoint_path(args.resume_from_checkpoint, args.output_dir)
        model = PeftModel.from_pretrained(
            model,
            checkpoint_dir,
            is_trainable=True,
        )
    else:
        modules_to_save = find_modules_to_save(model)
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=parse_lora_targets(args.lora_target_modules),
            bias=args.lora_bias,
            modules_to_save=modules_to_save or None,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def compute_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    soft_loss_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = batch.pop("labels").float()
    binary_labels = batch.pop("binary_labels", None)
    metadata = {
        key: batch.pop(key)
        for key in ("group_keys", "score_keys", "category_keys")
        if key in batch
    }
    score_positions = batch.pop("score_token_positions")
    candidate_token_ids = batch.pop("candidate_token_ids")
    outputs = model(**batch)
    batch_indexes = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
    next_token_logits = outputs.logits[batch_indexes, score_positions]
    candidate_logits = next_token_logits.index_select(dim=-1, index=candidate_token_ids)
    scores = candidate_logits[:, 1] - candidate_logits[:, 0]
    target_distribution = torch.stack((1.0 - labels, labels), dim=-1)
    if soft_loss_type == "full_vocab_soft_ce":
        log_probs = F.log_softmax(next_token_logits.float(), dim=-1)
        target_log_probs = log_probs.index_select(dim=-1, index=candidate_token_ids)
        loss = -(target_distribution * target_log_probs).sum(dim=-1).mean()
    elif soft_loss_type == "candidate_soft_ce":
        target_log_probs = F.log_softmax(candidate_logits.float(), dim=-1)
        loss = -(target_distribution * target_log_probs).sum(dim=-1).mean()
    elif soft_loss_type == "bce_score":
        loss = F.binary_cross_entropy_with_logits(scores.float(), labels)
    else:
        raise ValueError(f"unknown soft_loss_type={soft_loss_type!r}")
    batch["labels"] = labels
    if binary_labels is not None:
        batch["binary_labels"] = binary_labels
    batch["score_token_positions"] = score_positions
    batch["candidate_token_ids"] = candidate_token_ids
    batch.update(metadata)
    return loss, scores


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def pearson_corr(predictions: list[float], targets: list[float]) -> float:
    if len(predictions) < 2 or len(targets) < 2:
        return float("nan")
    pred_array = np.array(predictions, dtype=float)
    target_array = np.array(targets, dtype=float)
    if np.isclose(float(np.std(pred_array)), 0.0) or np.isclose(float(np.std(target_array)), 0.0):
        return float("nan")
    return float(np.corrcoef(pred_array, target_array)[0, 1])


def score_error_metrics(
    predictions: list[float],
    targets: list[float],
) -> dict[str, float | int]:
    errors = np.array(predictions, dtype=float) - np.array(targets, dtype=float)
    if len(errors) == 0:
        return {
            "count": 0,
            "avg_prediction": float("nan"),
            "avg_target_score": float("nan"),
            "bias": float("nan"),
            "mae": float("nan"),
            "mse": float("nan"),
            "rmse": float("nan"),
            "max_abs_error": float("nan"),
            "pearson": float("nan"),
        }
    mse = float(np.mean(errors * errors))
    return {
        "count": len(errors),
        "avg_prediction": float(np.mean(predictions)),
        "avg_target_score": float(np.mean(targets)),
        "bias": float(np.mean(errors)),
        "mae": float(np.mean(np.abs(errors))),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "max_abs_error": float(np.max(np.abs(errors))),
        "pearson": pearson_corr(predictions, targets),
    }


def score_error_metrics_by_group(
    group_keys: list[str],
    predictions: list[float],
    targets: list[float],
    labels: list[int],
    binary_predictions: list[int],
) -> dict[str, dict[str, float | int]]:
    metrics_by_group: dict[str, dict[str, float | int]] = {}
    for group in sorted(set(group_keys)):
        indexes = [index for index, value in enumerate(group_keys) if value == group]
        group_labels = [labels[index] for index in indexes]
        group_binary_predictions = [binary_predictions[index] for index in indexes]
        group_predictions = [predictions[index] for index in indexes]
        group_targets = [targets[index] for index in indexes]
        metrics = score_error_metrics(group_predictions, group_targets)
        metrics_by_group[group] = {
            **metrics,
            "positive_count": sum(group_labels),
            "negative_count": len(group_labels) - sum(group_labels),
            "accuracy": (
                float(accuracy_score(group_labels, group_binary_predictions))
                if group_labels
                else float("nan")
            ),
        }
    return metrics_by_group


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    use_amp: bool,
    bf16: bool,
    max_eval_batches: int | None,
    soft_loss_type: str,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    labels_all: list[int] = []
    target_scores_all: list[float] = []
    probs_all: list[float] = []
    sample_groups_all: list[str] = []
    score_groups_all: list[str] = []
    category_groups_all: list[str] = []

    dtype = torch.bfloat16 if bf16 else torch.float16
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(dataloader, desc="eval", leave=False), start=1):
            if max_eval_batches is not None and batch_index > max_eval_batches:
                break
            batch = move_batch(batch, device)
            sample_group_keys = list(batch.pop("group_keys"))
            score_keys = list(batch.pop("score_keys"))
            category_keys = list(batch.pop("category_keys"))
            labels = batch["binary_labels"].detach().cpu().numpy().astype(int).tolist()
            target_scores = batch["labels"].detach().cpu().numpy().astype(float).tolist()
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp and device.type == "cuda"):
                loss, scores = compute_loss(model, batch, soft_loss_type=soft_loss_type)
            probs = torch.sigmoid(scores.float()).detach().cpu().numpy().tolist()
            losses.append(float(loss.detach().cpu()))
            labels_all.extend(labels)
            target_scores_all.extend(float(item) for item in target_scores)
            probs_all.extend(float(item) for item in probs)
            sample_groups_all.extend(sample_group_keys)
            score_groups_all.extend(score_keys)
            category_groups_all.extend(category_keys)

    predictions = [prediction_from_score(prob) for prob in probs_all]
    if labels_all:
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels_all,
            predictions,
            average="binary",
            zero_division=0,
        )
        accuracy = float(accuracy_score(labels_all, predictions))
    else:
        precision = recall = f1 = accuracy = float("nan")
    try:
        auc = roc_auc_score(labels_all, probs_all)
    except ValueError:
        auc = float("nan")

    overall_score_metrics = score_error_metrics(probs_all, target_scores_all)
    sample_group_metrics = score_error_metrics_by_group(
        sample_groups_all,
        probs_all,
        target_scores_all,
        labels_all,
        predictions,
    )
    score_group_metrics = score_error_metrics_by_group(
        score_groups_all,
        probs_all,
        target_scores_all,
        labels_all,
        predictions,
    )
    category_group_metrics = score_error_metrics_by_group(
        category_groups_all,
        probs_all,
        target_scores_all,
        labels_all,
        predictions,
    )

    model.train()
    return {
        "eval_loss": float(np.mean(losses)) if losses else float("nan"),
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc),
        "mae": overall_score_metrics["mae"],
        "mse": overall_score_metrics["mse"],
        "rmse": overall_score_metrics["rmse"],
        "bias": overall_score_metrics["bias"],
        "max_abs_error": overall_score_metrics["max_abs_error"],
        "pearson": overall_score_metrics["pearson"],
        "sample_group_metrics": sample_group_metrics,
        "score_group_metrics": score_group_metrics,
        "category_group_metrics": category_group_metrics,
    }


def append_metrics_jsonl(path: Path, metrics: TrainMetrics) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as output_file:
        output_file.write(json.dumps(asdict(metrics), ensure_ascii=False) + "\n")


def append_metrics_csv(path: Path, metrics: TrainMetrics) -> None:
    exists = path.exists()
    fields = list(asdict(metrics).keys())
    with path.open("a", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(asdict(metrics))


def append_group_metrics(
    jsonl_path: Path,
    csv_path: Path,
    step: int,
    epoch: float,
    dimension: str,
    group_metrics: dict[str, dict[str, float | int]],
) -> None:
    csv_exists = csv_path.exists()
    fields = [
        "step",
        "epoch",
        "dimension",
        "group",
        "count",
        "positive_count",
        "negative_count",
        "accuracy",
        "avg_prediction",
        "avg_target_score",
        "bias",
        "mae",
        "mse",
        "rmse",
        "max_abs_error",
        "pearson",
    ]
    with (
        jsonl_path.open("a", encoding="utf-8", newline="\n") as jsonl_file,
        csv_path.open("a", encoding="utf-8", newline="") as csv_file,
    ):
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        if not csv_exists:
            writer.writeheader()
        for group, metrics in sorted(group_metrics.items()):
            row = {
                "step": step,
                "epoch": epoch,
                "dimension": dimension,
                "group": group,
                **metrics,
            }
            jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            writer.writerow(row)


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_jsonable(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def rotate_checkpoints(output_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    checkpoints = sorted(
        [path for path in output_dir.glob("checkpoint-step-*") if path.is_dir()],
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    for checkpoint in checkpoints[:-keep_last]:
        shutil.rmtree(checkpoint, ignore_errors=True)


def save_adapter(model: Any, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[-1])
    except (IndexError, ValueError):
        return -1


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = [
        path
        for path in output_dir.glob("checkpoint-step-*")
        if path.is_dir() and (path / "training_state.pt").exists()
    ]
    if not checkpoints:
        return None
    return max(checkpoints, key=checkpoint_step)


def resolve_checkpoint_path(value: str | Path | None, output_dir: Path) -> Path | None:
    if value is None:
        return None
    text = str(value)
    if text.lower() == "latest":
        checkpoint = latest_checkpoint(output_dir)
        if checkpoint is None:
            raise ValueError(f"no resumable checkpoint found under {output_dir}")
        return checkpoint
    path = Path(text)
    if not path.exists():
        raise ValueError(f"resume checkpoint does not exist: {path}")
    if not (path / "training_state.pt").exists():
        raise ValueError(f"checkpoint is missing training_state.pt: {path}")
    return path


def save_training_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.cuda.amp.GradScaler,
    global_step: int,
    completed_epochs: int,
    batch_index: int,
    best_metric: float,
    best_step: int,
    start_time: float,
) -> None:
    save_adapter(model, tokenizer, checkpoint_dir)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "global_step": global_step,
            "completed_epochs": completed_epochs,
            "batch_index": batch_index,
            "best_metric": best_metric,
            "best_step": best_step,
            "elapsed_seconds": time.time() - start_time,
            "rng_state": get_rng_state(),
        },
        checkpoint_dir / "training_state.pt",
    )


def load_training_state(
    checkpoint_dir: Path | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.cuda.amp.GradScaler,
) -> dict[str, Any]:
    if checkpoint_dir is None:
        return {}
    state = torch.load(
        checkpoint_dir / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler.is_enabled() and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    set_rng_state(state.get("rng_state", {}))
    return state


def plot_metrics(metrics_jsonl: Path, output_png: Path) -> None:
    import matplotlib.pyplot as plt

    records = [json.loads(line) for line in metrics_jsonl.open("r", encoding="utf-8") if line.strip()]
    if not records:
        return

    train_records = [row for row in records if row["split"] == "train"]
    eval_records = [row for row in records if row["split"] == "test"]

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    if train_records:
        axes[0].plot([row["step"] for row in train_records], [row["loss"] for row in train_records], label="train_loss")
    if eval_records:
        axes[0].plot([row["step"] for row in eval_records], [row["eval_loss"] for row in eval_records], label="eval_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("step")
    axes[0].legend()

    if eval_records:
        steps = [row["step"] for row in eval_records]
        axes[1].plot(steps, [row.get("mae", float("nan")) for row in eval_records], label="mae")
        axes[1].plot(steps, [row.get("rmse", float("nan")) for row in eval_records], label="rmse")
        axes[1].set_title("Score Error")
        axes[1].set_xlabel("step")
        axes[1].legend()

        axes[2].plot(steps, [row.get("bias", float("nan")) for row in eval_records], label="bias")
        axes[2].plot(steps, [row.get("max_abs_error", float("nan")) for row in eval_records], label="max_abs_error")
        axes[2].set_title("Score Bias / Max Error")
        axes[2].set_xlabel("step")
        axes[2].legend()

        axes[3].plot(steps, [row.get("accuracy", float("nan")) for row in eval_records], label="accuracy")
        axes[3].plot(steps, [row.get("f1", float("nan")) for row in eval_records], label="f1")
        axes[3].plot(steps, [row.get("auc", float("nan")) for row in eval_records], label="auc")
        axes[3].set_title("Classification Metrics")
        axes[3].set_xlabel("step")
        axes[3].legend()

    figure.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=160)
    plt.close(figure)


def plot_group_metrics(group_jsonl: Path, output_png: Path) -> None:
    import matplotlib.pyplot as plt

    if not group_jsonl.exists():
        return
    records = [json.loads(line) for line in group_jsonl.open("r", encoding="utf-8") if line.strip()]
    if not records:
        return

    dimensions = [
        item
        for item in ("sample_type", "target_score", "category")
        if any(row.get("dimension") == item for row in records)
    ]
    if not dimensions:
        return
    figure, axes = plt.subplots(len(dimensions), 1, figsize=(12, 4 * len(dimensions)), squeeze=False)
    for axis, dimension in zip(axes.flatten(), dimensions):
        dimension_rows = [row for row in records if row.get("dimension") == dimension]
        latest_step = max(row["step"] for row in dimension_rows)
        latest_counts = {
            row["group"]: row["count"]
            for row in dimension_rows
            if row["step"] == latest_step
        }
        groups = sorted(latest_counts, key=lambda group: latest_counts[group], reverse=True)[:12]
        for group in groups:
            group_rows = [row for row in dimension_rows if row["group"] == group]
            group_rows.sort(key=lambda row: row["step"])
            axis.plot(
                [row["step"] for row in group_rows],
                [row.get("mae", float("nan")) for row in group_rows],
                marker="o",
                linewidth=1.5,
                label=f"{group} (n={group_rows[-1]['count']})",
            )
        axis.set_title(f"Score MAE By {dimension}")
        axis.set_xlabel("step")
        axis.set_ylabel("mae")
        axis.set_ylim(bottom=0.0)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=160)
    plt.close(figure)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = resolve_checkpoint_path(
        args.resume_from_checkpoint,
        args.output_dir,
    )

    metrics_jsonl = args.output_dir / "metrics.jsonl"
    metrics_csv = args.output_dir / "metrics.csv"
    group_metrics_jsonl = args.output_dir / "group_metrics.jsonl"
    group_metrics_csv = args.output_dir / "group_metrics.csv"
    plot_png = args.output_dir / "training_curves.png"
    group_plot_png = args.output_dir / "group_score_error_curves.png"
    state_json = args.output_dir / "trainer_state.json"

    if args.overwrite_output and args.output_dir.exists() and resume_checkpoint is None:
        for path in (
            metrics_jsonl,
            metrics_csv,
            group_metrics_jsonl,
            group_metrics_csv,
            plot_png,
            group_plot_png,
            state_json,
        ):
            if path.exists():
                path.unlink()

    save_json(args.output_dir / "training_args.json", vars(args))

    train_dataset = PointwiseRerankDataset(args.train_file, max_samples=args.max_train_samples)
    test_dataset = PointwiseRerankDataset(args.test_file, max_samples=args.max_eval_samples)
    label_counts = {
        "binary_target_source": "relevance_score > 0.5",
        "prediction_yes_rule": "predicted_score > 0.5",
        "train_positive": sum(row["binary_label"] == 1 for row in train_dataset.rows),
        "train_negative": sum(row["binary_label"] == 0 for row in train_dataset.rows),
        "test_positive": sum(row["binary_label"] == 1 for row in test_dataset.rows),
        "test_negative": sum(row["binary_label"] == 0 for row in test_dataset.rows),
        "train_avg_label_score": float(np.mean([row["label"] for row in train_dataset.rows])),
        "test_avg_label_score": float(np.mean([row["label"] for row in test_dataset.rows])),
        "train_score_counts": score_counts(train_dataset.rows),
        "test_score_counts": score_counts(test_dataset.rows),
        "train_skipped": train_dataset.skipped,
        "test_skipped": test_dataset.skipped,
        "train_group_counts": group_counts(train_dataset.rows),
        "test_group_counts": group_counts(test_dataset.rows),
        "train_category_counts": category_counts(train_dataset.rows),
        "test_category_counts": category_counts(test_dataset.rows),
    }
    save_json(args.output_dir / "data_summary.json", label_counts)

    model, tokenizer = build_model_and_tokenizer(args)
    collator = PairCollator(
        tokenizer,
        max_length=args.max_length,
        instruction=args.instruction,
    )

    def make_train_loader(epoch_index: int) -> DataLoader[dict[str, torch.Tensor]]:
        generator = torch.Generator()
        generator.manual_seed(args.seed + epoch_index)
        return DataLoader(
            train_dataset,
            batch_size=args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=args.dataloader_num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        )

    train_loader_for_length = make_train_loader(0)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if not (args.load_in_4bit or args.load_in_8bit):
        model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = math.ceil(len(train_loader_for_length) / args.gradient_accumulation_steps)
    max_train_steps = args.max_train_steps or steps_per_epoch * args.num_train_epochs
    warmup_steps = args.warmup_steps
    if warmup_steps == 0 and args.warmup_ratio > 0:
        warmup_steps = int(max_train_steps * args.warmup_ratio)
    scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")
    use_amp = (args.fp16 or args.bf16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16

    best_metric = float("inf") if metric_lower_is_better(args.metric_for_best_model) else -float("inf")
    best_step = 0
    global_step = 0
    completed_epochs = 0
    resume_batch_index = 0
    running_loss = 0.0
    running_count = 0
    start_time = time.time()
    resume_state = load_training_state(
        checkpoint_dir=resume_checkpoint,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    if resume_state:
        global_step = int(resume_state.get("global_step", 0))
        completed_epochs = int(resume_state.get("completed_epochs", 0))
        resume_batch_index = int(resume_state.get("batch_index", 0))
        best_metric = float(resume_state.get("best_metric", best_metric))
        best_step = int(resume_state.get("best_step", best_step))
        start_time = time.time() - float(resume_state.get("elapsed_seconds", 0.0))
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(total=max_train_steps, initial=global_step, desc="train")
    while global_step < max_train_steps and completed_epochs < args.num_train_epochs:
        epoch_number = completed_epochs + 1
        train_loader = make_train_loader(completed_epochs)
        for batch_index, batch in enumerate(train_loader, start=1):
            if resume_state and batch_index <= resume_batch_index:
                continue
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, _ = compute_loss(model, batch, soft_loss_type=args.soft_loss_type)
                loss = loss / args.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.detach().cpu()) * args.gradient_accumulation_steps
            running_count += 1

            if batch_index % args.gradient_accumulation_steps != 0:
                continue

            if args.max_grad_norm > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            progress.update(1)
            epoch_float = completed_epochs + batch_index / max(1, len(train_loader))

            if global_step % args.logging_steps == 0:
                train_loss = running_loss / max(1, running_count)
                running_loss = 0.0
                running_count = 0
                metrics = TrainMetrics(
                    step=global_step,
                    epoch=round(epoch_float, 4),
                    split="train",
                    loss=train_loss,
                    learning_rate=float(scheduler.get_last_lr()[0]),
                    elapsed_seconds=round(time.time() - start_time, 2),
                )
                append_metrics_jsonl(metrics_jsonl, metrics)
                append_metrics_csv(metrics_csv, metrics)
                progress.set_postfix(loss=f"{train_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

            should_eval = global_step % args.eval_steps == 0 or global_step == max_train_steps
            if should_eval:
                eval_result = evaluate(
                    model=model,
                    dataloader=test_loader,
                    device=device,
                    use_amp=use_amp,
                    bf16=args.bf16,
                    max_eval_batches=args.max_eval_batches,
                    soft_loss_type=args.soft_loss_type,
                )
                metrics = TrainMetrics(
                    step=global_step,
                    epoch=round(epoch_float, 4),
                    split="test",
                    eval_loss=eval_result["eval_loss"],
                    accuracy=eval_result["accuracy"],
                    precision=eval_result["precision"],
                    recall=eval_result["recall"],
                    f1=eval_result["f1"],
                    auc=eval_result["auc"],
                    mae=eval_result["mae"],
                    mse=eval_result["mse"],
                    rmse=eval_result["rmse"],
                    bias=eval_result["bias"],
                    max_abs_error=eval_result["max_abs_error"],
                    pearson=eval_result["pearson"],
                    learning_rate=float(scheduler.get_last_lr()[0]),
                    elapsed_seconds=round(time.time() - start_time, 2),
                )
                append_metrics_jsonl(metrics_jsonl, metrics)
                append_metrics_csv(metrics_csv, metrics)
                for dimension, key in (
                    ("sample_type", "sample_group_metrics"),
                    ("target_score", "score_group_metrics"),
                    ("category", "category_group_metrics"),
                ):
                    append_group_metrics(
                        jsonl_path=group_metrics_jsonl,
                        csv_path=group_metrics_csv,
                        step=global_step,
                        epoch=round(epoch_float, 4),
                        dimension=dimension,
                        group_metrics=eval_result[key],
                    )

                current_metric = float(eval_result.get(args.metric_for_best_model, float("nan")))

                checkpoint_dir = args.output_dir / f"checkpoint-step-{global_step}"
                if args.save_checkpoints:
                    save_training_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        global_step=global_step,
                        completed_epochs=completed_epochs,
                        batch_index=batch_index,
                        best_metric=best_metric,
                        best_step=best_step,
                        start_time=start_time,
                    )
                    rotate_checkpoints(args.output_dir, args.save_total_limit)

                if is_better_metric(current_metric, best_metric, args.metric_for_best_model):
                    best_metric = current_metric
                    best_step = global_step
                    save_adapter(model, tokenizer, args.output_dir / "best_adapter")

                save_json(
                    state_json,
                    {
                        "global_step": global_step,
                        "epoch": epoch_float,
                        "best_step": best_step,
                        "best_metric": best_metric,
                        "metric_for_best_model": args.metric_for_best_model,
                        "elapsed_seconds": round(time.time() - start_time, 2),
                    },
                )
                plot_metrics(metrics_jsonl, plot_png)
                plot_group_metrics(group_metrics_jsonl, group_plot_png)

            if global_step >= max_train_steps:
                break
        completed_epochs = epoch_number
        resume_state = {}
        resume_batch_index = 0

    progress.close()
    save_adapter(model, tokenizer, args.output_dir / "final_adapter")
    plot_metrics(metrics_jsonl, plot_png)
    plot_group_metrics(group_metrics_jsonl, group_plot_png)
    save_json(
        state_json,
        {
            "global_step": global_step,
            "best_step": best_step,
            "best_metric": best_metric,
            "metric_for_best_model": args.metric_for_best_model,
            "elapsed_seconds": round(time.time() - start_time, 2),
            "finished": True,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune a local Qwen3 reranker with soft pointwise relevance labels."
    )
    parser.add_argument("--model-path", type=Path, required=True, help="local Qwen3 reranker/base model path")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument(
        "--resume-from-checkpoint",
        help=(
            "checkpoint path to resume from, or 'latest' to use the newest "
            "checkpoint under --output-dir"
        ),
    )

    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--instruction",
        default=DEFAULT_INSTRUCTION,
        help="Qwen3 reranker task instruction inserted before each query/document pair.",
    )
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--soft-loss-type",
        default="full_vocab_soft_ce",
        choices=sorted(SOFT_LOSS_TYPES),
        help=(
            "full_vocab_soft_ce uses full-vocabulary log-softmax with soft yes/no targets; "
            "candidate_soft_ce normalizes only over no/yes; bce_score applies BCE to logit_yes-logit_no."
        ),
    )

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--lora-bias", default="none", choices=["none", "all", "lora_only"])

    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument(
        "--metric-for-best-model",
        default="rmse",
        choices=[
            "eval_loss",
            "mae",
            "mse",
            "rmse",
            "max_abs_error",
            "pearson",
            "auc",
            "f1",
            "accuracy",
            "precision",
            "recall",
        ],
        help="Metric used to save best_adapter. Error metrics are minimized; other metrics are maximized.",
    )
    parser.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--max-eval-batches", type=int)

    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260616)

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--bnb-4bit-quant-type", default="nf4")
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-slow-tokenizer", action="store_true")
    parser.add_argument("--ignore-mismatched-sizes", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    if args.overwrite_output and args.resume_from_checkpoint:
        parser.error("--overwrite-output cannot be used with --resume-from-checkpoint")
    if args.per_device_train_batch_size < 1:
        parser.error("--per-device-train-batch-size must be at least 1")
    if args.per_device_eval_batch_size < 1:
        parser.error("--per-device-eval-batch-size must be at least 1")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be at least 1")
    if args.eval_steps < 1:
        parser.error("--eval-steps must be at least 1")
    if args.logging_steps < 1:
        parser.error("--logging-steps must be at least 1")
    if args.bf16 and args.fp16:
        parser.error("--bf16 and --fp16 cannot both be enabled")
    if args.load_in_4bit and args.load_in_8bit:
        parser.error("--load-in-4bit and --load-in-8bit cannot both be enabled")
    if args.cpu and (args.fp16 or args.bf16 or args.load_in_4bit or args.load_in_8bit):
        parser.error("--cpu cannot be combined with fp16/bf16/quantized loading")
    return args


def main() -> int:
    train(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
