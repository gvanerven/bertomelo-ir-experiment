"""Fine-tune a ModernBERT encoder as a cross-encoder reranker on mMARCO (Portuguese).

Multi-GPU (DDP via accelerate) version.

The script trains a sequence-classification head (a single relevance score,
``num_labels=1``) on top of a ModernBERT checkpoint using the ``train`` split
of ``unicamp-dl/mmarco`` (config ``portuguese``), which is made of
``(query, positive, negative)`` triples.

For every triple, the model scores ``(query, positive)`` and ``(query,
negative)`` -- both in a single forward pass of size 2B -- and is optimized
with a pairwise logistic loss (``softplus(neg_score - pos_score)``).

Launch (2 GPUs)
---------------
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train_rerank.py \\
    --model_name_or_path unb-labia/BERTomelo-ModernBERT-Base-8k-Experimental \\
    --output_dir /home/gustavocgve/rede/output-rerank/bertomelo-modernbert-base-8k-ft-rerank-ptbr \\
    --dataset_dir /home/gustavocgve/rede/data/mmarco-portuguese \\
    --num_train_epochs 1 \\
    --eval_size 1000 \\
    --per_device_train_batch_size 32 \\
    --attn_implementation flash_attention_2 \\
    --bf16 --learning_rate 5e-4

Alternative: torchrun --nproc_per_node=2 train_rerank.py ...

In background:
nohup accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train_rerank.py [args] > train.log 2>&1 &

Note: the effective batch size is
per_device_train_batch_size * num_gpus * gradient_accumulation_steps.

Streaming (full ~39.7M-example train split):
accelerate launch --multi_gpu --num_processes 2 train_rerank.py --streaming --max_steps 200000
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

import datasets
import torch
import torch.nn.functional as F
import transformers
from datasets import IterableDataset as HFIterableDataset
from datasets import load_dataset, load_from_disk
from torch.utils.data import Dataset, IterableDataset, Subset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    EvalPrediction,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune ModernBERT as a cross-encoder reranker on mMARCO (pt).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument("--model_name_or_path", type=str, default="unb-labia/BERTomelo-ModernBERT-Base-v1")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        help="Optional attention implementation override (e.g. 'sdpa', 'flash_attention_2').",
    )

    # Dataset
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to the dataset directory (if already downloaded).")
    parser.add_argument("--dataset_name", type=str, default="unicamp-dl/mmarco")
    parser.add_argument("--dataset_config", type=str, default="portuguese")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle_buffer_size", type=int, default=10_000)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--eval_size", type=int, default=0,
                        help="Fixed number of held-out triples (used when --eval_fraction is 0).")
    parser.add_argument("--eval_fraction", type=float, default=0.0,
                        help="Fraction of QUERIES held out as the eval pool (e.g. 0.2). Split by query, "
                             "so no query appears in both train and eval. Map-style datasets only.")
    parser.add_argument("--eval_sample_size", type=int, default=None,
                        help="If set, each evaluation draws this many random triples from the eval pool "
                             "(new sample at every eval, same sample on every GPU).")
    parser.add_argument("--split_num_proc", type=int, default=8,
                        help="Processes used to split the dataset by query.")
    parser.add_argument("--max_length", type=int, default=8192)

    # Optimization
    parser.add_argument("--train_output_dir", type=str, default="./output/train-modernbert-rerank-ptbr")
    parser.add_argument("--output_dir", type=str, default="./output/modernbert-rerank-ptbr")
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--activation_checkpointing", action="store_true",
                        help="Enable gradient checkpointing (non-reentrant, DDP-safe).")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")

    # Logging / checkpointing
    parser.add_argument("--logging_steps", type=int, default=1000)
    parser.add_argument("--save_strategy", type=str, default="steps", choices=["no", "steps", "epoch", "best"])
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=4)
    parser.add_argument("--dataloader_num_workers", type=int, default=8,
                        help="Workers PER PROCESS (total = this * num_gpus).")
    parser.add_argument("--seed", type=int, default=42)

    # Hub
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    return parser.parse_args()


class RerankDataset(Dataset):
    """Map-style wrapper around a (query, positive, negative) triples dataset."""

    def __init__(self, hf_dataset):
        self.hf_dataset = hf_dataset

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        example = self.hf_dataset[idx]
        return {"query": example["query"], "positive": example["positive"], "negative": example["negative"]}


class RerankIterableDataset(IterableDataset):
    """Iterable wrapper around a streamed (query, positive, negative) triples dataset."""

    def __init__(self, hf_dataset: HFIterableDataset):
        self.hf_dataset = hf_dataset

    def __iter__(self) -> Iterable[Dict[str, str]]:
        for example in self.hf_dataset:
            yield {"query": example["query"], "positive": example["positive"], "negative": example["negative"]}

    def set_epoch(self, epoch: int) -> None:
        # Lets the Trainer reshuffle the stream each epoch (same seed on every rank).
        if hasattr(self.hf_dataset, "set_epoch"):
            self.hf_dataset.set_epoch(epoch)


@dataclass
class RerankCollator:
    """Tokenizes positives and negatives together: batch of size 2B.

    Rows [0, B) are (query, positive); rows [B, 2B) are (query, negative).
    A single forward pass per step avoids DDP issues with multiple forwards
    before backward (and is a bit faster).
    """

    tokenizer: PreTrainedTokenizerBase
    max_length: int = 8192

    def __call__(self, features: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        queries = [f["query"] for f in features]
        positives = [f["positive"] for f in features]
        negatives = [f["negative"] for f in features]

        enc = self.tokenizer(
            queries + queries,
            positives + negatives,
            padding=True,
            truncation="only_second",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return dict(enc)


class RerankTrainer(Trainer):
    """Trainer with a pairwise logistic loss over (positive, negative) scores.

    If ``eval_sample_size`` is set, every call to ``evaluate`` draws a fresh
    random subset of that size from the eval pool. The generator is seeded with
    ``seed + global_step``, so all GPUs pick the same subset and a resumed run
    reproduces the same samples.
    """

    def __init__(self, *args, eval_sample_size: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_sample_size = eval_sample_size

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        pool = eval_dataset if eval_dataset is not None else self.eval_dataset
        if (
            self.eval_sample_size
            and isinstance(pool, Dataset)
            and hasattr(pool, "__len__")
            and len(pool) > self.eval_sample_size
        ):
            g = torch.Generator().manual_seed(self.args.seed + self.state.global_step)
            idx = torch.randperm(len(pool), generator=g)[: self.eval_sample_size]
            idx = idx.sort().values.tolist()  # sorted -> faster Arrow reads
            pool = Subset(pool, idx)
        return super().evaluate(eval_dataset=pool, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        logits = model(**inputs).logits.squeeze(-1)
        bsz = logits.size(0) // 2
        pos_logits, neg_logits = logits[:bsz], logits[bsz:]

        loss = F.softplus(neg_logits - pos_logits).mean()

        if return_outputs:
            return loss, {"logits": torch.stack([pos_logits, neg_logits], dim=1)}
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return (loss.detach(), None, None)
        return (loss.detach(), outputs["logits"].detach(), None)


def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    logits = eval_pred.predictions
    pos_scores, neg_scores = logits[:, 0], logits[:, 1]
    return {"pairwise_accuracy": float((pos_scores > neg_scores).mean())}


def build_datasets(args: argparse.Namespace):
    if args.dataset_dir is not None:
        logger.info("Loading dataset from disk: %s", args.dataset_dir)
        raw_dataset = load_from_disk(args.dataset_dir)["train"]
    else:
        logger.info(
            "Loading dataset %s/%s (split=%s, streaming=%s)",
            args.dataset_name, args.dataset_config, args.dataset_split, args.streaming,
        )
        raw_dataset = load_dataset(
            args.dataset_name, args.dataset_config, split=args.dataset_split, streaming=args.streaming,
        )

    if args.dataset_dir is None and args.streaming:
        if args.max_steps <= 0 and args.max_train_samples is None:
            raise ValueError("With --streaming you must set --max_steps, or bound the run with --max_train_samples.")

        # Same seed on every rank -> identical stream order; accelerate then gives
        # each process a disjoint slice (dispatch_batches=False, see TrainingArguments).
        raw_dataset = raw_dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer_size)

        eval_raw = None
        train_raw = raw_dataset
        if args.eval_size > 0:
            eval_raw = raw_dataset.take(args.eval_size)
            train_raw = raw_dataset.skip(args.eval_size)
        if args.max_train_samples is not None:
            train_raw = train_raw.take(args.max_train_samples)

        train_dataset = RerankIterableDataset(train_raw)
        eval_dataset = RerankIterableDataset(eval_raw) if eval_raw is not None else None
        return train_dataset, eval_dataset

    # Map-style: the Trainer adds a DistributedSampler automatically.
    if args.eval_fraction > 0:
        # Split by QUERY (hash of the text): the same query has many triples in
        # mMARCO, so a per-triple split would leak queries into the eval set and
        # inflate the metrics. Hashing is deterministic -> identical on every GPU.
        threshold = int(args.eval_fraction * 10_000)

        def query_bucket(batch):
            return {
                "_bucket": [
                    int(hashlib.md5(q.encode("utf-8")).hexdigest()[:8], 16) % 10_000
                    for q in batch["query"]
                ]
            }

        bucketed = raw_dataset.map(query_bucket, batched=True, num_proc=args.split_num_proc,
                                   desc="Hashing queries")
        eval_hf = bucketed.filter(lambda b: [x < threshold for x in b], input_columns="_bucket",
                                  batched=True, num_proc=args.split_num_proc, desc="Eval split")
        train_hf = bucketed.filter(lambda b: [x >= threshold for x in b], input_columns="_bucket",
                                   batched=True, num_proc=args.split_num_proc, desc="Train split")
        if args.max_train_samples is not None:
            train_hf = train_hf.shuffle(seed=args.seed)
            train_hf = train_hf.select(range(min(args.max_train_samples, len(train_hf))))
        logger.info("Query-level split: %d train / %d eval triples", len(train_hf), len(eval_hf))
        # No need to shuffle train here: the Trainer's sampler shuffles every epoch.
        return RerankDataset(train_hf), RerankDataset(eval_hf)

    raw_dataset = raw_dataset.shuffle(seed=args.seed)

    eval_hf = None
    train_hf = raw_dataset
    if args.eval_size > 0:
        eval_hf = raw_dataset.select(range(args.eval_size))
        train_hf = raw_dataset.select(range(args.eval_size, len(raw_dataset)))
    if args.max_train_samples is not None:
        train_hf = train_hf.select(range(min(args.max_train_samples, len(train_hf))))

    train_dataset = RerankDataset(train_hf)
    eval_dataset = RerankDataset(eval_hf) if eval_hf is not None else None
    return train_dataset, eval_dataset


def main() -> None:
    args = parse_args()
    has_eval = args.eval_size > 0 or args.eval_fraction > 0
    if args.eval_fraction > 0 and args.streaming:
        raise ValueError("--eval_fraction requires a map-style dataset (use --dataset_dir, not --streaming).")

    # TrainingArguments first: it initializes the distributed environment
    # (one process per GPU, launched by accelerate/torchrun).
    training_args = TrainingArguments(
        output_dir=args.train_output_dir,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        activation_checkpointing=args.activation_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.activation_checkpointing else None,
        fp16=args.fp16,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.eval_steps if has_eval else None,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        seed=args.seed,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        report_to="tensorboard",
        # --- DDP-specific ---
        ddp_find_unused_parameters=False,
        # With an IterableDataset + dynamic padding, batches have different
        # sequence lengths and cannot be concatenated by the main process.
        # Each process reads the stream and keeps only its own slice instead.
        accelerator_config={"dispatch_batches": False},
    )

    # Logs only on the main process (avoids N copies of every message).
    log_level = logging.INFO if training_args.should_log else logging.WARNING
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=log_level)
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    logger.warning(
        "Process rank %d / world size %d, device %s",
        training_args.process_index, training_args.world_size, training_args.device,
    )

    set_seed(args.seed)

    logger.info("Loading tokenizer and model from %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model_kwargs: Dict[str, Any] = {"num_labels": 1}
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation
    # No device_map: in DDP each process holds a full copy of the model and the
    # Trainer moves it to its own GPU. device_map="auto" would split the layers
    # across GPUs (model parallelism), which conflicts with DDP.
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name_or_path, **model_kwargs)

    # Main process prepares shuffle indices / cache first; others reuse them.
    with training_args.main_process_first(desc="dataset loading"):
        train_dataset, eval_dataset = build_datasets(args)

    collator = RerankCollator(tokenizer=tokenizer, max_length=args.max_length)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)] if has_eval else []

    trainer = RerankTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=callbacks,
        compute_metrics=compute_metrics if has_eval else None,
        eval_sample_size=args.eval_sample_size,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    logger.info("Saving final model to %s", args.output_dir)
    trainer.save_model(args.output_dir)  # already saves only on rank 0
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)

    if args.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()