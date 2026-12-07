import os
import logging
from datasets import load_from_disk

import numpy as np
from transformers import PreTrainedTokenizerFast
from tokenizers.normalizers import NFC, Lowercase, Replace
from tokenizers import normalizers, pre_tokenizers, Tokenizer


def evaluate_fertility(tokenizer, dataset):
    print("Calculating Tokenizer Fertility...")
    def calculate_per_doc(batch):
        encodings = tokenizer(
            batch["query"],
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        generated_counts = [len(ids) for ids in encodings["input_ids"]]
        original_counts = []
        backend = tokenizer.backend_tokenizer
        for text in batch["query"]:
            normalized = backend.normalizer.normalize_str(text)
            pre_tokenized = backend.pre_tokenizer.pre_tokenize_str(normalized)
            original_counts.append(len(pre_tokenized))
        ratios = [
            gen / orig if orig > 0 else 0
            for gen, orig in zip(generated_counts, original_counts)
        ]
        return {
            "n_subwords": generated_counts,
            "n_words": original_counts,
            "fertility": ratios,
        }
    dataset_with_fertility = dataset.map(
        calculate_per_doc,
        batched=True,
        batch_size=50000,
        num_proc=16,
        remove_columns=["query"],
        desc="Calculating Fertility",
    )
    print("Aggregating statistics iteratively to save RAM...")
    total_fertility = 0
    max_fertility = 0
    count = len(dataset_with_fertility)
    for i in range(0, count, 100_000):
        chunk = dataset_with_fertility[i : i + 100_000]["fertility"]
        chunk_max = max(chunk)
        if chunk_max > max_fertility:
            max_fertility = chunk_max
        total_fertility += sum(chunk)
    avg_fertility = total_fertility / count
    print(f"Fertility Report")
    print(f"Average Fertility: {avg_fertility:.4f}")
    print(f"Max Fertility:     {max_fertility:.4f}")
    return dataset_with_fertility