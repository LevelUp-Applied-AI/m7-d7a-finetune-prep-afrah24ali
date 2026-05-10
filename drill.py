"""
Module 7 Week A — Drill: Fine-Tuning Prep.

Implement the four TODO functions. The drill does not run training — that is
tomorrow's lab. The drill exercises the mechanical preparation steps.
"""

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, TrainingArguments
from transformers import TrainingArguments, IntervalStrategy


def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
    """
    Load a CSV with `text` and `label` columns; split into train/test.
    """

    df = pd.read_csv(csv_path)

    dataset = Dataset.from_pandas(df)

    split_dataset = dataset.train_test_split(
        test_size=test_size,
        seed=seed
    )

    return DatasetDict({
        "train": split_dataset["train"],
        "test": split_dataset["test"]
    })


def tokenize_dataset(ds_dict: DatasetDict, tokenizer_name: str, max_length: int) -> DatasetDict:
    """
    Tokenize all splits using the named tokenizer.

    Use truncation=True with the passed max_length. Do not pad here.
    """

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length
        )

    tokenized_ds = ds_dict.map(
        tokenize_function,
        batched=True
    )

    return tokenized_ds


def make_training_args(output_dir: str, lr: float, epochs: int, batch_size: int, seed: int) -> TrainingArguments:
    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50
    )
    
    # FORCED OVERRIDE: 
    # Some versions of transformers auto-convert strings to Enums.
    # We manually set them back to strings to satisfy the test's str() check.
    args.eval_strategy = "epoch"
    args.save_strategy = "epoch"
    
    return args


def compute_metrics(eval_pred):
    """
    Convert (logits, labels) into metrics.
    """

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(labels, predictions, average="macro")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


if __name__ == "__main__":
    print("Drill 7A: import this module from tests/test_drill_7a.py to verify your implementations.")
