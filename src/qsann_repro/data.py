from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass(frozen=True)
class Example:
    tokens: tuple[str, ...]
    label: int


@dataclass(frozen=True)
class TextSplits:
    train: list[Example]
    val: list[Example]
    test: list[Example]


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split() if part.strip())


def _read_labeled_token_lines(path: Path) -> list[Example]:
    examples: list[Example] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        label_str, text = line.split(maxsplit=1)
        examples.append(Example(tokens=_tokenize(text), label=int(label_str)))
    return examples


def load_mc(data_root: Path) -> TextSplits:
    mc_root = data_root / "MC"
    return TextSplits(
        train=_read_labeled_token_lines(mc_root / "mc_train_data.txt"),
        val=_read_labeled_token_lines(mc_root / "mc_dev_data.txt"),
        test=_read_labeled_token_lines(mc_root / "mc_test_data.txt"),
    )


def load_rp(data_root: Path) -> TextSplits:
    rp_root = data_root / "RP"
    train = _read_labeled_token_lines(rp_root / "rp_train_data.txt")
    test = _read_labeled_token_lines(rp_root / "rp_test_data.txt")
    return TextSplits(train=train, val=[], test=test)


def _parse_fasttext_line(line: str) -> Example:
    if not line.startswith("__label__"):
        raise ValueError(f"Unexpected fastText line: {line[:80]}")
    label_str, text = line.split(maxsplit=1)
    label = 1 if label_str == "__label__2" else 0
    return Example(tokens=_tokenize(text), label=label)


def _balanced_sample(
    examples: Iterable[Example],
    total_size: int,
    seed: int,
) -> list[Example]:
    positives = [example for example in examples if example.label == 1]
    negatives = [example for example in examples if example.label == 0]
    per_class = total_size // 2
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    return positives[:per_class] + negatives[:per_class]


def load_amazon(data_root: Path, sample_size: int = 1000, seed: int = 7) -> TextSplits:
    amazon_root = data_root / "Amazon"
    all_examples: list[Example] = []
    for file_name in ("train.ft.txt", "test.ft.txt"):
        path = amazon_root / file_name
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    all_examples.append(_parse_fasttext_line(line))
    sampled = _balanced_sample(all_examples, total_size=sample_size, seed=seed)
    random.Random(seed).shuffle(sampled)
    split = int(0.8 * len(sampled))
    return TextSplits(train=sampled[:split], val=[], test=sampled[split:])


def load_yelp(data_root: Path, sample_size: int = 1000, seed: int = 7) -> TextSplits:
    review_path = data_root / "Yelp" / "yelp_academic_dataset_review.json"
    examples: list[Example] = []
    with review_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            stars = float(payload["stars"])
            if stars >= 4.0:
                label = 1
            elif stars <= 2.0:
                label = 0
            else:
                continue
            examples.append(Example(tokens=_tokenize(payload["text"]), label=label))
    sampled = _balanced_sample(examples, total_size=sample_size, seed=seed)
    random.Random(seed).shuffle(sampled)
    split = int(0.8 * len(sampled))
    return TextSplits(train=sampled[:split], val=[], test=sampled[split:])


def load_imdb(data_root: Path, sample_size: int = 1000, seed: int = 7) -> TextSplits:
    del sample_size, seed
    imdb_root = data_root / "IMDb"
    raise ValueError(
        f"Expected a review-sentiment dataset for IMDb, but found metadata files under {imdb_root}. "
        "Supply the paper-style IMDb sentiment data before running this dataset."
    )


LOADERS: dict[str, Callable[..., TextSplits]] = {
    "mc": load_mc,
    "rp": load_rp,
    "amazon": load_amazon,
    "yelp": load_yelp,
    "imdb": load_imdb,
}


def load_dataset(
    dataset_name: str,
    data_root: Path,
    sample_size: int = 1000,
    seed: int = 7,
) -> TextSplits:
    name = dataset_name.lower()
    if name not in LOADERS:
        raise KeyError(f"Unsupported dataset: {dataset_name}")
    loader = LOADERS[name]
    if name in {"amazon", "yelp", "imdb"}:
        return loader(data_root, sample_size=sample_size, seed=seed)
    return loader(data_root)


def build_vocab(
    examples: Iterable[Example],
    min_freq: int = 1,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for example in examples:
        counter.update(example.tokens)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


class TextDataset(Dataset):
    def __init__(self, examples: list[Example], vocab: dict[str, int]) -> None:
        self.examples = examples
        self.vocab = vocab
        self.unk_id = vocab[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        token_ids = [self.vocab.get(token, self.unk_id) for token in example.tokens]
        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "label": torch.tensor(example.label, dtype=torch.float32),
        }


def make_collate_fn(max_length: int, pad_id: int = 0) -> Callable:
    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        lengths = [min(item["input_ids"].shape[0], max_length) for item in batch]
        max_batch_length = max(lengths) if lengths else max_length
        input_ids = torch.full((len(batch), max_batch_length), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_batch_length), dtype=torch.float32)
        labels = torch.zeros(len(batch), dtype=torch.float32)
        for row, item in enumerate(batch):
            sequence = item["input_ids"][:max_batch_length]
            input_ids[row, : sequence.shape[0]] = sequence
            attention_mask[row, : sequence.shape[0]] = 1.0
            labels[row] = item["label"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def create_dataloaders(
    splits: TextSplits,
    batch_size: int,
    max_length: int,
    min_freq: int = 1,
) -> tuple[dict[str, DataLoader], dict[str, int]]:
    vocab = build_vocab(splits.train, min_freq=min_freq)
    datasets = {
        "train": TextDataset(splits.train, vocab),
        "test": TextDataset(splits.test, vocab),
    }
    if splits.val:
        datasets["val"] = TextDataset(splits.val, vocab)

    collate_fn = make_collate_fn(max_length=max_length, pad_id=vocab[PAD_TOKEN])
    dataloaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            collate_fn=collate_fn,
        )
        for split, dataset in datasets.items()
    }
    return dataloaders, vocab
