from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DEFAULT_DATA_ROOT, PRESETS
from .data import PAD_TOKEN, create_dataloaders, load_dataset
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    predictions = (probs >= 0.5).float()
    accuracy = (predictions == labels).float().mean().item()
    mse = torch.mean((probs - labels) ** 2).item()
    return {"accuracy": accuracy, "mse": mse}


def run_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    criterion,
    device: torch.device,
    train: bool,
) -> dict[str, float]:
    if train:
        model.train()
    else:
        model.eval()
    loss_total = 0.0
    logits_all = []
    labels_all = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.set_grad_enabled(train):
            logits = model(input_ids, attention_mask)
            loss = criterion(torch.sigmoid(logits), labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        loss_total += loss.item() * input_ids.shape[0]
        logits_all.append(logits.detach().cpu())
        labels_all.append(labels.detach().cpu())
    logits_cat = torch.cat(logits_all)
    labels_cat = torch.cat(labels_all)
    metrics = compute_metrics(logits_cat, labels_cat)
    metrics["loss"] = loss_total / len(dataloader.dataset)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train QSANN reproduction models.")
    parser.add_argument("--dataset", choices=sorted(PRESETS.keys()), required=True)
    parser.add_argument("--model", choices=("naive", "csann", "qsann"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    preset = PRESETS[args.dataset]
    set_seed(args.seed)

    splits = load_dataset(
        dataset_name=args.dataset,
        data_root=args.data_root,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    dataloaders, vocab = create_dataloaders(
        splits=splits,
        batch_size=args.batch_size or preset.batch_size,
        max_length=args.max_length,
    )

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = build_model(
        model_name=args.model,
        vocab_size=len(vocab),
        embed_dim=preset.embed_dim,
        qubits=preset.qubits,
        encoder_depth=preset.encoder_depth,
        qkv_depth=preset.qkv_depth,
        pad_id=vocab[PAD_TOKEN],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate or preset.lr,
        weight_decay=args.weight_decay if args.weight_decay is not None else preset.weight_decay,
    )
    criterion = nn.MSELoss()
    epochs = args.epochs or preset.epochs

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=dataloaders["train"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=True,
        )
        eval_split = "val" if "val" in dataloaders else "test"
        eval_metrics = run_epoch(
            model=model,
            dataloader=dataloaders[eval_split],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train=False,
        )
        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"{eval_split}_loss={eval_metrics['loss']:.4f} {eval_split}_acc={eval_metrics['accuracy']:.4f}"
        )

    test_metrics = run_epoch(
        model=model,
        dataloader=dataloaders["test"],
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train=False,
    )
    print(
        "final_test "
        f"loss={test_metrics['loss']:.4f} "
        f"acc={test_metrics['accuracy']:.4f} "
        f"mse={test_metrics['mse']:.4f}"
    )


if __name__ == "__main__":
    main()
