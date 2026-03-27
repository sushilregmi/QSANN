from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .config import DEFAULT_DATA_ROOT, PRESETS
from .data import PAD_TOKEN, build_vocab, load_dataset
from .models import build_model

FINAL_TEST_RE = re.compile(r"final_test\s+loss=([0-9.]+)\s+acc=([0-9.]+)\s+mse=([0-9.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed QSANN reproduction experiments.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(PRESETS.keys()), required=True)
    parser.add_argument("--models", nargs="+", choices=("naive", "csann", "qsann"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("experiment_results.csv"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def compute_parameter_counts(dataset: str, model_name: str, data_root: Path, sample_size: int) -> tuple[int, int]:
    preset = PRESETS[dataset]
    splits = load_dataset(dataset, data_root=data_root, sample_size=sample_size, seed=7)
    vocab = build_vocab(splits.train)
    model = build_model(
        model_name=model_name,
        vocab_size=len(vocab),
        embed_dim=preset.embed_dim,
        qubits=preset.qubits,
        encoder_depth=preset.encoder_depth,
        qkv_depth=preset.qkv_depth,
        pad_id=vocab[PAD_TOKEN],
    )
    total_params = sum(parameter.numel() for parameter in model.parameters())
    paper_style_params = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if not name.startswith("embedding.") and not name.startswith("embedding.embedding.")
    )
    return total_params, paper_style_params


def run_one(dataset: str, model: str, seed: int, args: argparse.Namespace) -> dict[str, float | int | str]:
    preset = PRESETS[dataset]
    cmd = [
        sys.executable,
        "-m",
        "qsann_repro.train",
        "--dataset",
        dataset,
        "--model",
        model,
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--data-root",
        str(args.data_root),
        "--sample-size",
        str(args.sample_size),
        "--max-length",
        str(args.max_length),
        "--epochs",
        str(args.epochs or preset.epochs),
        "--batch-size",
        str(args.batch_size or preset.batch_size),
    ]
    env = dict(**__import__("os").environ)
    src_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src_root if not env.get("PYTHONPATH") else f"{src_root}:{env['PYTHONPATH']}"

    started = time.perf_counter()
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    runtime_seconds = time.perf_counter() - started

    match = FINAL_TEST_RE.search(completed.stdout)
    if not match:
        raise RuntimeError(
            f"Could not find final_test line for dataset={dataset}, model={model}, seed={seed}.\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

    total_params, paper_style_params = compute_parameter_counts(
        dataset=dataset,
        model_name=model,
        data_root=args.data_root,
        sample_size=args.sample_size,
    )

    return {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "loss": float(match.group(1)),
        "acc": float(match.group(2)),
        "mse": float(match.group(3)),
        "runtime_seconds": runtime_seconds,
        "total_params": total_params,
        "paper_style_params": paper_style_params,
    }


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    groups: dict[tuple[str, str], list[dict[str, float | int | str]]] = {}
    for row in rows:
        groups.setdefault((str(row["dataset"]), str(row["model"])), []).append(row)

    for (dataset, model), group_rows in sorted(groups.items()):
        accs = [float(row["acc"]) for row in group_rows]
        losses = [float(row["loss"]) for row in group_rows]
        runtimes = [float(row["runtime_seconds"]) for row in group_rows]
        total_params = int(group_rows[0]["total_params"])
        paper_style_params = int(group_rows[0]["paper_style_params"])
        acc_mean = statistics.mean(accs)
        acc_std = statistics.pstdev(accs) if len(accs) > 1 else 0.0
        loss_mean = statistics.mean(losses)
        runtime_mean = statistics.mean(runtimes)
        print(
            f"dataset={dataset} model={model} runs={len(group_rows)} "
            f"acc_mean={acc_mean:.4f} acc_std={acc_std:.4f} "
            f"loss_mean={loss_mean:.4f} runtime_mean_s={runtime_mean:.2f} "
            f"paper_style_params={paper_style_params} total_params={total_params}"
        )


def write_csv(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "model",
        "seed",
        "loss",
        "acc",
        "mse",
        "runtime_seconds",
        "paper_style_params",
        "total_params",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows: list[dict[str, float | int | str]] = []

    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                print(f"running dataset={dataset} model={model} seed={seed}", flush=True)
                row = run_one(dataset=dataset, model=model, seed=seed, args=args)
                rows.append(row)
                print(
                    f"finished dataset={dataset} model={model} seed={seed} "
                    f"acc={row['acc']:.4f} loss={row['loss']:.4f}",
                    flush=True,
                )

    write_csv(rows, args.output)
    print_summary(rows)
    print(f"saved_results={args.output}")


if __name__ == "__main__":
    main()
