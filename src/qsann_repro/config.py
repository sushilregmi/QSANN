from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    qubits: int
    embed_dim: int
    encoder_depth: int
    qkv_depth: int
    lr: float
    weight_decay: float
    batch_size: int
    epochs: int


PRESETS = {
    "mc": DatasetPreset(
        name="mc",
        qubits=2,
        embed_dim=6,
        encoder_depth=1,
        qkv_depth=1,
        lr=0.002,
        weight_decay=0.0,
        batch_size=1,
        epochs=40,
    ),
    "rp": DatasetPreset(
        name="rp",
        qubits=4,
        embed_dim=24,
        encoder_depth=4,
        qkv_depth=5,
        lr=0.008,
        weight_decay=0.2,
        batch_size=1,
        epochs=50,
    ),
    "yelp": DatasetPreset(
        name="yelp",
        qubits=4,
        embed_dim=12,
        encoder_depth=1,
        qkv_depth=1,
        lr=0.008,
        weight_decay=0.2,
        batch_size=8,
        epochs=20,
    ),
    "imdb": DatasetPreset(
        name="imdb",
        qubits=4,
        embed_dim=12,
        encoder_depth=1,
        qkv_depth=1,
        lr=0.008,
        weight_decay=0.002,
        batch_size=8,
        epochs=20,
    ),
    "amazon": DatasetPreset(
        name="amazon",
        qubits=4,
        embed_dim=12,
        encoder_depth=1,
        qkv_depth=2,
        lr=0.008,
        weight_decay=0.2,
        batch_size=8,
        epochs=20,
    ),
}


DEFAULT_DATA_ROOT = Path("/home/unt.ad.unt.edu/srr0248/Desktop/QML/Data")
