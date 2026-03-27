from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

try:
    import pennylane as qml
except ImportError:  # pragma: no cover - handled at runtime
    qml = None


def _require_pennylane() -> None:
    if qml is None:
        raise ImportError(
            "PennyLane is required for QSANN. Install dependencies with `pip install -r requirements.txt`."
        )


def _init_embedding(module: nn.Embedding) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=0.01)
    if module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


def _init_linear(module: nn.Linear) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=0.01)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class AngleEmbedding(nn.Module):
    """Maps token ids to bounded rotation angles for quantum encoding."""

    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        _init_embedding(self.embedding)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        return torch.tanh(embedded) * math.pi


class ClassicalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        _init_embedding(self.embedding)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


def build_observable_specs(qubits: int, output_dim: int) -> list[tuple[str, tuple[int, ...]]]:
    specs: list[tuple[str, tuple[int, ...]]] = []
    for basis in ("Z", "X", "Y"):
        for wire in range(qubits):
            specs.append((basis, (wire,)))
            if len(specs) == output_dim:
                return specs

    pair_bases = ("ZZ", "XX", "YY", "ZX", "XZ", "ZY", "YZ", "XY", "YX")
    for left in range(qubits):
        for right in range(left + 1, qubits):
            for basis in pair_bases:
                specs.append((basis, (left, right)))
                if len(specs) == output_dim:
                    return specs

    raise ValueError(f"Cannot build {output_dim} observables with {qubits} qubits")


def _apply_observable(spec: tuple[str, tuple[int, ...]]):
    basis, wires = spec
    if basis == "Z":
        return qml.PauliZ(wires[0])
    if basis == "X":
        return qml.PauliX(wires[0])
    if basis == "Y":
        return qml.PauliY(wires[0])

    pair_ops = {
        "ZZ": (qml.PauliZ, qml.PauliZ),
        "XX": (qml.PauliX, qml.PauliX),
        "YY": (qml.PauliY, qml.PauliY),
        "ZX": (qml.PauliZ, qml.PauliX),
        "XZ": (qml.PauliX, qml.PauliZ),
        "ZY": (qml.PauliZ, qml.PauliY),
        "YZ": (qml.PauliY, qml.PauliZ),
        "XY": (qml.PauliX, qml.PauliY),
        "YX": (qml.PauliY, qml.PauliX),
    }
    if basis in pair_ops:
        left_op, right_op = pair_ops[basis]
        return left_op(wires[0]) @ right_op(wires[1])
    raise ValueError(f"Unsupported observable basis: {basis}")


def _apply_encoder(features: torch.Tensor, qubits: int, encoder_depth: int) -> None:
    for wire in range(qubits):
        qml.Hadamard(wires=wire)
    offset = 0
    for wire in range(qubits):
        qml.RX(features[offset + wire], wires=wire)
    offset += qubits
    for wire in range(qubits):
        qml.RY(features[offset + wire], wires=wire)
    offset += qubits
    for _ in range(encoder_depth):
        for wire in range(qubits - 1):
            qml.CNOT(wires=[wire, wire + 1])
        qml.CNOT(wires=[qubits - 1, 0])
        for wire in range(qubits):
            qml.RY(features[offset + wire], wires=wire)
        offset += qubits


def _apply_trainable_ansatz(weights: torch.Tensor, qubits: int, depth: int) -> None:
    offset = 0
    for wire in range(qubits):
        qml.RX(weights[offset + wire], wires=wire)
    offset += qubits
    for wire in range(qubits):
        qml.RY(weights[offset + wire], wires=wire)
    offset += qubits
    for _ in range(depth):
        for wire in range(qubits - 1):
            qml.CNOT(wires=[wire, wire + 1])
        qml.CNOT(wires=[qubits - 1, 0])
        for wire in range(qubits):
            qml.RY(weights[offset + wire], wires=wire)
        offset += qubits


class NaiveClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int = 0) -> None:
        super().__init__()
        self.embedding = ClassicalEmbedding(vocab_size, embed_dim, pad_id=pad_id)
        self.classifier = nn.Linear(embed_dim, 1)
        _init_linear(self.classifier)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        pooled = masked_mean(embedded, attention_mask)
        return self.classifier(pooled).squeeze(-1)


class ClassicalSelfAttentionClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int = 0) -> None:
        super().__init__()
        self.embedding = ClassicalEmbedding(vocab_size, embed_dim, pad_id=pad_id)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.classifier = nn.Linear(embed_dim, 1)
        _init_linear(self.query)
        _init_linear(self.key)
        _init_linear(self.value)
        _init_linear(self.classifier)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = torch.matmul(q, k.transpose(-1, -2))
        invalid = attention_mask.unsqueeze(1) == 0
        scores = scores.masked_fill(invalid, -1e9)
        weights = torch.softmax(scores, dim=-1)
        attended = x + torch.matmul(weights, v)
        pooled = masked_mean(attended, attention_mask)
        return self.classifier(pooled).squeeze(-1)


@dataclass(frozen=True)
class QSANNConfig:
    vocab_size: int
    embed_dim: int
    qubits: int
    encoder_depth: int
    qkv_depth: int
    pad_id: int = 0
    device_name: str = "default.qubit"


class QuantumSelfAttentionClassifier(nn.Module):
    def __init__(self, config: QSANNConfig) -> None:
        super().__init__()
        _require_pennylane()
        self.config = config
        self.embedding = AngleEmbedding(config.vocab_size, config.embed_dim, pad_id=config.pad_id)
        self.classifier = nn.Linear(config.embed_dim, 1)
        _init_linear(self.classifier)

        param_dim = config.qubits * (config.qkv_depth + 2)
        self.query_weights = nn.Parameter(torch.randn(param_dim, dtype=torch.float32) * 0.01)
        self.key_weights = nn.Parameter(torch.randn(param_dim, dtype=torch.float32) * 0.01)
        self.value_weights = nn.Parameter(torch.randn(param_dim, dtype=torch.float32) * 0.01)
        self.observable_specs = build_observable_specs(config.qubits, config.embed_dim)

        self.q_device = qml.device(config.device_name, wires=config.qubits)
        self.k_device = qml.device(config.device_name, wires=config.qubits)
        self.v_device = qml.device(config.device_name, wires=config.qubits)
        self.query_qnode = qml.QNode(self._query_circuit, self.q_device, interface="torch")
        self.key_qnode = qml.QNode(self._key_circuit, self.k_device, interface="torch")
        self.value_qnode = qml.QNode(self._value_circuit, self.v_device, interface="torch")

    def _query_circuit(self, features: torch.Tensor, weights: torch.Tensor):
        _apply_encoder(features, self.config.qubits, self.config.encoder_depth)
        _apply_trainable_ansatz(weights, self.config.qubits, self.config.qkv_depth)
        return qml.expval(qml.PauliZ(0))

    def _key_circuit(self, features: torch.Tensor, weights: torch.Tensor):
        _apply_encoder(features, self.config.qubits, self.config.encoder_depth)
        _apply_trainable_ansatz(weights, self.config.qubits, self.config.qkv_depth)
        return qml.expval(qml.PauliZ(0))

    def _value_circuit(self, features: torch.Tensor, weights: torch.Tensor):
        _apply_encoder(features, self.config.qubits, self.config.encoder_depth)
        _apply_trainable_ansatz(weights, self.config.qubits, self.config.qkv_depth)
        return [qml.expval(_apply_observable(spec)) for spec in self.observable_specs]

    def _run_token_circuits(self, token_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        queries = []
        keys = []
        values = []
        target_dtype = token_features.dtype
        target_device = token_features.device
        for features in token_features:
            query_value = self.query_qnode(features, self.query_weights)
            key_value = self.key_qnode(features, self.key_weights)
            value_output = self.value_qnode(features, self.value_weights)
            queries.append(query_value.to(dtype=target_dtype, device=target_device))
            keys.append(key_value.to(dtype=target_dtype, device=target_device))
            values.append(torch.stack(list(value_output)).to(dtype=target_dtype, device=target_device))
        return torch.stack(queries), torch.stack(keys), torch.stack(values)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        batch_outputs = []
        for sample_embeddings, sample_mask in zip(embedded, attention_mask):
            valid_tokens = sample_embeddings[sample_mask.bool()]
            if valid_tokens.shape[0] == 0:
                batch_outputs.append(torch.zeros(self.config.embed_dim, device=embedded.device, dtype=embedded.dtype))
                continue
            queries, keys, values = self._run_token_circuits(valid_tokens)
            pairwise = queries.unsqueeze(1) - keys.unsqueeze(0)
            weights = torch.exp(-(pairwise ** 2))
            weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-9)
            attended = valid_tokens + torch.matmul(weights, values)
            batch_outputs.append(attended.mean(dim=0).to(dtype=embedded.dtype, device=embedded.device))
        pooled = torch.stack(batch_outputs).to(dtype=embedded.dtype, device=embedded.device)
        return self.classifier(pooled).squeeze(-1)


def masked_mean(values: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    weights = attention_mask.unsqueeze(-1)
    weighted = values * weights
    denom = torch.clamp(weights.sum(dim=1), min=1e-9)
    return weighted.sum(dim=1) / denom


def build_model(
    model_name: str,
    vocab_size: int,
    embed_dim: int,
    qubits: int,
    encoder_depth: int,
    qkv_depth: int,
    pad_id: int = 0,
) -> nn.Module:
    name = model_name.lower()
    if name == "naive":
        return NaiveClassifier(vocab_size=vocab_size, embed_dim=embed_dim, pad_id=pad_id)
    if name == "csann":
        return ClassicalSelfAttentionClassifier(vocab_size=vocab_size, embed_dim=embed_dim, pad_id=pad_id)
    if name == "qsann":
        return QuantumSelfAttentionClassifier(
            QSANNConfig(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                qubits=qubits,
                encoder_depth=encoder_depth,
                qkv_depth=qkv_depth,
                pad_id=pad_id,
            )
        )
    raise KeyError(f"Unsupported model: {model_name}")
