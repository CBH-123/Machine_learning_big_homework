"""Train only the price encoders. Trading results never enter this module."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import math
import platform

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn

import compare
import features
import market_data
import settings
import strategy
import tcn
from experiments.close_seeds import BLOCKS, FIELDS, read_inputs, write_json

OUT = settings.output_dir("architecture_comparison")
PREDICTIONS = OUT / "predictions.csv"
MANIFEST = OUT / "training.json"
SEEDS = (2024, 2025, 2026)
DEFAULT = 2026
THREADS = 2
WIDTH = 16


# Ported from 545d2ab, step24_sequence_comparison.py. The input is [B, C, T].
class LSTM(nn.Module):
    def __init__(self, extra=0):
        super().__init__()
        self.encoder = nn.LSTM(len(features.FEATURE_NAMES) + extra, WIDTH, batch_first=True)
        self.dropout = nn.Dropout(tcn.DROPOUT)
        self.output = nn.Linear(WIDTH, 1)

    def forward(self, x):
        states, _ = self.encoder(x.transpose(1, 2).contiguous())
        return self.output(self.dropout(states[:, -1])).squeeze(-1)


class PatchTransformer(nn.Module):
    patch_days = 7
    stride_days = 4

    def __init__(self, extra=0, *, channels=None):
        super().__init__()
        if channels is None:
            channels = len(features.FEATURE_NAMES) + extra
        patches, remainder = divmod(tcn.LOOKBACK - self.patch_days, self.stride_days)
        if remainder or patches < 0:
            raise ValueError("The last patch must include the latest session")
        self.embedding = nn.Linear(channels * self.patch_days, WIDTH)
        self.position = nn.Parameter(torch.empty(1, patches + 1, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=WIDTH, nhead=2, dim_feedforward=32, dropout=tcn.DROPOUT,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.output = nn.Linear(WIDTH, 1)

    def forward(self, x):
        patches = x.unfold(-1, self.patch_days, self.stride_days).transpose(1, 2).flatten(2)
        encoded = self.encoder(self.embedding(patches) + self.position)
        return self.output(encoded[:, -1]).squeeze(-1)


class Serial(nn.Module):
    """Reconstruction: feed all LSTM states to the historical patch encoder."""
    def __init__(self, extra=0):
        super().__init__()
        self.lstm = nn.LSTM(len(features.FEATURE_NAMES) + extra, WIDTH, batch_first=True)
        self.transformer = PatchTransformer(channels=WIDTH)

    def forward(self, x):
        states, _ = self.lstm(x.transpose(1, 2).contiguous())
        return self.transformer(states.transpose(1, 2))


MODELS = {"tcn": tcn.TinyTCN, "lstm": LSTM, "transformer": PatchTransformer, "serial": Serial}
JOBS = [(model, seed) for model in ("serial", "transformer", "lstm", "tcn")
        for seed in reversed(SEEDS) if seed == DEFAULT or model in ("tcn", "transformer")]


def column(model, seed):
    return f"{model}_{seed}"


def inputs():
    return {
        "columns": [column(*job) for job in JOBS],
        "blocks": {name: list(bounds) for name, bounds in BLOCKS.items()},
        "threads": THREADS, "device": "cpu", "config": json.loads(json.dumps(settings.snapshot())),
        "sha256": {**compare.source_hashes(), **{
            name: compare.file_hash(settings.PROJECT_ROOT / name) for name in (
                "experiments/architecture_training.py", "experiments/close_seeds.py",
                "outputs/unified_comparison/input_signals.csv",
            )}},
    }


def train_one(job):
    model, seed = job
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    prices, _ = read_inputs("course")
    result = []
    old_seed = tcn.SEED
    try:
        tcn.SEED = seed
        with threadpool_limits(limits=1, user_api="blas"):
            for block, bounds in BLOCKS.items():
                first, last = map(date.fromisoformat, bounds)
                rows = [r for r in prices if r["date"] <= last]
                forecasts, fits, _ = tcn.rolling(
                    rows, first, last, torch.device("cpu"), model_factory=MODELS[model], model_name=model,
                )
                result.extend((block, *(r[k] for k in FIELDS), r["predicted_return"]) for r in forecasts)
                print(model, seed, block, len(fits), "fits", len(forecasts), "predictions", flush=True)
    finally:
        tcn.SEED = old_seed
    return result


def validate(rows, prices, archive):
    by_date = {str(p["date"]): i for i, p in enumerate(prices)}
    offsets = {}
    for row, ref in zip(rows, archive, strict=True):
        a, b, fit, label = (row[k] for k in FIELDS)
        block = row["block"]
        first, last = BLOCKS[block]
        if (not first <= b <= last or (a, b) != (ref["asof_date"], ref["target_date"])
                or by_date[b] != by_date[a] + 1):
            raise ValueError(f"Misaligned session {b}")
        i = by_date[a]
        refit = i - (i - offsets.setdefault(block, i)) % settings.MARKET.refit_every
        if not label == fit == str(prices[refit]["date"]) <= a < b:
            raise ValueError(f"Unexpected training window or future label on {b}")
        if not all(math.isfinite(float(row[column(*job)])) for job in JOBS):
            raise ValueError(f"Non-finite forecast on {b}")


def train(workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    protocol = inputs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(train_one, JOBS))
    rows = []
    for batch in zip(*batches, strict=True):
        if len({r[:-1] for r in batch}) != 1:
            raise ValueError("Different training dates across models")
        rows.append({**dict(zip(("block", *FIELDS), batch[0][:-1], strict=True)),
                     **{column(*job): r[-1] for job, r in zip(JOBS, batch, strict=True)}})
    validate(rows, *read_inputs("course"))
    if inputs() != protocol:
        raise RuntimeError("Training inputs changed while workers were running")
    market_data.write_csv(PREDICTIONS, rows)
    write_json(MANIFEST, {
        "inputs": protocol, "predictions_sha256": compare.file_hash(PREDICTIONS),
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "parameters": {name: sum(p.numel() for p in factory().parameters())
                       for name, factory in MODELS.items()},
        "sessions": len(rows), "fits_per_run": len({r["fit_asof"] for r in rows}),
    })


def load():
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if meta["inputs"] != inputs() or meta["predictions_sha256"] != compare.file_hash(PREDICTIONS):
        raise ValueError("Stale predictions. Run python -m experiments architecture_comparison --retrain")
    prices, archive = read_inputs("course")
    rows = strategy.read(PREDICTIONS)
    validate(rows, prices, archive)
    return prices, archive, rows
