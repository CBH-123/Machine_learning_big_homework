"""从 V3 的 features.py 和 tcn.py 提取，仅在重新生成历史筛选用卷积预测时导入。"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CHANNELS, DILATIONS, DROPOUT = 8, (1, 2, 4, 8), 0.05
SEED, LR, WEIGHT_DECAY, BATCH = 1, .001, .01, 128

FEATURE_NAMES = ['return_1', 'return_2', 'return_5', 'return_10', 'return_20', 'lag_return_1', 'lag_return_2', 'lag_return_3', 'ma_gap_5', 'ma_gap_10', 'ma_gap_20', 'ma_gap_60', 'volatility_5', 'volatility_10', 'volatility_20', 'candle_body', 'candle_range', 'upper_shadow', 'lower_shadow', 'volume_ratio_5', 'volume_ratio_20', 'log_volume_change', 'amount_ratio_20', 'log_amount_change', 'price_position_20']

def build_features(rows: list[dict]) -> np.ndarray:
    """第 i 行仅访问 rows[:i+1]；保留前60行 NaN，绝不用未来数据回填。"""
    n = len(rows)
    x = np.full((n, len(FEATURE_NAMES)), np.nan)
    arrays = {k: np.array([r[k] for r in rows], dtype=float) for k in ('open', 'high', 'low', 'close', 'volume', 'amount')}
    c, o, h, low, v, a = [arrays[k] for k in ('close', 'open', 'high', 'low', 'volume', 'amount')]
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1]
    for i in range(60, n):
        f = [c[i] / c[i - w] - 1 for w in (1, 2, 5, 10, 20)]
        f += [ret[i - k] for k in (1, 2, 3)]
        f += [c[i] / np.mean(c[i - w + 1:i + 1]) - 1 for w in (5, 10, 20, 60)]
        f += [np.std(ret[i - w + 1:i + 1], ddof=1) for w in (5, 10, 20)]
        f += [(c[i] - o[i]) / o[i], (h[i] - low[i]) / c[i], (h[i] - max(o[i], c[i])) / c[i], (min(o[i], c[i]) - low[i]) / c[i]]
        f += [v[i] / max(np.mean(v[i - w + 1:i + 1]), 1e-12) - 1 for w in (5, 20)]
        f += [np.log((v[i] + 1) / (v[i - 1] + 1)), a[i] / max(np.mean(a[i - 19:i + 1]), 1e-12) - 1, np.log((a[i] + 1) / (a[i - 1] + 1))]
        lo, hi = (np.min(low[i - 19:i + 1]), np.max(h[i - 19:i + 1]))
        f += [(c[i] - lo) / max(hi - lo, 1e-12)]
        x[i] = f
    return x


class TinyTCN(nn.Module):

    def __init__(self, extra_features=0):
        super().__init__()
        self.input_layer = nn.Conv1d(len(FEATURE_NAMES), CHANNELS, kernel_size=1)
        self.temporal_layers = nn.Sequential(*(CausalBlock(d) for d in DILATIONS))
        self.output_layer = nn.Linear(CHANNELS, 1)
        self.aux_layer = None
        if extra_features:
            with torch.random.fork_rng(devices=[]):
                self.aux_layer = nn.Conv1d(extra_features, CHANNELS, kernel_size=1, bias=False)
            nn.init.zeros_(self.aux_layer.weight)

    def forward(self, x):
        z = self.input_layer(x if self.aux_layer is None else x[:, :len(FEATURE_NAMES), :])
        if self.aux_layer is not None:
            z = z + self.aux_layer(x[:, len(FEATURE_NAMES):, :])
        features = self.temporal_layers(z)
        return self.output_layer(features[:, :, -1]).squeeze(-1)

class CausalBlock(nn.Module):

    def __init__(self, dilation):
        super().__init__()
        self.left_pad = 2 * dilation
        self.conv = nn.Conv1d(CHANNELS, CHANNELS, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        features = self.conv(F.pad(x, (self.left_pad, 0)))
        return x + self.dropout(F.relu(features))

def fit_window(windows, returns, device, epochs, *, model_factory=TinyTCN):
    mean = windows.mean(axis=(0, 2), keepdims=True)
    scale = np.maximum(windows.std(axis=(0, 2), keepdims=True), 1e-06)
    x = torch.from_numpy(np.clip((windows - mean) / scale, -6, 6).astype(np.float32)).to(device)
    y = torch.from_numpy((returns * 100).astype(np.float32)).to(device)
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    model = model_factory(windows.shape[1] - len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    losses = []
    model.train()
    for _ in range(epochs):
        total_loss = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), generator=generator).split(BATCH):
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.huber_loss(model(x[ids]), y[ids], delta=1.0)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(ids)
        losses.append(float(total_loss.item() / len(x)))
    return (model.eval(), mean, scale, losses)

def predict(model, window, mean, scale, device):
    x = torch.from_numpy(np.clip((window - mean) / scale, -6, 6).astype(np.float32)).to(device)
    with torch.inference_mode():
        return float(model(x).item() / 100)
