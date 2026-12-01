"""M4 models: small CNN from scratch and ResNet18 (SSL4EO-S12 Sentinel-2 MoCo) fine-tuned.

Both take the 13-channel 32 x 32 chips of :mod:`stubble.m4.dataset` and output one logit
(burnt). Training uses class-weighted BCE (weight n / (2 n_class)), flips, 90 degree rotations
and +-2 px shifts, a fixed number of epochs (no early stopping: each CV fold has no spare
validation split, and the test fold is never looked at), and averages ``n_seeds`` runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

# SSL4EO-S12 ALL band order of the pretrained first layer
PRETRAINED_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09",
                    "B10", "B11", "B12"]
OUR_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


def device() -> torch.device:
    """CUDA when available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmallCNN(nn.Module):
    """Three conv blocks (32-64-128) with batch norm, global average pooling, dropout."""

    def __init__(self, in_ch: int = 13) -> None:
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


class ResNet18S2(nn.Module):
    """torchgeo ResNet18 with SSL4EO-S12 Sentinel-2 (13-band MoCo) weights, 13 -> our 13 ch.

    First layer: for each of our 6 bands the matching pretrained filter slice, shared by the
    pre and post copies at half weight; the dNBR channel gets the mean over all 13 pretrained
    slices. The new layer is rescaled by 13 / 7 so its output magnitude roughly matches the
    pretrained one (7 independent inputs instead of 13). Input: reflectance / 10 000 (the
    pretraining normalisation) and dNBR as is, upsampled 32 -> ``size`` px (bilinear).
    """

    def __init__(self, size: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        from torchgeo.models import ResNet18_Weights, resnet18

        w = ResNet18_Weights.SENTINEL2_ALL_MOCO if pretrained else None
        net = resnet18(weights=w)
        old = net.conv1.weight.data.clone()                       # (64, 13, 7, 7)
        new = torch.zeros(64, 13, *old.shape[2:])
        for k, b in enumerate(OUR_BANDS):
            src = old[:, PRETRAINED_BANDS.index(b)]
            new[:, k], new[:, 6 + k] = 0.5 * src, 0.5 * src
        new[:, 12] = old.mean(dim=1)
        net.conv1 = nn.Conv2d(13, 64, 7, 2, 3, bias=False)
        net.conv1.weight.data = new * (13 / 7)
        net.reset_classifier(1)
        self.net, self.size = net, size

    def encoder_params(self) -> list[nn.Parameter]:
        """Every parameter except the classifier head."""
        head = set(map(id, self.net.get_classifier().parameters()))
        return [p for p in self.net.parameters() if id(p) not in head]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, :12] / 10000.0, x[:, 12:]], dim=1)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.net(x).squeeze(1)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random flips, 90 degree rotations and +-2 px shifts (reflect padding), per batch item."""
    out = []
    for xi in x:
        k = int(torch.randint(0, 4, (1,), generator=gen))
        xi = torch.rot90(xi, k, dims=(1, 2))
        if torch.rand(1, generator=gen) < 0.5:
            xi = torch.flip(xi, dims=(2,))
        dy, dx = (int(v) for v in torch.randint(-2, 3, (2,), generator=gen))
        if dy or dx:
            xi = F.pad(xi[None], (2, 2, 2, 2), mode="reflect")[0]
            xi = xi[:, 2 + dy:2 + dy + x.shape[2], 2 + dx:2 + dx + x.shape[3]]
        out.append(xi)
    return torch.stack(out)


@dataclass
class TrainCfg:
    """Training settings for one model family."""
    kind: str                 # "cnn" | "resnet"
    epochs: int
    lr: float
    lr_encoder: float = 1e-4  # resnet, after unfreezing
    freeze_epochs: int = 0    # resnet: encoder frozen for the first epochs
    batch: int = 32
    weight_decay: float = 1e-2
    n_seeds: int = 3


def _norm_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=(0, 2, 3), keepdims=True)
    sd = x.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def train_predict(tc: TrainCfg, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray,
                  seed: int) -> tuple[np.ndarray, nn.Module, dict]:
    """Train one model on (x_tr, y_tr); return test probabilities, the model, norm stats."""
    dev = device()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if tc.kind == "cnn":  # per-band z-score from the training fold
        mu, sd = _norm_stats(x_tr)
        model: nn.Module = SmallCNN()
    else:                 # pretrained normalisation lives inside the model
        mu, sd = np.zeros((1, 13, 1, 1), np.float32), np.ones((1, 13, 1, 1), np.float32)
        model = ResNet18S2()
    model.to(dev)
    xt = torch.from_numpy((x_tr - mu) / sd)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n, npos = len(y_tr), max(int(y_tr.sum()), 1)
    w_pos, w_neg = n / (2 * npos), n / (2 * max(n - npos, 1))

    def make_opt(frozen: bool) -> torch.optim.Optimizer:
        if tc.kind == "cnn":
            return torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        enc = model.encoder_params()
        head = list(model.net.get_classifier().parameters())
        for p in enc:
            p.requires_grad_(not frozen)
        groups = [{"params": head, "lr": tc.lr}]
        if not frozen:
            groups.append({"params": enc, "lr": tc.lr_encoder})
        return torch.optim.AdamW(groups, weight_decay=tc.weight_decay)

    frozen = tc.freeze_epochs > 0
    opt = make_opt(frozen)
    for ep in range(tc.epochs):
        if frozen and ep == tc.freeze_epochs:
            frozen, opt = False, make_opt(False)
        model.train()
        if tc.kind == "resnet" and frozen:  # frozen encoder: keep its BN statistics
            model.net.eval()
            model.net.get_classifier().train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, tc.batch):
            idx = perm[i:i + tc.batch]
            if len(idx) < 2:
                continue
            xb = augment(xt[idx], gen).to(dev)
            yb = yt[idx].to(dev)
            wb = torch.where(yb > 0.5, w_pos, w_neg)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, weight=wb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        xe = torch.from_numpy((x_te - mu) / sd).to(dev)
        logits = []
        for k in range(4):  # test-time augmentation: the four 90 degree rotations
            logits.append(model(torch.rot90(xe, k, dims=(2, 3))))
        p = torch.sigmoid(torch.stack(logits).mean(0)).cpu().numpy()
    return p, model.cpu(), {"mu": mu, "sd": sd}
