"""DeepLOB backbone with deepLOB / deepOF / deepVOL input stems and 9 horizon heads (SPEC §6).

Layer list from the paper's Tables 13-14 (arXiv 2211.13777 v3), 32 conv filters,
LSTM(64); conv activation LeakyReLU(0.01) as in Zhang et al. (2019) (not stated in
the paper); batch normalisation after every conv layer and the inception block
(App. A.9, Keras momentum 0.6 = PyTorch momentum 0.4); dropout 0.2 after inception.

  stem deepLOB  (B,1,T,40): block1 [1x2 s(1,2)] -> (T,20); block2 [1x2 s(1,2)] -> (T,10)
  stem deepOF   (B,1,T,20): block2 [1x2 s(1,2)] -> (T,10)          (enters at block 2)
  stem deepVOL  (B,1,T,W,2): Conv3d 1x2x2 -> (T,W-1), 2 temporal convs
  shared:       block3 [1 x width] -> (T,1); inception (3 x 64) -> (T,192); LSTM(64)
  heads:        one Linear(64 -> 3) per horizon (DEVIATIONS #3)
Each block = spatial conv + two temporal (4x1, 'same') convs, each conv -> LeakyReLU -> BN.
"""

from __future__ import annotations

import torch
from torch import nn


def _act_bn(c: int, slope: float, mom: float) -> list[nn.Module]:
    return [nn.LeakyReLU(slope), nn.BatchNorm2d(c, momentum=mom)]


def temporal(c: int) -> nn.Sequential:
    """4x1 temporal conv with Keras-style 'same' padding (1 before, 2 after)."""
    return nn.Sequential(nn.ZeroPad2d((0, 0, 1, 2)), nn.Conv2d(c, c, (4, 1)))


def conv_block(cin: int, c: int, kernel: tuple[int, int], stride: tuple[int, int],
               slope: float, mom: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, c, kernel, stride=stride), *_act_bn(c, slope, mom),
        temporal(c), *_act_bn(c, slope, mom),
        temporal(c), *_act_bn(c, slope, mom),
    )


class VolStem(nn.Module):
    """3D conv (1x2x2) over (T, W, 2): compares adjacent ticks on both sides of the mid."""

    def __init__(self, c: int, slope: float, mom: float):
        super().__init__()
        self.conv3d = nn.Conv3d(1, c, (1, 2, 2))
        self.post = nn.Sequential(
            *_act_bn(c, slope, mom),
            temporal(c), *_act_bn(c, slope, mom),
            temporal(c), *_act_bn(c, slope, mom),
        )

    def forward(self, x):                      # (B, 1, T, W, 2)
        return self.post(self.conv3d(x).squeeze(-1))   # (B, C, T, W-1)


class Inception(nn.Module):
    def __init__(self, cin: int, c: int, slope: float, mom: float):
        super().__init__()
        def b(k):
            return nn.Sequential(nn.Conv2d(cin, c, 1), *_act_bn(c, slope, mom),
                                 nn.Conv2d(c, c, (k, 1), padding="same"),
                                 *_act_bn(c, slope, mom))
        self.b3, self.b5 = b(3), b(5)
        self.bp = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                nn.Conv2d(cin, c, 1), *_act_bn(c, slope, mom))

    def forward(self, x):
        return torch.cat([self.b3(x), self.b5(x), self.bp(x)], dim=1)


class DeepLOB(nn.Module):
    def __init__(self, rep: str, n_horizons: int = 9, levels: int = 10, vol_w: int = 10,
                 conv_filters: int = 32, inception_filters: int = 64, lstm_hidden: int = 64,
                 leaky_slope: float = 0.01, bn_momentum: float = 0.4, dropout: float = 0.2):
        super().__init__()
        c, s, m = conv_filters, leaky_slope, bn_momentum
        self.rep = rep
        if rep in ("deepLOB", "deepLOB_abs"):        # same input layout, prices relative / absolute
            self.stem = nn.Sequential(conv_block(1, c, (1, 2), (1, 2), s, m),
                                      conv_block(c, c, (1, 2), (1, 2), s, m))
            width = levels
        elif rep == "deepOF":
            self.stem = conv_block(1, c, (1, 2), (1, 2), s, m)
            width = levels
        elif rep == "deepVOL":
            self.stem = VolStem(c, s, m)
            width = vol_w - 1
        else:
            raise ValueError(f"unknown representation {rep!r}")
        self.block3 = conv_block(c, c, (1, width), (1, 1), s, m)
        self.inception = Inception(c, inception_filters, s, m)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(3 * inception_filters, lstm_hidden, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(lstm_hidden, 3) for _ in range(n_horizons))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) or (B, T, W, 2) -> logits (B, H, 3)."""
        z = self.block3(self.stem(x.unsqueeze(1)))         # (B, C, T, 1)
        z = self.drop(self.inception(z)).squeeze(-1)       # (B, 192, T)
        out, _ = self.lstm(z.transpose(1, 2))              # (B, T, hidden)
        h = out[:, -1]
        return torch.stack([hd(h) for hd in self.heads], dim=1)


def build_model(cfg: dict, rep: str) -> DeepLOB:
    m = cfg["model"]
    return DeepLOB(rep, n_horizons=len(cfg["labels"]["horizons"]), levels=cfg["data"]["levels"],
                   vol_w=cfg["inputs"]["vol_window_ticks"], conv_filters=m["conv_filters"],
                   inception_filters=m["inception_filters"], lstm_hidden=m["lstm_hidden"],
                   leaky_slope=m["leaky_slope"], bn_momentum=m["bn_momentum"],
                   dropout=m["dropout"])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
