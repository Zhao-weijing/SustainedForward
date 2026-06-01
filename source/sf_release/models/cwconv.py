from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CWConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
        num_class: int = 10,
        dropout: float = 0.0,
        detach: bool = True,
    ) -> None:
        super().__init__()
        assert out_channels % num_class == 0
        self.num_class = num_class
        self.detach = detach

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        torch.nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor, no_norm: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if self.detach:
            x = x.detach()

        y = self.conv(x)
        y = self.relu(y)
        y = self.dropout(y)

        g = y.view(y.size(0), self.num_class, -1).mean(dim=2)
        if no_norm:
            return y, g
        y = F.group_norm(y, self.num_class)
        return y, g

