from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cwconv import CWConv
from .reconstructionnet import ReconstructionNet


NO_SHORTCUT = 0
ADD_SHORTCUT = 1
CONCAT_SHORTCUT = 2


class ResnetRe(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_class: int = 10,
        planes: tuple[int, int, int, int] = (100, 200, 400, 800),
        dropout: float = 0.0,
        bias: bool = False,
        learning_rate: float = 0.1,
        lr_min: float = 0.01,
        weight_decay: float = 0.0,
        devices: list[torch.device] | None = None,
        epochs: int = 150,
        dataset_name: str = "cifar10",
        recon_dims: int = 32,
        reconstruction_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.num_class = num_class
        self.total_epochs = epochs
        self.current_epoch = 0

        self.devices = devices or [torch.device("cuda" if torch.cuda.is_available() else "cpu")]
        recon_device = self.devices[0]
        self.recon_net = ReconstructionNet(channels=in_channels, dims=recon_dims, device=recon_device)
        checkpoint_path = Path(reconstruction_checkpoint) if reconstruction_checkpoint is not None else None
        if checkpoint_path is None or not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing reconstruction checkpoint for task '{dataset_name}': {checkpoint_path}"
            )
        checkpoint = torch.load(checkpoint_path, map_location=recon_device)
        state_dict = checkpoint["state_dict"]
        filtered_state_dict = {
            key: value
            for key, value in state_dict.items()
            if any(f"br{i}.encode" in key for i in range(4))
        }
        self.recon_net.load_state_dict(filtered_state_dict, strict=False)
        self.recon_net = self.recon_net.to(recon_device)
        self.recon_net.eval()
        for param in self.recon_net.parameters():
            param.requires_grad = False

        self.input_shortcut_flag = [True]
        self.shortcut_flag = [NO_SHORTCUT]
        self.downsample_flag = [False]
        for _ in range(4):
            self.input_shortcut_flag.extend([False, True, False, True])
            self.shortcut_flag.extend([NO_SHORTCUT, ADD_SHORTCUT, NO_SHORTCUT, CONCAT_SHORTCUT])
            self.downsample_flag.extend([False, False, False, True])
        self.input_shortcut_flag[-1] = False

        k = 32
        self.layers = nn.ModuleList(
            [
                CWConv(in_channels=in_channels, out_channels=planes[0], kernel_size=3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[0], planes[0], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[0] + k, planes[0], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[0], planes[0], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[0] + k, planes[0], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[1], planes[1], 3, stride=2, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[1] + 2 * k, planes[1], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[1], planes[1], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[1] + 2 * k, planes[1], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[2], planes[2], 3, stride=2, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[2] + 4 * k, planes[2], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[2], planes[2], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[2] + 4 * k, planes[2], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[3], planes[3], 3, stride=2, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[3] + 8 * k, planes[3], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[3], planes[3], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
                CWConv(planes[3] + 8 * k, planes[3], 3, stride=1, padding=1, bias=bias, num_class=num_class, dropout=dropout),
            ]
        )

        num_layer = len(self.layers)
        num_device = len(self.devices)
        layer_groups = [i * num_layer // num_device for i in range(num_device)]
        layer_groups.append(num_layer)
        for i in range(num_device):
            for j in range(layer_groups[i], layer_groups[i + 1]):
                self.layers[j].to(self.devices[i])

        self.optimizers = [
            torch.optim.AdamW(layer.parameters(), lr=learning_rate, weight_decay=weight_decay)
            for layer in self.layers
        ]
        self.schedulers = [
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_min)
            for optimizer in self.optimizers
        ]

        self.register_buffer("start_layer", torch.tensor(1, dtype=torch.int))
        self.register_buffer("end_layer", torch.tensor(16, dtype=torch.int))

    def _maybe_fuse_reconstruction(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        recon_out: torch.Tensor | None,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if layer_idx not in (2, 4, 6, 8, 10, 12, 14, 16):
            return x, recon_out

        with torch.no_grad():
            if layer_idx == 2:
                recon_out = self.recon_net.br0.encode(x_recon)
            elif layer_idx == 6:
                recon_out = self.recon_net.br1.encode(recon_out)
            elif layer_idx == 10:
                recon_out = self.recon_net.br2.encode(recon_out)
            elif layer_idx == 14:
                recon_out = self.recon_net.br3.encode(recon_out)

            assert recon_out is not None
            if recon_out.shape[2:] != x.shape[2:]:
                recon_out = F.interpolate(recon_out, size=x.shape[2:], mode="bilinear")
            x = torch.cat([x, F.layer_norm(recon_out, recon_out.shape[1:])], dim=1)
        return x, recon_out

    def forward(self, x: torch.Tensor, layer_idx: int = -1, no_norm: bool = False) -> torch.Tensor:
        devices = [next(layer.parameters()).device for layer in self.layers]
        x_recon = x.clone()
        x = F.layer_norm(x, x.shape[1:])
        g_cls = None
        shortcut = torch.zeros_like(x)
        recon_out = None

        start_layer = int(self.start_layer.item())
        end_layer = int(self.end_layer.item())

        for i, layer in enumerate(self.layers):
            if i > end_layer:
                break
            x = x.to(devices[i])

            if i == layer_idx:
                x, _ = layer(x, no_norm=no_norm)
                return x

            x, recon_out = self._maybe_fuse_reconstruction(x, x_recon, recon_out, i)
            x, g = layer(x)

            if start_layer < i <= end_layer:
                g_cls += g.to(devices[0])
            elif i == start_layer:
                g_cls = g.to(devices[0])

            if self.shortcut_flag[i] == ADD_SHORTCUT:
                x += shortcut.to(x.device)
            elif self.shortcut_flag[i] == CONCAT_SHORTCUT:
                x = torch.cat([x, shortcut.to(x.device)], dim=1)

            if self.input_shortcut_flag[i]:
                shortcut = F.avg_pool2d(x, 2, stride=2).detach() if self.downsample_flag[i] else x.detach()

        return g_cls

    def update(self, dataloader) -> None:
        devices = [next(layer.parameters()).device for layer in self.layers]
        criterion = nn.CrossEntropyLoss()
        self.current_epoch += 1
        self.train()
        self.recon_net.eval()

        for x, labels in dataloader:
            x, labels = x.to(devices[0]), labels.to(devices[0])
            x_recon = x.clone()
            x = F.layer_norm(x, x.shape[1:])
            shortcut = torch.zeros(1, device=devices[0])
            recon_out = None

            for i, layer in enumerate(self.layers):
                x, labels = x.to(devices[i]), labels.to(devices[i])
                self.optimizers[i].zero_grad()
                x, recon_out = self._maybe_fuse_reconstruction(x, x_recon, recon_out, i)
                x, g = layer(x)
                loss = criterion(g, labels)
                loss.backward()
                self.optimizers[i].step()

                if self.shortcut_flag[i] == ADD_SHORTCUT:
                    x += shortcut.to(x.device)
                elif self.shortcut_flag[i] == CONCAT_SHORTCUT:
                    x = torch.cat([x, shortcut.to(x.device)], dim=1)

                if self.input_shortcut_flag[i]:
                    shortcut = F.avg_pool2d(x, 2, stride=2).detach() if self.downsample_flag[i] else x.detach()

        for scheduler in self.schedulers:
            scheduler.step()

    def pruning(self, dataloader) -> tuple[float, float]:
        devices = [next(layer.parameters()).device for layer in self.layers]
        corrects = [[0.0 for _ in range(len(self.layers))] for _ in range(len(self.layers))]
        self.eval()
        total = 0

        with torch.no_grad():
            for x, labels in dataloader:
                x, labels = x.to(devices[0]), labels.to(devices[0])
                total += labels.size(0)
                shortcut = torch.zeros(1, device=devices[0])
                x_recon = x.clone()
                x = F.layer_norm(x, x.shape[1:])
                recon_out = None
                gs_cls = [0 for _ in range(len(self.layers))]

                for i, layer in enumerate(self.layers):
                    x = x.to(devices[i])
                    x, recon_out = self._maybe_fuse_reconstruction(x, x_recon, recon_out, i)
                    x, g = layer(x)
                    for j in range(i + 1):
                        gs_cls[j] = gs_cls[j] + g.to(devices[0])
                        pred = torch.argmax(gs_cls[j], dim=1)
                        corrects[j][i] += torch.eq(pred, labels).sum().float().item()

                    if self.shortcut_flag[i] == ADD_SHORTCUT:
                        x += shortcut.to(x.device)
                    elif self.shortcut_flag[i] == CONCAT_SHORTCUT:
                        x = torch.cat([x, shortcut.to(x.device)], dim=1)

                    if self.input_shortcut_flag[i]:
                        shortcut = F.avg_pool2d(x, 2, stride=2).detach() if self.downsample_flag[i] else x.detach()

        best_pred = 0.0
        best_start = 0
        best_end = 0
        for j in range(len(self.layers)):
            for i in range(j + 1):
                if corrects[i][j] > best_pred:
                    best_pred = corrects[i][j]
                    best_start = i
                    best_end = j

        self.start_layer = torch.tensor(best_start, dtype=torch.int)
        self.end_layer = torch.tensor(best_end, dtype=torch.int)
        total_layer_acc = corrects[1][-1] / total
        return 100 * best_pred / total, 100 * total_layer_acc

    def test_local_acc(self, dataloader) -> list[float]:
        devices = [next(layer.parameters()).device for layer in self.layers]
        corrects = [0.0 for _ in range(len(self.layers))]
        self.eval()
        total = 0

        with torch.no_grad():
            for x, labels in dataloader:
                x, labels = x.to(devices[0]), labels.to(devices[0])
                total += labels.size(0)
                shortcut = torch.zeros(1, device=devices[0])
                x_recon = x.clone()
                x = F.layer_norm(x, x.shape[1:])
                recon_out = None

                for i, layer in enumerate(self.layers):
                    x, labels = x.to(devices[i]), labels.to(devices[i])
                    x, recon_out = self._maybe_fuse_reconstruction(x, x_recon, recon_out, i)
                    x, g = layer(x)
                    pred = torch.argmax(g, dim=1)
                    corrects[i] += torch.eq(pred, labels).sum().float().item()

                    if self.shortcut_flag[i] == ADD_SHORTCUT:
                        x += shortcut.to(x.device)
                    elif self.shortcut_flag[i] == CONCAT_SHORTCUT:
                        x = torch.cat([x, shortcut.to(x.device)], dim=1)

                    if self.input_shortcut_flag[i]:
                        shortcut = F.avg_pool2d(x, 2, stride=2).detach() if self.downsample_flag[i] else x.detach()

        return [100 * correct / total for correct in corrects]


Resnet_Re = ResnetRe

