from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW


class Block(nn.Module):
    def __init__(self, encode: nn.Sequential, decode: nn.Sequential, optimizer: AdamW) -> None:
        super().__init__()
        self.encode = encode
        self.decode = decode
        self.optimizer = optimizer


class ReconstructionNet(nn.Module):
    def __init__(
        self,
        channels: int,
        dims: int,
        k: int = 32,
        lr: float = 0.001,
        scale: int = 1,
        bn: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.loss: float | None = None
        self.layer_losses: list[float] = []
        self.device = device if device is not None else torch.device("cpu")
        self.k = k

        self.br0 = self._make_block(channels, k, dims, lr, scale, bn, maxpool=False)
        self.br1 = self._make_block(k, 2 * k, dims, lr, scale, bn, maxpool=True)
        self.br2 = self._make_block(2 * k, 4 * k, dims // 2, lr, scale, bn, maxpool=True)
        self.br3 = self._make_block(4 * k, 8 * k, dims // 4, lr, scale, bn, maxpool=True)

    def _make_block(
        self,
        in_channels: int,
        out_channels: int,
        dims: int,
        lr: float,
        scale: int,
        bn: bool,
        maxpool: bool = False,
    ) -> Block:
        in_channels *= scale if in_channels != 3 else 1
        out_channels *= scale

        encode = nn.Sequential(
            nn.BatchNorm2d(in_channels) if bn else nn.LayerNorm([in_channels, dims, dims]),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2) if maxpool else nn.Identity(),
        ).to(self.device)

        decode = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest") if maxpool else nn.Identity(),
            nn.ConvTranspose2d(out_channels, in_channels, kernel_size=3, padding=1, bias=False),
        ).to(self.device)

        optimizer = AdamW(list(encode.parameters()) + list(decode.parameters()), lr=lr, weight_decay=5e-4)
        return Block(encode, decode, optimizer)

    def forward(
        self,
        x: torch.Tensor,
        mode: str = "eval",
        initial_sparsity_weight: float = 0.0,
        target_sparsity: float = 0.0,
    ) -> torch.Tensor:
        if mode == "train":
            br0_out, br0_loss = self._train_block(self.br0, x, initial_sparsity_weight, target_sparsity)
            del x
            torch.cuda.empty_cache()
            br1_out, br1_loss = self._train_block(self.br1, br0_out, initial_sparsity_weight, target_sparsity)
            del br0_out
            torch.cuda.empty_cache()
            br2_out, br2_loss = self._train_block(self.br2, br1_out, initial_sparsity_weight, target_sparsity)
            del br1_out
            torch.cuda.empty_cache()
            br3_out, br3_loss = self._train_block(self.br3, br2_out, initial_sparsity_weight, target_sparsity)
            self.layer_losses = [br0_loss, br1_loss, br2_loss, br3_loss]
            self.loss = sum(self.layer_losses) / len(self.layer_losses)
            return br3_out

        with torch.no_grad():
            br0_out = self.br0.encode(x)
            br1_out = self.br1.encode(br0_out)
            br2_out = self.br2.encode(br1_out)
            br3_out = self.br3.encode(br2_out)
            return br3_out

    def _train_block(
        self,
        block: Block,
        x: torch.Tensor,
        initial_sparsity_weight: float = 0.0,
        target_sparsity: float = 0.0,
    ) -> tuple[torch.Tensor, float]:
        sparsity_weight = initial_sparsity_weight
        best_loss = float("inf")
        patience = 20
        patience_counter = 0

        for _ in range(100):
            features = block.encode(x)
            l1_penalty = sparsity_weight * torch.norm(features, p=1)
            reconstruction_loss = F.mse_loss(block.decode(features), x)
            loss = reconstruction_loss + l1_penalty

            block.optimizer.zero_grad()
            loss.backward()
            block.optimizer.step()

            current_sparsity = (features.abs() < 1e-3).float().mean()
            if current_sparsity < target_sparsity * 0.9:
                sparsity_weight *= 1.05
            elif current_sparsity > target_sparsity * 1.1:
                sparsity_weight *= 0.95

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        return features.detach(), loss.item()

