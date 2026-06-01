from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from sf_release.data.cifar import get_cifar_dataloaders
from sf_release.models.reconstructionnet import ReconstructionNet


def get_subset_loader(
    full_loader: DataLoader,
    fraction: float = 0.01,
    batch_size: int = 10_000,
    seed: int = 2222,
) -> DataLoader:
    full_dataset = full_loader.dataset
    subset_size = max(1, int(len(full_dataset) * fraction))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(full_dataset), subset_size, replace=False)
    subset = Subset(full_dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=True)


def pretrain_reconstruction(
    model: ReconstructionNet,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 1,
) -> None:
    print("Starting reconstruction pretraining...")
    model.train()
    model.to(device)

    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, (x, _) in enumerate(train_loader):
            x = x.to(device)
            model.zero_grad()
            _ = model(x, mode="train")
            total_loss += float(model.loss)

            if batch_idx % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} Batch {batch_idx}, "
                    f"Recon Loss: {model.loss:.4f}"
                )
                print(
                    "Layer Losses - "
                    f"Block0: {model.layer_losses[0]:.4f}, "
                    f"Block1: {model.layer_losses[1]:.4f}, "
                    f"Block2: {model.layer_losses[2]:.4f}, "
                    f"Block3: {model.layer_losses[3]:.4f}"
                )

        print(f"Epoch {epoch + 1}/{epochs}, Avg Recon Loss: {total_loss / len(train_loader):.4f}")


def save_checkpoint(model: ReconstructionNet, save_dir: Path, task: str) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"pretrained_recon_{task}.pth"
    state_dict = model.state_dict()
    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if any(f"br{i}.encode" in key for i in range(4))
        or any(f"br{i}.decode" in key for i in range(4))
    }
    torch.save({"state_dict": filtered_state_dict}, save_path)
    print(f"Model saved to {save_path}")
    return save_path


def evaluate_reconstruction(
    model: ReconstructionNet,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[float]]:
    print("\nEvaluating on test set...")
    model.eval()
    total_loss = 0.0
    total_layer_losses = [0.0] * 4

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            br0_out = model.br0.encode(x)
            br0_loss = F.mse_loss(model.br0.decode(br0_out), x).item()

            br1_out = model.br1.encode(br0_out)
            br1_loss = F.mse_loss(model.br1.decode(br1_out), br0_out).item()

            br2_out = model.br2.encode(br1_out)
            br2_loss = F.mse_loss(model.br2.decode(br2_out), br1_out).item()

            br3_out = model.br3.encode(br2_out)
            br3_loss = F.mse_loss(model.br3.decode(br3_out), br2_out).item()

            layer_losses = [br0_loss, br1_loss, br2_loss, br3_loss]
            total_loss += sum(layer_losses) / len(layer_losses)
            for i, loss in enumerate(layer_losses):
                total_layer_losses[i] += loss

    avg_loss = total_loss / len(test_loader)
    avg_layer_losses = [loss / len(test_loader) for loss in total_layer_losses]

    print("\nTest Results:")
    print(f"Average Reconstruction Loss: {avg_loss:.4f}")
    print("Layer Losses:")
    for i, loss in enumerate(avg_layer_losses):
        print(f"Block {i}: {loss:.4f}")

    return avg_loss, avg_layer_losses


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage-1 reconstruction pretraining for the SF CIFAR release.")
    parser.add_argument("--task", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--save_dir", type=Path, default=Path("./artifacts/checkpoints"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--subset_fraction", type=float, default=0.01)
    parser.add_argument("--pretrain_batch_size", type=int, default=10_000)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2222)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 50)
    print("Reconstruction pretraining configuration")
    print("=" * 50)
    print(f"Task: {args.task}")
    print(f"Device: {device}")
    print(f"Data dir: {args.data_dir}")
    print(f"Checkpoint dir: {args.save_dir}")
    print("=" * 50 + "\n")

    train_loader, _, test_loader = get_cifar_dataloaders(
        task=args.task,
        root=args.data_dir,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    model = ReconstructionNet(channels=3, dims=32, device=device)
    pretrain_loader = get_subset_loader(
        train_loader,
        fraction=args.subset_fraction,
        batch_size=args.pretrain_batch_size,
        seed=args.seed,
    )
    pretrain_reconstruction(model, pretrain_loader, device=device, epochs=args.epochs)
    evaluate_reconstruction(model, test_loader, device=device)
    save_checkpoint(model, save_dir=args.save_dir, task=args.task)


if __name__ == "__main__":
    main()
