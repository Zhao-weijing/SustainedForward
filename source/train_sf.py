from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch

from sf_release.data.cifar import get_cifar_dataloaders
from sf_release.models.resnet_re import ResnetRe
from sf_release.utils.training_checkpoint import load_training_checkpoint, save_training_checkpoint


def test_model(model: ResnetRe, test_loader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0.0
    for x, labels in test_loader:
        x, labels = x.to(device), labels.to(device)
        with torch.no_grad():
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            correct += torch.eq(pred, labels).sum().float().item()
        total += labels.size(0)
    return 100 * correct / total


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage-2 SF CIFAR training entry point.")
    parser.add_argument("--task", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr_min", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    parser.add_argument("--seed", type=int, default=2222)
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--recon_checkpoint", type=Path, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_step", type=int, default=1)
    parser.add_argument("--skip_train_eval", action="store_true", default=False)
    parser.add_argument("--skip_layer_acc", action="store_true", default=False)
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    return parser


def build_devices(device_ids: list[int]) -> list[torch.device]:
    if torch.cuda.is_available():
        return [torch.device(f"cuda:{idx}") for idx in device_ids]
    return [torch.device("cpu")]


def default_output_dir(task: str) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return Path("./runs") / f"{timestamp}_{task}_resnet_re"


def default_recon_checkpoint(task: str) -> Path:
    return Path("./artifacts/checkpoints") / f"pretrained_recon_{task}.pth"


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir or default_output_dir(args.task)
    recon_checkpoint = args.recon_checkpoint or default_recon_checkpoint(args.task)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "training.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    devices = build_devices(args.devices)
    seed = args.seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    logging.info("=" * 50)
    logging.info("Training Parameters:")
    logging.info(f"Task: {args.task}")
    logging.info("Architecture: resnet_re")
    logging.info(f"Epochs: {args.epochs}")
    logging.info(f"Learning Rate: {args.lr}")
    logging.info(f"Min Learning Rate: {args.lr_min}")
    logging.info(f"Weight Decay: {args.weight_decay}")
    logging.info(f"Dropout: {args.dropout}")
    logging.info(f"Seed: {args.seed}")
    logging.info(f"Devices: {[str(device) for device in devices]}")
    logging.info(f"Output Directory: {output_dir}")
    logging.info(f"Reconstruction Checkpoint: {recon_checkpoint}")
    logging.info("=" * 50)

    train_loader, valid_loader, test_loader = get_cifar_dataloaders(
        task=args.task,
        root=args.data_dir,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    num_class = 10 if args.task == "cifar10" else 100
    model = ResnetRe(
        in_channels=3,
        num_class=num_class,
        dropout=args.dropout,
        learning_rate=args.lr,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        devices=devices,
        epochs=args.epochs,
        dataset_name=args.task,
        recon_dims=32,
        reconstruction_checkpoint=recon_checkpoint,
    )

    start_epoch = 0
    best_valid_acc = float("-inf")
    if args.resume_checkpoint is not None:
        start_epoch, best_valid_acc = load_training_checkpoint(
            args.resume_checkpoint,
            model=model,
            optimizers=model.optimizers,
            schedulers=model.schedulers,
            map_location=devices[0],
        )
        logging.info(
            f"Load checkpoint from {args.resume_checkpoint}; "
            f"resume from epoch {start_epoch + 1}, best valid acc {best_valid_acc:.2f}%"
        )

    train_acc, valid_acc, test_acc = 0.0, 0.0, 0.0
    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        model.train()
        model.update(train_loader)
        model.eval()
        train_time = time.time() - start_time

        pruning_time = time.time()
        valid_acc, before_acc = model.pruning(valid_loader)
        pruning_time = time.time() - pruning_time

        test_start = time.time()
        test_acc = test_model(model, test_loader, devices[0])
        test_time = time.time() - test_start

        if epoch % args.save_step == 0:
            if args.skip_train_eval:
                train_acc = float("nan")
            else:
                train_acc = test_model(model, train_loader, devices[0])

            csv_path = output_dir / "accuracy.csv"
            if not csv_path.exists():
                csv_path.write_text("epoch,train_acc,valid_acc,test_acc\n", encoding="utf-8")
            with csv_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{epoch},{train_acc},{valid_acc},{test_acc}\n")

            logging.info(
                f"Epoch: {epoch + 1:03d}/{args.epochs:03d}: "
                f"Train Acc: {train_acc:.2f}%"
            )

        logging.info(
            f"Epoch: {epoch + 1:03d}/{args.epochs:03d}: "
            f"Pruning ({int(model.start_layer.item()):02d}->{int(model.end_layer.item()):02d}): "
            f"Valid Acc:{before_acc:.2f}% -> {valid_acc:.2f}%  "
            f"Test Acc: {test_acc:.2f}%  || "
            f"Train Time: {train_time:.2f}s, "
            f"Pruning Time: {pruning_time:.2f}s, "
            f"Test Time: {test_time:.2f}s || "
            f"lr: {model.optimizers[0].param_groups[0]['lr']:.5f}"
        )

        checkpoint_paths = save_training_checkpoint(
            checkpoint_dir=output_dir,
            model=model,
            optimizers=model.optimizers,
            schedulers=model.schedulers,
            epoch=epoch,
            best_valid_acc=best_valid_acc,
            valid_acc=valid_acc,
            test_acc=test_acc,
            train_acc=train_acc,
            args=vars(args),
        )
        best_valid_acc = max(best_valid_acc, valid_acc)
        if "best" in checkpoint_paths:
            logging.info(f"Saved new best checkpoint: {checkpoint_paths['best']}")

    if args.skip_train_eval:
        train_acc = float("nan")
    else:
        train_acc = test_model(model, train_loader, devices[0])
    logging.info(f"Final Train Acc: {train_acc:.2f}%")

    if not args.skip_layer_acc:
        train_layer_acc_list = model.test_local_acc(train_loader)
        test_layer_acc_list = model.test_local_acc(test_loader)
        with (output_dir / "layer_acc.csv").open("w", encoding="utf-8") as handle:
            for train_layer_acc, test_layer_acc in zip(train_layer_acc_list, test_layer_acc_list):
                handle.write(f"{train_layer_acc},{test_layer_acc}\n")

    model = model.to("cpu")
    torch.save(model.state_dict(), output_dir / "model.pth")
    torch.save([scheduler.state_dict() for scheduler in model.schedulers], output_dir / "scheduler.pth")
    torch.save({"epoch": epoch}, output_dir / "epoch_info.pth")


if __name__ == "__main__":
    main()
