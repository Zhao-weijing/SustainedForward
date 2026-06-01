from pathlib import Path

import torch

from sf_release.utils.training_checkpoint import load_training_checkpoint, save_training_checkpoint


def test_save_training_checkpoint_writes_last_and_best(tmp_path: Path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    paths = save_training_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizers=[optimizer],
        schedulers=[scheduler],
        epoch=2,
        best_valid_acc=30.0,
        valid_acc=31.5,
        test_acc=29.0,
        train_acc=float("nan"),
        args={"task": "cifar10"},
    )

    assert paths["last"].name == "checkpoint_last.pth"
    assert paths["best"].name == "checkpoint_best.pth"
    assert paths["last"].exists()
    assert paths["best"].exists()

    checkpoint = torch.load(paths["last"], map_location="cpu")
    assert checkpoint["epoch"] == 2
    assert checkpoint["best_valid_acc"] == 31.5
    assert checkpoint["metrics"]["test_acc"] == 29.0
    assert checkpoint["args"]["task"] == "cifar10"
    assert len(checkpoint["optimizer_state_dict"]) == 1
    assert len(checkpoint["scheduler_state_dict"]) == 1


def test_load_training_checkpoint_restores_state_and_next_epoch(tmp_path: Path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    with torch.no_grad():
        model.weight.fill_(3.0)
    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()

    checkpoint_path = save_training_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizers=[optimizer],
        schedulers=[scheduler],
        epoch=4,
        best_valid_acc=10.0,
        valid_acc=12.0,
        test_acc=9.0,
        train_acc=8.0,
    )["last"]

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.1)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)

    start_epoch, best_valid_acc = load_training_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizers=[restored_optimizer],
        schedulers=[restored_scheduler],
        map_location="cpu",
    )

    assert start_epoch == 5
    assert best_valid_acc == 12.0
    assert torch.equal(restored_model.weight, model.weight)
    assert restored_optimizer.state_dict()["param_groups"][0]["lr"] == optimizer.state_dict()["param_groups"][0]["lr"]
    assert restored_scheduler.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]

