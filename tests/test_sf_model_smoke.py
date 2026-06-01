from pathlib import Path

import torch

from sf_release.models.reconstructionnet import ReconstructionNet
from sf_release.models.resnet_re import ResnetRe


def _write_mock_recon_checkpoint(path: Path) -> None:
    model = ReconstructionNet(channels=3, dims=32, device=torch.device("cpu"))
    state_dict = model.state_dict()
    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if any(f"br{i}.encode" in key for i in range(4))
        or any(f"br{i}.decode" in key for i in range(4))
    }
    torch.save({"state_dict": filtered_state_dict}, path)


def test_resnet_re_forward_with_temp_reconstruction_checkpoint(tmp_path: Path):
    checkpoint_path = tmp_path / "pretrained_recon_cifar10.pth"
    _write_mock_recon_checkpoint(checkpoint_path)

    model = ResnetRe(
        in_channels=3,
        num_class=10,
        devices=[torch.device("cpu")],
        reconstruction_checkpoint=checkpoint_path,
    )
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 10)

