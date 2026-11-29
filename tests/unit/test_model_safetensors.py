"""Published weights: model.safetensors plus config.json reproduce the checkpoint exactly."""

import json
from pathlib import Path

import chess
import pytest
import torch
from safetensors import safe_open

from chessnet.config import MODEL_PRESETS
from chessnet.encoding import ENCODING_VERSION, EncodingVersionError
from chessnet.model.checkpoint import load_checkpoint, load_network, save_checkpoint
from chessnet.model.resnet import ChessNet
from chessnet.model.safetensors_format import (
    CONFIG_NAME,
    export_safetensors,
    load_safetensors,
)
from chessnet.search.evaluator import NetworkEvaluator


def trained_checkpoint(path: Path) -> Path:
    """A tiny network whose batch-norm statistics have moved, as after training."""
    torch.manual_seed(0)
    network = ChessNet(MODEL_PRESETS["tiny"])
    with torch.no_grad():
        for _ in range(3):
            network(torch.randn(8, 19, 8, 8))  # training mode: updates the running stats
    return save_checkpoint(path, network, config={"train": {"model": "tiny"}}, step=7,
                           dataset_manifest_hash="ab" * 32)  # fmt: skip


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    return trained_checkpoint(tmp_path / "tiny.pt")


def test_safetensors_reproduce_the_checkpoint_bit_for_bit(checkpoint: Path, tmp_path: Path) -> None:
    weights, config = export_safetensors(checkpoint, tmp_path / "published")
    assert (weights.name, config.name) == ("model.safetensors", CONFIG_NAME)
    original = load_network(checkpoint).eval()
    published = load_network(weights).eval()
    original_state, published_state = original.state_dict(), published.state_dict()
    assert original_state.keys() == published_state.keys()  # buffers too
    for name, tensor in original_state.items():
        assert torch.equal(tensor, published_state[name]), name
    planes = torch.randn(16, 19, 8, 8)
    with torch.no_grad():
        expected, actual = original(planes), published(planes)
    assert torch.equal(expected.policy, actual.policy)
    assert torch.equal(expected.value, actual.value)


def test_an_export_is_reproducible(checkpoint: Path, tmp_path: Path) -> None:
    first = export_safetensors(checkpoint, tmp_path / "a")
    second = export_safetensors(checkpoint, tmp_path / "b")
    for one, other in zip(first, second, strict=True):
        assert one.read_bytes() == other.read_bytes()
    with safe_open(first[0], framework="pt") as file:
        assert file.metadata() == {"format": "pt"}  # nothing that varies between exports


def test_the_config_describes_the_network_and_its_origin(checkpoint: Path, tmp_path: Path) -> None:
    _, path = export_safetensors(checkpoint, tmp_path)
    config = json.loads(path.read_text())
    source = load_checkpoint(checkpoint)
    tiny = MODEL_PRESETS["tiny"]
    assert config["preset"] == "tiny"
    assert (config["blocks"], config["filters"], config["se_ratio"]) == (4, 64, tiny.se_ratio)
    assert (config["input_planes"], config["policy_size"]) == (19, 4672)
    assert config["value_head"] == "wdl"
    assert config["value_classes"] == ["win", "draw", "loss"]
    assert config["encoding_version"] == ENCODING_VERSION
    assert config["training"] == {
        "chessnet_version": source.chessnet_version,
        "git_commit": source.git_sha,
        "step": 7,
        "created_at": source.created_at,
        "dataset_manifest_sha256": "ab" * 32,
    }


def edit_config(path: Path, **changes: object) -> None:
    config = json.loads(path.read_text())
    config.update(changes)
    path.write_text(json.dumps(config))


def test_loading_refuses_a_missing_or_foreign_config(checkpoint: Path, tmp_path: Path) -> None:
    weights, config = export_safetensors(checkpoint, tmp_path)
    original = config.read_text()
    edit_config(config, encoding_version=ENCODING_VERSION + 1)
    with pytest.raises(EncodingVersionError, match="encoding version"):
        load_safetensors(weights)
    config.write_text(original)
    edit_config(config, format=2)
    with pytest.raises(ValueError, match="not a chessnet config"):
        load_safetensors(weights)
    config.write_text(original)
    edit_config(config, policy_size=1858)
    with pytest.raises(ValueError, match="1858 policy outputs"):
        load_safetensors(weights)
    config.write_text(original)
    edit_config(config, blocks=6)  # weights of 4 blocks, config of 6
    with pytest.raises(RuntimeError, match="Missing key"):
        load_safetensors(weights)
    config.unlink()
    with pytest.raises(FileNotFoundError, match=r"config\.json is missing"):
        load_network(weights)


def test_the_engine_loads_published_weights(checkpoint: Path, tmp_path: Path) -> None:
    weights, _ = export_safetensors(checkpoint, tmp_path)
    evaluator = NetworkEvaluator.from_checkpoint(weights)
    reference = NetworkEvaluator.from_checkpoint(checkpoint)
    board = chess.Board()
    assert evaluator.evaluate([board])[0] == reference.evaluate([board])[0]
