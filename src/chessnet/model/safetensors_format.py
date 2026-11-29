"""Published weights: ``model.safetensors`` plus ``config.json``, loadable without pickle.

A training checkpoint (``.pt``) is a ``torch.save`` dictionary that also holds the optimizer,
scheduler and RNG states. For publishing, the network is written as two files that load
without running any code:

* ``model.safetensors``: the state dict (every parameter and buffer). Its only metadata is
  ``{"format": "pt"}``, so the file's bytes depend on the weights alone and an export is
  reproducible;
* ``config.json``: what is needed to rebuild and feed the network (preset, sizes, input
  planes, policy size, value head, encoding version) and where the weights came from.

:func:`load_safetensors` refuses a config of another format or encoding version, as
:func:`~chessnet.model.checkpoint.load_checkpoint` does for checkpoints.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Final

import torch
from safetensors.torch import load_file, save_file

from chessnet.config import ModelConfig
from chessnet.encoding import ENCODING_VERSION, EncodingVersionError
from chessnet.encoding.board import NUM_PLANES
from chessnet.encoding.moves import POLICY_SIZE
from chessnet.encoding.value import DRAW, LOSS, WDL_CLASSES, WIN
from chessnet.model.checkpoint import Checkpoint, load_checkpoint
from chessnet.model.resnet import ChessNet

WEIGHTS_NAME: Final = "model.safetensors"
CONFIG_NAME: Final = "config.json"
#: Version of the config.json layout; loading refuses any other.
CONFIG_FORMAT: Final = 1
_CLASS_NAMES: Final = {WIN: "win", DRAW: "draw", LOSS: "loss"}


def network_config(checkpoint: Checkpoint) -> dict[str, Any]:
    """The ``config.json`` for a checkpoint's network (values recorded in the checkpoint)."""
    train = checkpoint.config.get("train", {})
    return {
        "format": CONFIG_FORMAT,
        "model_type": "chessnet",
        "preset": train.get("model"),
        **checkpoint.model_config.model_dump(),
        "input_planes": NUM_PLANES,
        "policy_size": POLICY_SIZE,
        "value_head": "wdl",
        "value_classes": [_CLASS_NAMES[index] for index in WDL_CLASSES],
        "encoding_version": checkpoint.encoding_version,
        "training": {
            "chessnet_version": checkpoint.chessnet_version,
            "git_commit": checkpoint.git_sha,
            "step": checkpoint.step,
            "created_at": checkpoint.created_at,
            "dataset_manifest_sha256": checkpoint.dataset_manifest_hash,
        },
    }


def _write_atomically(path: Path, write: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_safetensors(checkpoint_path: str | Path, directory: str | Path) -> tuple[Path, Path]:
    """Write ``model.safetensors`` and ``config.json`` for a checkpoint into ``directory``.

    The weights go through the network first, so a state dict that does not fit the
    checkpoint's model config is refused. Returns the two paths.
    """
    checkpoint = load_checkpoint(checkpoint_path)
    network = ChessNet(checkpoint.model_config)
    network.load_state_dict(checkpoint.model_state)
    tensors = {name: tensor.contiguous() for name, tensor in network.state_dict().items()}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weights, config = directory / WEIGHTS_NAME, directory / CONFIG_NAME
    _write_atomically(weights, lambda path: save_file(tensors, path, metadata={"format": "pt"}))
    text = json.dumps(network_config(checkpoint), indent=2) + "\n"
    _write_atomically(config, lambda path: path.write_text(text, encoding="utf-8"))
    return weights, config


def read_config(path: str | Path) -> dict[str, Any]:
    """The ``config.json`` next to the weights file ``path``, checked against this code.

    Raises:
        FileNotFoundError: if there is no ``config.json`` next to ``path``.
        EncodingVersionError: if the weights were trained with another ``ENCODING_VERSION``.
        ValueError: if the config has another format, or other input or output sizes.
    """
    config_path = Path(path).with_name(CONFIG_NAME)
    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} is missing: {Path(path).name} needs it next to it")
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("format") != CONFIG_FORMAT:
        raise ValueError(f"{config_path} is not a chessnet config (format {config.get('format')})")
    version = config.get("encoding_version")
    if version != ENCODING_VERSION:
        raise EncodingVersionError(
            f"{path} was trained with encoding version {version}, but this code uses version "
            f"{ENCODING_VERSION}; its weights cannot be used"
        )
    if (config.get("input_planes"), config.get("policy_size")) != (NUM_PLANES, POLICY_SIZE):
        raise ValueError(
            f"{config_path} describes {config.get('input_planes')} input planes and "
            f"{config.get('policy_size')} policy outputs; this code uses {NUM_PLANES} and "
            f"{POLICY_SIZE}"
        )
    return config


def load_safetensors(path: str | Path, *, map_location: str | torch.device = "cpu") -> ChessNet:
    """Build the network described by the ``config.json`` next to ``path`` and load its weights."""
    config = read_config(path)
    model_config = ModelConfig.model_validate(
        {field: config[field] for field in ModelConfig.model_fields}
    )
    network = ChessNet(model_config)
    network.load_state_dict(load_file(path, device=str(map_location)))
    return network
