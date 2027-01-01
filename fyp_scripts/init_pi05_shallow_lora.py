#!/usr/bin/env python3
"""Extract a three-layer PI05 LoRA checkpoint from a six-layer adapter."""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from lerobot.policies.pi05.configuration_pi05 import shallow_layer_indices, shallow_lora_targets

SOURCE_DEPTH = 6
INIT_DEPTH = 3
SOURCE_PROJECTIONS = 79
INIT_PROJECTIONS = 37


def read_init_weights(source: Path, adapter_config: dict) -> dict[str, Tensor]:
    """Copy the selected tensors with their original PEFT keys."""
    source_targets = re.compile(shallow_lora_targets(SOURCE_DEPTH))
    init_targets = re.compile(shallow_lora_targets(INIT_DEPTH))
    ranks = adapter_config["rank_pattern"]
    alphas = adapter_config["alpha_pattern"]
    weights = {}
    with safe_open(source / "adapter_model.safetensors", framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        modules = set()
        for key in sorted(keys):
            module, _, suffix = key.rpartition(".lora_")
            if suffix not in {"A.weight", "B.weight"} or not source_targets.fullmatch(module):
                raise ValueError(f"Unexpected tensor in the six-layer adapter: {key}")
            modules.add(module)

        init_modules = sorted(module for module in modules if init_targets.fullmatch(module))
        if (
            len(modules) != SOURCE_PROJECTIONS
            or len(keys) != 2 * SOURCE_PROJECTIONS
            or len(init_modules) != INIT_PROJECTIONS
        ):
            raise ValueError(
                f"Expected {SOURCE_PROJECTIONS} source projections with A/B weights "
                f"and {INIT_PROJECTIONS} retained projections"
            )

        for module in init_modules:
            projection = module.rsplit(".", 1)[-1]
            rank = ranks[projection]
            if rank < 1 or alphas[projection] < 1:
                raise ValueError(f"Invalid rank or alpha for {projection}")
            key_a, key_b = f"{module}.lora_A.weight", f"{module}.lora_B.weight"
            weight_a, weight_b = checkpoint.get_tensor(key_a), checkpoint.get_tensor(key_b)
            if (
                weight_a.ndim != 2
                or weight_b.ndim != 2
                or weight_a.size(0) != rank
                or weight_b.size(1) != rank
            ):
                raise ValueError(f"LoRA weight shapes do not match the configured rank for {module}")
            weights[key_a] = weight_a
            weights[key_b] = weight_b
    return weights


def copy_processors(source: Path, output: Path) -> None:
    """Copy the processor manifests and their referenced local assets."""
    assets = set()
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        processor = source / name
        config = json.loads(processor.read_text())
        for step in config["steps"]:
            if state := step.get("state_file"):
                assets.add(Path(state))
            assets.update(Path(path) for path in step.get("artifacts", {}).values())
        shutil.copy2(processor, output / name)

    for relative_path in sorted(assets):
        if relative_path.is_absolute() or ".." in relative_path.parts or relative_path == Path("."):
            raise ValueError(f"Expected a relative processor asset path: {relative_path}")
        asset = source / relative_path
        target = output / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if asset.is_dir():
            shutil.copytree(asset, target)
        else:
            shutil.copy2(asset, target)


def create_init_adapter(source: Path, output: Path) -> int:
    """Write the three-layer initial adapter directory and return its tensor count."""
    if output.exists():
        raise ValueError(f"Output already exists: {output}")

    policy_config = json.loads((source / "config.json").read_text())
    adapter_config = json.loads((source / "adapter_config.json").read_text())
    if (
        policy_config.get("type") != "pi05"
        or not policy_config.get("shallow_lora")
        or policy_config.get("shallow_lora_depth", SOURCE_DEPTH) != SOURCE_DEPTH
        or adapter_config.get("peft_type") != "LORA"
        or not adapter_config.get("base_model_name_or_path")
    ):
        raise ValueError("The source must be a six-layer PI05 LoRA checkpoint with a base model path")

    weights = read_init_weights(source, adapter_config)
    policy_config["shallow_lora_depth"] = INIT_DEPTH
    policy_config["use_peft"] = True
    adapter_config["target_modules"] = shallow_lora_targets(INIT_DEPTH)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pi05-lora-", dir=output.parent) as temporary:
        # Publish the new directory only after all weights and processor assets are present.
        staging = Path(temporary) / "adapter"
        staging.mkdir()
        copy_processors(source, staging)
        (staging / "config.json").write_text(json.dumps(policy_config, indent=2) + "\n")
        (staging / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
        save_file(weights, staging / "adapter_model.safetensors", metadata={"format": "pt"})
        staging.rename(output)
    return len(weights)


def main() -> None:
    """Convert an adapter checkpoint specified on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Six-layer LoRA pretrained_model directory")
    parser.add_argument("output", type=Path, help="New three-layer LoRA directory")
    args = parser.parse_args()
    count = create_init_adapter(args.source, args.output)
    layers = ", ".join(str(index + 1) for index in shallow_layer_indices(INIT_DEPTH))
    print(f"Saved {count} LoRA tensors for layers {layers} to {args.output}")


if __name__ == "__main__":
    main()
