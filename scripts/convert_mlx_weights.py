"""Lossless bidirectional weight converter between PyTorch `laya` and `laya-mlx`.

Linear weight memory layouts already match `(out_features, in_features)` across
PyTorch and MLX; only 14 parameter keys in the decision attention projection and
sequential heads (`scorer`, `act_head`) differ in naming.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def remap_key_to_pytorch(name: str) -> str:
    if name.endswith(".self_attn.in_proj.weight"):
        return name[: -len(".in_proj.weight")] + ".in_proj_weight"
    if name.endswith(".self_attn.in_proj.bias"):
        return name[: -len(".in_proj.bias")] + ".in_proj_bias"
    for prefix in ("scorer", "act_head"):
        if name.startswith(prefix + ".layers."):
            return prefix + "." + name[len(prefix + ".layers.") :]
    return name


def remap_key_to_mlx(name: str) -> str:
    name = name.replace(".in_proj_weight", ".in_proj.weight")
    name = name.replace(".in_proj_bias", ".in_proj.bias")
    for prefix in ("scorer", "act_head"):
        if name.startswith(prefix + ".") and not name.startswith(prefix + ".layers."):
            name = prefix + ".layers." + name[len(prefix) + 1 :]
    return name


def convert_checkpoint(src: Path, dst: Path, direction: str) -> int:
    from safetensors.torch import load_file, save_file

    fn = remap_key_to_pytorch if direction == "to-pytorch" else remap_key_to_mlx
    tensors = load_file(str(src / "model.safetensors"))
    converted = {}
    for k, v in tensors.items():
        nk = fn(k)
        if nk in converted:
            raise ValueError(f"Duplicate target key after {direction} conversion: {nk}")
        converted[nk] = v.contiguous()

    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("encoder", "tokenizer"):
        if (src / sub).is_dir():
            if (dst / sub).exists():
                shutil.rmtree(dst / sub)
            shutil.copytree(src / sub, dst / sub)
    if (src / "rl_agent_config.json").exists():
        shutil.copy2(src / "rl_agent_config.json", dst / "rl_agent_config.json")
    save_file(converted, str(dst / "model.safetensors"))
    return len(converted)


def main() -> int:
    p = argparse.ArgumentParser(description="Convert Laya checkpoints between PyTorch and MLX naming.")
    p.add_argument("--src", type=Path, required=True, help="Source checkpoint directory.")
    p.add_argument("--dst", type=Path, required=True, help="Destination checkpoint directory.")
    p.add_argument("--direction", choices=["to-pytorch", "to-mlx"], required=True)
    args = p.parse_args()
    n = convert_checkpoint(args.src, args.dst, args.direction)
    print(f"Converted {n} tensors ({args.direction}) -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
