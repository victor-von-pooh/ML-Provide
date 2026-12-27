"""
画面の E2E テスト用に, ノイズから画像を作る小さなモデルの定義と, 重み 2 つを書く

見比べの画面を通すためのもので, 学習はしない (乱数の初期値のままの重み)
"""

import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from ml_modelcontrol import build_model

# 画像の 1 辺の画素の数
SIZE = 8


def image_spec() -> dict[str, Any]:
    """
    ノイズの混ざった画像と時刻から, 加えたノイズを当てるモデルの定義を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    pixels = SIZE * SIZE
    spec = {
        "format_version": 1, "name": "image_denoiser",
        "inputs": {"noisy": {"shape": [2, 1, SIZE, SIZE]},
                   "step": {"shape": [2], "dtype": "int64",
                            "fill": "arange"}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "noisy"},
            "x_fc": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": pixels, "out_features": 16}},
            "t_emb": {"unit": "op.SinusoidalEmbedding", "inputs": "step",
                      "params": {"embedding_dim": 16}},
            "add": {"unit": "op.Add", "inputs": {"xs": ["x_fc", "t_emb"]}},
            "head": {"unit": "nn.Linear", "inputs": "add",
                     "params": {"in_features": 16, "out_features": pixels}},
            "shape": {"unit": "nn.Unflatten", "inputs": "head",
                      "params": {"dim": 1,
                                 "unflattened_size": [1, SIZE, SIZE]}},
        },
        "outputs": {"noise": "shape"},
    }

    return spec


def main(root: Path) -> None:
    """
    定義と, 乱数の種の違う 2 つの重みを書く関数

    Parameters
    ----------
    root: Path
        作るディレクトリ

    Returns
    ----------
    None
    """
    root.mkdir(parents=True, exist_ok=True)
    spec = image_spec()
    (root / "denoiser.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )
    for seed in range(2):
        torch.save(build_model(spec, seed=seed).state_dict(),
                   root / f"weights-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
