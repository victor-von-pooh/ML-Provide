"""
画面の E2E テスト用に, 渡した文の続きを書く小さな推論パッケージ 2 つと, 2 つに渡す
文のデータを書く

見比べの画面を通すためのもので, 学習はしない (乱数の初期値のままの重み)
"""

import sys
from pathlib import Path
from typing import Any

import ml_inference
import pandas as pd
import torch
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

# 入力の文に使う文字と, 番号の並びの長さと, 語彙の大きさ (文字と埋め草など)
LETTERS = "あいうえおかきくけこ"
LENGTH = 4
SIZE = 14

# 学習に使ったことにする文の数と, 見比べに使える文の数 (30 組に足りない数)
LEARNED = 40
FRESH = 12


def write_table(path: Path, start: int, count: int) -> Path:
    """
    重ならない文の表を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    start: int
        最初の文の番号
    count: int
        文の数

    Returns
    ----------
    path: Path
        書いたファイル
    """
    texts = [
        "".join(LETTERS[int(digit)] for digit in f"{number:04d}")
        for number in range(start, start + count)
    ]
    pd.DataFrame({
        "text": texts, "mood": ["良い", "悪い"] * (count // 2)
    }).to_csv(path, index=False)

    return path


def text_spec() -> dict[str, Any]:
    """
    番号の並びから, 次の番号を当てるモデルの定義を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"ids": {"shape": [2, LENGTH], "dtype": "int64"}},
        "nodes": {
            "embed": {"unit": "nn.Embedding", "inputs": "ids",
                      "params": {"num_embeddings": SIZE,
                                 "embedding_dim": 8}},
            "head": {"unit": "nn.Linear", "inputs": "embed",
                     "params": {"in_features": 8, "out_features": SIZE}},
        },
        "outputs": {"logits": "head"},
    }

    return spec


def main(root: Path) -> None:
    """
    乱数の種の違う 2 つの推論パッケージと, 文のデータを書く関数

    Parameters
    ----------
    root: Path
        作るディレクトリ

    Returns
    ----------
    None
    """
    root.mkdir(parents=True, exist_ok=True)
    learned = write_table(root / "learned.csv", 0, LEARNED)
    write_table(root / "fresh.csv", 5000, FRESH)
    recipe = {
        "format_version": 1, "target": "mood", "task": "classification",
        "steps": [],
        "item_steps": [{"op": "vocabulary", "unit": "char",
                        "length": LENGTH}],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(learned, text_column="text"), recipe, dataset)
    spec = text_spec()
    for seed in (1, 2):
        weights = root / f"weights-{seed}.pt"
        torch.save(build_model(spec, seed=seed).state_dict(), weights)
        ml_inference.make_bundle(
            root / f"writer-{seed}", spec, dataset, weights, form="text",
            role="generate", inputs={"ids": {"source": "state"}},
            procedure={"name": "greedy", "steps": 8, "seed": 0}
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
