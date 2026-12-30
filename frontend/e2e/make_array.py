"""
画面の E2E テスト用に, 数値の配列の推論パッケージ (出力の形 array) の元になる, 配列の
データセット, モデルの定義, 標準化して学習した実験と, 推論する配列のファイルを作る

チャンネルは 2 つで, 単位を大きく変える (300 前後と 0.01 前後). 1 つだと, 元の単位に
戻す軸やチャンネルを間違えても正しく見えるため. モデルは標準化した入力をそのまま
返す幅 1 の畳み込みで, 学習のスクリプトと同じく, 実験の中に元の単位に戻す推論
パッケージ (ML-Inference の make_bundle) を置く
"""

import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle

# 1 件の縦と横 (違う数にして, 軸の取り違えに気付けるようにする)
HEIGHT, WIDTH = 12, 10

# チャンネルごとの中心と幅
CENTERS = np.array([300.0, 0.0])[:, None, None]
SCALES = np.array([20.0, 0.01])[:, None, None]


def fields(count: int, seed: int) -> np.ndarray:
    """
    単位の違う 2 チャンネルの場を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    values: np.ndarray
        (件数, 2, 縦, 横) の float32
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, 2, HEIGHT, WIDTH))

    return (CENTERS + SCALES * noise).astype(np.float32)


def main(root: Path) -> None:
    """
    データセット, モデルの定義, 実験, 推論する配列のファイルを作る関数

    Parameters
    ----------
    root: Path
        作るディレクトリ (dataset/, model.yaml, run/, fresh.npz と, 配列の名前だけを
        変えた renamed.npz を作る)

    Returns
    ----------
    None
    """
    # 学習のデータセット (正解は入力と同じ場)
    root.mkdir(parents=True, exist_ok=True)
    values = fields(24, 0)
    np.savez(root / "fields.npz", x=values, y=values)
    recipe = {
        "target": "target", "task": "regression", "steps": [],
        "item_steps": [{"op": "standardize_array"}],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "fields.npz"), recipe, root / "dataset")

    # 標準化した入力をそのまま返すモデル
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 2, HEIGHT, WIDTH]}},
        "nodes": {
            "same": {"unit": "nn.Conv2d",
                     "params": {"in_channels": 2, "out_channels": 2,
                                "kernel_size": 1},
                     "inputs": "x"},
        },
        "outputs": {"y": "same"},
    }
    (root / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")

    # 標準化して学習した実験 (中の推論パッケージは元の単位に戻す値を持つ)
    run = root / "run"
    run.mkdir()
    (run / "run.json").write_text("{}", encoding="utf-8")
    torch.save({"nodes.same.weight": torch.eye(2)[:, :, None, None],
                "nodes.same.bias": torch.zeros(2)}, run / "final_model.pt")
    make_bundle(run / "inference", spec, root / "dataset",
                run / "final_model.pt", form="array", target_scale="train")

    # 推論する 4 件. 正解を入力からずらし, 1 つ目のチャンネルは後の件ほど, 2 つ目の
    # チャンネルは前の件ほど大きく外れるようにする (元の単位なら, 全体の RMSE は 6.6)
    given = fields(4, 1)
    order = np.arange(4)
    ratio = np.stack([order, order[::-1]], axis=1)[:, :, None, None] / 4
    truth = (given + SCALES * ratio).astype(np.float32)
    np.savez(root / "fresh.npz", x=given, y=truth)
    np.savez(root / "renamed.npz", measured=given, answer=truth)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
