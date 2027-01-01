"""
画面の E2E テスト用に, 学習済みのモデルの推論パッケージ (バージョン 6. ML-Inference の
make_ready_bundle) を作り, 推論する画像を書くモジュール

推論の段階の画面では学習済みのモデルの推論パッケージを作らないので, 前に作った推論パッケージを
場所で登録して読む場合を確かめるために使う. 出どころはダミーの e2e_ready の e2e
(重みは部品が自分で作る) なので, ネットワークを使わない
"""

import sys
from pathlib import Path

import numpy as np
from ml_inference import make_ready_bundle, register_units
from PIL import Image


def main(root: Path) -> None:
    """
    学習済みのモデルの推論パッケージと, 推論する画像 (赤, 緑, 青と, 読めない
    ファイル) を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ (推論パッケージは root / "bundle", 画像は
        root / "images")

    Returns
    ----------
    None
    """
    # ダミーの出どころの部品 (起動の設定で読むのと同じモジュール)
    register_units(["e2e_ready"])
    make_ready_bundle(root / "bundle", "colors", "V1", library="e2e",
                      name="色の分類", overwrite=True)

    # 1 色の画像 3 枚と, 読めないファイル
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(["a_red", "b_green", "c_blue"]):
        array = np.zeros((24, 32, 3), dtype=np.uint8)
        array[:, :, index] = 255
        Image.fromarray(array).save(images / f"{name}.png")
    (images / "d_broken.png").write_bytes(b"not an image")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
