"""
推論に使った深度などの画像を, ファイルに入っている数のまま結果の横に並べるテスト

読み込みが画素を 0 から 255 に縮めるので, どのテストもファイルから推論し, 画面が受け取る値
を見る
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import Data, export_dataset, load_data
from ml_inference import make_bundle
from ml_modelcontrol import build_model
from PIL import Image
from test_formula_values import client
from test_input_pictures import infer, pictures

__all__ = ["client"]

# 深度の画像の縦と横と, 学習に使う数と, 新しいファイルの数
HIGH, WIDE = 20, 24
COUNT, FRESH = 8, 2

# 測れなかった所の印と, ミリをメートルに直す手順
MARK = 65535
STEP = {"op": "raw_values", "scale": 0.001, "missing": MARK}


def depths(count: int, seed: int) -> np.ndarray:
    """
    深度の数の並びを作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    made: np.ndarray
        (件, 縦, 横) の 1000 から 3000 の数. 1 行目の 2 つは, どの件も 1000 と 3000
    """
    made = np.random.default_rng(seed).integers(
        1000, 3000, (count, HIGH, WIDE)
    ).astype(np.float64)
    made[:, 0, :2] = 1000, 3000

    return made


def write_depths(folder: Path, values: np.ndarray, kind: str) -> None:
    """
    深度のファイルを置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    values: np.ndarray
        (件, 縦, 横) の数
    kind: str
        png (16 ビット), tif (小数), npy

    Returns
    ----------
    None
    """
    folder.mkdir(parents=True)
    for index, value in enumerate(values):
        place = folder / f"{index:02}.{kind}"
        if kind == "npy":
            np.save(place, value.astype(np.float32))
        else:
            Image.fromarray(value.astype(
                np.uint16 if kind == "png" else np.float32
            )).save(place)


def write_photos(folder: Path, count: int) -> None:
    """
    深度と組にする, 色のある写真を置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    count: int
        枚数

    Returns
    ----------
    None
    """
    folder.mkdir(parents=True)
    for index in range(count):
        Image.fromarray(np.random.default_rng(index).integers(
            0, 255, (HIGH, WIDE, 3), dtype=np.uint8
        )).save(folder / f"{index:02}.png")


def make(
    root: Path, data: Data, formula: str, shape: list[int],
    inputs: dict[str, tuple[str, list[int]]],
    steps: Optional[dict[str, list[dict[str, Any]]]] = None,
    columns: Optional[list[dict[str, Any]]] = None
) -> Path:
    """
    モデルを使わない式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (dataset と bundle に書く)
    data: Data
        読んだデータ
    formula: str
        式
    shape: list[int]
        1 件の答えの形
    inputs: dict[str, tuple[str, list[int]]]
        式の入力の名前から, 場所 (x が件のファイル, ほかは組の相手の入力データ) と 1 件の形
    steps: Optional[dict[str, list[dict[str, Any]]]] = None
        入力の場所から, 1 件ごとの前処理
    columns: Optional[list[dict[str, Any]]] = None
        足す表の列の入力データ (name, kind, columns)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    steps = steps or {}
    records = [*(data.source.get("paired_files") or []),
               *(data.source.get("paired_arrays") or [])]
    export_dataset(data, {
        "format_version": 1, "task": "none",
        "item_steps": steps.get("x", []),
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [{
            "name": item["name"], "kind": item.get("kind", "array"),
            "column": item["column"],
            "item_steps": steps.get(item["name"], []),
        } for item in records] + (columns or []),
    }, root / "dataset")
    made = {
        "format_version": 4, "name": "求めた絵", "formula": formula,
        "inputs": {name: {
            "shape": [2, *size], "dtype": "float32", "source": source,
        } for name, (source, size) in inputs.items()},
        "models": {},
        "outputs": {"value": {"shape": [2, *shape], "dtype": "float32"}},
    }
    weights = root / "weights.pt"
    torch.save(build_model(made, seed=0).state_dict(), weights)
    make_bundle(root / "bundle", made, root / "dataset", weights)

    return root / "bundle"


def drawn(values: np.ndarray, lost: np.ndarray) -> list[list[int]]:
    """
    1000 を黒, 3000 を白にした画素を返す関数

    Parameters
    ----------
    values: np.ndarray
        (縦, 横) の数
    lost: np.ndarray
        測れなかった所

    Returns
    ----------
    pixels: list[list[int]]
        0 から 255 の画素 (測れなかった所は黒)
    """
    pixels: list[list[int]] = np.where(
        lost, 0, np.round((values - 1000) / 2000 * 255)
    ).astype(int).tolist()

    return pixels


@pytest.mark.parametrize("kind, bad", [
    ("tif", np.nan), ("tif", np.inf), ("png", None),
])
def test_file_numbers_are_drawn(
    client: TestClient, tmp_path: Path, kind: str, bad: Optional[float]
) -> None:
    """
    16 ビットと小数の深度は, 測れなかった所を除いた一番小さい数が黒, 一番大きい数が白に
    なり, どの数を描いたかと測れなかった所が文で分かる. 出力の絵と明暗の向きがそろう

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: str
        ファイルの種類
    bad: Optional[float]
        測れなかった所に入れる値 (None なら入れない)

    Returns
    ----------
    None
    """
    values, lost = depths(FRESH, 5), np.zeros((HIGH, WIDE), dtype=bool)
    lost[7] = bad is not None
    write_depths(tmp_path / "old", depths(COUNT, 0), kind)
    write_depths(tmp_path / "new", np.where(lost, bad, values), kind)
    result = infer(client, make(
        tmp_path, load_data(tmp_path / "old", loader="image_folder"),
        "2 * x", [1, HIGH, WIDE], {"x": ("x", [1, HIGH, WIDE])},
    ), tmp_path / "new")
    for row in range(FRESH):
        [found] = pictures(client, result, row)
        picture = found["picture"]
        assert picture["image"] == drawn(values[row], lost)
        assert picture["shade"] == (
            "ファイルに入っている数の 1,000 を黒、3,000 を白にして描いている。この 1 "
            "枚だけの範囲にしている。計算には、この数を 0 から 255 に縮めた画素を"
            "使っている。"
        )
        assert picture["lost"] == (None if bad is None else (
            "測れなかった所 (数でない値か無限大) が 24 個 (全体の 5.0%) あり、黒で"
            "描いている。計算には 0 として使っている。"
        ))
        assert found["note"] is None

        # 出力も, 数の大きい所が明るい
        made = client.get(f"/api/results/{result}/artifacts/{row}").json()
        both = [np.asarray(one)[~lost] for one in (
            made["image"], picture["image"]
        )]
        assert np.corrcoef(*both)[0, 1] > 0.99


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_nothing_measured(client: TestClient, tmp_path: Path) -> None:
    """
    どこも測れなかった深度は, 黒い絵だけでなく, そのことを文で伝える

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_depths(tmp_path / "old", depths(COUNT, 0), "tif")
    write_depths(tmp_path / "new", np.full((1, HIGH, WIDE), np.nan), "tif")
    result = infer(client, make(
        tmp_path, load_data(tmp_path / "old", loader="image_folder"),
        "2 * x", [1, HIGH, WIDE], {"x": ("x", [1, HIGH, WIDE])},
    ), tmp_path / "new")
    [found] = pictures(client, result, 0)
    assert found["picture"]["image"] == [[0] * WIDE] * HIGH
    assert found["picture"]["shade"] is None
    assert found["picture"]["lost"] == (
        "どこも測れなかった所 (数でない値か無限大) なので、全体を黒で描いている。計"
        "算には 0 として使っている。"
    )


@pytest.mark.parametrize("kind, step, told", [
    ("png", STEP, "計算には、この数に 0.001 を掛けた値を使っている。"),
    ("tif", {"op": "raw_values"}, ""), ("npy", None, ""),
])
def test_depth_beside_a_photo(
    client: TestClient, tmp_path: Path, kind: str,
    step: Optional[dict[str, Any]], told: str
) -> None:
    """
    写真と深度を組にして使う式では, 写真と深度が並ぶ. 倍率や印を直して計算に使うときは,
    描いた数との違いが文で分かる. .npy の深度も並び, 画像の形でない小さな行列 (カメラの
    向き) は並ばない. 0 から 255 の写真には描き方の文が付かない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: str
        深度のファイルの種類
    step: Optional[dict[str, Any]]
        深度を元の数で使う手順
    told: str
        倍率の文

    Returns
    ----------
    None
    """
    grids, lost = kind == "npy", np.zeros((HIGH, WIDE), dtype=bool)
    values = depths(COUNT, 5)
    lost[7] = kind == "png"
    for folder in ("old", "new"):
        write_photos(tmp_path / folder / "写真", COUNT)
        write_depths(tmp_path / folder / "深度",
                     np.where(lost, MARK, values), kind)
        if grids:
            (tmp_path / folder / "向き").mkdir()
            for index in range(COUNT):
                np.save(tmp_path / folder / "向き" / f"{index:02}.npy",
                        np.eye(4, dtype=np.float32))
    data = load_data(tmp_path / "old", loader="image_folder",
                     **({} if grids else {"folders": "pair"}))
    depth, *turned = [item["name"] for item in sorted([
        *(data.source.get("paired_files") or []),
        *(data.source.get("paired_arrays") or []),
    ], key=lambda item: item["column"] != "深度")]
    inputs = {"x": ("x", [3, HIGH, WIDE]),
              "d": (depth, [HIGH, WIDE] if grids else [1, HIGH, WIDE]),
              **({"r": (turned[0], [4, 4])} if grids else {})}
    formula = "x + d" if not grids else (
        "x + stack(d * r[:, 0:1, 0:1], d, d, dim=1)"
    )
    result = infer(client, make(
        tmp_path, data, formula, [3, HIGH, WIDE], inputs,
        {depth: [step]} if step else {},
    ), tmp_path / "new")
    photo, found = pictures(client, result, 3)
    assert photo["picture"]["shade"] is None
    assert photo["picture"]["lost"] is None
    assert (found["name"], found["place"]) == ("深度", f"深度/03.{kind}")
    assert found["picture"]["image"] == drawn(values[3], lost)
    assert found["picture"]["shade"] == (
        "ファイルに入っている数の 1,000 を黒、3,000 を白にして描いている。この 1 枚だ"
        f"けの範囲にしている。{told}"
    )
    assert found["note"] is None and found["picture"]["lost"] == (
        "測れなかった所 (印の 65,535、数でない値、無限大のどれか) が 24 個 (全体の "
        "5.0%) あり、黒で描いている。計算には 0 として使っている。"
        if kind == "png" else None
    )


def test_input_values_are_the_file_numbers(
    client: TestClient, tmp_path: Path
) -> None:
    """
    答えが数値の配列の結果でも, 入力の図の値が, 縮めた画素でなくファイルに入っている数に
    なる. 測れなかった所は値の無い所になる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = depths(COUNT, 5)
    values[:, 7] = np.nan
    write_depths(tmp_path / "old", depths(COUNT, 0), "tif")
    write_depths(tmp_path / "new", values, "tif")
    result = infer(client, make(
        tmp_path, load_data(tmp_path / "old", loader="image_folder"),
        "x[:, 0]", [HIGH, WIDE], {"x": ("x", [1, HIGH, WIDE])},
    ), tmp_path / "new")
    panel = client.get(
        f"/api/results/{result}/arrays/3", params={"side": "input"}
    ).json()["panels"]["input"]
    assert (panel["min"], panel["max"]) == (1000, 3000)
    assert panel["channels"] == ["ファイルに入っている数"]
    assert panel["values"][7] == [None] * WIDE
    assert panel["values"][8] == values[3, 8].tolist()
