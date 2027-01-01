"""
組にした 2 つのファイルで学習した式の推論パッケージに, 何を渡すかの説明が出るテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import Data, export_dataset, load_data
from ml_inference import make_bundle
from ml_modelcontrol import build_model
from PIL import Image
from test_formula_values import PICTURE, client, layer

from ml_provide.given_sides import given_pair, given_side, paired_sides

# 学習に使う組の数と, 新しいファイルの数
COUNT, FRESH = 12, 3

# 組の置き方ごとの, ファイルの場所
PLACES = {"folder": "{side}/{index:02}{tail}",
          "name": "{index:02}_{side}{tail}",
          "inside": "{index:02}/{side}{tail}"}

# 組で学習したときの, 前と後の側
BEFORE = {"name": "前", "kind": "image"}
AFTER = {"name": "後", "kind": "image"}

# 数の列を足す入力データと, 列を受け取る入力の場所
ANGLES = {"name": "columns", "kind": "table", "columns": ["角度"]}
ANGLE = "columns.角度"

__all__ = ["client"]


def write_side(
    folder: Path, side: str, way: str = "folder", array: bool = False,
    count: int = COUNT, seed: int = 0
) -> list[str]:
    """
    組の片方のファイルを置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    side: str
        片方の名前
    way: str = "folder"
        置き方 (PLACES の名前)
    array: bool = False
        写真でなく .npy を置くか
    count: int = COUNT
        ファイルの数
    seed: int = 0
        乱数の種

    Returns
    ----------
    places: list[str]
        置いたファイルの, フォルダからの場所
    """
    rng = np.random.default_rng(seed)
    places = [PLACES[way].format(
        side=side, index=index, tail=".npy" if array else ".png"
    ) for index in range(count)]
    for place in places:
        path = folder / place
        path.parent.mkdir(parents=True, exist_ok=True)
        if array:
            np.save(path, rng.random(PICTURE[1:], dtype=np.float32))
        else:
            Image.fromarray(rng.integers(
                0, 255, (*PICTURE[1:], 3), dtype=np.uint8
            )).save(path)

    return places


def make(root: Path, data: Data, sources: list[str]) -> Path:
    """
    入力ごとのモデルの和で写真を作る式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (dataset と bundle に書く)
    data: Data
        組にして読んだデータ
    sources: list[str]
        式の入力の場所 (x が件のファイル, ANGLE が表の列, ほかは相手の入力データの名前)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    records = [*(data.source.get("paired_files") or []),
               *(data.source.get("paired_arrays") or [])]
    angled = ANGLE in sources
    grids = [item["name"] for item in data.source.get("paired_arrays") or []]
    export_dataset(data, {
        "format_version": 1, "task": "none",
        "steps": [{"op": "cast", "columns": ["角度"], "to": "float"}]
        if angled else [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [*({
            "name": item["name"], "kind": item.get("kind", "array"),
            "column": item["column"],
        } for item in records), *([ANGLES] if angled else [])],
    }, root / "dataset")
    names = [f"i{index}" for index in range(len(sources))]
    shapes = [(1,) if source == ANGLE else PICTURE[1:] if source in grids
              else PICTURE for source in sources]
    made = {
        "format_version": 4, "name": "絵",
        "formula": " + ".join(f"g_{name}({name})" for name in names),
        "inputs": {name: {
            "shape": [2, *shape], "dtype": "float32", "source": source,
        } for name, shape, source in zip(names, shapes, sources, strict=True)},
        "models": {f"g_{name}": {
            "spec": layer(shape, PICTURE), "inputs": [name]
        } for name, shape in zip(names, shapes, strict=True)},
        "outputs": {"value": {"shape": [2, *PICTURE], "dtype": "float32"}},
    }
    weights = root / "weights.pt"
    torch.save(build_model(made, seed=0).state_dict(), weights)
    make_bundle(root / "bundle", made, root / "dataset", weights)

    return root / "bundle"


def given(client: TestClient, bundle: Path) -> dict[str, Any]:
    """
    推論パッケージを登録し, 1 つの画面に出す中身を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: Path
        推論パッケージ

    Returns
    ----------
    view: dict[str, Any]
        登録と説明 (渡す側の説明は given_side)
    """
    added = client.post("/api/bundles", json={"path": str(bundle)})
    assert added.status_code == 201, added.text
    view = client.get(f"/api/bundles/{added.json()['id']}").json()
    assert view["ok"], view["error"]

    return view


def infer(client: TestClient, view: dict[str, Any], source: Path) -> list[str]:
    """
    推論し, 結果の件の名前を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    view: dict[str, Any]
        登録と説明
    source: Path
        推論するデータ

    Returns
    ----------
    names: list[str]
        計算した件の名前
    """
    done = client.post(
        f"/api/bundles/{view['id']}/predict", json={"source": str(source)}
    )
    assert done.status_code == 201, done.text
    assert done.json()["summary"]["skipped"] == 0
    rows = client.get(f"/api/results/{done.json()['id']}/rows").json()["rows"]
    names = [row["path"] for row in rows]

    return names


@pytest.mark.parametrize("way", [*PLACES])
@pytest.mark.parametrize("source, side", [
    ("x", {**BEFORE, "unneeded": [AFTER]}),
    ("picture", {**AFTER, "unneeded": [BEFORE]}),
])
def test_used_side_is_told_and_works(
    client: TestClient, tmp_path: Path, way: str, source: str,
    side: dict[str, Any]
) -> None:
    """
    渡す側と要らない側が出て, 渡す側のファイルだけで計算できる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方
    source: str
        式が使う側
    side: dict[str, Any]
        期待する説明

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "新しい写真"
    for seed, name in enumerate(("前", "後")):
        write_side(pairs, name, way, seed=seed)
    view = given(client, make(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ), [source]))
    assert view["given_side"] == side and view["given_table"] is None
    assert view["given_pair"] is None
    places = write_side(fresh, side["name"], way, count=FRESH, seed=5)
    assert infer(client, view, fresh) == places
    assert len(infer(client, view, fresh / places[0])) == 1
    # 学習のときと同じ置き方のフォルダも渡せる
    assert len(infer(client, view, pairs)) == COUNT


@pytest.mark.parametrize("way", [*PLACES])
def test_both_sides_are_told_and_work(
    client: TestClient, tmp_path: Path, way: str
) -> None:
    """
    両方を使う式では, 渡す側の名前と, 片方だけを渡したときに止まる文と同じ置き方の文が
    出て, その置き方のデータで計算できる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "新しい写真"
    for seed, name in enumerate(("前", "後")):
        write_side(pairs, name, way, seed=seed)
    view = given(client, make(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ), ["x", "picture"]))
    pair = view["given_pair"]
    assert view["given_side"] is None and pair["sides"] == [BEFORE, AFTER]
    assert "「前」と「後」の画像を組にして使います。" in pair["text"]

    places = write_side(fresh, "前", way, count=FRESH, seed=5)
    alone = client.post(f"/api/bundles/{view['id']}/predict",
                        json={"source": str(fresh)})
    assert alone.status_code == 400
    assert alone.json()["detail"] == pair["text"]
    write_side(fresh, "後", way, count=FRESH, seed=6)
    assert infer(client, view, fresh) == places


def test_table_beside_the_used_side(
    client: TestClient, tmp_path: Path
) -> None:
    """
    表の列も使う式では, 使う側のファイルの場所だけを file_name に書いた表で計算できる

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
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    before = write_side(pairs, "前")
    after = write_side(pairs, "後", seed=1)
    angles = np.linspace(0.1, 0.9, COUNT)
    pd.DataFrame({
        "file_name": before, "次の写真": after, "角度": angles
    }).to_csv(pairs / "metadata.csv", index=False)
    data = load_data(pairs, loader="image_folder")
    view = given(client, make(tmp_path, data, ["picture", ANGLE]))
    # 表に相手の場所を書いた組では, 列の名前で言う. file_name の側には名前が無い
    assert view["given_side"] == {
        "name": "次の写真", "kind": "image", "unneeded": []
    }
    places = write_side(fresh, "後", count=FRESH, seed=5)
    pd.DataFrame({"file_name": places, "角度": angles[:FRESH]}).to_csv(
        fresh / "metadata.csv", index=False
    )
    assert infer(client, view, fresh) == places

    first = given(client, make(tmp_path / "first", data, ["x", ANGLE]))
    assert first["given_side"] == {
        "name": None, "kind": "image",
        "unneeded": [{"name": "次の写真", "kind": "image"}],
    }


def test_photo_with_arrays(client: TestClient, tmp_path: Path) -> None:
    """
    写真と .npy の組で学習し, 片方だけを使う式では, もう片方が要らないと分かる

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
    pairs = tmp_path / "pairs"
    write_side(pairs, "写真")
    write_side(pairs, "温度", array=True, seed=1)
    data = load_data(pairs, loader="image_folder")
    view = given(client, make(tmp_path, data, ["x"]))
    assert view["given_side"] == {
        "name": None, "kind": "image",
        "unneeded": [{"name": "温度", "kind": "array"}],
    }
    places = write_side(tmp_path / "fresh", "写真", count=FRESH, seed=5)
    assert infer(client, view, tmp_path / "fresh") == places

    [grid] = data.source["paired_arrays"]
    view = given(client, make(tmp_path / "grid", data, [grid["name"]]))
    assert view["given_side"] == {
        "name": "温度", "kind": "array", "unneeded": []
    }
    places = write_side(tmp_path / "grids", "温度", array=True, count=FRESH)
    assert infer(client, view, tmp_path / "grids") == places


def test_nothing_told_for_others(client: TestClient, tmp_path: Path) -> None:
    """
    写真と配列の組の両方を使う式と, 組で学習していない式では, 何も言わない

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
    pairs, alone = tmp_path / "pairs", tmp_path / "alone"
    write_side(pairs, "写真")
    write_side(pairs, "温度", array=True, seed=1)
    data = load_data(pairs, loader="image_folder")
    [grid] = data.source["paired_arrays"]
    both = make(tmp_path / "both", data, ["x", grid["name"]])
    places = write_side(alone, "写真")
    pd.DataFrame({
        "file_name": places, "角度": np.linspace(0, 1, COUNT)
    }).to_csv(alone / "metadata.csv", index=False)
    data = load_data(alone, loader="image_folder")
    for bundle in (both, make(tmp_path / "table", data, ["x", ANGLE])):
        view = given(client, bundle)
        assert view["given_side"] is None and view["given_pair"] is None
    for description in (None, {}, {"formula": None}, {"formula": {}}):
        assert given_side({"path": str(tmp_path)}, description) is None
        assert given_pair({"path": str(tmp_path)}, description) is None


def test_sides_of_other_records() -> None:
    """
    カメラの位置のファイルに書いた組は扱わず, 3 つで 1 組なら, 側を全て返す

    Returns
    ----------
    None
    """
    records = [{"column": name, "place": name, "main": "image",
                "layout": "folder", "kind": "image"}
               for name in ("depth", "normal")]
    assert [*paired_sides({"source": {"paired_files": records}})] == [
        None, "depth", "normal"
    ]
    framed = [{**item, "layout": "frame"} for item in records]
    for source in (None, {}, {"paired_files": framed}):
        assert paired_sides({"source": source}) == {}


@pytest.mark.parametrize("layout, main, place, names", [
    ("folder", "写真", "音", ("写真", "音")),
    ("beside", "", "audio", (None, None)),
    ("table", "", "音の場所", (None, "音の場所")),
])
def test_sides_of_mixed_records(
    layout: str, main: str, place: str,
    names: tuple[Optional[str], Optional[str]]
) -> None:
    """
    写真と音のように種類の違う組では, 側ごとの種類を返し, 名前が無い置き方では名前を空
    にする

    Parameters
    ----------
    layout: str
        組の置き方
    main: str
        記録にある, 件の側の名前
    place: str
        記録にある, 相手の側の名前
    names: tuple[Optional[str], Optional[str]]
        期待する, 件の側と相手の側の名前

    Returns
    ----------
    None
    """
    record = {"column": "sound", "place": place, "main": main,
              "layout": layout, "kind": "audio", "main_kind": "image"}
    owner, partner = names
    assert paired_sides({"source": {"paired_files": [record]}}) == {
        None: {"name": owner, "kind": "image"},
        "sound": {"name": partner, "kind": "audio"},
    }
