"""
写真と音のように種類の違うファイルの組で学習した式の推論パッケージのテスト
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_eda import load_data
from ml_inference import formula_beside
from PIL import Image
from test_audio_bundle import write_wave
from test_formula_values import client
from test_given_sides import given
from test_input_depth import make

__all__ = ["client"]

pytest.importorskip(
    "ml_eda.mixedkinds", reason="種類の違うファイルを組にして読めるのは、この機能の"
    "ある ML-EDA だけ"
)
if not hasattr(formula_beside, "partner_loader"):
    pytest.skip("音だけを使う式でも推論できるのは、この機能のある ML-Inference だけ",
                allow_module_level=True)

# 学習に使う組の数と, 新しい組の数
COUNT, FRESH = 8, 3

# 写真の大きさと, 音のサンプルの数
PHOTO, SOUND = (3, 18, 20), 400

# 組の置き方ごとの, 写真と音の場所
PLACES = {"folder": ("写真/{:02}.png", "音/{:02}.wav"),
          "beside": ("{:02}.png", "{:02}.wav"),
          "table": ("写真/{:02}.png", "録音/{:02}.wav")}

# 表の列に音の場所を書くときの, 列の名前
COLUMN = "音の場所"

# 置き方ごとの, 写真と音の側
SIDES = {
    way: [{"name": photo, "kind": "image"}, {"name": sound, "kind": "audio"}]
    for way, photo, sound in (
        ("folder", "写真", "音"), ("beside", None, None),
        ("table", None, COLUMN)
    )
}

# 式が使う側ごとの, 式と答えの形
FORMULAS = {"写真": "mean(x, dim=2)", "音": "mean(s * s, dim=2)",
            "両方": "mean(x, dim=2) * mean(s * s)"}
SHAPES = {"写真": [3, PHOTO[-1]], "音": [1], "両方": [3, PHOTO[-1]]}


def write_pairs(
    folder: Path, way: str, count: int, seed: int = 0,
    parts: tuple[str, ...] = ("写真", "音")
) -> list[list[str]]:
    """
    写真と音の組を置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    way: str
        置き方 (PLACES の名前)
    count: int
        組の数
    seed: int = 0
        乱数の種
    parts: tuple[str, ...] = ("写真", "音")
        置く側

    Returns
    ----------
    places: list[list[str]]
        写真の場所の一覧と, 音の場所の一覧
    """
    rng = np.random.default_rng(seed)
    places = [[form.format(index) for index in range(count)]
              for form in PLACES[way]]
    for photo, sound in zip(*places, strict=True):
        if "写真" in parts:
            (folder / photo).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(
                0, 255, (*PHOTO[1:], 3), dtype=np.uint8
            )).save(folder / photo)
        if "音" in parts:
            write_wave(folder / sound, rng.uniform(-0.5, 0.5, (SOUND, 1)))
    if way == "table" and len(parts) == 2:
        photos, sounds = places
        pd.DataFrame({"file_name": photos, COLUMN: sounds}).to_csv(
            folder / "metadata.csv", index=False
        )

    return places


def mixed_bundle(root: Path, way: str, used: str) -> Path:
    """
    写真と音の組で学習した, 決まった側だけを使う式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (組は pairs に置く)
    way: str
        置き方 (PLACES の名前)
    used: str
        式が使う側 (FORMULAS の名前)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    write_pairs(root / "pairs", way, COUNT)
    data = load_data(root / "pairs", loader="image_folder", folders="pair")
    [record] = data.source["paired_files"]
    formula, name = FORMULAS[used], record["name"]
    inputs = {"x": ("x", [*PHOTO]), "s": (name, [1, SOUND])}
    bundle = make(root, data, formula, SHAPES[used], {
        key: value for key, value in inputs.items()
        if f"mean({key}" in formula
    }, {name: [{"op": "resample", "rate": 8000}]})

    return bundle


def predict(
    client: TestClient, view: dict[str, Any], source: Path
) -> dict[str, Any]:
    """
    推論し, 結果の登録か, 止まった文を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    view: dict[str, Any]
        推論パッケージの登録と説明
    source: Path
        推論するデータ

    Returns
    ----------
    result: dict[str, Any]
        結果の登録 (止まれば, detail に文)
    """
    result: dict[str, Any] = client.post(
        f"/api/bundles/{view['id']}/predict", json={"source": str(source)}
    ).json()

    return result


@pytest.mark.parametrize("way", [*PLACES])
@pytest.mark.parametrize("used", ["写真", "音"])
def test_kind_of_the_used_side(
    client: TestClient, tmp_path: Path, way: str, used: str
) -> None:
    """
    片方だけを使う式では, 渡す側と要らない側を正しい種類で伝え, 渡す側のファイルだけで
    計算できる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方
    used: str
        式が使う側

    Returns
    ----------
    None
    """
    view = given(client, mixed_bundle(tmp_path, way, used))
    side, other = SIDES[way] if used == "写真" else SIDES[way][::-1]
    assert view["given_side"] == {**side, "unneeded": [other]}
    assert view["given_pair"] is None
    write_pairs(tmp_path / "fresh", way, FRESH, 5, (used,))
    result = predict(client, view, tmp_path / "fresh")
    assert result["summary"]["predicted"] == FRESH, result


@pytest.mark.parametrize("way", [*PLACES])
def test_both_kinds_are_told(
    client: TestClient, tmp_path: Path, way: str
) -> None:
    """
    両方を使う式では, 写真と音のどちらも要ることと置き方を伝え, その置き方のデータで計
    算できる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方

    Returns
    ----------
    None
    """
    view = given(client, mixed_bundle(tmp_path, way, "両方"))
    pair = view["given_pair"]
    assert view["given_side"] is None and pair["sides"] == SIDES[way]
    write_pairs(tmp_path / "alone", way, FRESH, 5, ("音",))
    stopped = predict(client, view, tmp_path / "alone")
    assert stopped["detail"] == pair["text"]
    write_pairs(tmp_path / "fresh", way, FRESH, 5)
    result = predict(client, view, tmp_path / "fresh")
    assert result["summary"]["predicted"] == FRESH, result


@pytest.mark.parametrize("way", [*PLACES])
@pytest.mark.parametrize("used", [*FORMULAS])
def test_used_files_are_shown(
    client: TestClient, tmp_path: Path, way: str, used: str
) -> None:
    """
    組のままのデータを渡した結果で, 計算に使った写真を見られ, 使った音を聞ける. 使って
    いない側は出さない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方
    used: str
        式が使う側

    Returns
    ----------
    None
    """
    view = given(client, mixed_bundle(tmp_path, way, used))
    fresh = tmp_path / "fresh"
    photos, sounds = write_pairs(fresh, way, FRESH, 5)
    result = predict(client, view, fresh)
    for row in range(FRESH):
        root = f"/api/results/{result['id']}/inputs/{row}"
        shown = client.get(f"{root}/pictures").json()
        assert [item["place"] for item in shown["pictures"]] == (
            [] if used == "音" else [photos[row]]
        )
        assert [item["place"] for item in shown["sounds"]] == (
            [] if used == "写真" else [sounds[row]]
        )
        for item in shown["sounds"]:
            assert item["note"] is None
            assert item["name"] == SIDES[way][1]["name"]
            heard = client.get(f"{root}/sound",
                               params={"column": item["column"]})
            assert heard.content == (fresh / sounds[row]).read_bytes()
