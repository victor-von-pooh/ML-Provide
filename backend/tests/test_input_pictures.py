"""
推論に使った元の画像を, 結果の出力の横に並べる API のテスト
"""
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_eda import load_data
from PIL import Image
from test_formula_values import client
from test_given_sides import COUNT, FRESH, given, make, write_side

from ml_provide.input_pictures import picture_of

__all__ = ["client"]


def infer(client: TestClient, bundle: Path, source: Path) -> str:
    """
    推論パッケージを登録して推論し, 結果の id を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: Path
        推論パッケージ
    source: Path
        推論するデータ

    Returns
    ----------
    result: str
        結果の id
    """
    done = client.post(
        f"/api/bundles/{given(client, bundle)['id']}/predict",
        json={"source": str(source)},
    )
    assert done.status_code == 201, done.text
    result: str = done.json()["id"]

    return result


def pictures(
    client: TestClient, result: str, row: int
) -> list[dict[str, Any]]:
    """
    結果の行の, 元の画像を取る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result: str
        結果の id
    row: int
        行の位置

    Returns
    ----------
    found: list[dict[str, Any]]
        元の画像の一覧
    """
    response = client.get(f"/api/results/{result}/inputs/{row}/pictures")
    assert response.status_code == 200, response.text
    found: list[dict[str, Any]] = response.json()["pictures"]

    return found


def same_as_file(found: dict[str, Any], folder: Path) -> bool:
    """
    描く画素が, 渡したファイルの画素と同じかを返す関数

    Parameters
    ----------
    found: dict[str, Any]
        元の画像 1 枚 (pictures の値)
    folder: Path
        推論したデータの場所

    Returns
    ----------
    same: bool
        全ての画素が同じなら True
    """
    with Image.open(folder / found["place"]) as image:
        same = np.array_equal(found["picture"]["image"], np.asarray(image))

    return same


@pytest.mark.parametrize("sources, names", [
    (["x"], ["前"]), (["picture"], ["後"]), (["x", "picture"], ["前", "後"]),
])
@pytest.mark.parametrize("way", ["folder", "name"])
def test_only_used_pictures(
    client: TestClient, tmp_path: Path, way: str, sources: list[str],
    names: list[str]
) -> None:
    """
    組のままのフォルダを渡しても, 式が使った側の画像だけが, 渡したファイルの画素のまま
    出る

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方
    sources: list[str]
        式が使う側
    names: list[str]
        並べる側の名前

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    for seed, side in enumerate(("前", "後")):
        write_side(pairs, side, way, seed=seed)
        write_side(fresh, side, way, count=FRESH, seed=seed + 5)
    result = infer(client, make(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ), sources), fresh)
    for row in range(FRESH):
        found = pictures(client, result, row)
        assert [item["name"] for item in found] == names
        for item in found:
            assert item["place"] == (
                f"{item['name']}/{row:02}.png" if way == "folder"
                else f"{row:02}_{item['name']}.png"
            )
            assert item["note"] is None and same_as_file(item, fresh)


@pytest.mark.parametrize("column", ["後", "次の写真"])
def test_outside_files_are_not_read(
    client: TestClient, tmp_path: Path, column: str
) -> None:
    """
    結果の表の場所か, フォルダの中のリンクが, 渡したデータの外を指しても, そのファイルは
    読まない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    column: str
        相手の場所を持つ列 (後 はフォルダで分けた組, 次の写真 は表に書いた組)

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    for folder, count in ((pairs, COUNT), (fresh, FRESH)):
        before, after = (write_side(folder, side, count=count, seed=seed)
                         for seed, side in enumerate(("前", "後")))
        if column != "後":
            pd.DataFrame({"file_name": before, column: after}).to_csv(
                folder / "metadata.csv", index=False
            )
    write_side(tmp_path, "外", count=1, seed=9)
    outside = tmp_path / "外" / "00.png"
    data = load_data(pairs, loader="image_folder",
                     **({"folders": "pair"} if column == "後" else {}))
    result = infer(client, make(tmp_path, data, ["x", "picture"]), fresh)
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    assert all(item["picture"] for item in pictures(client, result, 0))

    # 書き換えた結果の表
    for place in ("../外/00.png", "前/../../外/00.png", str(outside)):
        frame = pd.read_csv(table, encoding="utf-8-sig")
        frame.loc[0, ["path", column]] = place
        frame.to_csv(table, index=False, encoding="utf-8-sig")
        found = pictures(client, result, 0)
        assert [item["place"] for item in found] == [place, place]
        for item in found:
            assert item["picture"] is None
            assert "の中に見つかりません" in item["note"]

    # 推論した後に, 外を指すリンクに替わったファイル
    (fresh / after[1]).unlink()
    (fresh / after[1]).symlink_to(outside)
    first, second = pictures(client, result, 1)
    assert first["picture"] and second["picture"] is None


def test_beside_one_file_is_not_read(
    client: TestClient, tmp_path: Path
) -> None:
    """
    1 つのファイルを渡した結果では, 結果の表の場所が隣のファイルを指しても読まない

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
    for seed, side in enumerate(("前", "後")):
        write_side(pairs, side, seed=seed)
    data = load_data(pairs, loader="image_folder", folders="pair")
    result = infer(client, make(tmp_path, data, ["picture"]),
                   pairs / "後" / "00.png")
    [found] = pictures(client, result, 0)
    assert found["picture"] and found["name"] == "後"
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    for place in ("01.png", "../前/00.png", str(pairs / "前" / "00.png")):
        frame["後"] = place
        frame.to_csv(table, index=False, encoding="utf-8-sig")
        [found] = pictures(client, result, 0)
        assert found["place"] == place and found["picture"] is None


def test_photos_without_pairs(client: TestClient, tmp_path: Path) -> None:
    """
    組で学習していない画像にも名前の無い 1 枚が出る. 推論した後にファイルが変わったとき
    と, 無くなったときは, その理由も出る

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
    photos, fresh = tmp_path / "photos", tmp_path / "fresh"
    write_side(photos, "写真")
    places = write_side(fresh, "写真", count=FRESH, seed=5)
    result = infer(client, make(
        tmp_path, load_data(photos, loader="image_folder"), ["x"]
    ), fresh)
    [found] = pictures(client, result, 1)
    assert (found["name"], found["place"]) == (None, places[1])
    assert found["note"] is None and same_as_file(found, fresh)

    later = (fresh / places[1]).stat().st_mtime + 3600
    os.utime(fresh / places[1], (later, later))
    [found] = pictures(client, result, 1)
    assert found["picture"] is not None and "書き換え" in found["note"]
    shutil.rmtree(fresh)
    [found] = pictures(client, result, 1)
    assert found["picture"] is None and "見つからない" in found["note"]
    assert client.get(
        f"/api/results/{result}/inputs/{COUNT}/pictures"
    ).status_code == 404


def test_depth_is_stretched() -> None:
    """
    0 から 255 でない画像は, 1 枚の中で引き伸ばして描く. 絵にできない形は出さない

    Returns
    ----------
    None
    """
    depth = np.array([[[500, 500], [9000, 4750]]], dtype=np.uint16)
    picture = picture_of(depth)
    assert picture is not None and picture["stretched"]
    assert picture["image"] == [[0, 0], [255, 128]]
    flat = picture_of(np.full((1, 2, 2), 7.0))
    assert flat is not None and flat["image"] == [[0, 0], [0, 0]]
    dark = picture_of(np.full((3, 2, 2), 10, dtype=np.uint8))
    assert dark is not None and dark["image"] == [[[10] * 3] * 2] * 2
    assert picture_of(np.zeros((5, 2, 2))) is None
