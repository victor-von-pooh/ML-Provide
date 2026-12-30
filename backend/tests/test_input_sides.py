"""
2 つのファイルを組にして学習した式の結果で, 「入力」が計算に使った側のファイルになるテ
スト
"""
import json
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_eda import load_data
from PIL import Image
from test_audio_bundle import write_wave
from test_formula_values import client
from test_given_sides import ANGLES
from test_input_depth import make
from test_input_pictures import infer

__all__ = ["client"]

# 件数と, 写真の大きさと, 温度の格子の大きさ
COUNT = 8
PHOTO, GRID = (3, 18, 20), (16, 17)

# 表の「角度」の列を使う式の入力の場所と 1 件の形
ANGLE = ("columns.角度", [1])


def grid_values(index: int) -> np.ndarray:
    """
    温度の格子を作る関数

    Parameters
    ----------
    index: int
        件の番号

    Returns
    ----------
    values: np.ndarray
        GRID の形の数
    """
    values = np.random.default_rng(100 + index).random(GRID, np.float32)

    return values


def write_scene(folder: Path) -> None:
    """
    写真と温度の格子の組を置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ

    Returns
    ----------
    None
    """
    for side in ("写真", "温度"):
        (folder / side).mkdir(parents=True)
    for index in range(COUNT):
        Image.fromarray(np.random.default_rng(index).integers(
            0, 255, (*PHOTO[1:], 3), dtype=np.uint8
        )).save(folder / "写真" / f"{index:02}.png")
        np.save(folder / "温度" / f"{index:02}.npy", grid_values(index))


def shown_input(
    client: TestClient, result: str, row: int, **chosen: Any
) -> dict[str, Any]:
    """
    結果の行の, 入力の図を取る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result: str
        結果の id
    row: int
        行の位置
    **chosen: Any
        チャンネルと切り口

    Returns
    ----------
    view: dict[str, Any]
        API の答え
    """
    response = client.get(f"/api/results/{result}/arrays/{row}",
                          params={"side": "input", **chosen})
    assert response.status_code == 200, response.text
    view: dict[str, Any] = response.json()

    return view


def picture_places(client: TestClient, result: str, row: int) -> list[str]:
    """
    結果の行の, 出力の横に並べる「元の画像」の場所を取る関数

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
    places: list[str]
        並べる順の場所
    """
    response = client.get(f"/api/results/{result}/inputs/{row}/pictures")
    assert response.status_code == 200, response.text
    places = [item["place"] for item in response.json()["pictures"]]

    return places


@pytest.mark.parametrize("formula, used", [
    ("2 * g", True), ("mean(x) * x[:, 0]", False), ("mean(x) * g", False),
])
def test_used_side_is_drawn(
    client: TestClient, tmp_path: Path, formula: str, used: bool
) -> None:
    """
    温度だけを使う式の結果では, 入力が写真でなく温度になり, その名前と場所も返る. 写真を
    使う式では, 今までどおり件のファイル (写真) になる. どれも「元の画像」と同じ側になる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式 (x が写真, g が温度)
    used: bool
        温度だけを使うか

    Returns
    ----------
    None
    """
    write_scene(tmp_path / "pairs")
    data = load_data(tmp_path / "pairs", loader="image_folder")
    [grid] = data.source["paired_arrays"]
    given = {"x": ("x", [*PHOTO]), "g": (grid["name"], [*GRID])}
    bundle = make(
        tmp_path, data, formula, [*(GRID if "g" in formula else PHOTO[1:])],
        {name: item for name, item in given.items() if name in formula}
    )
    result = infer(client, bundle, tmp_path / "pairs")
    view, places = shown_input(client, result, 3), picture_places(
        client, result, 3
    )
    panel = view["panels"]["input"]
    # 件の名前は写真のまま
    assert view["name"] == "写真/03.png" and view["note"] is None
    if not used:
        assert view["given"] is None
        assert panel["shape"] == [*PHOTO]
        assert panel["channels"] == ["赤", "緑", "青"]
        assert places[0] == "写真/03.png"
        return
    assert view["given"] == {"name": "温度", "place": "温度/03.npy"}
    assert places == ["温度/03.npy"]
    # 予測と同じく, 全体を 1 つのチャンネルにする
    assert panel["shape"] == [1, *GRID]
    assert np.allclose(np.asarray(panel["values"]), grid_values(3), atol=1e-5)

    # 温度だけのフォルダでは, 件の名前も温度
    copied = shutil.copytree(bundle, tmp_path / "copied")
    result = infer(client, copied, tmp_path / "pairs" / "温度")
    alone = shown_input(client, result, 3)
    assert alone["name"] == "03.npy"
    assert alone["given"] == {"name": "温度", "place": "03.npy"}
    assert alone["panels"] == view["panels"] and alone["note"] is None
    assert picture_places(client, result, 3) == ["03.npy"]


def test_input_stays_inside(client: TestClient, tmp_path: Path) -> None:
    """
    結果の表の場所か, フォルダの中のリンクが, 渡したデータの外を指しても, 相手の配列は
    読まない. 無くなったときも理由を返す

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
    write_scene(tmp_path / "pairs")
    data = load_data(tmp_path / "pairs", loader="image_folder")
    [grid] = data.source["paired_arrays"]
    result = infer(client, make(
        tmp_path, data, "2 * g", [*GRID], {"g": (grid["name"], [*GRID])}
    ), tmp_path / "pairs")
    outside = tmp_path / "外.npy"
    np.save(outside, grid_values(0))
    (tmp_path / "pairs" / "温度" / "link.npy").symlink_to(outside)
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    for place in ("../外.npy", "温度/../../外.npy", str(outside),
                  "温度/link.npy", "温度/無い.npy"):
        frame.loc[0, "温度"] = place
        frame.to_csv(table, index=False, encoding="utf-8-sig")
        view = shown_input(client, result, 0)
        assert view["panels"] == {}, place
        assert place in view["note"]


def test_written_pose_is_drawn(client: TestClient, tmp_path: Path) -> None:
    """
    transforms.json のカメラの向きだけを使う式では, 結果の表の欄に書いてあるその数が入力
    になる. 向きだけのファイルは無いので, 場所は返さない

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
    write_scene(tmp_path / "all")
    folder = tmp_path / "all" / "写真"
    poses = [(np.eye(4) * (index + 1)).tolist() for index in range(COUNT)]
    (folder / "transforms.json").write_text(json.dumps({"frames": [{
        "file_path": f"{index:02}.png", "transform_matrix": pose,
    } for index, pose in enumerate(poses)]}))
    data = load_data(folder, loader="image_folder")
    [pose, *_] = data.source["paired_arrays"]
    result = infer(client, make(
        tmp_path, data, "2 * p", [3, 4], {"p": (pose["name"], [3, 4])}
    ), folder)
    view = shown_input(client, result, 2)
    assert view["given"] == {"name": pose["column"], "place": None}
    # 読み込みは, 決まった値の 4 行目を除いて書く
    assert view["panels"]["input"]["values"] == poses[2][:3]


@pytest.mark.parametrize("name, side", [("s", "人の声"), ("x", None)])
def test_used_sound_is_played(
    client: TestClient, tmp_path: Path, name: str, side: Optional[str]
) -> None:
    """
    混ざった音と人の声の組で学習し, 人の声と表の列だけを使う式では, 聞ける入力も波形も
    人の声になる. 混ざった音を使う式では, 今までどおり件のファイルになる. どちらも, 渡
    したデータの外は配らない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    name: str
        式が使う入力 (x が混ざった音, s が人の声)
    side: Optional[str]
        入力の名前 (件のファイルなら None)

    Returns
    ----------
    None
    """
    pairs, folders = tmp_path / "pairs", ("混ざった音", "人の声")
    for at, folder in enumerate(folders):
        (pairs / folder).mkdir(parents=True)
        for index in range(COUNT):
            write_wave(pairs / folder / f"{index:02}.wav",
                       np.random.default_rng(10 * index + at).uniform(
                           -0.5, 0.5, (400, 1)))
    main, other = folders
    pd.DataFrame({
        "file_name": [f"{main}/{index:02}.wav" for index in range(COUNT)],
        other: [f"{other}/{index:02}.wav" for index in range(COUNT)],
        "角度": np.linspace(0.1, 0.9, COUNT),
    }).to_csv(pairs / "metadata.csv", index=False)
    data = load_data(pairs, loader="audio_folder")
    [record] = data.source["paired_files"]
    same = [{"op": "resample", "rate": 8000}]
    result = infer(client, make(
        tmp_path, data, f"{name} * stack(a, dim=1)", [1, 400], {
            name: ("x" if name == "x" else record["name"], [1, 400]),
            "a": ANGLE,
        }, {"x": same, record["name"]: same}, [ANGLES]
    ), pairs)
    place = f"{side or main}/02.wav"
    preview = client.get(f"/api/results/{result}/artifacts/2").json()
    assert preview["input"] == place and preview["name"] == f"{main}/02.wav"
    played = client.get(f"/api/results/{result}/inputs/2/file")
    assert played.content == (pairs / place).read_bytes()
    view = shown_input(client, result, 2)
    assert view["given"] == (side and {"name": side, "place": place})
    assert view["panels"]["input"]["view"] == "line"
    # 音は絵にしないので, 「元の画像」には使わない側も並ばない
    assert picture_places(client, result, 2) == []

    # 使った側の列に書いた場所が, 渡したデータの外を指すときは配らない
    outside = tmp_path / "外.wav"
    write_wave(outside, np.zeros((400, 1)))
    (pairs / other / "link.wav").symlink_to(outside)
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    for spot in ("../外.wav", str(outside), f"{other}/link.wav"):
        frame.loc[2, side or "path"] = spot
        frame.to_csv(table, index=False, encoding="utf-8-sig")
        preview = client.get(f"/api/results/{result}/artifacts/2").json()
        assert preview["input"] is None and spot in preview["input_note"]
        lost = client.get(f"/api/results/{result}/inputs/2/file")
        assert lost.status_code == 404 and spot in lost.json()["detail"]


@pytest.mark.parametrize("formula, used", [
    ("mean(x * x, dim=2)", ["混ざった音"]), ("mean(s * s, dim=2)", ["人の声"]),
    ("mean(x * s, dim=2)", ["混ざった音", "人の声"]),
])
def test_used_sounds_are_heard(
    client: TestClient, tmp_path: Path, formula: str, used: list[str]
) -> None:
    """
    出力が音でない結果でも, 計算に使った音だけを全て聞ける. 使っていない音と, 渡したデ
    ータの外の音は配らない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式 (x が混ざった音, s が人の声)
    used: list[str]
        式が使う側のフォルダ

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    for at, folder in enumerate(("混ざった音", "人の声")):
        for index in range(COUNT):
            write_wave(pairs / folder / f"{index:02}.wav",
                       np.random.default_rng(10 * index + at).uniform(
                           -0.5, 0.5, (400, 1)))
    data = load_data(pairs, loader="audio_folder", folders="pair")
    [record] = data.source["paired_files"]
    # 名前の順で先のフォルダが件の側
    sides = {record["main"]: None, record["place"]: record["column"]}
    names = {"混ざった音": "x", "人の声": "s"}
    steps = [{"op": "resample", "rate": 8000}]
    inputs = {names[side]: (
        "x" if sides[side] is None else record["name"], [1, 400]
    ) for side in used}
    result = infer(client, make(
        tmp_path, data, formula, [1], inputs,
        {"x": steps, record["name"]: steps}
    ), pairs)
    root = f"/api/results/{result}/inputs/2"
    shown = client.get(f"{root}/pictures").json()
    assert shown["pictures"] == []
    assert {item["name"]: item for item in shown["sounds"]} == {
        side: {"name": side, "column": sides[side], "note": None,
               "place": f"{side}/02.wav"} for side in used
    }
    for side, column in sides.items():
        heard = client.get(f"{root}/sound", params=(
            {} if column is None else {"column": column}
        ))
        assert heard.status_code == (200 if side in used else 404)
        if side in used:
            place = pairs / side / "02.wav"
            assert heard.content == place.read_bytes()
    assert client.get(
        f"{root}/sound", params={"column": "path"}
    ).status_code == 404

    outside = tmp_path / "外.wav"
    write_wave(outside, np.zeros((400, 1)))
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    side = used[-1]
    frame.loc[2, sides[side] or "path"] = "../外.wav"
    frame.to_csv(table, index=False, encoding="utf-8-sig")
    lost = client.get(f"{root}/pictures").json()["sounds"][-1]
    assert lost["place"] == "../外.wav" and "見つかりません" in lost["note"]
    heard = client.get(f"{root}/sound", params=(
        {} if sides[side] is None else {"column": sides[side]}
    ))
    assert heard.status_code == 404
    assert heard.json()["detail"] == lost["note"]
