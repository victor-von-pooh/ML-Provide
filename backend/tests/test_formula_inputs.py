"""
書いた式で数値の配列を求めた結果で, 入力の画像と音を図にし, 図にできない入力は
理由を伝えるテスト
"""
import io
import json
import wave
from pathlib import Path
from typing import Any, Optional

import av
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle
from ml_modelcontrol import build_model
from PIL import Image
from test_formula_values import client, layer, write_pictures

from ml_provide.array_items import in_pack, inside_source, undrawn_reason

# 音のサンプリング周波数と, 1 件のサンプル数
RATE = 8000
LENGTH = 200

# 割合で分ける
SPLIT = {"method": "random", "valid": 0.25, "seed": 0}

__all__ = ["client"]


def write_sounds(
    folder: Path, channels: int, count: int, length: int = LENGTH,
    pitch: float = 200
) -> Path:
    """
    チャンネルごとに高さの違う音を書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ
    channels: int
        チャンネルの数
    count: int
        件の数
    length: int = LENGTH
        1 件のサンプル数
    pitch: float = 200
        1 件目の音の高さ (Hz)

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    folder.mkdir()
    times = np.arange(length) / RATE
    for index in range(count):
        waves = np.stack([
            0.1 * (place + 1)
            * np.sin(2 * np.pi * (pitch + 40 * index) * times)
            for place in range(channels)
        ], axis=1)
        with wave.open(str(folder / f"{index}.wav"), "wb") as stream:
            stream.setnchannels(channels)
            stream.setsampwidth(2)
            stream.setframerate(RATE)
            stream.writeframes(np.round(waves * 32767).astype("<i2").tobytes())

    return folder


def write_record(folder: Path, filmed: bool) -> Path:
    """
    カメラが 1 台のロボットの実演の記録 (LeRobot の形) を 4 回分書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ
    filmed: bool
        写真を動画に入れるか (False は parquet の列に入れる)

    Returns
    ----------
    folder: Path
        書いたディレクトリ. 写真は 16 x 16 の 1 色で, 赤は回ごと, 緑は行ごとに明る
        くなる
    """
    camera, places = "observation.images.top", {
        "data_path": "data/{episode_index:03d}.parquet",
        "video_path": "videos/{video_key}/{episode_index:03d}.mp4",
    }
    for episode in range(4):
        rows = [{
            "observation.state": [0.1 * episode], "action": [0.1 * frame],
            "timestamp": frame / 10, "frame_index": frame,
            "episode_index": episode, "task_index": 0,
        } for frame in range(3)]
        shots = [np.full((16, 16, 3), (60 * episode, 60 * frame, 0), np.uint8)
                 for frame in range(3)]
        if filmed:
            video = folder / places["video_path"].format(
                video_key=camera, episode_index=episode
            )
            video.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(video), "w") as stream:
                track = stream.add_stream("mpeg4", rate=10)
                track.codec_context.width = track.codec_context.height = 16
                track.codec_context.pix_fmt = "yuv420p"
                for shot in shots:
                    stream.mux(track.encode(av.VideoFrame.from_ndarray(shot)))
                stream.mux(track.encode())
        else:
            for row, shot in zip(rows, shots, strict=True):
                picture = io.BytesIO()
                Image.fromarray(shot).save(picture, "PNG")
                row[camera] = {"bytes": picture.getvalue(), "path": None}
        table = folder / places["data_path"].format(episode_index=episode)
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(table, index=False)
    one = {"dtype": "float32", "shape": [1], "names": ["x"]}
    (folder / "meta").mkdir()
    (folder / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "push"}), encoding="utf-8"
    )
    (folder / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "fps": 10, "total_episodes": 4, **places,
        "features": {
            "observation.state": one, "action": one,
            camera: {"dtype": "video" if filmed else "image",
                     "shape": [16, 16, 3],
                     "names": ["height", "width", "channels"]},
        },
    }), encoding="utf-8")

    return folder


def infer(
    client: TestClient, root: Path, source: Path, spec: dict[str, Any],
    recipe: Optional[dict[str, Any]] = None
) -> str:
    """
    データセットと式の推論パッケージを作り, 同じデータを推論する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        作業のディレクトリ
    source: Path
        学習と推論に使うデータ
    spec: dict[str, Any]
        式の定義 (inputs, models, outputs)
    recipe: Optional[dict[str, Any]] = None
        データセットのレシピに足す項目

    Returns
    ----------
    result_id: str
        推論の結果の id
    """
    export_dataset(load_data(source), {
        "format_version": 1, "split": SPLIT, **(recipe or {})
    }, root / "dataset")
    made = {"format_version": 4, "name": "地図", "formula": "g(x)", **spec}
    weights = root / "weights.pt"
    torch.save(build_model(made, seed=0).state_dict(), weights)
    make_bundle(root / "bundle", made, root / "dataset", weights)
    added = client.post(
        "/api/bundles", json={"path": str(root / "bundle")}
    ).json()
    done = client.post(
        f"/api/bundles/{added['id']}/predict", json={"source": str(source)}
    )
    assert done.status_code == 201, done.text
    result = done.json()
    assert result["output_form"] == "array"
    assert result["summary"]["skipped"] == 0
    result_id = str(result["id"])

    return result_id


def map_spec(shape: tuple[int, ...], source: str = "x") -> dict[str, Any]:
    """
    入力から 4 x 5 の地図を求める式の定義を返す関数

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の入力の形
    source: str = "x"
        入力の元 (x か, 表の列の名前)

    Returns
    ----------
    spec: dict[str, Any]
        inputs, models, outputs
    """
    spec = {
        "inputs": {"x": {"shape": [2, *shape], "dtype": "float32",
                         "source": source}},
        "models": {"g": {"spec": layer(shape, (4, 5)), "inputs": ["x"]}},
        "outputs": {"value": {"shape": [2, 4, 5], "dtype": "float32"}},
    }

    return spec


def given(
    client: TestClient, result_id: str, channel: int = 0
) -> dict[str, Any]:
    """
    1 件目の入力の図を取る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result_id: str
        推論の結果の id
    channel: int = 0
        チャンネルの番号

    Returns
    ----------
    view: dict[str, Any]
        入力の図と断り
    """
    found = client.get(
        f"/api/results/{result_id}/arrays/0",
        params={"side": "input", "channel": channel}
    )
    assert found.status_code == 200, found.text
    view: dict[str, Any] = found.json()

    return view


@pytest.mark.parametrize("channels, names", [
    (1, ["0"]), (2, ["左", "右"]), (3, ["0", "1", "2"])
])
def test_sounds_are_drawn(
    client: TestClient, tmp_path: Path, channels: int, names: list[str]
) -> None:
    """
    音の入力が, チャンネルごとの波形の線になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    channels: int
        音のチャンネルの数
    names: list[str]
        画面に出すチャンネルの名前

    Returns
    ----------
    None
    """
    sounds = write_sounds(tmp_path / "sounds", channels, 6)
    result_id = infer(
        client, tmp_path, sounds, map_spec((channels, LENGTH))
    )
    last = channels - 1
    view = given(client, result_id, last)
    panel = view["panels"]["input"]
    assert view["note"] is None and view["name"] == "0.wav"
    assert (panel["view"], panel["shape"]) == ("line", [channels, LENGTH])
    assert panel["channels"] == names
    times = np.arange(LENGTH) / RATE
    expected = 0.1 * channels * np.sin(2 * np.pi * 200 * times)
    assert np.allclose(panel["values"], expected, atol=1e-4)

    # 推論した後に消した音は, 音として伝える
    (sounds / "0.wav").unlink()
    view = given(client, result_id)
    assert view["panels"] == {}
    assert view["note"].startswith("入力の音声 0.wav が、")


def test_long_sound_keeps_its_size(
    client: TestClient, tmp_path: Path
) -> None:
    """
    長い音の線が, とびとびの値でなく, 区間ごとの最小と最大になることを確かめる関
    数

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
    # 16 サンプルおきに取ると, 500 Hz の音はどこも同じ高さの値になり, 線が平ら
    # になる
    sounds = write_sounds(tmp_path / "sounds", 1, 6, 4000, 500)
    result_id = infer(client, tmp_path, sounds, map_spec((1, 4000)))
    view = given(client, result_id)
    panel = view["panels"]["input"]
    assert panel["reduced"] and len(panel["values"]) == 250
    pairs = np.reshape(panel["values"], (-1, 2))
    assert np.allclose(np.sort(pairs, axis=1), [-0.1, 0.1], atol=1e-3)
    assert view["note"] == (
        "長い音の波形は、短い区間ごとの一番小さい値と一番大きい値を結んで描い"
        "ています。"
    )


@pytest.mark.parametrize("mode, names", [
    ("RGB", ["赤", "緑", "青"]), ("L", ["明るさ"])
])
def test_pictures_are_drawn_by_color(
    client: TestClient, tmp_path: Path, mode: str, names: list[str]
) -> None:
    """
    画像の入力が, 色ごとの縦横の図になり, 画像の表に書いてある min の列を値の
    範囲と取り違えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    mode: str
        画像の色の並び
    names: list[str]
        画面に出すチャンネルの名前

    Returns
    ----------
    None
    """
    folder = write_pictures(tmp_path / "pictures", 6)
    for path in folder.iterdir():
        Image.open(path).convert(mode).resize((8, 6)).save(path)
    pd.DataFrame({
        "file_name": [f"{index}.png" for index in range(6)], "min": 12.5
    }).to_csv(folder / "metadata.csv", index=False)
    result_id = infer(
        client, tmp_path, folder, map_spec((len(names), 6, 8))
    )
    pixels = np.asarray(Image.open(folder / "0.png")).reshape(6, 8, -1)
    for place in range(len(names)):
        view = given(client, result_id, place)
        panel = view["panels"]["input"]
        assert view["note"] is None
        assert (panel["view"], panel["shape"]) == ("grid", [len(names), 6, 8])
        assert panel["channels"] == names
        assert np.array_equal(panel["values"], pixels[:, :, place])


@pytest.mark.parametrize("filmed", [False, True])
def test_recorded_pictures_are_drawn(
    client: TestClient, tmp_path: Path, filmed: bool
) -> None:
    """
    ロボットの記録のフォルダを渡した結果で, 入力の写真と, 何回目の何行目かが出るこ
    とを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    filmed: bool
        写真を動画に入れた記録か

    Returns
    ----------
    None
    """
    record = write_record(tmp_path / "record", filmed)
    result_id = infer(client, tmp_path, record, map_spec((3, 16, 16)))
    found = client.get(
        f"/api/results/{result_id}/arrays/5", params={"side": "input"}
    )
    assert found.status_code == 200, found.text
    view = found.json()
    panel = view["panels"]["input"]
    assert (view["note"], view["name"]) == (None, "episode 1、frame 2")
    assert (panel["view"], panel["shape"]) == ("grid", [3, 16, 16])
    # 動画は少しぼけて, 値がずれる
    assert np.allclose(panel["values"], 60, atol=8 if filmed else 0)

    # 推論した後に消した写真は, 場所を伝える
    for path in record.rglob("*.mp4" if filmed else "data/*.parquet"):
        path.unlink()
    view = client.get(
        f"/api/results/{result_id}/arrays/5", params={"side": "input"}
    ).json()
    assert view["panels"] == {} and view["note"]


def test_recorded_places_stay_in_the_folder(tmp_path: Path) -> None:
    """
    記録の写真の場所も, 推論したフォルダの外なら読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "record"
    root.mkdir()
    for name in ("record/a.mp4", "b.mp4", "record/c.parquet"):
        (tmp_path / name).touch()
    assert inside_source(root, "a.mp4#t=0.100000")
    assert inside_source(root, "c.parquet#column=top&row=3")
    assert not inside_source(root, "../b.mp4#t=0.100000")
    assert not inside_source(root, "d.mp4#t=0.100000")


def test_places_in_npz_stay_in_the_folder(tmp_path: Path) -> None:
    """
    1 件を 1 つの .npz に入れたデータの, .npz の中の配列の場所を, 推論したデータの中とみ
    なし, 外の .npz は読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "runs"
    (root / "b").mkdir(parents=True)
    for name in ("runs/a.npz", "runs/b/data.npz", "out.npz"):
        np.savez(tmp_path / name, force=np.zeros((2, 2)))
    (root / "link.npz").symlink_to(tmp_path / "out.npz")
    for place in ("a.npz/force", "b/data.npz/force", "a.npz/force[3]",
                  "a.npz/field/x"):
        assert inside_source(root, place), place
    for place in ("../out.npz/force", "a.npz/../../out.npz/force",
                  "link.npz/force", "none.npz/force", "b/force"):
        assert not inside_source(root, place), place

    # 1 つの .npz を渡した結果では, その中だけ
    source = root / "a.npz"
    assert in_pack(source, "a.npz/force") and in_pack(source, "a.npz/x[3]")
    for place in ("b/data.npz/force", "a.npz/../b/data.npz/force",
                  "../out.npz/force", "force", ""):
        assert not in_pack(source, place), place
    assert not in_pack(root, "a.npz/force")


def test_rows_are_not_drawn(client: TestClient, tmp_path: Path) -> None:
    """
    表の行から配列を求めた結果で, 入力を図にしない理由が出ることを確かめる関数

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
    heats = np.linspace(20.0, 80.0, 12)
    pd.DataFrame({"heat": heats, "width": heats ** 2}).to_csv(
        tmp_path / "plates.csv", index=False
    )
    result_id = infer(
        client, tmp_path, tmp_path / "plates.csv", map_spec((1,), "heat")
    )
    view = given(client, result_id)
    assert view["panels"] == {}
    assert view["note"] == (
        "この件の入力は表の行なので、図にしていません。値は「詳しく見る」の中の"
        "表で見られます。"
    )
    assert view["name"] is None
    shown = client.get(f"/api/results/{result_id}/rows").json()
    assert "heat" in shown["rows"][0]


@pytest.mark.parametrize("kind, name", [
    ("text", "文"), ("pointcloud", "点群"), ("graph", "グラフ"),
    ("items", "ファイルの組"), ("noise", "ノイズだけ"),
    ("points", "座標の表の行")
])
def test_other_inputs_are_told(kind: str, name: str) -> None:
    """
    図にできない種類の入力の理由に, 種類の名前が入ることを確かめる関数

    Parameters
    ----------
    kind: str
        データの種類
    name: str
        画面での呼び方

    Returns
    ----------
    None
    """
    reason = undrawn_reason(kind)
    assert reason is not None
    assert reason.startswith(f"この件の入力は{name}なので、")
    assert all(undrawn_reason(kept) is None
               for kept in ("array", "image", "audio"))
