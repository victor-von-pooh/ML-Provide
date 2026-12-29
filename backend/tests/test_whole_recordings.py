"""
長い録音を区間に分けて学習した推論パッケージで, 録音ごとに 1 本につないだ出力と, 渡
した録音を画面に配ることのテスト
"""
import io
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle
from test_audio_bundle import (
    LENGTH,
    RATE,
    SECONDS,
    client,  # noqa: F401
    write_wave,
)

from ml_provide.array_items import OUTLINED
from ml_provide.sounds import part_label, pick_channel


def make_noise(count: int, seed: int) -> np.ndarray:
    """
    どの所も値の違う音を返す関数

    Parameters
    ----------
    count: int
        サンプルの数
    seed: int
        乱数の種

    Returns
    ----------
    samples: np.ndarray
        -0.8 から 0.8 の値
    """
    samples = np.random.default_rng(seed).uniform(-0.8, 0.8, count)

    return samples


def read_wave(content: bytes) -> np.ndarray:
    """
    届いた 16 bit の PCM の音を読む関数

    Parameters
    ----------
    content: bytes
        ファイルの中身

    Returns
    ----------
    values: np.ndarray
        (サンプル, チャンネル) の整数
    """
    with wave.open(io.BytesIO(content)) as stream:
        assert stream.getframerate() == RATE
        raw = stream.readframes(stream.getnframes())
        shape = (-1, stream.getnchannels())
    values = np.frombuffer(raw, "<i2").reshape(shape).astype(int)

    return values


def split_bundle(root: Path) -> Path:
    """
    録音を区間に分けて書き出したデータから, 入力を半分の大きさにして返す推論パッケージ
    を作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    for index in range(4):
        write_wave(root / f"learned/{index}.wav", make_noise(
            3 * LENGTH, index
        ))
    export_dataset(load_data(
        root / "learned", loader="audio_folder", split_seconds=SECONDS
    ), {
        "target": None, "item_steps": [{"op": "resample", "rate": RATE}],
        "split": {"method": "group", "column": "file", "valid": 0.25,
                  "seed": 0},
    }, root / "dataset")
    spec = {
        "format_version": 1, "inputs": {"x": {"shape": [2, 1, LENGTH]}},
        "nodes": {"gain": {
            "unit": "nn.Conv1d", "inputs": "x", "params": {
                "in_channels": 1, "out_channels": 1, "kernel_size": 1
            },
        }},
        "outputs": {"waveform": "gain"},
    }
    torch.save({
        "nodes.gain.weight": torch.full((1, 1, 1), 0.5),
        "nodes.gain.bias": torch.zeros(1)
    }, root / "w.pt")
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt",
                form="audio", target={"kind": "audio"})

    return root / "bundle"


def test_whole_recordings_are_played(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    渡した録音ごとに, 同じ長さの 1 本の出力を聞け, 区間の入力はその区間だけを聞ける
    """
    bundle = client.post(
        "/api/bundles", json={"path": str(split_bundle(tmp_path))}
    ).json()
    new, counts = tmp_path / "new", [4 * LENGTH + 300, 2 * LENGTH]
    given = [make_noise(count, 10 + index)
             for index, count in enumerate(counts)]
    for name, samples in zip("ab", given, strict=True):
        write_wave(new / f"{name}.wav", samples)
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(new)})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["output_runs"] == [
        {"name": "a.wav", "steps": 5, "empty": 0, "seconds": 1.0375},
        {"name": "b.wav", "steps": 3, "empty": 0, "seconds": 0.5},
    ]

    # 結論は, 区間の数でなく録音の数で言う
    brief = result["brief"]
    assert brief["headline"] == (
        "録音 2 本を推論し、録音ごとに 1 本の音声につなげた"
    )
    assert brief["headline_note"] == (
        "録音 2 本を、学習のときと同じ 0.25 秒の区間に分けて計算しました (全部で "
        "8 件)。答えは、録音ごとに 1 本の音につなげて受け取れます。出力の音声は"
        "合計 1.54 秒。"
    )
    assert brief["next"].startswith("録音ごとに入力と出力の音声を聞き比べて")

    # つないだ出力は, 渡した録音とサンプルの数が同じ. 2 度目は作り直さない
    place = f"/api/results/{result['id']}"
    for index, samples in enumerate(given):
        numbers = np.round(samples * 32767)[:, None] * 0.5
        response = client.get(f"{place}/runs/{index}/file")
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "audio/wav"
        whole = read_wave(response.content)
        assert whole.shape == numbers.shape
        assert np.abs(whole - numbers).max() <= 1
        one = client.get(f"{place}/runs/{index}/file", params={"channel": 0})
        assert np.array_equal(read_wave(one.content), whole)
    made = sorted((tmp_path / "home").rglob("joined/*"))
    assert [file.name for file in made] == [
        "000000-0.wav", "000000.wav", "000001-0.wav", "000001.wav"
    ]
    made[1].write_bytes(b"kept")
    assert client.get(f"{place}/runs/0/file").content == b"kept"

    # 渡した録音は, 元のファイルのまま
    whole = client.get(f"{place}/runs/1/input")
    assert whole.content == (new / "b.wav").read_bytes()

    # 区間の入力は, その区間だけ. 場所は秒で読める形にする
    row = client.get(f"{place}/artifacts/1").json()
    assert row["input"] == "a.wav の 0.2 秒から 0.45 秒"
    response = client.get(f"{place}/inputs/1/file")
    part = np.round(given[0] * 32767)[1600:1600 + LENGTH]
    assert np.abs(read_wave(response.content)[:, 0] - part).max() <= 1
    view = client.get(f"{place}/arrays/1", params={"side": "input"}).json()
    drawn = view["panels"]["input"]
    assert view["note"] == OUTLINED and drawn["shape"] == [1, LENGTH]
    assert drawn["max"] == pytest.approx(part.max() / 32768, abs=1e-3)


def test_missing_recordings_are_told(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    無い録音, 無いチャンネル, 動かした録音, 答えの無い録音は, 理由を返す
    """
    bundle = client.post(
        "/api/bundles", json={"path": str(split_bundle(tmp_path))}
    ).json()
    new = tmp_path / "new"
    write_wave(new / "a.wav", make_noise(2 * LENGTH, 1))
    write_wave(tmp_path / "c.wav", make_noise(LENGTH, 2))
    result = client.post(f"/api/bundles/{bundle['id']}/predict",
                         json={"source": str(new)}).json()
    place = f"/api/results/{result['id']}"
    for last in ("file", "input"):
        response = client.get(f"{place}/runs/1/{last}")
        assert response.status_code == 404
        assert response.json()["detail"] == "この結果に、その録音はありません。"
    response = client.get(f"{place}/runs/0/file", params={"channel": 1})
    assert response.status_code == 400
    assert "チャンネル 1 がありません" in response.json()["detail"]
    (new / "a.wav").unlink()
    (new / "a.wav").symlink_to(tmp_path / "c.wav")
    for path in ("runs/0/input", "inputs/1/file"):
        response = client.get(f"{place}/{path}")
        assert response.status_code == 404
        assert "の中に見つかりません" in response.json()["detail"]

    # 渡したファイルが 1 つの録音なら, そのファイルだけを聞ける
    write_wave(new / "one.wav", make_noise(2 * LENGTH, 3))
    result = client.post(f"/api/bundles/{bundle['id']}/predict",
                         json={"source": str(new / "one.wav")}).json()
    whole = client.get(f"/api/results/{result['id']}/runs/0/input")
    assert whole.content == (new / "one.wav").read_bytes()


def test_one_channel_is_taken(tmp_path: Path) -> None:
    """
    別々の音を並べた wav から, 1 つのチャンネルだけを同じ長さで取り出す
    """
    values = np.arange(-300, 300, dtype="<i2").reshape(-1, 3)
    with wave.open(str(tmp_path / "all.wav"), "wb") as stream:
        stream.setnchannels(3)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(values.tobytes())
    for channel in range(3):
        pick_channel(tmp_path / "all.wav", channel, tmp_path / "one.wav")
        one = read_wave((tmp_path / "one.wav").read_bytes())
        assert np.array_equal(one, values[:, [channel]])


@pytest.mark.parametrize("given, wanted", [
    ("mix/00.wav#t=1.5,3.5", "mix/00.wav の 1.5 秒から 3.5 秒"),
    ("mix/00.wav", "mix/00.wav"),
    ("", ""),
])
def test_part_is_told_in_seconds(given: str, wanted: str) -> None:
    """
    区間の場所は, 秒で読める形にする
    """
    assert part_label(given) == wanted
