"""
音の結果で, 求めた音をチャンネルごとに聞けるように配り, 波形の図にすることのテ
スト
"""
import io
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_inference.audio import write_wav
from test_audio_bundle import (
    LENGTH,
    RATE,
    audio_bundle,
    client,
    tone,
    write_pairs,
)

from ml_provide.sounds import (
    channel_names,
    one_channel,
    sound_gain,
    wave_preview,
)

__all__ = ["client"]


def infer(client: TestClient, root: Path) -> tuple[str, Path]:
    """
    音の推論パッケージで 4 件を推論する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        作業のディレクトリ

    Returns
    ----------
    made: tuple[str, Path]
        結果の id と, 結果のディレクトリ
    """
    added = client.post(
        "/api/bundles", json={"path": str(audio_bundle(root))}
    ).json()
    write_pairs(root / "fresh", 4, 1)
    done = client.post(
        f"/api/bundles/{added['id']}/predict",
        json={"source": str(root / "fresh")}
    )
    assert done.status_code == 201, done.text
    name = str(done.json()["id"])
    table = next((root / "home").rglob(f"{name}/predictions.csv"))
    made = (name, table.parent)

    return made


def split_sound(place: Path, tracks: Optional[int]) -> np.ndarray:
    """
    2 件目の求めた音を, 高さの違う 2 チャンネルの音に替える関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    tracks: Optional[int]
        チャンネルが別々の音なら, 音の数 (左右の音なら None)

    Returns
    ----------
    waves: np.ndarray
        書いた音 (2, サンプル数)
    """
    waves = np.stack([tone(0), 0.5 * tone(5)])
    write_wav(sorted(place.rglob("*.wav"))[1], waves, RATE)
    file = place / "result.yaml"
    meta = yaml.safe_load(file.read_text("utf-8"))
    if tracks is not None:
        meta["artifacts"]["tracks"] = tracks
    file.write_text(yaml.safe_dump(meta, allow_unicode=True), "utf-8")

    return waves


def heard(content: bytes) -> np.ndarray:
    """
    届いた wav を波形にする関数

    Parameters
    ----------
    content: bytes
        wav の中身

    Returns
    ----------
    waves: np.ndarray
        (チャンネル数, サンプル数) の値
    """
    with wave.open(io.BytesIO(content), "rb") as stream:
        assert stream.getframerate() == RATE
        numbers = np.frombuffer(
            stream.readframes(stream.getnframes()), dtype="<i2"
        ).reshape(-1, stream.getnchannels())
    waves = numbers.T / 32767

    return waves


@pytest.mark.parametrize(("tracks", "names"), [
    (None, ["左", "右"]), (2, ["1 つ目", "2 つ目"])
])
def test_channels_are_heard_alone(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    tracks: Optional[int], names: list[str]
) -> None:
    """
    2 チャンネルの音を 1 つずつ聞け, 左右の音か別々の音かが分かり, 途中で作
    ったファイルが残らないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        設定を一時的に替える pytest の部品
    tracks: Optional[int]
        チャンネルが別々の音なら, 音の数
    names: list[str]
        1 つずつ聞くときの呼び方

    Returns
    ----------
    None
    """
    name, place = infer(client, tmp_path)
    waves = split_sound(place, tracks)
    preview = client.get(f"/api/results/{name}/artifacts/1").json()
    assert preview["shape"] == [2, LENGTH]
    assert (preview["parts"], preview["apart"]) == (names, tracks is not None)

    # 一時的なファイルを書く場所
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    where = f"/api/results/{name}/artifacts/1/file"
    for channel, expected in enumerate(waves):
        sent = client.get(where, params={"channel": channel})
        assert sent.status_code == 200, sent.text
        assert sent.headers["content-type"] == "audio/wav"
        assert f"-{channel + 1}.wav" in sent.headers["content-disposition"]
        got = heard(sent.content)
        assert got.shape == (1, LENGTH)
        np.testing.assert_allclose(got[0], expected, atol=1e-4)

    # ブラウザが音の途中から読むとき
    part = client.get(where, params={"channel": 1},
                      headers={"range": "bytes=0-99"})
    assert (part.status_code, len(part.content)) == (206, 100)
    assert list(scratch.iterdir()) == []

    # 番号を渡さなければ, 2 つのチャンネルが入ったまま
    np.testing.assert_allclose(heard(client.get(where).content), waves,
                               atol=1e-4)
    missing = client.get(where, params={"channel": 2})
    assert missing.status_code == 400
    assert missing.json()["detail"] == (
        "音声を取り出せません: チャンネル 2 がありません。"
    )


def test_sounds_are_drawn(client: TestClient, tmp_path: Path) -> None:
    """
    入力の音と求めた音を波形の図にし, チャンネルを選べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    name, place = infer(client, tmp_path)
    waves = split_sound(place, 2)
    where = f"/api/results/{name}/arrays"

    made = panel_of(client, f"{where}/0", side="output")
    assert made["reduced"]
    told = client.get(f"{where}/0", params={"side": "output"}).json()["note"]
    assert told.startswith("長い音の波形は、短い区間ごとの")
    assert made["channels"] == ["0"]
    given = panel_of(client, f"{where}/0", side="input")
    assert np.abs(given["values"]).max() == pytest.approx(
        2 * np.abs(made["values"]).max(), rel=1e-3
    )

    # 別々の音は, 選んだ方の大きさの波になる
    for channel, expected in enumerate(waves):
        panel = panel_of(client, f"{where}/1", side="output", channel=channel)
        assert panel["channels"] == ["1 つ目", "2 つ目"]
        assert np.abs(panel["values"]).max() == pytest.approx(
            np.abs(expected).max(), abs=1e-3
        )
    missing = client.get(f"{where}/1", params={"side": "output", "channel": 2})
    assert missing.status_code == 400


def panel_of(client: TestClient, where: str, **query: Any) -> dict[str, Any]:
    """
    入力か求めた音の図の値を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    where: str
        1 件の図の場所
    query: Any
        入力か出力か (side) と, チャンネルの番号 (channel)

    Returns
    ----------
    panel: dict[str, Any]
        図の値
    """
    sent = client.get(where, params=query)
    assert sent.status_code == 200, sent.text
    name = "input" if query["side"] == "input" else "prediction"
    panel = dict(sent.json()["panels"][name])

    return panel


def test_gain_is_told() -> None:
    """
    式で求めた音を小さくした件だけ, 倍率を返すことを確かめる関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"gain": [0.25, 1.0, np.nan]})
    found = [sound_gain({"formula": {"name": "音"}}, frame, row)
             for row in range(3)]
    assert found == [0.25, None, None]

    # 式でない結果の同じ名前の列は, 使う人のデータの列
    assert sound_gain({}, frame, 0) is None
    assert sound_gain({"formula": {"name": "音"}}, frame[[]], 0) is None


def test_channel_names() -> None:
    """
    チャンネルの呼び方が, 左右の音, 別々の音, 3 つ以上のチャンネルで変わるこ
    とを確かめる関数

    Returns
    ----------
    None
    """
    assert channel_names(1, None) == []
    assert channel_names(2, None) == ["左", "右"]
    assert channel_names(2, 2) == ["1 つ目", "2 つ目"]
    assert channel_names(3, None) == ["1 つ目", "2 つ目", "3 つ目"]


def test_unreadable_wav(tmp_path: Path) -> None:
    """
    wav として読めない音と, 16 bit でない音は, 理由を伝えて止めることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF....WAVEjunk")
    with pytest.raises(ValueError):
        one_channel(broken, 0)
    coarse = tmp_path / "coarse.wav"
    with wave.open(str(coarse), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(1)
        stream.setframerate(RATE)
        stream.writeframes(bytes(10))
    assert wave_preview(coarse)["parts"] == []
    with pytest.raises(ValueError, match="8 bit"):
        one_channel(coarse, 0)
