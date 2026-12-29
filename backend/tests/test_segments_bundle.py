"""
時間の区間の推論パッケージ (出力の形 segments) を登録して推論し, 結論を区間の
行でなく件で数えることのテスト
"""
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle

from ml_provide.app import create_app
from ml_provide.briefs import output_brief

# テストで使うトークン
TOKEN = "test-token"

# 音声の標本化の周波数, 秒, 1 刻みの標本の数 (1 刻みは 0.01 秒)
RATE = 8000
SECONDS = 0.4
HOP = 80
STEPS = int(RATE * SECONDS) // HOP


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きのクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def write_level(path: Path, levels: list[float]) -> None:
    """
    1 刻みごとに決めた一定の振幅を並べた, 1 チャンネルの音声を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    levels: list[float]
        刻みごとの振幅 (0 から 1)

    Returns
    ----------
    None
    """
    # 16 bit の整数にして, 標準ライブラリの wave で書く
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.repeat(np.asarray(levels, dtype=float), HOP)
    numbers = np.round(samples * 32768).clip(-32768, 32767)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(numbers.astype("<i2").tobytes())


def segments_bundle(root: Path) -> Path:
    """
    区間の表を読んで区間の正解の手順で書き出したデータセットから, 時間の
    区間の推論パッケージを作る関数

    モデルは刻みごとの振幅の平均 m から, クラス loud に 40 m − 10, quiet に
    10 − 40 m の logits を出す. 境目は 0.9 なので, 振幅 0.25 の刻みはどちらの
    クラスの区間にもならない

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 前半が大きい音の音声と, その区間の表
    sounds = root / "sounds"
    lines = ["file_name,start,end,label"]
    for index in range(6):
        write_level(sounds / f"s{index}.wav",
                    [0.5] * 20 + [0.0] * (STEPS - 20))
        lines += [f"s{index}.wav,0.0,0.2,loud", f"s{index}.wav,0.2,0.4,quiet"]
    (sounds / "segments.csv").write_text("\n".join(lines) + "\n", "utf-8")
    recipe = {
        "format_version": 1, "target": "segments", "task": "none",
        "item_steps": [{"op": "resample", "rate": RATE},
                       {"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": SECONDS}],
        "target_steps": [{"op": "segment_frames", "step": 0.01}],
        "split": {"method": "random", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(sounds), recipe, root / "dataset")

    # 1 刻みの標本を 1 回で畳み込み, (件数, 刻み, クラス) に入れ替える
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, int(RATE * SECONDS)]}},
        "nodes": {
            "conv": {"unit": "nn.Conv1d",
                     "params": {"in_channels": 1, "out_channels": 2,
                                "kernel_size": HOP, "stride": HOP},
                     "inputs": "x"},
            "swap": {"unit": "op.Transpose",
                     "params": {"dim0": 1, "dim1": 2}, "inputs": "conv"},
        },
        "outputs": {"logits": "swap"},
    }
    weights = root / "w.pt"
    torch.save({
        "nodes.conv.weight": torch.stack([
            torch.full((1, HOP), 40.0 / HOP), torch.full((1, HOP), -40.0 / HOP)
        ]),
        "nodes.conv.bias": torch.tensor([-10.0, 10.0]),
    }, weights)
    path = root / "bundle"
    make_bundle(
        path, spec, root / "dataset", weights, form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01,
                        "threshold": 0.9},
    )

    return path


def write_fresh(root: Path) -> Path:
    """
    推論する新しい音声のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    fresh: Path
        前半が大きい音の件 (区間 2 つ), 全て無音の件 (区間 1 つ), 読めない件,
        区間の無い件の 4 件のフォルダ
    """
    fresh = root / "fresh"
    write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_level(fresh / "b.wav", [0.0] * STEPS)
    (fresh / "c.wav").write_bytes(b"RIFF....WAVEjunk")
    write_level(fresh / "d.wav", [0.25] * STEPS)

    return fresh


def test_segments_counted_by_items(
    tmp_path: Path, client: TestClient
) -> None:
    """
    時間の区間の推論パッケージを登録して推論し, 結論が区間の行でなく件で
    数え, 区間の数, クラスごとの秒の合計, 区間の無い件の数を残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 区間の正解の手順を持つデータセットから作った推論パッケージを登録する
    response = client.post(
        "/api/bundles", json={"path": str(segments_bundle(tmp_path))}
    )
    assert response.status_code == 201, response.text
    bundle = response.json()
    description = bundle["description"]
    assert description["format_version"] == 21
    assert description["output"]["form"] == "segments"
    assert description["column_output"] is False

    # 4 件 (区間の行は 5 行) を推論すると, 件で数えた結論のまま残る
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(write_fresh(tmp_path))})
    assert response.status_code == 201, response.text
    result = response.json()
    summary = result["summary"]
    assert {k: summary[k] for k in ("rows", "predicted", "skipped")} == {
        "rows": 4, "predicted": 3, "skipped": 1
    }
    assert (summary["segments"], summary["empty"]) == (3, 1)
    assert summary["seconds"] == pytest.approx({"loud": 0.15, "quiet": 0.65})
    assert result["sentences"][0] == "4 件のうち 3 件を推論 (1 件は推論できず)。"
    assert result["segments"] == {
        "classes": ["loud", "quiet"], "step": 0.01, "threshold": 0.9,
        "min_seconds": 0.1, "seconds": SECONDS,
    }

    # 結論のカードは件と区間の数. 補足に, 学習の音と大きさの違う件 (全て無音の
    # 件) があること, クラスごとの秒, 区間の無い件, 音声の先頭から見た秒 (データ
    # セットのレシピのそろえた秒)
    brief = result["brief"]
    assert brief["headline"] == "3 件を推論し、区間を 3 個見つけた"
    note = brief["headline_note"]
    assert note.startswith(
        "渡した 音声 のうち 1 件は、学習で見た値の範囲の外です。"
    )
    assert note.endswith(
        "クラスごとの秒の合計は loud 0.15 秒、quiet 0.65 秒。"
        "区間が 1 つも無かったのは 1 件。推論しなかったのは 1 件。"
        "理由: 中身を読めません (c.wav に fmt か data の欄がありません)。"
        "音声は先頭から 0.4 秒までしか見ていないので、それより後ろの区間は"
        "出ない。"
    )

    # 表は 1 行が 1 つの区間. 区間の無い件と読めない件も 1 行で残る
    rows = client.get(f"/api/results/{result['id']}/rows").json()
    assert rows["total"] == 5
    found = [
        (Path(row["path"]).name, row["item"], row["label"], row["status"])
        for row in rows["rows"]
    ]
    assert found == [
        ("a.wav", 0, "loud", "ok"), ("a.wav", 0, "quiet", "ok"),
        ("b.wav", 1, "quiet", "ok"), ("c.wav", 2, None, "skipped"),
        ("d.wav", 3, None, "ok"),
    ]

    # 一覧と読み直しでも件で数える
    listed = client.get("/api/results").json()
    assert listed[0]["summary"]["rows"] == 4
    again = client.get(f"/api/results/{result['id']}").json()
    assert (again["summary"]["segments"], again["summary"]["empty"]) == (3, 1)

    # 結論の決め方は列の出力だけ
    response = client.post(f"/api/results/{result['id']}/conclude",
                           json={"rules": {}})
    assert response.status_code == 400


def segments_meta(
    predicted: int, found: Any, empty: int = 0, skipped: int = 0,
    seconds: Optional[float] = None
) -> dict[str, Any]:
    """
    時間の区間の結果の result.yaml の中身を作る関数

    Parameters
    ----------
    predicted: int
        推論した件の数
    found: Any
        区間の数 (無い前の結果は None)
    empty: int
        区間の無い件の数
    skipped: int
        推論しなかった件の数
    seconds: Optional[float]
        音声をそろえた秒 (無い結果は None)

    Returns
    ----------
    meta: dict[str, Any]
        要約を作るのに使う中身
    """
    summary: dict[str, Any] = {
        "rows": predicted + skipped, "predicted": predicted,
        "skipped": skipped,
    }
    if found is not None:
        summary.update(segments=found, empty=empty,
                       seconds={"a": 0.0, "b": 0.0})
    meta = {
        "column_output": False, "output_form": "segments",
        "summary": summary, "segments": {"seconds": seconds},
    }

    return meta


def test_segments_truth_metric(
    tmp_path: Path, client: TestClient
) -> None:
    """
    区間の表を持つ音声のフォルダを推論すると, 学習に使っていない件を正解と
    比べた区間の誤り率を参考の数として結論に出し, 比べられないときは理由
    を出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    bundle = client.post(
        "/api/bundles", json={"path": str(segments_bundle(tmp_path))}
    ).json()

    # 大きい音が 0.1 秒と 0.3 秒の 2 件 (正解は 0.2 秒まで) と, 学習に使った
    # 件と同じ中身の 1 件. 2 件とも 0.4 秒のうち 0.2 秒がずれる
    checked = tmp_path / "checked"
    lines = ["file_name,start,end,label"]
    for index, loud in enumerate((10, 30)):
        write_level(checked / f"n{index}.wav",
                    [0.5] * loud + [0.0] * (STEPS - loud))
        lines += [f"n{index}.wav,0.0,0.2,loud", f"n{index}.wav,0.2,0.4,quiet"]
    write_level(checked / "n2.wav", [0.5] * 20 + [0.0] * (STEPS - 20))
    (checked / "segments.csv").write_text("\n".join(lines) + "\n", "utf-8")
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(checked)})
    assert response.status_code == 201, response.text
    brief = response.json()["brief"]
    measured = (
        "渡したデータの、学習に使っていない 2 件で測った区間の誤り率は 0.5 "
        "です。学習に使った 1 件は外しました。"
    )
    assert brief["verdict"] == "unknown"
    assert brief["points"] == [measured]
    assert brief["measures"] == [{"text": measured, "role": "other"}]

    # 区間の表の無いフォルダは, 比べなかった理由を出す
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(write_fresh(tmp_path))})
    assert response.status_code == 201, response.text
    brief = response.json()["brief"]
    reason = (
        "渡したデータに区間の表 segments.csv が無いので、正解と比べて"
        "いません。"
    )
    assert (brief["reason"], brief["points"]) == (reason, [reason])


def test_segments_brief_edges() -> None:
    """
    区間が 1 つも無い結果, 1 件も推論しなかった結果, 区間の数の無い前の
    結果, 区間の無い件の数の無い結果の要約を確かめる関数

    Returns
    ----------
    None
    """
    # 区間が 1 つも無ければ, そう言う (クラスごとの秒は全て 0 なので出さない)
    brief = output_brief(segments_meta(3, 0, empty=3))
    assert brief is not None
    assert brief["headline"] == "3 件を推論したが、区間は 1 つも見つからなかった"
    assert brief["headline_note"] is None

    # 区間が無くても, 音声の先頭から見た秒は補足に書く (長い音声の後ろに
    # 区間があっても出ないことを伝えるため)
    brief = output_brief(segments_meta(3, 0, empty=3, skipped=1, seconds=10.0))
    assert brief is not None
    assert brief["headline_note"] == (
        "推論しなかったのは 1 件。音声は先頭から 10 秒までしか見ていないので、"
        "それより後ろの区間は出ない。"
    )

    # 1 件も推論しなかった結果と, 区間の数の無い前の結果は件数だけ
    for meta, headline in (
        (segments_meta(0, 0, skipped=2), "1 件も推論できなかった"),
        (segments_meta(2, None), "2 件を推論した"),
    ):
        brief = output_brief(meta)
        assert brief is not None
        assert brief["headline"] == headline
    assert output_brief(segments_meta(0, 0, skipped=2))["headline_note"] == (
        "推論しなかったのは 2 件。"
    )

    # 区間の無い件の数を持たない結果は, その数を補足に書かない
    meta = segments_meta(2, 1)
    del meta["summary"]["empty"]
    brief = output_brief(meta)
    assert brief is not None
    assert brief["headline"] == "2 件を推論し、区間を 1 個見つけた"
    assert "区間が 1 つも無かった" not in str(brief["headline_note"])
