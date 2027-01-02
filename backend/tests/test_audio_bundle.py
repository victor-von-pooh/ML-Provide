"""
音声の推論パッケージ (出力の形 audio) を登録して推論し, 結論を件と出力の秒の
合計で出し, 1 件ごとの入力と出力の音声を画面に配ることのテスト
"""
import shutil
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_eda.audio import AUDIO_EXTENSIONS
from ml_inference import make_bundle
from ml_quest import answer, example_problem, get_value
from ml_quest.problem import set_value

from ml_provide.app import create_app
from ml_provide.briefs import aligned_brief, output_brief, value_text
from ml_provide.sounds import AUDIO_TYPES, input_audio

# テストで使うトークン
TOKEN = "test-token"

# 音声のサンプリング周波数, 秒, 1 件のサンプル数
RATE = 8000
SECONDS = 0.25
LENGTH = int(RATE * SECONDS)

# 段が 1 つの問題の設定の役割の鍵
PART = "ml.parts.0"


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


def write_wave(path: Path, samples: np.ndarray) -> None:
    """
    1 チャンネルの 16 bit の PCM の音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    samples: np.ndarray
        (サンプル数,) の -1 から 1 の値

    Returns
    ----------
    None
    """
    # 16 bit の整数にして, 標準ライブラリの wave で書く
    path.parent.mkdir(parents=True, exist_ok=True)
    numbers = np.round(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(numbers.tobytes())


def tone(index: int) -> np.ndarray:
    """
    件ごとに高さの違う音を返す関数

    Parameters
    ----------
    index: int
        件の番号

    Returns
    ----------
    samples: np.ndarray
        (サンプル数,) の float64
    """
    # 200 Hz から 40 Hz ずつ上げる
    times = np.arange(LENGTH) / RATE
    samples = 0.5 * np.sin(2 * np.pi * (200 + 40 * index) * times)

    return samples


def write_pairs(root: Path, count: int, seed: int) -> None:
    """
    雑音の入った音声と雑音の無い音声の対と, 正解の表を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ (雑音の入った音声は noisy/, 正解は clean/)
    count: int
        対の数
    seed: int
        雑音の乱数の種

    Returns
    ----------
    None
    """
    # 正解の列の名前は使う人が決める (ここでは clean)
    rng = np.random.default_rng(seed)
    rows = ["file_name,clean"]
    for index in range(count):
        clean = tone(index)
        noisy = clean + 0.05 * (index + 1) * rng.standard_normal(LENGTH)
        write_wave(root / "clean" / f"{index:02d}.wav", clean)
        write_wave(root / "noisy" / f"{index:02d}.wav", noisy)
        rows.append(f"noisy/{index:02d}.wav,clean/{index:02d}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n")


def audio_bundle(root: Path) -> Path:
    """
    雑音の除去のデータセットから, 入力を半分の大きさにして返す音声の推論
    パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 正解の表が指す正解の音声を, 入力と同じ形にそろえたデータセット
    write_pairs(root / "pairs", 8, 0)
    recipe = {
        "target": "clean",
        "item_steps": [{"op": "resample", "rate": RATE},
                       {"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": SECONDS}],
        "target_steps": [{"op": "align_audio"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "pairs", loader="audio_folder"), recipe,
                   root / "dataset")

    # 幅 1 の畳み込みで入力を 0.5 倍する ((件数, 1, サンプル数) から同じ形)
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, LENGTH]}},
        "nodes": {
            "gain": {"unit": "nn.Conv1d",
                     "params": {"in_channels": 1, "out_channels": 1,
                                "kernel_size": 1},
                     "inputs": "x"},
        },
        "outputs": {"waveform": "gain"},
    }
    weights = root / "w.pt"
    torch.save({"nodes.gain.weight": torch.full((1, 1, 1), 0.5),
                "nodes.gain.bias": torch.zeros(1)}, weights)
    path = root / "bundle"
    make_bundle(path, spec, root / "dataset", weights, form="audio",
                target={"kind": "audio"})

    return path


def label_bundle(root: Path) -> Path:
    """
    音を高さで分ける推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 学習では 1 件の長さを SECONDS にそろえる
    for index in range(8):
        name = "low" if index < 4 else "high"
        write_wave(root / "sounds" / name / f"{index}.wav", tone(index))
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [{"op": "fix_length", "seconds": SECONDS}],
        "split": {"method": "stratified", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "sounds"), recipe, root / "dataset")
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, LENGTH]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": LENGTH, "out_features": 2},
                     "inputs": "flat"},
        },
        "outputs": {"logits": "head"},
    }
    weights = root / "w.pt"
    torch.save({"nodes.head.weight": torch.zeros(2, LENGTH),
                "nodes.head.bias": torch.tensor([0.0, 1.0])}, weights)
    make_bundle(root / "bundle", spec, root / "dataset", weights)

    return root / "bundle"


def write_fresh(root: Path) -> Path:
    """
    推論する新しい雑音の入った音声のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    fresh: Path
        正解の表のある 4 件のフォルダ (4 件目の入力は読めない)
    """
    fresh = root / "fresh"
    write_pairs(fresh, 4, 1)
    (fresh / "noisy" / "03.wav").write_bytes(b"RIFF....WAVEjunk")

    return fresh


def test_audio_counted_and_played(tmp_path: Path, client: TestClient) -> None:
    """
    音声の推論パッケージを登録して推論し, 結論を件と出力の秒の合計で出し,
    正解と比べた SI-SDR を参考の数にし, 1 件ごとの入力と出力の音声を配る
    ことを確かめる関数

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
    # 正解の音声を入力にそろえる手順を持つデータセットから作った推論
    # パッケージを登録する
    place = audio_bundle(tmp_path)
    response = client.post("/api/bundles", json={"path": str(place)})
    assert response.status_code == 201, response.text
    bundle = response.json()
    description = bundle["description"]
    assert description["format_version"] == 22
    assert description["output"]["form"] == "audio"
    assert description["column_output"] is False

    # 4 件を推論すると, 推論のときの結論 (件数と出力の秒の合計) のまま残る
    fresh = write_fresh(tmp_path)
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(fresh)})
    assert response.status_code == 201, response.text
    result = response.json()
    summary = result["summary"]
    assert {k: summary[k] for k in ("rows", "predicted", "skipped")} == {
        "rows": 4, "predicted": 3, "skipped": 1
    }
    assert summary["seconds"] == pytest.approx(3 * SECONDS)
    assert result["sentences"] == [
        "4 件のうち 3 件を推論 (1 件は推論できず)。",
        "出力の音声は合計 0.75 秒。",
    ]
    assert result["artifacts"]["format"] == "wav"
    assert result["artifacts"]["count"] == 3

    # 結論のカードは件と書き出した音声の数. 補足に出力の秒の合計と推論
    # しなかった件. 正解と比べた SI-SDR は参考の数 (学習に使っていない件)
    brief = result["brief"]
    assert brief["headline"] == "3 件を推論し、出力の音声を 3 件書き出した"
    assert brief["headline_note"] == (
        "出力の音声は合計 0.75 秒。推論しなかったのは 1 件。理由: 中身を読めま"
        "せん (03.wav に fmt か data の欄がありません)。"
    )
    value = ml_inference.truth_metric(
        place, ml_inference.predict(place, fresh), fresh
    )["value"]
    measured = (
        "渡したデータの、学習に使っていない 3 件で測った SI-SDR は "
        f"{value_text(value)} です。予測できなかった 1 件は外しました。"
    )
    assert brief["verdict"] == "unknown"
    assert brief["points"] == [measured]
    assert brief["measures"] == [{"text": measured, "role": "other"}]
    assert brief["next"] == (
        "1 件ずつ入力と出力の音声を聞き比べて、思った音になっているかを確認"
        "してください。"
    )

    # 一覧と読み直しでも同じ結論
    listed = client.get("/api/results").json()
    assert listed[0]["summary"]["seconds"] == pytest.approx(3 * SECONDS)
    again = client.get(f"/api/results/{result['id']}").json()
    assert again["brief"]["headline"] == brief["headline"]

    # 1 件の出力は wav の頭から読んだ形と秒, 入力の音声の場所 (配列として
    # 開かない)
    rows = client.get(f"/api/results/{result['id']}/rows").json()
    assert [row["status"] for row in rows["rows"]] == [
        "ok", "ok", "ok", "skipped"
    ]
    preview = client.get(f"/api/results/{result['id']}/artifacts/1").json()
    assert preview["view"] == "audio" and preview["form"] == "audio"
    assert preview["shape"] == [1, LENGTH]
    assert (preview["rate"], preview["seconds"]) == (RATE, SECONDS)
    assert preview["input"] == "noisy/01.wav"
    assert preview["input_note"] is None

    # 出力の音声は audio/wav で, 入力の音声は元のファイルのまま配る
    output = client.get(f"/api/results/{result['id']}/artifacts/1/file")
    assert output.status_code == 200
    assert output.headers["content-type"] == "audio/wav"
    assert output.content[:4] == b"RIFF"
    assert ".wav" in output.headers["content-disposition"]
    played = client.get(f"/api/results/{result['id']}/inputs/1/file")
    assert played.status_code == 200
    assert played.headers["content-type"] == "audio/wav"
    assert played.content == (fresh / "noisy" / "01.wav").read_bytes()

    # 推論しなかった行は出力の音声が無い. 入力の音声を動かすと, 理由を
    # 言って配らない
    missing = client.get(f"/api/results/{result['id']}/artifacts/3/file")
    assert missing.status_code == 404
    assert missing.json()["detail"] == (
        "この行は推論していないので音声がありません。"
    )
    (fresh / "noisy" / "01.wav").rename(fresh / "moved.wav")
    preview = client.get(f"/api/results/{result['id']}/artifacts/1").json()
    assert preview["input"] is None
    assert preview["input_note"].startswith(
        "入力の音声 noisy/01.wav が、推論したデータの場所"
    )
    assert client.get(
        f"/api/results/{result['id']}/inputs/1/file"
    ).status_code == 404
    assert client.get(
        f"/api/results/{result['id']}/inputs/9/file"
    ).status_code == 404

    # 結論の決め方は列の出力だけ
    response = client.post(f"/api/results/{result['id']}/conclude",
                           json={"rules": {}})
    assert response.status_code == 400


def test_audio_input_outside(tmp_path: Path, client: TestClient) -> None:
    """
    入力の音声は推論したデータの場所の中だけを配り, 配列の出力の結果からは
    配らないことを確かめる関数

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
        "/api/bundles", json={"path": str(audio_bundle(tmp_path))}
    ).json()

    # 1 つのファイルを推論した結果は, そのファイルだけを配る
    single = tmp_path / "single.wav"
    write_wave(single, tone(2))
    result = client.post(f"/api/bundles/{bundle['id']}/predict",
                         json={"source": str(single)}).json()
    preview = client.get(f"/api/results/{result['id']}/artifacts/0").json()
    assert preview["input"] == "single.wav"
    played = client.get(f"/api/results/{result['id']}/inputs/0/file")
    assert played.content == single.read_bytes()

    # フォルダを推論した結果の表の場所が, フォルダの外 (.., 絶対パス, 外を
    # 指すリンク) か音声でないファイルを指すときは配らない
    fresh = tmp_path / "pairs"
    folder = client.post(f"/api/bundles/{bundle['id']}/predict",
                         json={"source": str(fresh)}).json()
    outside = tmp_path / "outside.wav"
    write_wave(outside, tone(3))
    (fresh / "noisy" / "link.wav").symlink_to(outside)
    table = next(
        (tmp_path / "home").rglob(f"{folder['id']}/predictions.csv")
    )
    text = table.read_text("utf-8")
    for given in ("../outside.wav", "../../outside.wav", str(outside),
                  "noisy/link.wav", "metadata.csv"):
        table.write_text(text.replace("noisy/00.wav", given, 1), "utf-8")
        preview = client.get(
            f"/api/results/{folder['id']}/artifacts/0"
        ).json()
        assert preview["input"] is None, given
        assert preview["input_note"].startswith(f"入力の音声 {given} が")
        assert client.get(
            f"/api/results/{folder['id']}/inputs/0/file"
        ).status_code == 404, given
    table.write_text(text, "utf-8")
    assert client.get(
        f"/api/results/{folder['id']}/inputs/0/file"
    ).status_code == 200

    # データセットの分割を推論した結果は, 元の入力の音声を聞けないと言う
    meta = {"source_path": None, "split": {"dataset": "d", "name": "test"}}
    assert input_audio(meta, pd.DataFrame({"path": ["a.wav"]}), 0) == (
        None,
        "データセットの分割を推論した結果なので、元の入力の音声はここでは"
        "聞けません。",
    )

    # 配列の出力の結果 (領域) には入力の音声が無い
    added = client.post("/api/samples").json()
    mask = next(b for b in added if "図形の領域" in b["name"])
    source = Path(mask["path"]).parent
    images = next(p for p in source.rglob("*") if p.is_dir() and any(
        f.suffix == ".png" for f in p.iterdir()
    ))
    shown = client.post(f"/api/bundles/{mask['id']}/predict",
                        json={"source": str(images)}).json()
    response = client.get(f"/api/results/{shown['id']}/inputs/0/file")
    assert response.status_code == 404
    assert response.json()["detail"] == "この結果には入力の音声がありません。"


@pytest.mark.parametrize("extension", AUDIO_EXTENSIONS)
def test_every_readable_sound_is_played(
    extension: str, tmp_path: Path
) -> None:
    """
    ML-EDA が読める音声は, どの拡張子でも入力の音声として画面で聞ける
    """
    path = tmp_path / f"a{extension}"
    path.write_bytes(b"")
    frame = pd.DataFrame({"path": [path.name]})
    assert input_audio({"source_path": str(tmp_path)}, frame, 0) == (
        path.resolve(), None
    )
    assert AUDIO_TYPES[extension].startswith("audio/")


@pytest.mark.parametrize("make", [audio_bundle, label_bundle])
def test_part_of_a_long_sound_is_told(
    make: Callable[[Path], Path], tmp_path: Path, client: TestClient
) -> None:
    """
    学習でそろえた長さより長い録音を渡した結果が, 録音の一部だけから答えたことを
    結論の補足の先頭で言い, 結論を出し直しても消えず, 同じ長さの音では言わないこと
    を確かめる関数

    Parameters
    ----------
    make: Callable[[Path], Path]
        推論パッケージを作る関数 (音を出すモデルと, 音を分けるモデル)
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    bundle = client.post(
        "/api/bundles", json={"path": str(make(tmp_path))}
    ).json()
    write_wave(tmp_path / "same" / "a.wav", tone(0))
    write_wave(tmp_path / "long" / "a.wav", tone(0))
    write_wave(tmp_path / "long" / "b.wav", np.tile(tone(1), 40))
    same, long = [
        client.post(f"/api/bundles/{bundle['id']}/predict",
                    json={"source": str(tmp_path / name)}).json()
        for name in ("same", "long")
    ]
    told = (
        "1 件の音は学習でそろえた長さの 0.25 秒より長いので、先頭の 0.25 秒だけ"
        "から答えを出しています。"
    )
    assert same["given_note"] is None
    assert told not in (same["brief"]["headline_note"] or "")
    assert long["given_note"].startswith(told)
    assert long["brief"]["headline_note"].startswith(long["given_note"])

    # 結論を出し直しても残る (決め方は列の出力だけ)
    if long["column_output"]:
        again = client.post(f"/api/results/{long['id']}/conclude",
                            json={"rules": {}}).json()
        assert again["given_note"] == long["given_note"]
        assert again["brief"] == long["brief"]

    # 項目の無い前の結果も, 今までと同じに開ける
    path = tmp_path / "home/results" / long["id"] / "result.yaml"
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    del meta["heard_sentences"]
    path.write_text(yaml.safe_dump(meta, allow_unicode=True),
                    encoding="utf-8")
    response = client.get(f"/api/results/{long['id']}")
    assert response.status_code == 200, response.text
    assert response.json()["given_note"] is None
    assert response.json()["brief"]["headline"] == long["brief"]["headline"]


def audio_meta(predicted: int, skipped: int = 0) -> dict[str, Any]:
    """
    音声の結果の result.yaml の中身を作る関数

    Parameters
    ----------
    predicted: int
        推論した件の数
    skipped: int
        推論しなかった件の数

    Returns
    ----------
    meta: dict[str, Any]
        要約を作るのに使う中身
    """
    meta = {
        "column_output": False, "output_form": "audio",
        "summary": {"rows": predicted + skipped, "predicted": predicted,
                    "skipped": skipped, "seconds": 1.5 * predicted},
        "artifacts": {"format": "wav", "count": predicted},
    }

    return meta


def test_audio_brief_edges() -> None:
    """
    1 件も推論しなかった音声の結果, 秒の合計の無い結果, 書き出した数の
    記録の無い結果, 学習に使った件を見分けられない結果の要約を確かめる関数

    Returns
    ----------
    None
    """
    # 1 件も推論しなかった結果は, 件数を見出しに入れない
    brief = output_brief(audio_meta(0, skipped=2))
    assert brief is not None
    assert brief["headline"] == "1 件も推論できなかった"
    assert brief["headline_note"] == "推論しなかったのは 2 件。"

    # 秒の合計と書き出した数の記録が無ければ, 推論した件の数で言い, 補足は
    # 出さない
    meta = audio_meta(1200)
    del meta["summary"]["seconds"]
    del meta["artifacts"]
    brief = output_brief(meta)
    assert brief is not None
    assert brief["headline"] == (
        "1,200 件を推論し、出力の音声を 1,200 件書き出した"
    )
    assert brief["headline_note"] is None

    # 学習に使った件を見分けられないとき, SI-SDR は高く出ると言う (大きい
    # ほど良い指標なので)
    meta = {**audio_meta(4), "truth_metric": {
        "metric": "si_sdr", "rows": 4, "skipped": 0, "missing": 0,
        "learned": None, "value": 12.5, "reason": None,
    }}
    brief = output_brief(meta)
    assert brief is not None
    assert brief["points"] == [
        "渡したデータの 4 件で測った SI-SDR は 12.5 です。この推論パッケージ"
        "は学習に使った件を見分けられないので、学習に使った件が混ざっている"
        "と SI-SDR は高く出ます。"
    ]


def test_audio_verdict_color() -> None:
    """
    元の実験の判定がある音声の結果は, 結論をその色にし, 正解と比べた SI-SDR
    は参考の数として後ろに並べ, 緑では入力と出力を聞き比べることを次に
    勧めることを確かめる関数

    Returns
    ----------
    None
    """
    measured = (
        "渡したデータの、学習に使っていない 4 件で測った SI-SDR は 12.5 "
        "です。"
    )
    meta = {**audio_meta(4), "truth_metric": {
        "metric": "si_sdr", "rows": 4, "skipped": 0, "missing": 0,
        "learned": 0, "value": 12.5, "reason": None,
    }}
    text = (
        "テスト用の 8 件で、SI-SDR は 12.0 でした。入力をそのまま返すモデルは "
        "5.0 です。"
    )
    for level, follow in (
        ("good", "1 件ずつ入力と出力の音声を聞き比べて"),
        ("unclear", "学習に使うデータを増やすか"),
        ("bad", "正解の付け方とモデルの定義を見直して"),
    ):
        verdict = {"level": level, "title": "比べる相手", "text": text,
                   "split": "test", "rows": 8}
        found = aligned_brief(output_brief(meta), verdict, meta)
        assert found is not None
        assert (found["level"], found["basis"]) == (level, "experiment")
        assert found["points"] == [
            f"学習のときの評価 (学習に使っていない件): {text}",
            f"{measured}結論の判定は学習のときの評価で出しています。",
        ]
        assert found["next"].startswith(follow)
        assert found["headline"] == "4 件を推論し、出力の音声を 4 件書き出した"


def audio_problem() -> dict[str, Any]:
    """
    見本の課題を, 音声のフォルダから正解の種類と出力の形が音声の問題に
    した問題の設定を作る関数

    Returns
    ----------
    problem: dict[str, Any]
        後ろの段階に渡せる問題の設定 (目的の列は clean)
    """
    problem = example_problem("総菜を作る量")
    columns = [*get_value(problem, "information.columns"), "clean"]
    for key, value in (("information.columns", columns),
                       (f"{PART}.target.kind", "audio"),
                       (f"{PART}.output", "audio"),
                       (f"{PART}.evaluation.metric", "si_sdr")):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "audio_folder")
    problem = answer(problem, f"{PART}.target.column", "clean")

    return problem


def test_link_audio_problem(client: TestClient, tmp_path: Path) -> None:
    """
    音声の推論パッケージが, 出力の形が音声の問題につながり, 出力の形ごとの
    結論を作ることを文で出すことを確かめる関数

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
    # 推論パッケージの上の問題の設定は, 出力の形が同じなら候補になる
    project = tmp_path / "project"
    ml_quest.save_problem(audio_problem(), project)
    copy = project / "experiments" / "run" / "bundle"
    shutil.copytree(audio_bundle(tmp_path / "work"), copy)
    bundle = client.post("/api/bundles", json={"path": str(copy)}).json()
    url = f"/api/bundles/{bundle['id']}/problem"
    assert client.get(url).json()["hint"] == str(project / "problem.yaml")

    # つなぐと, 意思決定は付けず, 出力の形ごとの結論を作ることを言う.
    # 出力の形と目的の列が同じなので食い違いは無い
    state = client.put(url, json={"path": str(project)})
    assert state.status_code == 200, state.text
    linked = state.json()["linked"]
    assert linked["handled"] is False and linked["decision"] is None
    assert linked["output"] == "音声"
    assert linked["text"] == (
        "この問題の出力は音声です。意思決定は付けず、結論は出力の形ごとの"
        "決め方で出します。"
    )
    assert linked["issues"] == []
