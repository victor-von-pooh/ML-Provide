"""
知りたい情報がモデルのどの層に残っているかを, 裏で測る API のテスト
"""

import json
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference import layers
from ml_inference.audio import write_wav
from test_api import client  # noqa: F401
from test_bundle_v3 import register
from test_group_bundle import group_files  # noqa: F401
from test_measure_period import moving_of
from test_measurements import ALL, evaluation_of

from ml_provide import layer_measures as views
from ml_provide import layer_measures_api as jobs
from ml_provide.api import PREDICT_LOCK
from ml_provide.measure import (
    CHANGED,
    ID_PATTERN,
    MISSING_COLUMNS,
    REBUILT,
)
from ml_provide.reasons import UNREADABLE_FILE
from ml_provide.store import Store

# 待つ秒の上限
PATIENCE = 60.0

# 順番を待たせるために, 並びの先頭に置く測定の番号
AHEAD = "ahead"


@pytest.fixture(autouse=True)
def forget_jobs() -> Iterator[None]:
    """
    落ちたテストの測定が残って, 次のテストを待たせないようにする関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    yield
    with jobs.TURNS:
        for job in jobs.QUEUE:
            job.asked = True
        jobs.TURNS.notify_all()
        jobs.QUEUE[:] = [job for job in jobs.QUEUE if job.key != AHEAD]
        jobs.TURNS.wait_for(lambda: not jobs.QUEUE, PATIENCE)
        jobs.JOBS.clear()


def rows(count: int, seed: int) -> pd.DataFrame:
    """
    3 つの数の列と, 2 列目から決まる答えを持つ表を作る関数

    Parameters
    ----------
    count: int
        行の数
    seed: int
        乱数の種

    Returns
    ----------
    frame: pd.DataFrame
        a, b, c (入力), y (モデルが学習した答え. a と同じ), tone (b の符号),
        level (b の 3 倍)
    """
    values = np.random.default_rng(seed).normal(size=(count, 3))
    frame = pd.DataFrame(values, columns=["a", "b", "c"]).round(4)
    frame["y"] = frame["a"]
    frame["tone"] = np.where(frame["b"] > 0, "high", "low")
    frame["level"] = 3 * frame["b"]

    return frame


def add_layers(
    api: TestClient, root: Path, name: str = "3 層",
    split: Optional[dict[str, Any]] = None,
    more: Optional[dict[str, list[str]]] = None
) -> str:
    """
    全ての列を残す層, 1 列目だけを残す層, 答えの層を持つ推論パッケージを登録する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        作業のディレクトリ
    name: str = "3 層"
        名前
    split: Optional[dict[str, Any]] = None
        学習のデータの分け方 (渡さなければ, 全ての行で学習する)
    more: Optional[dict[str, list[str]]] = None
        学習のデータだけに足す, モデルには渡さない列

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    place = root / name
    run = place / "run"
    run.mkdir(parents=True)
    extra = more or {}
    rows(40, 1).assign(**extra).to_csv(place / "train.csv", index=False)
    export_dataset(load_data(place / "train.csv"), {
        "format_version": 1, "target": "y", "task": "regression",
        "steps": [{"op": "drop_columns",
                   "columns": ["tone", "level", *extra]}],
        "split": split or ALL,
    }, place / "dataset")
    sizes = {"wide": (3, 3), "narrow": (3, 2), "head": (2, 1)}
    spec = place / "model.yaml"
    spec.write_text(yaml.safe_dump({
        "format_version": 1, "inputs": {"x": {"shape": [2, 3]}}, "nodes": {
            node: {"unit": "nn.Linear", "inputs": source, "params": {
                "in_features": sizes[node][0], "out_features": sizes[node][1]
            }} for node, source in (
                ("wide", "x"), ("narrow", "wide"), ("head", "narrow")
            )
        }, "outputs": {"y": "head"}
    }), encoding="utf-8")
    weights = {"wide": torch.eye(3),
               "narrow": torch.tensor([[1.0, 0, 0], [2.0, 0, 0]]),
               "head": torch.tensor([[1.0, 0.0]])}
    torch.save({
        f"nodes.{node}.{key}": value for node, weight in weights.items()
        for key, value in (("weight", weight),
                           ("bias", torch.zeros(len(weight))))
    }, run / "final_model.pt")
    (run / "run.json").write_text("{}", encoding="utf-8")
    response = api.post("/api/bundles/create", json={
        "name": name, "spec": str(spec), "dataset": str(place / "dataset"),
        "weights": str(run),
    })
    assert response.status_code == 201, response.text
    bundle: str = response.json()["id"]

    return bundle


def write_rows(root: Path) -> Path:
    """
    学習に使っていない 90 行と, 学習に使った 10 行の評価の表を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    path: Path
        CSV
    """
    path = root / "evaluation.csv"
    pd.concat([rows(90, 2), rows(40, 1)[:10]]).to_csv(path, index=False)

    return path


def save_model(place: Path) -> Path:
    """
    重みが乱数の, 小さな音声のモデルを保存する関数

    Parameters
    ----------
    place: Path
        保存先のディレクトリ

    Returns
    ----------
    place: Path
        保存したディレクトリ
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(1)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=[8, 8], conv_stride=[5, 4],
        conv_kernel=[10, 8], num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(place)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=8000
    ).save_pretrained(place)

    return place


def write_sounds(root: Path) -> Path:
    """
    高さが 2 種類の短い音 24 件と, その表を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    sounds: Path
        音のディレクトリ (tone は高さ, person は 2 件ずつのまとまり)
    """
    sounds = root / "sounds"
    sounds.mkdir()
    table, times = [], np.arange(800) / 8000
    for number in range(24):
        pitch = [200, 1500][number % 2]
        name = f"{number:03d}.wav"
        write_wav(sounds / name, np.sin(
            2 * np.pi * pitch * times + number
        )[None].astype(np.float32), 8000)
        table.append({"file_name": name, "tone": str(pitch),
                      "person": f"p{number // 2}"})
    pd.DataFrame(table).to_csv(sounds / "metadata.csv", index=False)

    return sounds


def body_of(
    source: Path, metric: str = "accuracy", target: str = "tone",
    **more: Any
) -> dict[str, Any]:
    """
    測り始めるリクエストを作る関数

    Parameters
    ----------
    source: Path
        評価のデータの場所
    metric: str = "accuracy"
        指標
    target: str = "tone"
        読み取る答えの列
    **more: Any
        リクエストの他の項目 (model は必ず渡す)

    Returns
    ----------
    body: dict[str, Any]
        リクエスト
    """
    better = "lower" if metric in ("mae", "rmse") else "higher"
    body = {"evaluation": evaluation_of(source, metric, better),
            "target": target, **more}

    return body


def start(api: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """
    測り始める API を呼び, 受け付けたことを確かめる関数

    Parameters
    ----------
    api: TestClient
        クライアント
    body: dict[str, Any]
        リクエスト

    Returns
    ----------
    view: dict[str, Any]
        進みか結果
    """
    response = api.post("/api/layer-measurements", json=body)
    assert response.status_code == 202, response.text
    view: dict[str, Any] = response.json()

    return view


def read(api: TestClient, key: str) -> dict[str, Any]:
    """
    進みか結果を読む関数

    Parameters
    ----------
    api: TestClient
        クライアント
    key: str
        結果の番号

    Returns
    ----------
    view: dict[str, Any]
        進みか結果
    """
    response = api.get(f"/api/layer-measurements/{key}")
    assert response.status_code == 200, response.text
    view: dict[str, Any] = response.json()

    return view


def waited(
    api: TestClient, key: str, *states: str
) -> dict[str, Any]:
    """
    決まった様子になるまで待つ関数

    Parameters
    ----------
    api: TestClient
        クライアント
    key: str
        結果の番号
    *states: str
        待つ様子 (省くと, 終わりの様子のどれか)

    Returns
    ----------
    view: dict[str, Any]
        進みか結果
    """
    until = time.monotonic() + PATIENCE
    while time.monotonic() < until:
        view = read(api, key)
        if view["state"] in (states or jobs.OVER):
            return view
        time.sleep(0.01)
    raise AssertionError(f"{states} になりません: {view}")


def kept_files(root: Path) -> list[str]:
    """
    保存場所に残っている結果のファイルの名前を返す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    names: list[str]
        名前 (書きかけのファイルも含む)
    """
    names = sorted(path.name for path in
                   (root / "home" / views.LAYERS_DIR).glob("*"))

    return names


class Held:
    """
    measure_layers の代わりに, 合図があるまで特徴の計算を続ける処理

    begun は計算を始めた合図, go は読み取りに進ませる合図, calls は呼ばれた回数
    """

    def __init__(self, result: Optional[dict[str, Any]] = None):
        self.begun, self.go = threading.Event(), threading.Event()
        self.read, self.finish = threading.Event(), threading.Event()
        self.calls = 0
        self.result = result

    def __call__(
        self, *_: Any, progress: Callable[[int, int], None], **__: Any
    ) -> dict[str, Any]:
        """
        進みを知らせながら待つ関数

        Parameters
        ----------
        *_: Any
            使わない引数
        progress: Callable[[int, int], None]
            進みを受け取る関数
        **__: Any
            使わない引数

        Returns
        ----------
        result: dict[str, Any]
            渡された結果
        """
        self.calls += 1
        progress(0, 4)
        until = time.monotonic() + PATIENCE
        while not self.go.is_set() and time.monotonic() < until:
            progress(1, 4)
            self.begun.set()
            time.sleep(0.001)
        progress(3, 4)
        self.read.set()
        self.finish.wait(PATIENCE)
        progress(4, 4)
        if self.result is None:
            raise ValueError("測れません。")

        return self.result


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Held:
    """
    measure_layers を, 合図を待つ処理に差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    held: Held
        差し替えた処理
    """
    held = Held()
    monkeypatch.setattr(ml_inference, "measure_layers", held)

    return held


def test_layers_of_bundle(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージの層ごとの値, 一番良い層と差を言い切れない層, 学習に使った行を
    除いた数が返り, 同じ頼みには測り直さずに同じ結果を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle})
    begun = start(client, body)
    assert begun["state"] in (jobs.WAITING, jobs.GATHERING, jobs.READING)
    assert begun["result"] is None and begun["error"] is None
    view = waited(client, begun["id"])
    assert view["state"] == jobs.DONE and view["error"] is None
    result = view["result"]
    assert result["subject"]["kind"] == "bundle"
    assert result["subject"]["title"] == "3 層"
    assert result["count"] == 90 and result["unit"] == "行"
    assert result["left_out"] == {"failed": 0, "unlabeled": 0, "learned": 10}
    assert result["learned_checked"] is True and result["commit"] is None
    assert result["data_kind"] is None and result["rate"] is None
    assert result["metric"]["name"] == "accuracy"
    assert result["metric"]["better"] == "higher"

    # b の符号は, 全ての列を残す層からしか読み取れない
    layers = result["layers"]
    assert [(one["name"], one["title"], one["width"]) for one in layers] == [
        ("wide", "「wide」の出力", 3), ("narrow", "「narrow」の出力", 2),
        ("head", "「head」の出力", 1)
    ]
    values = [one["metrics"][0]["value"] for one in layers]
    assert values[0] > 0.9 and max(values[1:]) < 0.75
    assert result["best"] == "wide" and result["even"] == []
    assert layers[0]["from_best"] is None
    for one in layers[1:]:
        assert one["from_best"]["side"] == "worse"
        assert one["from_best"]["value"] == pytest.approx(
            one["metrics"][0]["value"] - values[0]
        )
        assert one["from_blind"]["side"] == "unsure"
    assert layers[0]["from_blind"]["side"] == "better"
    assert [one["title"] for one in result["untrained"]] == [
        one["title"] for one in layers
    ]
    assert all(one["from_untrained"] is not None for one in layers)
    assert result["blind"][0]["name"] == "accuracy"

    # 値は measure_layers のものと同じ
    path = tmp_path / "home"
    plain = ml_inference.measure_layers(
        {"bundle": next(path.glob("bundles/*"))}, source, "tone", "accuracy"
    )
    tops = plain["layers"][0]["values"]["accuracy"]["tops"]
    assert values[0] == pytest.approx(sum(tops) / len(tops))
    assert result["notes"] == [
        views.CHOSEN_NOTE.format(count=3, unit="行")
    ]

    # 同じ頼みは, 測り直さない
    monkeypatch.setattr(ml_inference, "measure_layers", None)
    assert start(client, body) == view
    views.VIEWS.clear()
    assert start(client, body) == view
    assert kept_files(tmp_path) == [f"{view['id']}.json"]
    assert PREDICT_LOCK.locked() is False

    # 消した結果は, 覚えていたものからも返らない
    place = f"/api/layer-measurements/{view['id']}"
    assert client.delete(place).status_code == 204
    assert kept_files(tmp_path) == []
    for response in (client.get(place), client.delete(place),
                     client.post(f"{place}/stop")):
        assert response.status_code == 404
        assert view["id"] in response.json()["detail"]


def test_even_layers_are_told(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    数を読み取るときは小さいほど良い指標で一番良い層を選び, どの層にも残る答えで
    は, 差を言い切れない層を並べることを確かめる関数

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
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    view = waited(client, start(client, body_of(
        source, "mae", "level", model={"bundle": bundle}, untrained=False
    ))["id"])
    result = view["result"]
    assert result["best"] == "wide" and result["even"] == []
    assert result["untrained"] is None
    assert all(one["from_untrained"] is None for one in result["layers"])
    assert result["layers"][1]["from_best"]["side"] == "worse"
    assert result["layers"][1]["from_best"]["value"] > 0

    # 1 つ目の列の符号は, 3 つの層のどれにも残っている
    frame = pd.read_csv(source)
    frame["sign"] = np.where(frame["a"] > 0, "plus", "minus")
    frame.to_csv(source, index=False)
    result = waited(client, start(client, body_of(
        source, target="sign", model={"bundle": bundle}
    ))["id"])["result"]
    others = {one["name"] for one in result["layers"]} - {result["best"]}
    assert set(result["even"]) == others and len(others) == 2


def test_layers_of_public_model(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    公開のモデルの層も測れ, 学習に使ったかを確かめられないことを知らせ, 保存した
    モデルの中身が変われば別の結果になることを確かめる関数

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
    place, sounds = save_model(tmp_path / "model"), write_sounds(tmp_path)
    body = body_of(sounds, model={"name": str(place)}, untrained=False,
                   group_column="person", limit=20)
    view = waited(client, start(client, body)["id"])
    assert view["state"] == jobs.DONE, view["error"]
    result = view["result"]
    assert result["subject"]["title"] == str(place)
    assert result["data_kind"] == "audio" and result["rate"] == 8000
    assert [one["title"] for one in result["layers"]] == [
        "層 0", "層 1", "層 2"
    ]
    assert result["learned_checked"] is False
    assert result["notes"][0] == views.PUBLIC_NOTE
    assert result["notes"][1] == views.LIMIT_NOTE.format(
        count="20", left="4", unit=result["unit"]
    )

    # 版の名前も中身も同じ結果の番号に入る
    with (place / "config.json").open("a") as file:
        file.write("\n")
    again = start(client, body)
    assert again["id"] != view["id"]
    waited(client, again["id"])


def test_stopping_leaves_nothing(
    client: TestClient, tmp_path: Path, held: Held  # noqa: F811
) -> None:
    """
    途中で止めると何も残らず, もう一度頼むと始めから測ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    held: Held
        合図を待つ処理

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle})
    key = start(client, body)["id"]
    assert held.begun.wait(PATIENCE)
    view = waited(client, key, jobs.GATHERING)
    assert view["share"] == 0.5 and view["left"] is not None

    # 同じ頼みを重ねても, 測るのは 1 つ. 測っている途中は消せない
    assert start(client, body)["id"] == key and held.calls == 1
    place = f"/api/layer-measurements/{key}"
    response = client.delete(place)
    assert response.status_code == 409
    assert response.json()["detail"] == jobs.STILL
    assert client.post(f"{place}/stop").json()["state"] in (
        jobs.STOPPING, jobs.STOPPED
    )
    view = waited(client, key)
    assert view["state"] == jobs.STOPPED and view["error"] is None
    assert view["left"] is None and view["result"] is None
    assert kept_files(tmp_path) == [] and jobs.QUEUE == []
    assert PREDICT_LOCK.locked() is False

    # 止めた後でも, もう一度頼める. 読み取りの段でも止められる
    held.begun.clear()
    assert start(client, body)["id"] == key
    assert held.begun.wait(PATIENCE) and held.calls == 2
    held.go.set()
    assert held.read.wait(PATIENCE)
    assert read(client, key)["state"] == jobs.READING
    assert client.post(f"{place}/stop").json()["state"] == jobs.STOPPING
    held.finish.set()
    assert waited(client, key)["state"] == jobs.STOPPED

    # 止めた記録も消せる
    assert client.delete(place).status_code == 204
    assert client.get(place).status_code == 404


def test_others_are_not_kept_waiting(
    client: TestClient, tmp_path: Path, held: Held  # noqa: F811
) -> None:
    """
    特徴を計算している間も, 区切りごとにほかの推論に順番が回り, 答えを読み取る段
    では推論の鍵を持たないことと, 後の頼みは前の測定が終わるまで待つことを確かめ
    る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    held: Held
        合図を待つ処理

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    first = start(client, body_of(source, model={"bundle": bundle}))["id"]
    assert held.begun.wait(PATIENCE)
    for _ in range(3):
        assert PREDICT_LOCK.acquire(timeout=5)
        PREDICT_LOCK.release()

    # 後の頼みは待ち, 待っている間に止められる
    more = {"model": {"bundle": bundle}}
    second = start(client, body_of(source, **more, limit=60))["id"]
    third = start(client, body_of(source, **more, limit=50))["id"]
    assert len({first, second, third}) == 3
    assert read(client, second)["state"] == jobs.WAITING
    assert client.post(
        f"/api/layer-measurements/{second}/stop"
    ).status_code == 200
    assert waited(client, second)["state"] == jobs.STOPPED
    assert read(client, first)["state"] == jobs.GATHERING
    assert read(client, third)["state"] == jobs.WAITING and held.calls == 1

    # 読み取りの段は, 鍵を持たない
    held.go.set()
    assert held.read.wait(PATIENCE)
    assert PREDICT_LOCK.locked() is False
    assert read(client, first)["state"] == jobs.READING
    held.finish.set()

    # 測れなかった理由が残り, 次の測定に進む
    view = waited(client, first)
    assert view["state"] == jobs.FAILED and view["error"] == "測れません。"
    assert waited(client, third)["state"] == jobs.FAILED
    assert held.calls == 2 and jobs.QUEUE == []


def test_stopping_at_the_end(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    測り終えた直後に止めても結果を残さず, 止めた後の失敗は失敗と伝えないことと, 結
    果を書く間に止めてもう一度頼むと, 前の処理が終わっても後の処理が残ることを確か
    める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    caplog: pytest.LogCaptureFixture
        残したログ

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle}, untrained=False)
    record, write = jobs.measured_record, jobs.write_kept
    again, go = threading.Event(), threading.Event()
    calls: list[str] = []

    def stop(key: str) -> None:
        response = client.post(f"/api/layer-measurements/{key}/stop")
        assert response.json()["state"] == jobs.STOPPING

    def stopped(basis: views.LayerBasis, tell: Any) -> dict[str, Any]:
        found = record(basis, tell)
        stop(basis.key)
        return found

    monkeypatch.setattr(jobs, "measured_record", stopped)
    key = start(client, body)["id"]
    assert waited(client, key)["state"] == jobs.STOPPED
    assert kept_files(tmp_path) == []

    # 止めると頼んだ後に, 重みを取れないなどで失敗したとき
    def failed(basis: views.LayerBasis, tell: Any) -> dict[str, Any]:
        stop(basis.key)
        raise ValueError("重みを取れません。")

    monkeypatch.setattr(jobs, "measured_record", failed)
    start(client, body)
    found = waited(client, key)
    assert found["state"] == jobs.STOPPED and found["error"] is None
    assert "重みを取れません。" in caplog.text

    # 1 回目は書く間に止めて頼み直し, 2 回目は合図まで測り続ける
    def held(*args: Any) -> dict[str, Any]:
        calls.append(key)
        if len(calls) == 2:
            again.set()
            assert go.wait(PATIENCE)
        return record(*args)

    def writing(*args: Any) -> None:
        if len(calls) == 1:
            stop(key)
            assert start(client, body)["state"] == jobs.WAITING
        write(*args)

    monkeypatch.setattr(jobs, "measured_record", held)
    monkeypatch.setattr(jobs, "write_kept", writing)
    start(client, body)
    assert again.wait(PATIENCE)
    assert read(client, key)["state"] == jobs.GATHERING
    place = f"/api/layer-measurements/{key}"
    assert client.delete(place).status_code == 409
    go.set()
    assert waited(client, key)["state"] == jobs.DONE
    assert kept_files(tmp_path) == [f"{key}.json"] and jobs.QUEUE == []


@pytest.mark.parametrize("what", ["data", "bundle"])
def test_changes_while_measuring(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """
    測っている間に評価のデータか推論パッケージが変われば, 理由を伝えて結果を残さ
    ないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    what: str
        変えるもの

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    measure = ml_inference.measure_layers

    def changing(model: dict[str, Any], *args: Any, **more: Any) -> Any:
        result = measure(model, *args, **more)
        if what == "data":
            source.write_text(source.read_text() + "0,0,0,0,low,0\n")
        else:
            (Path(model["bundle"].path) / "memo.txt").write_text("変更")
        return result

    monkeypatch.setattr(ml_inference, "measure_layers", changing)
    view = waited(client, start(client, body_of(
        source, model={"bundle": bundle}, untrained=False
    ))["id"])
    assert view["state"] == jobs.FAILED
    assert view["error"] == (CHANGED if what == "data" else REBUILT)
    assert kept_files(tmp_path) == []


def test_reasons_of_refusal(
    client: TestClient, tmp_path: Path,  # noqa: F811
    group_files: tuple[Path, Path]  # noqa: F811
) -> None:
    """
    測り始められない頼みを理由を付けて断ることと, 測る途中で分かる間違いの理由が
    残ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    group_files: tuple[Path, Path]
        層ごとに測れない, 件をまとまりに分ける推論パッケージ

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    good = body_of(source, model={"bundle": bundle})
    other = register(client, group_files[0])["id"]
    for change, status, words in (
        ({"model": {}}, 400, jobs.ONE_MODEL),
        ({"model": {"name": "a/b", "bundle": bundle}}, 400, jobs.ONE_MODEL),
        ({"model": {"bundle": "0" * 32}}, 404, "見つかりません"),
        ({"model": {"bundle": other}}, 400, "層ごとに測れません"),
        ({"target": " "}, 400, jobs.NO_TARGET),
        ({"evaluation": {}}, 400, "。"),
        ({"evaluation": moving_of(source)}, 400, jobs.NO_PERIOD),
        ({"evaluation": evaluation_of(tmp_path / "none.csv")}, 400,
         "none.csv がありません"),
        ({"limit": 0}, 422, "")
    ):
        response = client.post("/api/layer-measurements",
                               json={**good, **change})
        assert response.status_code == status, (change, response.text)
        assert words in str(response.json()["detail"])
    assert jobs.QUEUE == [] and kept_files(tmp_path) == []

    # 列の間違いは, 測り始めてから分かる
    view = waited(client, start(client, {**good, "target": "無い列"})["id"])
    assert view["state"] == jobs.FAILED and "無い列" in view["error"]


def test_broken_results(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    壊れた結果のファイルは理由を付けて断り, もう一度頼むと測り直し, 消せることを
    確かめる関数. 保存場所の外は読まない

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
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle}, untrained=False)
    key = waited(client, start(client, body)["id"])["id"]
    path = tmp_path / "home" / views.LAYERS_DIR / f"{key}.json"
    place = f"/api/layer-measurements/{key}"
    kept = json.loads(path.read_text(encoding="utf-8"))
    lacking = {name: value for name, value in kept.items()
               if name != "result"}
    for text in ("{", "[]", json.dumps({**kept, "format_version": 0}),
                 json.dumps(lacking), json.dumps({**kept, "result": None})):
        path.write_text(text, encoding="utf-8")
        views.VIEWS.clear()
        response = client.get(place)
        assert response.status_code == 400
        assert key in response.json()["detail"]
    for text in ("{", json.dumps(lacking)):
        assert waited(client, start(client, body)["id"])["state"] == jobs.DONE
        path.write_text(text, encoding="utf-8")
        views.VIEWS.clear()
        assert client.delete(place).status_code == 204
        assert not path.exists()
    for name in ("..", "%2e%2e%2fsecret", "x" * 32):
        assert client.get(
            f"/api/layer-measurements/{name}"
        ).status_code == 404
    store = Store(tmp_path / "home")
    path.write_text(json.dumps({"format_version": views.LAYERS_VERSION}))
    path.rename(store.home / "secret.json")
    assert views.read_layers(store, "../secret") is None


def test_number_follows_the_content(tmp_path: Path) -> None:
    """
    結果の番号は, 測り方とデータの中身が変われば変わり, 推論パッケージの名前だけ
    を変えても変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    def key(**more: Any) -> str:
        given = {
            "model": {"bundle": "x"}, "subject": {"title": "名前", "mark": 1},
            "evaluation": evaluation_of(tmp_path / "a.csv"),
            "source": tmp_path / "a.csv", "mark": "m",
            "reading": {"target": "y", "limit": 5}, "guessed": False, **more
        }
        return views.LayerBasis(**given).key

    assert key() == key(subject={"title": "別の名前", "mark": 1})
    others = {
        key(), key(subject={"title": "名前", "mark": 2}), key(mark="n"),
        key(reading={"target": "z", "limit": 5}),
        key(evaluation=evaluation_of(tmp_path / "b.csv")), key(guessed=True)
    }
    assert len(others) == 6
    assert all(ID_PATTERN.fullmatch(one) for one in others)


def test_notes_and_titles() -> None:
    """
    測れなかった層, 確かめられなかった件, 値の無い層の知らせ方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    record: dict[str, Any] = {
        "subject": {"kind": "bundle"}, "lost_group": "人", "result": {
            "learned_checked": False, "over_limit": 0, "unit": "件",
            "skipped": {"body": "…", "body:2": "…"}, "model": {}
        }
    }
    assert views.layer_notes(record, 1) == [
        views.UNCHECKED_NOTE,
        views.LOST_GROUP_NOTE.format(column="人", unit="件"),
        "「body」の出力、「body」の層 2 は、途中の値を取り出せないので測ってい"
        "ません。"
    ]
    # 何十個もあるときは, 何が起きたかまで読める長さにする
    record["result"]["skipped"] = {f"n{number}": "…" for number in range(80)}
    names = "、".join(f"「n{number}」の出力" for number in range(5))
    assert views.layer_notes(record, 1)[-1] == views.SKIPPED_NOTE.format(
        names=f"{names} など 80 個"
    )
    assert views.listed(["a"] * 5) == "a、a、a、a、a"

    def content(value: Optional[float], better: str) -> dict[str, Any]:
        return {"metrics": [{"value": value, "better": better}]}

    for better, wanted in (("lower", 1), ("higher", 3)):
        assert views.best_place([
            content(value, better) for value in (None, 1.0, 1.0, 2.0)
        ]) == wanted
    assert views.best_place([content(None, "lower")]) is None


class Spied:
    """
    measure_layers の代わりに, 渡されたものを書いて決めた結果を返す処理
    """

    def __init__(self, result: dict[str, Any]):
        self.result = result
        self.given: list[dict[str, Any]] = []
        # 計算を始める前にすること
        self.before: Callable[[], Any] = lambda: None

    def __call__(
        self, model: dict[str, Any], source: Path, **more: Any
    ) -> dict[str, Any]:
        """
        渡されたものを書き, 決めた結果を返す関数

        Parameters
        ----------
        model: dict[str, Any]
            測るモデル
        source: Path
            評価のデータ
        **more: Any
            測り方の設定

        Returns
        ----------
        result: dict[str, Any]
            決めた結果
        """
        self.given.append({"model": model, "source": source, **more})
        self.before()

        return self.result


def written(
    values: list[Optional[float]], seed: int = 0, **more: Any
) -> dict[str, Any]:
    """
    層ごとの 30 件の誤差から, measure_layers の値を作る関数

    Parameters
    ----------
    values: list[Optional[float]]
        層ごとの値 (None なら求められない)
    seed: int = 0
        件ごとのばらつきの, 乱数の種
    **more: Any
        替える項目

    Returns
    ----------
    result: dict[str, Any]
        measure_layers の値. 件ごとに少しずつ違う値にする
    """
    def entry(place: int, value: Optional[float]) -> dict[str, Any]:
        noise = np.random.default_rng([seed, place]).normal(0, 0.1, 30)
        noise -= noise.mean()
        size = 0.0 if value is None else 1.0
        return {
            "name": f"n{place}", "node": f"n{place}", "layer": None,
            "width": 4, "strengths": [1.0], "values": {"mae": {
                "tops": (size * ((value or 0.0) + noise)).tolist(),
                "unders": [size] * 30
            }}
        }

    result = {
        "layers": [entry(place, value) for place, value in enumerate(values)],
        "untrained": None, "blind": {"values": entry(99, 5.0)["values"]},
        "items": [{"id": str(number), "groups": {}, "at": None}
                  for number in range(30)],
        "left_out": {"failed": 0, "unlabeled": 0, "learned": 0},
        "reasons": {}, "skipped": {}, "classes": None,
        "learned_checked": True, "over_limit": 0, "unit": "行",
        "data_version": "d", "model": {}, **more
    }

    return result


def record_of(
    result: dict[str, Any], source: Path, **subject: Any
) -> dict[str, Any]:
    """
    measure_layers の値から, 残す中身を作る関数

    Parameters
    ----------
    result: dict[str, Any]
        measure_layers の値
    source: Path
        評価のデータの場所
    **subject: Any
        測ったモデル

    Returns
    ----------
    record: dict[str, Any]
        layers_record の値
    """
    basis = views.LayerBasis(
        {}, {"kind": "bundle", "title": "名前", **subject},
        evaluation_of(source), source, "m", {"target": "y"}, False
    )
    record = views.layers_record(basis, result, "2026-01-01T00:00:00+09:00")

    return record


def test_layers_are_compared(tmp_path: Path) -> None:
    """
    重みが乱数の層との差は同じ名前の層と比べ, 値を求められなかった層を「差がある
    と言い切れない層」に入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "a.csv"
    bare = written([3.0, 1.0, 2.0], seed=1)["layers"]
    view = views.layers_view(record_of(
        written([1.0, 1.02, 2.0], untrained=bare[::-1]), source
    ))
    sides = [{
        name: one[f"from_{name}"] and one[f"from_{name}"]["side"]
        for name in ("best", "untrained", "blind")
    } for one in view["layers"]]
    assert sides == [
        {"best": None, "untrained": "better", "blind": "better"},
        {"best": "unsure", "untrained": "unsure", "blind": "better"},
        {"best": "worse", "untrained": "unsure", "blind": "better"}
    ]
    assert view["best"] == "n0" and view["even"] == ["n1"]
    assert [round(one["metrics"][0]["value"]) for one in view["untrained"]
            ] == [2, 1, 3]

    # 値の無い層
    view = views.layers_view(record_of(written([1.0, None, 1.02]), source))
    assert view["best"] == "n0" and view["even"] == ["n2"]
    assert view["notes"] == [views.CHOSEN_NOTE.format(count=2, unit="行")]
    for values in ([1.0, None], [None, None]):
        view = views.layers_view(record_of(written(values), source))
        assert view["even"] == [] and view["notes"] == []


def test_notes_of_chosen_items(tmp_path: Path) -> None:
    """
    選んで測った件の数に, 読めなかった件と学習に使った件も数えることと, 公開のモ
    デルの重みの変更の番号を知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    left = {"failed": 2, "unlabeled": 40, "learned": 3}
    result = written([1.0], over_limit=1200, left_out=left)
    assert views.layer_notes(record_of(result, tmp_path), 1) == [
        views.LIMIT_NOTE.format(count="35", left="1,200", unit="行")
    ]
    model = {"bundle": "a", "fixed": ["ear", "E.line"]}
    bare = written([1.0])["layers"]
    for untrained, told in ((bare, True), (None, False)):
        result = written([1.0], model=model, untrained=untrained)
        notes = views.layer_notes(record_of(result, tmp_path), 1)
        assert notes == [
            views.FIXED_NOTE.format(names="「ear」、「E.line」")
        ] * told
    many = [f"w{number}" for number in range(6)]
    result = written([1.0], model={**model, "fixed": many}, untrained=bare)
    record = record_of(result, tmp_path)
    names = "、".join(f"「{name}」" for name in many[:5])
    assert views.layer_notes(record, 1) == [
        views.FIXED_NOTE.format(names=f"{names} など 6 個")
    ]
    assert views.layers_view(record)["fixed"] == many
    commit = "0123456789abcdef"
    result = written([1.0], model={"commit": commit})
    for revision, told in (("main", True), (commit, False)):
        notes = views.layer_notes(record_of(
            result, tmp_path, kind="public", name="a/b", revision=revision
        ), 1)
        assert notes == [
            views.PUBLIC_NOTE,
            *([views.COMMIT_NOTE.format(commit="0123456")] if told else [])
        ]


def test_settings_are_passed(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    評価の読み込みの設定としきい値, 測り方の設定がそのまま渡り, 学習のときに分かっ
    ているまとまりの列は, 書かなくても使うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    split = {"method": "group", "column": "tone", "valid": 0.0,
             "test": 0.0, "seed": 0}
    bundle = add_layers(client, tmp_path, split=split)
    source = write_rows(tmp_path)
    spied = Spied(written([1.0]))
    monkeypatch.setattr(ml_inference, "measure_layers", spied)
    evaluation = evaluation_of(source, guards=[
        {"name": "rmse", "better": "lower", "line": 1.0}
    ], options={"encoding": "utf-8"})
    body = {"model": {"bundle": bundle}, "evaluation": evaluation,
            "target": "level", "limit": 40, "untrained": False}
    for change, wanted in (
        ({}, "tone"), ({"group_column": "c"}, "c")
    ):
        view = waited(client, start(client, {**body, **change})["id"])
        assert view["state"] == jobs.DONE, view["error"]
        given = spied.given.pop()
        assert given["metrics"] == ["mae", "rmse"]
        assert given["options"] == {"encoding": "utf-8"}
        assert given["group_column"] == wanted
        assert given["target"] == "level" and given["limit"] == 40
        assert given["untrained"] is False
        assert given["id_column"] is None and given["positive"] is None
        assert view["result"]["reading"]["group_column"] == wanted

    # 数が決まらない件数の上限は, 測り始める前に断る
    response = client.post("/api/layer-measurements",
                           json={**body, "limit": 9})
    assert response.status_code == 422


def test_groups_come_only_from_groups(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習のデータを分けた列は, まとまりごとに分けたときだけ使い, 評価のデータに無け
    れば, まとまりを分けずに測って知らせることと, 使う人が選んだ列が無ければ断るこ
    とを確かめる関数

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
    source = write_rows(tmp_path)
    frame = pd.read_csv(source)

    # train と valid を書いた列は, まとまりではない
    marks = ["valid" if number % 5 == 0 else "train" for number in range(40)]
    given = add_layers(client, tmp_path, "列で分けた", {
        "method": "given", "column": "part"
    }, {"part": marks})
    frame.assign(part="test").to_csv(tmp_path / "part.csv", index=False)
    for place in (source, tmp_path / "part.csv"):
        view = waited(client, start(client, body_of(
            place, model={"bundle": given}
        ))["id"])
        assert view["state"] == jobs.DONE, view["error"]
        assert view["result"]["reading"]["group_column"] is None
        assert "まとまり" not in "".join(view["result"]["notes"])

    # 人ごとに分けて学習したモデル
    people = [f"p{number // 4}" for number in range(40)]
    grouped = add_layers(client, tmp_path, "人で分けた", {
        "method": "group", "column": "person", "valid": 0.2, "test": 0.0,
        "seed": 0
    }, {"person": people})
    body = body_of(source, model={"bundle": grouped})
    view = waited(client, start(client, body)["id"])
    assert view["state"] == jobs.DONE, view["error"]
    result = view["result"]
    assert result["reading"]["group_column"] is None
    note = views.LOST_GROUP_NOTE.format(column="person", unit="行")
    assert note in result["notes"]
    view = waited(client, start(
        client, {**body, "group_column": "person"}
    )["id"])
    assert view["error"] == "評価のデータにまとまりの列 person がありません。"
    view = waited(client, start(client, {**body, "id_column": "code"})["id"])
    assert view["error"] == "評価のデータに識別子の列 code がありません。"

    # 列があれば使い, 足りなければ列の名前を伝える
    for size, state in ((2, jobs.DONE), (12, jobs.FAILED)):
        place = tmp_path / f"people{size}.csv"
        frame.assign(person=[
            f"q{number // size}" for number in range(len(frame))
        ]).to_csv(place, index=False)
        view = waited(client, start(client, body_of(
            place, model={"bundle": grouped}
        ))["id"])
        assert view["state"] == state
        if state == jobs.FAILED:
            assert "まとまりの列 person で数えて" in view["error"]
            continue
        assert view["result"]["reading"]["group_column"] == "person"
        assert note not in view["result"]["notes"]


def test_stopped_twice_still_shows_the_result(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果を書いている間に止めて頼み直し, それも止めても, 残った結果を返すことと, 結
    果のファイルを読めなければ, 止めた記録を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(ml_inference, "measure_layers", Spied(written([1.0])))
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    view = waited(client, start(
        client, body_of(source, model={"bundle": bundle})
    )["id"])
    assert view["state"] == jobs.DONE
    home, key = tmp_path / "home", view["id"]
    again = jobs.LayerJob(key)
    again.state = jobs.STOPPED
    jobs.JOBS[home, key] = again
    assert read(client, key) == view
    views.VIEWS.clear()
    (home / views.LAYERS_DIR / f"{key}.json").write_text("{")
    assert read(client, key)["state"] == jobs.STOPPED


def test_same_request_has_same_number(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データとモデルの場所の書き方と, 使わない設定だけが違う頼みは, 同じ番号になるこ
    とを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    spied = Spied(written([1.0], model={"commit": None}))
    monkeypatch.setattr(ml_inference, "measure_layers", spied)
    source, model = write_rows(tmp_path), tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (tmp_path / "link.csv").symlink_to(source)
    (tmp_path / "link").symlink_to(model)

    def number(
        place: Path = source, name: str = str(model), metric: str = "mae",
        revision: str = "main", **more: Any
    ) -> str:
        body = body_of(place, metric, "level", model={
            "name": name, "revision": revision
        }, **more)
        view = waited(client, start(client, body)["id"])
        assert view["state"] == jobs.DONE, view["error"]
        key: str = view["id"]
        return key

    first = number()
    assert len(spied.given) == 1
    assert {
        number(tmp_path / "link.csv"),
        number(tmp_path / "model" / ".." / source.name),
        number(name=f"{model}/"), number(name=str(tmp_path / "link")),
        number(revision=""), number(positive="x"), number(id_column=""),
        number(group_column="")
    } == {first}
    assert len(spied.given) == 1
    others = {number(revision="v2"), number(metric="recall", positive="a"),
              number(metric="recall", positive="b"), number(id_column="a"),
              number(name="a/b")}
    assert len({first, *others}) == 6
    assert [one["model"]["revision"] for one in spied.given] == [
        "main", "v2", "main", "main", "main", "main"
    ]


@pytest.mark.parametrize("when", ["waiting", "measuring"])
@pytest.mark.parametrize("what", ["model", "data"])
def test_public_model_is_replaced(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, what: str, when: str
) -> None:
    """
    頼んだ後に公開のモデルのフォルダかデータが変われば, 前の中身の番号に新しい中
    身の結果を残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    what: str
        変えるもの
    when: str
        変える時

    Returns
    ----------
    None
    """
    spied = Spied(written([1.0]))
    monkeypatch.setattr(ml_inference, "measure_layers", spied)
    source, model = write_rows(tmp_path), (tmp_path / "model").resolve()
    model.mkdir()
    place = {"model": model / "config.json", "data": source}[what]
    (model / "config.json").write_text("{}")

    def change() -> None:
        with place.open("a") as file:
            file.write("\n")

    if when == "measuring":
        spied.before = change
        job = start(client, body_of(source, "mae", "level",
                                    model={"name": str(model)}))
    else:
        # 前の測定が終わるまで待たせる
        ahead = jobs.LayerJob(AHEAD)
        jobs.QUEUE.append(ahead)
        job = start(client, body_of(source, "mae", "level",
                                    model={"name": str(model)}))
        assert job["state"] == jobs.WAITING
        change()
        with jobs.TURNS:
            jobs.QUEUE.remove(ahead)
            jobs.TURNS.notify_all()
    view = waited(client, job["id"])
    assert view["state"] == jobs.FAILED
    assert view["error"] == (
        CHANGED if what == "data" else jobs.REPLACED.format(name=model)
    )
    assert kept_files(tmp_path) == []
    assert len(spied.given) == (what == "data" or when == "measuring")


@pytest.mark.parametrize("how", ["rebuilt", "removed"])
def test_bundle_changes_while_waiting(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """
    順番を待つ間に推論パッケージが作り直されるか消されたら, 測らずに理由を伝える
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    how: str
        作り直すか消すか

    Returns
    ----------
    None
    """
    spied = Spied(written([1.0]))
    monkeypatch.setattr(ml_inference, "measure_layers", spied)
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    ahead = jobs.LayerJob(AHEAD)
    jobs.QUEUE.append(ahead)
    job = start(client, body_of(source, model={"bundle": bundle}))
    entry = Store(tmp_path / "home").find(bundle)
    assert entry is not None
    if how == "removed":
        shutil.rmtree(entry["path"])
    else:
        (Path(entry["path"]) / "memo.txt").write_text("変更")
    with jobs.TURNS:
        jobs.QUEUE.remove(ahead)
        jobs.TURNS.notify_all()
    view = waited(client, job["id"])
    assert view["state"] == jobs.FAILED and spied.given == []
    assert view["error"] == (
        REBUILT if how == "rebuilt" else jobs.REMOVED.format(name="3 層")
    )


@pytest.mark.parametrize("fails", [False, True])
def test_bundle_is_removed_while_measuring(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """
    測っている間に推論パッケージが消されたら, 測り終えても, 途中で読めなくなって
    も, 消されたことを伝えて結果を残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    fails: bool
        測る途中で, 重みのファイルが無くて止まるか

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    entry = Store(tmp_path / "home").find(bundle)
    assert entry is not None

    def removed() -> None:
        shutil.rmtree(entry["path"])
        if fails:
            raise FileNotFoundError(2, "No such file", "weights.pt")

    spied = Spied(written([1.0]))
    spied.before = removed
    monkeypatch.setattr(ml_inference, "measure_layers", spied)
    view = waited(client, start(
        client, body_of(source, model={"bundle": bundle})
    )["id"])
    assert view["state"] == jobs.FAILED and len(spied.given) == 1
    assert view["error"] == jobs.REMOVED.format(name="3 層")
    assert kept_files(tmp_path) == []


def test_rebuilt_bundle_is_told(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    測った後に推論パッケージが作り直されたかを返し, 消されていれば分からないと返す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(ml_inference, "measure_layers", Spied(written([1.0])))
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    key = waited(client, start(
        client, body_of(source, model={"bundle": bundle})
    )["id"])["id"]
    assert read(client, key)["result"]["rebuilt"] is False
    entry = Store(tmp_path / "home").find(bundle)
    assert entry is not None
    (Path(entry["path"]) / "memo.txt").write_text("変更")
    assert read(client, key)["result"]["rebuilt"] is True
    shutil.rmtree(entry["path"])
    assert read(client, key)["result"]["rebuilt"] is None
    assert client.delete(f"/api/bundles/{bundle}").status_code in (200, 204)
    assert read(client, key)["result"]["rebuilt"] is None

    name = tmp_path / "model"
    name.mkdir()
    view = waited(client, start(
        client, body_of(source, "mae", "level", model={"name": str(name)})
    )["id"])
    assert view["result"]["rebuilt"] is None


def test_reading_public_model_blocks_nobody(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    公開のモデルを読んでいる間は推論の鍵を持たず, 計算を始めてから持つことと, 残り
    の時間に読む時間を入れないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    reading, go = threading.Event(), threading.Event()
    seen: list[tuple[bool, Optional[float]]] = []

    def slow(*_: Any, progress: Callable[[int, int], None], **__: Any) -> Any:
        reading.set()
        assert go.wait(PATIENCE)
        for done in (0, 1, 2):
            progress(done, 4)
            job = next(iter(jobs.JOBS.values()))
            seen.append((PREDICT_LOCK.locked(), job.left()))
        return written([1.0])

    jobs.JOBS.clear()
    monkeypatch.setattr(ml_inference, "measure_layers", slow)
    source, name = write_rows(tmp_path), tmp_path / "model"
    name.mkdir()
    key = start(client, body_of(
        source, "mae", "level", model={"name": str(name)}
    ))["id"]
    assert reading.wait(PATIENCE)
    assert PREDICT_LOCK.locked() is False
    time.sleep(0.5)
    go.set()
    assert waited(client, key)["state"] == jobs.DONE
    assert [held for held, _ in seen] == [True, True, False]
    assert seen[0][1] is None and seen[2][1] is None
    assert seen[1][1] is not None and seen[1][1] < 0.5


def test_public_model_is_built_alone(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    公開のモデルのファイルをそろえる間は推論の鍵を持たず, 組み立てる間は, 数の型と
    乱数の種をほかの推論と取り合わないように, 鍵を持つことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    model, sounds = save_model(tmp_path / "model"), write_sounds(tmp_path)
    seen: list[tuple[str, bool]] = []
    build, fetch = layers.PublicModel.build, layers.fetch_files

    def built(*given: Any) -> Any:
        seen.append(("build", PREDICT_LOCK.locked()))
        return build(*given)

    def fetched(*given: Any) -> None:
        seen.append(("fetch", PREDICT_LOCK.locked()))
        fetch(*given)

    monkeypatch.setattr(layers.PublicModel, "build", built)
    monkeypatch.setattr(layers, "fetch_files", fetched)
    view = waited(client, start(client, body_of(
        sounds, "accuracy", "tone", model={"name": str(model)}
    ))["id"])
    assert view["state"] == jobs.DONE, view["error"]
    assert seen == [("fetch", False), ("build", True), ("build", True)]
    assert PREDICT_LOCK.locked() is False


def test_time_left_counts_only_the_work(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    残りの時間を, 初めの知らせから数え, 鍵を譲って待った時間を除いて求めることと,
    推論パッケージでは読み始める前から鍵を持つことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    clock = {"now": 100.0}

    class Turn(jobs.PredictTurn):
        def give_way(self) -> None:
            clock["now"] += 50

    monkeypatch.setattr(jobs.time, "perf_counter", lambda: clock["now"])
    job, turn = jobs.LayerJob("a"), Turn(False)
    job.enter(jobs.GATHERING)
    clock["now"] += 30

    # 進まない間にモデルを組み立てた時間は, 1 件あたりの時間に入れない
    job.told(2, 20, turn)
    clock["now"] += 40

    # 20 % から始まり, 2 秒で 10 % ずつ進む
    job.told(2, 20, turn)
    assert job.left() is None
    for done, left in ((3, 14.0), (4, 12.0)):
        clock["now"] += 2
        job.told(done, 20, turn)
        assert job.left() == left
    monkeypatch.undo()

    # 画面が残りの時間を読む間に, 測る側が次の段に進んでも止まらない
    class Moving(jobs.LayerJob):
        @property
        def share(self) -> float:
            self.began = None
            return self.written

        @share.setter
        def share(self, value: float) -> None:
            self.written = value

    moving = Moving("b")
    moving.enter(jobs.GATHERING)
    moving.start, moving.began, moving.written = 0.0, 100.0, 0.5
    assert moving.left() is not None
    assert moving.left() is None
    for waits in (True, False):
        with jobs.PredictTurn(waits):
            assert PREDICT_LOCK.locked() is waits
        assert PREDICT_LOCK.locked() is False


def test_finished_job_never_hides_the_result(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前に止めた記録が残っていても, 測り終えた結果があれば, 次に読むときも結果を返す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(ml_inference, "measure_layers", Spied(written([1.0])))
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle})
    key = waited(client, start(client, body)["id"])["id"]
    old = jobs.LayerJob(key)
    old.state = jobs.STOPPED
    jobs.JOBS[Store(tmp_path / "home").home, key] = old
    assert start(client, body)["state"] == jobs.DONE
    assert read(client, key)["state"] == jobs.DONE

    # 消してから測り直すと, 覚えていた前の結果でなく, 新しい結果になる
    monkeypatch.setattr(ml_inference, "measure_layers",
                        Spied(written([1.0, 2.0])))
    place = f"/api/layer-measurements/{key}"
    assert client.delete(place).status_code == 204
    view = waited(client, start(client, body)["id"])
    assert view["id"] == key and len(view["result"]["layers"]) == 2


def test_unstarted_job_leaves_the_queue(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    処理を動かせなかった頼みが並びに残って, 後の頼みを待たせないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(ml_inference, "measure_layers", Spied(written([1.0])))
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    body = body_of(source, model={"bundle": bundle})

    class Refused(threading.Thread):
        def start(self) -> None:
            if self.name == "layers":
                raise RuntimeError("can't start new thread")
            super().start()

    with monkeypatch.context() as patch:
        patch.setattr(jobs.threading, "Thread", Refused)
        response = client.post("/api/layer-measurements", json=body)
        assert response.status_code == 500
    assert jobs.QUEUE == []
    assert waited(client, start(client, body)["id"])["state"] == jobs.DONE


def test_reasons_are_readable(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めないファイル, 保存できない場所, 足りない列, 想定外のエラーの理由が, 直し方
    の分かる文になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle, source = add_layers(client, tmp_path), write_rows(tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    own = body_of(source, "mae", "level", model={"bundle": bundle})
    public = {**own, "model": {"name": str(model)}}

    def refused(body: dict[str, Any]) -> str:
        response = client.post("/api/layer-measurements", json=body)
        assert response.status_code == 400, response.text
        detail: str = response.json()["detail"]
        return detail

    # 読めないファイルと, 長すぎる場所
    for path in (source, model / "config.json"):
        path.chmod(0)
        assert refused(public) == views.NO_PERMISSION.format(name=path.name)
        path.chmod(0o600)
    source.chmod(0)
    assert refused(own) == UNREADABLE_FILE.format(name=source.name)
    source.chmod(0o600)
    assert "がありません" in refused({
        **own, "evaluation": evaluation_of(tmp_path / ("a" * 300))
    })

    # モデルが使う列が無いデータ
    frame = pd.read_csv(source)
    frame.drop(columns="b").to_csv(tmp_path / "lacking.csv", index=False)
    view = waited(client, start(client, {
        **own, "evaluation": evaluation_of(tmp_path / "lacking.csv")
    })["id"])
    assert view["error"] == MISSING_COLUMNS.format(names="b")

    # 使う人の部品のエラーは種類も出し, 公開のモデルのエラーは決まった文にする
    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("mat1 and mat2")

    with monkeypatch.context() as patch:
        patch.setattr(ml_inference, "measure_layers", broken)
        view = waited(client, start(client, own)["id"])
        assert view["error"] == "RuntimeError: mat1 and mat2"
        view = waited(client, start(client, {
            **public, "model": {"name": "a/b"}
        })["id"])
        assert view["error"].startswith(f"{jobs.NOT_MEASURED}。")
        assert "mat1" not in view["error"]

    # 公開のモデルのファイルを読めないとき. 理由の分かる文なら, そのまま伝える
    told = "このファイルは開けません。"
    for error, wanted in ((OSError(5, "Input/output error"), jobs.NOT_READ),
                          (OSError(told), told)):
        def unread(*_: Any, error: Exception = error, **__: Any) -> Any:
            raise error

        with monkeypatch.context() as patch:
            patch.setattr(ml_inference, "measure_layers", unread)
            view = waited(client, start(client, public)["id"])
        assert wanted in view["error"]
        assert "Input" not in view["error"]

    # 保存できない場所. 書きかけのファイルも残さない
    def full(self: Path, *_: Any) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ml_inference, "measure_layers", Spied(written([1.0])))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", full)
        view = waited(client, start(client, own)["id"])
    assert view["error"] == jobs.NOT_SAVED.format(place=tmp_path / "home")
    assert kept_files(tmp_path) == []
