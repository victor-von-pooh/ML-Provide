"""
数値の配列の推論パッケージ (出力の形 array) の, 予測の値の単位と, 1 件ごとの
入力, 正解, 予測, 差のテスト

チャンネルは 2 つで, 単位を大きく変える (300 前後と 0.01 前後). 1 つだと,
元の単位に戻す軸やチャンネルを間違えても正しく見えるため
"""
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data

from ml_provide import api, array_items, value_units
from ml_provide.app import create_app
from ml_provide.briefs import (
    ARRAY_LOOK_NEXT,
    ARRAY_NEXT,
    OUTPUT_REFERENCE,
    OUTPUT_UNCOMPARED,
    TRUTH_REFERENCE,
    unscaled_brief,
)
from ml_provide.value_units import (
    NEEDLESS_SCALE,
    UNIT_NOTES,
    with_value_unit,
)

# テストで使うトークン
TOKEN = "test-token"

# 1 件の縦と横 (違う数にして, 軸の取り違えに気付けるようにする)
HEIGHT, WIDTH = 6, 5

# チャンネルごとの中心と幅
CENTERS = np.array([300.0, 0.0])
SCALES = np.array([20.0, 0.01])

# モデルの出力のずれ (標準化した値で, チャンネルごと)
SHIFTS = np.array([0.5, -1.0])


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


def fields(count: int, seed: int) -> np.ndarray:
    """
    単位の違う 2 チャンネルの場を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    values: np.ndarray
        (件数, 2, 縦, 横) の float32
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, 2, HEIGHT, WIDTH))
    values = CENTERS[:, None, None] + SCALES[:, None, None] * noise

    return values.astype(np.float32)


def write_parts(
    root: Path, last: bool = False, cells: int = 1
) -> dict[str, str]:
    """
    推論パッケージの元になる, モデルの定義, データセット, 重みを書く関数

    正解は入力と同じ場にし, モデルは標準化した入力に, チャンネルごとに違う
    ずれを足して返す. 正しいチャンネルの幅で戻せば, 誤差はずれと幅の積になる

    Parameters
    ----------
    root: Path
        書くディレクトリ
    last: bool = False
        チャンネルを最後の軸に置くか (省くと先頭)
    cells: int = 1
        格子を粗くして学習するなら, 軸ごとに 1 つにまとめる点の数

    Returns
    ----------
    parts: dict[str, str]
        推論パッケージを作る API の spec, dataset, weights
    """
    root.mkdir(parents=True, exist_ok=True)
    values = fields(24, 0)
    if last:
        values = np.moveaxis(values, 1, -1)
    np.savez(root / "fields.npz", x=values, y=values)
    recipe = {
        "target": "target", "task": "regression", "steps": [],
        "item_steps": [
            *([{"op": "coarsen_array", "cells": cells}] if cells > 1 else []),
            {"op": "standardize_array"},
        ],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "fields.npz"), recipe, root / "dataset")

    # 幅 1 の畳み込みで, 入力をそのまま通してずれだけを足す
    spec = {
        "format_version": 1,
        "inputs": {
            "x": {"shape": [2, 2, HEIGHT // cells, WIDTH // cells]}
        },
        "nodes": {
            "shift": {"unit": "nn.Conv2d",
                      "params": {"in_channels": 2, "out_channels": 2,
                                 "kernel_size": 1},
                      "inputs": "x"},
        },
        "outputs": {"y": "shift"},
    }
    (root / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    torch.save({"nodes.shift.weight": torch.eye(2)[:, :, None, None],
                "nodes.shift.bias": torch.tensor(SHIFTS).float()},
               root / "w.pt")
    parts = {"spec": str(root / "model.yaml"), "dataset": str(root / "dataset"),
             "weights": str(root / "w.pt")}

    return parts


def create(
    client: TestClient, parts: dict[str, str], scale: Any, name: str = "m"
) -> dict[str, Any]:
    """
    推論パッケージを作る画面と同じ API で, 推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    parts: dict[str, str]
        write_parts の値
    scale: Any
        target_scale (train, チャンネルごとの center と scale, None)
    name: str = "m"
        推論パッケージの名前

    Returns
    ----------
    bundle: dict[str, Any]
        登録した推論パッケージ
    """
    response = client.post("/api/bundles/create", json={
        **parts, "name": name, "form": "array", "target_scale": scale
    })
    assert response.status_code == 201, response.text
    bundle: dict[str, Any] = response.json()

    return bundle


def infer(
    client: TestClient, bundle: dict[str, Any], source: Path,
    options: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    推論して結果を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: dict[str, Any]
        推論パッケージ
    source: Path
        推論するデータ
    options: Optional[dict[str, Any]] = None
        読み込みの設定

    Returns
    ----------
    result: dict[str, Any]
        結果
    """
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(source), "options": options}
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()

    return result


def predicted(
    client: TestClient, result: dict[str, Any], row: int
) -> np.ndarray:
    """
    結果の行の, 書き出した予測の配列を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result: dict[str, Any]
        結果
    row: int
        行の位置

    Returns
    ----------
    values: np.ndarray
        予測 (学習のデータと同じ軸の並び)
    """
    response = client.get(f"/api/results/{result['id']}/artifacts/{row}/file")
    assert response.status_code == 200, response.text
    values: np.ndarray = np.load(io.BytesIO(response.content))

    return values


def rewrite(file: Path, **values: np.ndarray) -> None:
    """
    推論した後に, データのファイルを書き換える関数

    Parameters
    ----------
    file: Path
        .npz か .npy のファイル
    **values: np.ndarray
        入れる配列 (.npy は 1 つだけ)

    Returns
    ----------
    None
    """
    if file.suffix == ".npy":
        np.save(file, *values.values())
    else:
        np.savez(file, **values)
    # 時刻の粗い環境でも, 結果を作った時刻より必ず新しくする
    later = time.time() + 60
    os.utime(file, (later, later))


def arrays(
    client: TestClient, result: dict[str, Any], row: int, **query: Any
) -> dict[str, Any]:
    """
    結果の 1 件の, 入力か, 正解と予測と差を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result: dict[str, Any]
        結果
    row: int
        行の位置
    **query: Any
        side, channel, slice

    Returns
    ----------
    view: dict[str, Any]
        API の返り値
    """
    response = client.get(
        f"/api/results/{result['id']}/arrays/{row}", params=query
    )
    assert response.status_code == 200, response.text
    view: dict[str, Any] = response.json()

    return view


def learned(client: TestClient, place: Path) -> dict[str, Any]:
    """
    作る画面で選んだ場所の, 学習の記録から分かる正解の標準化を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    place: Path
        実験のフォルダか重みのファイル

    Returns
    ----------
    found: dict[str, Any]
        API の array_scale
    """
    response = client.get(
        "/api/experiments/verdict", params={"path": str(place)}
    )
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()["array_scale"]

    return found


def write_run(
    root: Path, parts: dict[str, str], scale: Any, correct: int = 95
) -> Path:
    """
    学習のコードが残す実験のフォルダ (重み, 比べる相手との評価, 中の推論
    パッケージの説明) を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    parts: dict[str, str]
        write_parts の値
    scale: Any
        実験の中の推論パッケージが持つ target_scale
    correct: int = 95
        評価の 100 件のうち, モデルが正解した件 (比べる相手は 40 件)

    Returns
    ----------
    run: Path
        実験のフォルダ
    """
    run = root / "outputs" / "fields" / "2026-01-01" / "00-00-00"
    (run / "inference").mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    (run / "final_model.pt").write_bytes(Path(parts["weights"]).read_bytes())
    (run / "inference" / "inference.yaml").write_text(yaml.safe_dump({
        "output": {"form": "array"}, "model": {"target_scale": scale},
    }), encoding="utf-8")
    (run / "evaluations").mkdir()
    (run / "evaluations" / "trivial_test.json").write_text(json.dumps({
        "name": "trivial_test", "split": "test", "kind": "table", "x": None,
        "columns": ["rows", "correct", "trivial_correct", "trivial_answer"],
        "rows": [{"rows": 100, "correct": correct, "trivial_correct": 40,
                  "trivial_answer": "平均"}],
        "description": None, "baseline": "いつも平均", "guard": False,
        "epoch": 1, "created_at": "2026-01-01T09:00:00+09:00",
    }), encoding="utf-8")

    return run


@pytest.mark.parametrize("last", [False, True])
def test_scale_is_restored_by_channel(
    tmp_path: Path, client: TestClient, last: bool
) -> None:
    """
    学習用の正解から戻した予測が, チャンネルごとの元の単位になることを,
    チャンネルが先頭の軸の配列と, 最後の軸の配列で確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    last: bool
        チャンネルを最後の軸に置くか

    Returns
    ----------
    None
    """
    parts = write_parts(tmp_path / "parts", last)
    described = client.get(
        "/api/datasets/describe", params={"path": parts["dataset"]}
    ).json()
    assert described["array_target"] == {
        "name": "y", "shape": [2, HEIGHT, WIDTH], "channels": ["y0", "y1"]
    }

    bundle = create(client, parts, "train")
    assert bundle["value_unit"] == "original"
    assert bundle["unit_note"] is None
    values = fields(5, 1)
    placed = np.moveaxis(values, 1, -1) if last else values
    np.savez(tmp_path / "test.npz", x=placed, y=placed)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "original"
    assert result["unit_note"] is None

    # 正解と入力は同じ場なので, 差はチャンネルごとのずれと幅の積になる
    scale = yaml.safe_load(
        (Path(bundle["path"]) / "inference.yaml").read_text(encoding="utf-8")
    )["model"]["target_scale"]["scale"]
    assert scale == pytest.approx(SCALES, rel=0.2)
    diff = predicted(client, result, 2) - placed[2]
    for channel in (0, 1):
        part = diff[..., channel] if last else diff[channel]
        shift = SHIFTS[channel] * scale[channel]
        assert part == pytest.approx(
            np.full((HEIGHT, WIDTH), shift), rel=0.02, abs=abs(shift) * 0.02
        )
    assert any("RMSE は" in point for point in result["brief"]["points"])
    # 結論には, 単位の違いに気付ける値の範囲を, チャンネルごとに残す
    assert any(
        "予測の値の範囲は、y0 が" in text for text in result["sentences"]
    )


def test_written_scale_is_used_in_channel_order(
    tmp_path: Path, client: TestClient
) -> None:
    """
    画面で書いた, チャンネルの順の中心と幅で戻すことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    bundle = create(client, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    assert bundle["value_unit"] == "original"
    values = fields(3, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    high, low = predicted(client, result, 0)
    assert high.mean() == pytest.approx(310, abs=20)
    assert np.abs(low).max() < 0.1


def test_unscaled_prediction_is_warned(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化して学習した実験から, 元の単位に戻さずに作った推論パッケージと結果
    に, 標準化されたままの値だという注意が出て, 正解と比べた数を使わない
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
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "standardized"
    assert bundle["unit_note"] == UNIT_NOTES["standardized"]
    assert "標準化されたままの値" in bundle["unit_note"]["text"]
    # 直し方は, 押すボタンと選ぶ欄の名前まで書く
    for name in ("推論パッケージを足す", "学習の結果から作る", "予測の値の単位"):
        assert f"「{name}」" in bundle["unit_note"]["next"]

    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "standardized"
    assert result["unit_note"] == UNIT_NOTES["standardized"]
    # 学習のときの評価が良くても, 値を使えないので判定できないにする
    brief = result["brief"]
    assert result["experiment_verdict"]["level"] == "good"
    assert (brief["verdict"], brief["level"]) == ("unknown", "unknown")
    assert brief["reason"].startswith("予測が標準化されたままの値なので")
    assert "「予測の値の単位」" in brief["next"]
    assert not any("RMSE は" in point for point in brief["points"])

    # 単位を残す前に推論した結果も, 推論パッケージから見分ける
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    assert meta.pop("value_unit") == "standardized"
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    again = client.get(f"/api/results/{result['id']}").json()
    assert again["value_unit"] == "standardized"
    assert again["brief"]["level"] == "unknown"
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["level"] == "unknown"


def test_unscaled_result_is_not_judged_by_training(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化されたままの予測の判定を灰にした結果では, 正解の配列が無くても形が
    違っても, 学習のときの評価で判定したとは言わず, その数を判定に使った数に
    しないことを確かめる関数. 学習のときの評価が比べる相手に負けていれば, 赤の
    ままにし, 判定に使ったと言う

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
    parts = write_parts(tmp_path / "parts")
    scale = {"center": CENTERS.tolist(), "scale": SCALES.tolist()}
    values = fields(4, 1)
    for name, truth in (("none", {}), ("shape", {"y": values[..., :3]}),
                        ("same", {"y": values})):
        np.savez(tmp_path / f"{name}.npz", x=values, **truth)

    briefs = {}
    for level, correct in (("good", 95), ("bad", 10)):
        run = write_run(tmp_path / level, parts, scale, correct)
        bundle = create(client, {**parts, "weights": str(run)}, None, level)
        for name in ("none", "shape", "same"):
            result = infer(client, bundle, tmp_path / f"{name}.npz")
            assert result["experiment_verdict"]["level"] == level
            briefs[level, name] = result["brief"]

    for (level, name), brief in briefs.items():
        text = "\n".join([brief["reason"], *brief["points"]])
        roles = [item["role"] for item in brief["measures"]]
        assert brief["points"][0].startswith("予測が標準化されたままの値なので")
        if name != "same":
            assert "正解と比べていません" in text
            # 保存し直しても比べられないので, 比べるための直し方を出さない
            assert "比べるときは" not in text
        if level == "good":
            assert brief["level"] == "unknown"
            assert brief["next"] == UNIT_NOTES["standardized"]["next"]
            assert TRUTH_REFERENCE not in text and "basis" not in brief
            assert roles and set(roles) == {"other"}
        else:
            assert (brief["level"], brief["verdict"]) == ("bad", "unreliable")
            assert "学び直してください" in brief["next"]
            assert not brief["reason"].startswith("予測が標準化された")
            assert (TRUTH_REFERENCE in text) == (name != "same")
            assert roles[0] == "basis"

    # 正解と比べた記録の無い前の結果の, 学習のときの評価で判定したという文
    old = {"level": "good", "points": [OUTPUT_REFERENCE], "next": "a"}
    found = unscaled_brief(old, {"value_unit": "standardized"})
    assert found["points"][1:] == [OUTPUT_UNCOMPARED]


def test_result_opens_without_the_unit(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単位を残す前に推論した結果で, 単位を見分けるときにエラーになっても, 結果の
    画面と一覧を開けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    del meta["value_unit"]
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    asked = []

    def broken(*given: Any) -> None:
        """
        単位を見分ける関数の代わりに, エラーにする関数

        Parameters
        ----------
        given: Any
            元の関数の引数
        """
        asked.append(given)
        raise RuntimeError("壊れた記録")

    monkeypatch.setattr(value_units, "value_unit", broken)
    opened = client.get(f"/api/results/{result['id']}")
    assert opened.status_code == 200 and asked
    assert (opened.json()["value_unit"], opened.json()["unit_note"]) == (
        None, None
    )
    listed = client.get("/api/results")
    assert [item["id"] for item in listed.json()] == [result["id"]]


def test_unknown_training_is_noted(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化して学習したかが分からない推論パッケージでは, 言い切らずに断り,
    正解と比べた数は残すことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    bundle = create(client, parts, None)
    assert bundle["value_unit"] == "unsure"
    assert bundle["unit_note"] == UNIT_NOTES["unsure"]
    assert "標準化して学習したモデルなら" in bundle["unit_note"]["text"]
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    points = result["brief"]["points"]
    assert points[0] == UNIT_NOTES["unsure"]["text"]
    assert any("RMSE は" in point for point in points)


def test_plain_training_needs_no_note(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化せずに学習した実験 (平均 0 と標準偏差 1 を渡す学習のコード) から,
    戻さずに作った推論パッケージは, 元の単位の値として扱い, 注意を出さない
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
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": [0.0, 0.0], "scale": [1.0, 1.0]
    })
    assert learned(client, run)["state"] == "plain"
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "original"
    assert bundle["unit_note"] is None
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "original"
    assert result["unit_note"] is None
    # 学習のときの評価の判定をそのまま使い, 正解と比べた数も出す
    assert result["brief"]["level"] == "good"
    assert any("RMSE は" in point for point in result["brief"]["points"])


def test_plain_training_is_not_restored(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化せずに学習したと分かっている実験から, 戻す値を付けて作ろうとすると,
    理由と直し方を伝えて断り, 何も残さないことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    plain = {"center": [0.0, 0.0], "scale": [1.0, 1.0]}
    run = write_run(tmp_path, parts, plain)
    body = {**parts, "weights": str(run), "name": "m", "form": "array"}
    for scale in ("train", {"center": CENTERS.tolist(),
                            "scale": SCALES.tolist()}):
        response = client.post(
            "/api/bundles/create", json={**body, "target_scale": scale}
        )
        assert response.status_code == 400
        assert response.json()["detail"] == NEEDLESS_SCALE
    assert client.get("/api/bundles").json() == []
    assert not list((tmp_path / "home").glob("bundles/*"))

    # 値の変わらない 0 と 1 は, 学習のコードと同じ書き方なので断らない
    bundle = create(client, {**parts, "weights": str(run)}, plain)
    assert bundle["value_unit"] == "original"


def test_needlessly_restored_bundle_is_warned(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    標準化せずに学習したモデルに戻す値を付けた推論パッケージ (断る前に作った
    ものなど) では, 元の単位と言わずに注意と直し方を出し, 正解と比べた数を
    出さず, 判定しないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": [0.0, 0.0], "scale": [1.0, 1.0]
    })
    monkeypatch.setattr(api, "needless_scale", lambda *_: False)
    bundle = create(client, {**parts, "weights": str(run)}, "train")
    assert bundle["value_unit"] == "rescaled"
    assert bundle["unit_note"] == UNIT_NOTES["rescaled"]
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["unit_note"] == UNIT_NOTES["rescaled"]
    brief = result["brief"]
    assert result["experiment_verdict"]["level"] == "good"
    assert brief["level"] == "unknown"
    assert brief["reason"].startswith("標準化せずに学習したモデルの予測に")
    assert brief["next"] == UNIT_NOTES["rescaled"]["next"]
    assert not any("RMSE は" in point for point in brief["points"])
    # 1 件ずつ見るときも, 差と誤差を出さない
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"target", "prediction"}
    assert view["note"].startswith("標準化せずに学習したモデルの予測に")
    assert "rmse" not in result["columns"]


def test_other_outputs_are_left_alone(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数値の配列でない推論パッケージと結果には, 値の単位も注意も付かず, 要約も
    元のままなことを確かめる関数. 一覧では, 単位を見分けるためのファイルも
    読まない (推論パッケージが多いと, 一覧が遅くなるため)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    asked: list[Any] = []
    monkeypatch.setattr(api, "bundle_unit", asked.append)
    added = client.post("/api/samples").json()
    assert len(client.get("/api/bundles").json()) == len(added)
    assert asked == []
    assert {"class", "value"} <= {
        bundle["description"]["output"]["form"] for bundle in added
    }
    for bundle in added:
        assert (bundle["value_unit"], bundle["unit_note"]) == (None, None)
        result = infer(client, bundle, Path(bundle["sample_input"]))
        assert (result["value_unit"], result["unit_note"]) == (None, None)

    # 値の単位を持たない中身は, 同じものをそのまま返す
    brief = {"level": "good", "points": ["a"], "next": "b"}
    assert unscaled_brief(brief, {}) is brief
    assert unscaled_brief(brief, {"value_unit": "original"}) is brief
    for form in ("value", "class", "image", "text", None):
        meta = {"output_form": form, "bundle": {"path": str(tmp_path)}}
        assert with_value_unit(meta, None) is meta


def test_learned_scale_is_read_from_the_run(
    tmp_path: Path, client: TestClient
) -> None:
    """
    作る画面で選んだ実験の記録から, 標準化して学習したかと, 使った値を返す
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
    parts = write_parts(tmp_path / "parts")
    unknown = {"state": "unknown", "center": None, "scale": None}

    # 標準化して学習した実験は, フォルダでも重みのファイルでも, 使った値まで
    scale = {"center": CENTERS.tolist(), "scale": SCALES.tolist()}
    run = write_run(tmp_path / "scaled", parts, scale)
    for place in (run, run / "final_model.pt"):
        assert learned(client, place) == {"state": "scaled", **scale}

    # 1 つでも標準化したチャンネルがあれば, 標準化した実験
    part = {"center": [0.0, 0.0], "scale": [1.0, 0.01]}
    run = write_run(tmp_path / "part", parts, part)
    assert learned(client, run) == {"state": "scaled", **part}

    # 戻す値を渡していない実験は, 標準化しなかったとは言い切らない
    run = write_run(tmp_path / "unstated", parts, None)
    assert learned(client, run) == {**unknown, "state": "unstated"}
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "unsure"

    # 記録の無い重み, 無い場所, 読めない値, 配列でない推論パッケージの実験
    assert learned(client, Path(parts["weights"])) == unknown
    assert learned(client, tmp_path / "none") == unknown
    for number, broken in enumerate((
        {"center": [0.0], "scale": [1.0, 1.0]}, {"center": 0.0, "scale": 1.0},
        {"center": ["a"], "scale": [1.0]}, "train",
    )):
        run = write_run(tmp_path / f"broken{number}", parts, broken)
        assert learned(client, run) == unknown
    (run / "inference" / "inference.yaml").write_text(yaml.safe_dump({
        "output": {"form": "value"}, "model": {"target_scale": scale},
    }), encoding="utf-8")
    assert learned(client, run) == unknown


def test_missing_truth_points_to_no_absent_field(
    tmp_path: Path, client: TestClient
) -> None:
    """
    正解の名前が学習のときと違うファイルの結果で, 比べていない理由と,
    画面に無い欄を指さない直し方を出すことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    np.savez(tmp_path / "renamed.npz", x=values, truth=values)
    result = infer(client, bundle, tmp_path / "renamed.npz")
    points = [
        point for point in result["brief"]["points"]
        if "正解と比べていません" in point
    ]
    assert len(points) == 1
    assert "保存し直してください。" in points[0]
    assert "読み込みの設定" not in points[0]


@pytest.mark.parametrize("last", [False, True])
def test_items_are_shown_in_original_units(
    tmp_path: Path, client: TestClient, last: bool
) -> None:
    """
    1 件ごとの入力, 正解, 予測, 差が, チャンネルごとの元の単位で, 縦と横を
    取り違えずに並ぶことを, チャンネルが先頭の軸の配列と, 最後の軸の配列で
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    last: bool
        チャンネルを最後の軸に置くか

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts", last), "train")
    values = fields(5, 1)
    truth = values.copy()
    # 件 3 の 1 つ目のチャンネルと, 件 4 の 2 つ目のチャンネルに, 1 か所だけ
    # 大きな外れを作る
    truth[3, 0, 4, 1] += 500
    truth[4, 1, 2, 3] -= 5
    x, y = (np.moveaxis(item, 1, -1) if last else item
            for item in (values, truth))
    np.savez(tmp_path / "test.npz", x=x, y=y)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["output_array"]["channels"] == ["y0", "y1"]
    assert result["truth_metric"]["rows"] == 5
    assert result["truth_metric"]["reason"] is None
    assert result["brief"]["next"] == ARRAY_NEXT

    for channel, row, place in ((0, 3, [4, 1]), (1, 4, [2, 3])):
        given = arrays(client, result, row, side="input", channel=channel)
        view = arrays(client, result, row, channel=channel)
        assert (given["note"], view["note"]) == (None, None)
        assert view["name"] == f"x[{row}]"
        assert set(given["panels"]) == {"input"}
        assert set(view["panels"]) == {"target", "prediction", "diff"}
        shown = {**given["panels"], **view["panels"]}
        # 軸の並びによらず (チャンネル, 縦, 横) で見せる
        for panel in shown.values():
            assert panel["shape"] == [2, HEIGHT, WIDTH]
        own = predicted(client, result, row)
        own = (np.moveaxis(own, -1, 0) if last else own)[channel]
        diff = own.astype(np.float64) - truth[row, channel]
        for name, expected in (
            ("input", values[row, channel]), ("target", truth[row, channel]),
            ("prediction", own), ("diff", diff),
        ):
            assert np.array(shown[name]["values"]) == pytest.approx(
                expected, rel=1e-4, abs=np.abs(diff).max() * 1e-4
            )

        # 誤差は見ているチャンネルの値で, 差が最も大きい所は作った外れの所
        assert view["errors"]["rmse"] == pytest.approx(
            np.sqrt((diff ** 2).mean()), rel=1e-4
        )
        assert view["errors"]["mae"] == pytest.approx(
            np.abs(diff).mean(), rel=1e-4
        )
        assert view["gap"]["place"] == place
        assert view["gap"]["diff"] == pytest.approx(
            diff[tuple(place)], rel=1e-4
        )

        # 件の一覧の, そのチャンネルの誤差の大きい順の先頭も同じ件
        rows = client.get(
            f"/api/results/{result['id']}/rows",
            params={"sort": f"rmse:y{channel}", "descending": True}
        ).json()
        assert rows["rows"][0]["index"] == row
        assert rows["rows"][0][f"rmse:y{channel}"] == pytest.approx(
            view["errors"]["rmse"], rel=1e-4
        )


def test_fine_truth_is_shown_on_the_coarse_grid(
    tmp_path: Path, client: TestClient
) -> None:
    """
    格子を粗くして学習した推論パッケージでは, 元の細かい格子の正解も同じ割合で粗く
    して予測の横に並べ, 後から書き換えた正解は並べないことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts", cells=2), "train")
    values, truth = fields(3, 1), fields(3, 2)
    file = tmp_path / "test.npz"
    np.savez(file, x=values, y=truth)
    result = infer(client, bundle, file)
    given = arrays(client, result, 1, side="input")
    assert given["panels"]["input"]["shape"] == [2, HEIGHT, WIDTH]

    # 縦と横の 2 点ずつの平均. 横の余る 1 点は使わない
    coarse = truth[1, 0, :, :4].reshape(3, 2, 2, 2).mean(axis=(1, 3))
    own = predicted(client, result, 1)[0]
    view = arrays(client, result, 1)
    assert view["note"] is None
    for name, expected in (
        ("target", coarse), ("prediction", own), ("diff", own - coarse)
    ):
        assert view["panels"][name]["shape"] == [2, 3, 2]
        assert np.array(view["panels"][name]["values"]) == pytest.approx(
            expected, abs=1e-3
        )
    assert view["errors"]["rmse"] == pytest.approx(
        np.sqrt(((own - coarse) ** 2).mean()), rel=1e-3
    )

    # 粗くすると同じ値になる書き換えにも, 元の格子の値の範囲で気付く
    changed = truth.copy()
    changed[1, 0, 0, 0] += 100
    changed[1, 0, 0, 1] -= 100
    np.savez(file, x=values, y=changed)
    os.utime(file, (1, 1))
    view = arrays(client, result, 1)
    assert set(view["panels"]) == {"prediction"}
    assert view["note"] == array_items.CHANGED.format(what="正解")


def test_unscaled_items_have_no_errors(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化されたままの予測では, 正解と予測を並べるだけで, 差も誤差も出さず,
    件の一覧と CSV にも誤差の列が無く, 誤差で並べ替えられないことを確かめる
    関数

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
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    bundle = create(client, {**parts, "weights": str(run)}, None)
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "standardized"
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"target", "prediction"}
    assert view["note"].startswith("予測が標準化されたままの値なので")
    assert set(view["errors"].values()) == {None}
    assert view["gap"] is None
    # 誤差の列が無くても, 推論した後に変わった正解は並べない
    np.savez(tmp_path / "test.npz", x=values, y=values + 5)
    os.utime(tmp_path / "test.npz", (1, 1))
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"prediction"}
    assert view["note"] == array_items.CHANGED.format(what="正解")

    # 値の範囲の列は残し, 誤差の列だけが無い
    base = f"/api/results/{result['id']}"
    text = client.get(f"{base}/download").content.decode("utf-8-sig")
    for columns in (result["columns"], text.splitlines()[0].split(",")):
        assert {"path", "min", "target_min"} <= set(columns)
        assert not [
            name for name in columns
            if name.startswith(("rmse", "mae", "relative_l2"))
        ]
    assert client.get(
        f"{base}/rows", params={"sort": "rmse"}
    ).status_code == 400

    # 標準化したかが分からない結果は, 正しい値のこともあるので残す
    unsure = infer(client, create(client, parts, None), tmp_path / "test.npz")
    assert unsure["value_unit"] == "unsure"
    assert "rmse:y0" in unsure["columns"]
    assert "diff" in arrays(client, unsure, 0)["panels"]


@pytest.mark.parametrize("unit", ["standardized", "rescaled", "original"])
@pytest.mark.parametrize("recorded", [False, True])
def test_errors_of_old_results_are_hidden(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch,
    unit: str, recorded: bool
) -> None:
    """
    誤差の列を残していた前の結果を開いても, 元の単位の値でなければ誤差の列が
    無く, 誤差で並べ替えられず, CSV にも出ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    unit: str
        予測の値の単位
    recorded: bool
        結果が単位を持つか (単位を残す前の結果は持たない)

    Returns
    ----------
    None
    """
    parts = write_parts(tmp_path / "parts")
    scale = {"center": [0.0, 0.0], "scale": [1.0, 1.0]} if (
        unit == "rescaled"
    ) else {"center": CENTERS.tolist(), "scale": SCALES.tolist()}
    run = write_run(tmp_path, parts, scale)
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    with monkeypatch.context() as patch:
        # 列を除く前のアプリと, 余分に戻す値を断る前のアプリの代わり
        patch.setattr(api, "without_errors", lambda frame, _: frame)
        patch.setattr(api, "needless_scale", lambda *_: False)
        bundle = create(
            client, {**parts, "weights": str(run)},
            None if unit == "standardized" else "train"
        )
        result = infer(client, bundle, tmp_path / "test.npz")
    root = tmp_path / "home" / "results" / result["id"]
    # 数として読み直すと変わる欄を入れておく
    table = (root / "predictions.csv").read_text(encoding="utf-8-sig")
    header, first = table.splitlines()[:2]
    lowest = first.split(",")[header.split(",").index("min")]
    (root / "predictions.csv").write_text(
        table.replace(lowest, "1.50"), encoding="utf-8-sig"
    )
    written = (root / "predictions.csv").read_bytes()
    if not recorded:
        meta = yaml.safe_load((root / "result.yaml").read_text("utf-8"))
        assert meta.pop("value_unit") == unit
        (root / "result.yaml").write_text(
            yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8"
        )

    base = f"/api/results/{result['id']}"
    opened = client.get(base).json()
    assert opened["value_unit"] == unit
    rows = client.get(f"{base}/rows").json()
    ordered = client.get(f"{base}/rows", params={"sort": "rmse:y0"})
    file = client.get(f"{base}/download")
    assert file.headers["content-type"] == "text/csv; charset=utf-8"
    assert file.headers["content-disposition"] == (
        f'attachment; filename="predictions-{result["id"]}.csv"'
    )
    old, new = (
        pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", dtype=str,
                    keep_default_na=False)
        for content in (written, file.content)
    )
    errors = [
        name for name in old.columns
        if name.split(":")[0] in array_items.ERROR_NAMES
    ]
    assert "rmse" in errors and "rmse:y0" in errors
    if unit == "original":
        assert set(errors) <= set(opened["columns"]) & set(rows["columns"])
        assert ordered.status_code == 200 and file.content == written
        return
    for columns in (opened["columns"], rows["columns"], rows["rows"][0]):
        assert not set(errors) & set(columns)
        assert {"path", "min", "target_min"} <= set(columns)
    assert ordered.status_code == 400
    # 他の欄は, 元の文字のまま
    assert file.content.startswith(b"\xef\xbb\xbf")
    pd.testing.assert_frame_equal(new, old.drop(columns=errors))


def test_items_without_truth(tmp_path: Path, client: TestClient) -> None:
    """
    正解の無いデータでは, 入力と予測だけを並べ, 比べていない理由を結論と
    同じ文で出すことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    np.savez(tmp_path / "alone.npz", x=values)
    result = infer(client, bundle, tmp_path / "alone.npz")
    assert result["truth_metric"]["value"] is None
    assert result["brief"]["next"] == ARRAY_LOOK_NEXT
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"prediction"}
    assert view["note"] == result["truth_metric"]["reason"]
    assert "読み込みの設定" not in view["note"]
    assert any(view["note"] in text for text in result["brief"]["points"])
    assert set(view["errors"].values()) == {None}
    assert view["gap"] is None
    given = arrays(client, result, 0, side="input")
    assert set(given["panels"]) == {"input"} and given["note"] is None


def test_learned_items_are_noted(tmp_path: Path, client: TestClient) -> None:
    """
    学習に使った件を開いたときは, 差と誤差を出し, 外れが小さく出ることがある
    と断ることを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    # 学習に使った件の後ろに, 新しい件を並べる
    values = np.concatenate([fields(24, 0)[:3], fields(2, 1)])
    np.savez(tmp_path / "mixed.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "mixed.npz")
    rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
    used = [row["index"] for row in rows if row["learned"]]
    fresh = [row["index"] for row in rows if not row["learned"]]
    assert (used, fresh) == ([0, 1, 2], [3, 4])
    view = arrays(client, result, used[0])
    assert view["note"] == array_items.LEARNED_NOTE
    assert "diff" in view["panels"] and view["errors"]["rmse"] is not None
    assert arrays(client, result, fresh[0])["note"] is None


def test_changed_data_is_not_shown(
    tmp_path: Path, client: TestClient
) -> None:
    """
    推論した後に書き換えた正解と入力は並べず, 消したデータでは, 予測だけを
    理由と一緒に出すことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(4, 1)
    file = tmp_path / "test.npz"
    np.savez(file, x=values, y=values)
    result = infer(client, bundle, file)
    assert "target" in arrays(client, result, 1)["panels"]

    # 前に読んだデータを使い回さず, 書き換えに気付く
    np.savez(file, x=values, y=values + 5)
    os.utime(file, (1, 1))
    view = arrays(client, result, 1)
    assert set(view["panels"]) == {"prediction"}
    assert view["note"] == array_items.CHANGED.format(what="正解")
    assert "input" in arrays(client, result, 1, side="input")["panels"]

    # 値の範囲が同じで, 並びだけが変わった正解にも, 誤差で気付く
    np.savez(file, x=values, y=values[..., ::-1])
    os.utime(file, (2, 2))
    assert set(arrays(client, result, 1)["panels"]) == {"prediction"}

    # 同じ名前のファイルに別の入力を入れ直した
    np.savez(file, x=fields(4, 2), y=values)
    os.utime(file, (3, 3))
    given = arrays(client, result, 1, side="input")
    assert given["panels"] == {}
    assert given["note"] == array_items.CHANGED.format(what="入力")

    # データを消しても, 予測は見られる
    file.unlink()
    view = arrays(client, result, 1)
    assert set(view["panels"]) == {"prediction"}
    assert "見つからない" in view["note"]
    given = arrays(client, result, 1, side="input")
    assert given["panels"] == {} and "見つからない" in given["note"]


def test_rewritten_items_are_noted(
    tmp_path: Path, client: TestClient
) -> None:
    """
    推論した後に, 値の範囲が同じ別の件に替わったファイルでは, 並べた上で,
    推論したときと同じかを確かめられないと断ることを確かめる関数. 誤差で同じと
    分かる正解と, 書き換えていないファイルには断りを付けない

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
    notes = {
        what: array_items.REWRITTEN.format(what=what)
        for what in ("入力", "正解")
    }
    parts = write_parts(tmp_path / "parts")
    bundle = create(client, parts, "train")
    # 件 1 は, 件 0 の上下を返したもの (値の範囲が同じ)
    one = fields(1, 1)
    values = np.concatenate([one, one[:, :, ::-1]])
    file = tmp_path / "test.npz"
    np.savez(file, x=values, y=values)
    result = infer(client, bundle, file)
    assert arrays(client, result, 0)["note"] is None
    assert arrays(client, result, 0, side="input")["note"] is None

    # 件の順を入れ替えた. 正解は, 誤差が合わないので並べない
    rewrite(file, x=values[::-1], y=values[::-1])
    given = arrays(client, result, 0, side="input")
    assert set(given["panels"]) == {"input"}
    assert given["note"] == notes["入力"]
    assert arrays(client, result, 0)["note"] == array_items.CHANGED.format(
        what="正解"
    )
    # 入力だけを上下に返した. 正解は, 誤差が合うので断らない
    rewrite(file, x=values[:, :, ::-1], y=values)
    assert arrays(client, result, 0, side="input")["note"] == notes["入力"]
    view = arrays(client, result, 0)
    assert "diff" in view["panels"] and view["note"] is None

    # フォルダでは, 書き換えた件だけを断る
    root = tmp_path / "fresh"
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        for index, value in enumerate(values):
            np.save(root / name / f"{index}.npy", value)
    result = infer(client, bundle, root)
    rewrite(root / "inputs" / "0.npy", x=values[1])
    assert [arrays(client, result, row, side="input")["note"]
            for row in (0, 1)] == [notes["入力"], None]

    # 学習に使った件は, 誤差の記録が無いので正解も断る
    used = fields(24, 0)[:1]
    np.savez(file, x=used, y=used)
    result = infer(client, bundle, file)
    assert arrays(client, result, 0)["note"] == array_items.LEARNED_NOTE
    rewrite(file, x=used, y=used[:, :, ::-1])
    view = arrays(client, result, 0)
    assert "diff" in view["panels"]
    assert view["note"] == f"{array_items.LEARNED_NOTE}{notes['正解']}"

    # 元の単位の値でない結果も, 誤差の記録が無い
    run = write_run(tmp_path, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    plain = create(client, {**parts, "weights": str(run)}, None, "plain")
    np.savez(file, x=values, y=values)
    result = infer(client, plain, file)
    before = arrays(client, result, 0)["note"]
    rewrite(file, x=values, y=values[::-1])
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"target", "prediction"}
    assert view["note"] == f"{before}{notes['正解']}"

    # 結果を作った時刻が分からなければ, 書き換えられたとは言わない
    assert not array_items.rewritten({}, file, "x[0]")
    assert not array_items.rewritten({"created_at": "不明"}, file, "x[0]")


def test_changed_data_says_what_to_do(
    tmp_path: Path, client: TestClient
) -> None:
    """
    推論した後にデータか推論パッケージが変わって読めないときの文が, 次にする
    ことで終わり, 結果の画面に無い欄を指さないことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    file = tmp_path / "test.npz"
    np.savez(file, x=values, y=values)
    result = infer(client, bundle, file)
    root = tmp_path / "fresh"
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        for index, value in enumerate(values):
            np.save(root / name / f"{index}.npy", value)
    folder = infer(client, bundle, root)

    def said(found: dict[str, Any]) -> list[str]:
        """
        最後の件の入力と出力の, 並べない理由を返す関数

        Parameters
        ----------
        found: dict[str, Any]
            結果

        Returns
        ----------
        notes: list[str]
            入力と出力の順の文
        """
        array_items.LOADED.clear()
        views = [arrays(client, found, 2, side=side)
                 for side in ("input", "output")]
        assert [set(view["panels"]) for view in views] == [
            set(), {"prediction"}
        ]

        return [view["note"] for view in views]

    texts = []
    # 件を減らした, 配列の名前を変えた, 正解だけを減らした
    for changed in (
        {"x": values[:2], "y": values[:2]}, {"given": values, "truth": values},
        {"x": values, "y": values[:2]},
    ):
        rewrite(file, **changed)
        texts += said(result)
    assert "test.npz に配列 x がありません。" in texts[2]
    # 正解の名前だけを変えた, 正解の形だけを変えた
    for truth in ({"truth": values}, {"y": values[..., :3]}):
        rewrite(file, x=values, **truth)
        texts.append(arrays(client, result, 2)["note"])
    # 開いた後に, 件のファイルが壊れた
    arrays(client, folder, 2)
    for name, side in (("inputs", "input"), ("targets", "output")):
        (root / name / "2.npy").write_bytes(b"broken")
        texts.append(arrays(client, folder, 2, side=side)["note"])
        assert f"{name}/2.npy を読めません。" in texts[-1]
        np.save(root / name / "2.npy", values[2])
    # 入力だけを足した
    np.save(root / "inputs" / "9.npy", values[0])
    texts += said(folder)
    assert "9.npy" in texts[-1]
    for text in texts:
        assert text.endswith(f"。{array_items.RESTORE}"), text
        assert "読み込みの設定" not in text and "保存し直" not in text
        assert text.count("ください") == 1

    file.unlink()
    for text in said(result):
        assert text.endswith("元の場所に戻すか、今のデータで推論し直して"
                             "ください。")
    client.delete(f"/api/bundles/{bundle['id']}")
    for text in said(folder):
        assert text.endswith("推論パッケージを登録し直してから、推論し直して"
                             "ください。")


def test_added_items_do_not_shift_inputs(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論した後にフォルダへ件を足して並びがずれても, 前の結果の入力と正解は
    推論した件のままで, 外を指すリンクを読む設定は, 読み込みに渡さないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    root = tmp_path / "fresh"
    values = fields(3, 1)
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        for index in (1, 2):
            np.save(root / name / f"{index}.npy", values[index])
    result = infer(client, bundle, root)
    before = arrays(client, result, 0, side="input")
    assert before["name"] == "inputs/1.npy"
    for name in ("inputs", "targets"):
        np.save(root / name / "0.npy", values[0])
    array_items.LOADED.clear()
    assert arrays(client, result, 0, side="input") == before
    assert "diff" in arrays(client, result, 0)["panels"]

    # 外を指すリンクの先を読まない守りを, 読み込みの中でも外さない
    given: list[dict[str, Any]] = []
    monkeypatch.setattr(
        array_items, "loaded_data",
        lambda bundle, source, options: given.append(options)
    )
    package: Any = object()
    array_items.result_data({
        "source_path": str(root),
        "options": {"follow_links": True, "channels": "first"}
    }, package, "入力")
    assert given == [{"channels": "first"}]


def test_only_inside_the_source_is_read(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    フォルダを推論した結果で, 推論したデータの場所の外を指す正解と入力を
    読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(2, 1)
    root = tmp_path / "fresh"
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        for index, value in enumerate(values):
            np.save(root / name / f"{index}.npy", value)
    result = infer(client, bundle, root)
    assert set(arrays(client, result, 0)["panels"]) == {
        "target", "prediction", "diff"
    }

    # 中を指していたファイルを, 外を指すリンクに替える
    secret = tmp_path / "secret.npy"
    np.save(secret, values[0])
    for name in ("inputs", "targets"):
        (root / name / "0.npy").unlink()
        (root / name / "0.npy").symlink_to(secret)
    array_items.LOADED.clear()
    view = arrays(client, result, 0)
    assert set(view["panels"]) == {"prediction"} and view["note"]
    given = arrays(client, result, 0, side="input")
    assert given["panels"] == {} and given["note"]

    # 外を指すリンクも読む設定で推論した結果でも同じ
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    meta["options"] = {**(meta.get("options") or {}), "follow_links": True}
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    array_items.LOADED.clear()
    assert set(arrays(client, result, 0)["panels"]) == {"prediction"}
    assert arrays(client, result, 0, side="input")["panels"] == {}

    # 結果の記録が外を指すように書き換えられても読まない. 読み込みが断る
    # 前に, 場所だけで断る
    table = tmp_path / "home" / "results" / result["id"] / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    column = meta["truth_metric"]["column"]
    frame[column] = "../secret.npy"
    frame["path"] = "../secret.npy"
    frame.to_csv(table, index=False, encoding="utf-8-sig")
    opened: list[str] = []
    monkeypatch.setattr(
        array_items, "result_data",
        lambda *_: (Spy(opened, "../secret.npy"), None)
    )
    assert set(arrays(client, result, 1)["panels"]) == {"prediction"}
    assert arrays(client, result, 1, side="input")["panels"] == {}
    assert opened == []


class Spy:
    """
    開こうとした場所を覚える, 読んだデータの代わり

    Parameters
    ----------
    opened: list[str]
        開こうとした場所を足す並び
    given: str
        全ての行の入力の場所
    """
    def __init__(self, opened: list[str], given: str) -> None:
        self.opened = opened
        self.frame = pd.DataFrame({"path": [given, given]})
        self.roles = {"path": "path"}
        # 読み込みの記録 (長さをそろえた記録は無い)
        self.source: dict[str, Any] = {}

    def load_item(self, index: int) -> np.ndarray:
        """
        入力を開く関数の代わり

        Parameters
        ----------
        index: int
            行の位置

        Returns
        ----------
        item: np.ndarray
            空の配列
        """
        self.opened.append(str(index))

        return np.zeros((2, HEIGHT, WIDTH), dtype=np.float32)

    def file_loader(self, place: str) -> np.ndarray:
        """
        正解を開く関数の代わり

        Parameters
        ----------
        place: str
            正解の場所

        Returns
        ----------
        item: np.ndarray
            空の配列
        """
        self.opened.append(place)

        return np.zeros((2, HEIGHT, WIDTH), dtype=np.float32)


def test_array_view_requests_are_checked(
    tmp_path: Path, client: TestClient
) -> None:
    """
    無い行, 無いチャンネル, 読めない切り口, 配列でない結果を断ることを確かめる
    関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(2, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    base = f"/api/results/{result['id']}/arrays"
    missing = client.get(f"{base}/9")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "件 9 が見つかりません。"
    assert client.get(f"{base}/0", params={"channel": 2}).status_code == 400
    assert client.get(f"{base}/0", params={"slice": "a"}).status_code == 400
    assert client.get(f"{base}/0", params={"slice": "0"}).status_code == 400
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    meta["output_form"] = "vector"
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    assert client.get(f"{base}/0").status_code == 404
    assert client.get(
        f"/api/results/{result['id']}"
    ).json()["truth_metric"] is None


def test_formula_is_not_compared_with_given_truth() -> None:
    """
    書いた式で求めた値の結果では, 渡したデータに正解があっても並べず, 正解が無いと
    は言わずに, 比べない推論パッケージだと伝えることを確かめる関数. 学習で正解と
    そのまま比べた値は, 「予測する」と同じに扱う

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"path": ["force[0]"], "target": ["moved[0]"]})
    raw = np.zeros((4, 4), dtype=np.float32)
    meta: dict[str, Any] = {
        "output_array": {"channel_axis": None, "channels": ["動いた量"],
                         "target_shape": [1, 4, 4]},
        "formula": {"name": "動いた量", "formula": "F(force)"},
        "has_target": True,
    }
    view = array_items.output_view(meta, frame, 0, None, raw, 0, [])
    assert list(view["panels"]) == ["prediction"]
    assert view["note"] == (
        "この推論パッケージでは正解と比べないので、入力と予測だけを並べています。"
    )
    # 学習のときと同じ形の正解と比べる推論パッケージでは, 正解の無い件だと伝える
    truth = {"data": "target", "compared": "差"}
    for formula in (None, {**meta["formula"], "truth": truth}):
        view = array_items.output_view(
            {**meta, "formula": formula}, frame.drop(columns="target"), 0,
            None, raw, 0, []
        )
        assert view["note"] == "この件には正解がありません。"


def test_formula_compared_in_training_shows_the_gap(
    tmp_path: Path, client: TestClient
) -> None:
    """
    書いた式で求めた値の結果で, 学習で正解とそのまま比べた記録 (truth) があれば正
    解, 予測, 差と誤差を並べ, 記録の無い結果 (記録を残さない ML-Inference の結果
    も) では予測だけを並べることを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values + 1)
    result = infer(client, bundle, tmp_path / "test.npz")
    plain = arrays(client, result, 1)
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    formula = {"name": "動いた量", "formula": "F(force)", "whole": False,
               "seed": None, "sentences": []}
    compared = {**formula, "truth": {"data": "target", "compared": "差"}}

    # 記録のある結果は「予測する」と同じ. 記録の無い結果には, 誤差も無い
    for told, metric in ((compared, meta["truth_metric"]), (formula, None)):
        place.write_text(yaml.safe_dump(
            {**meta, "formula": told, "truth_metric": metric},
            allow_unicode=True
        ), encoding="utf-8")
        view = arrays(client, result, 1)
        if metric is not None:
            assert set(view["panels"]) == {"target", "prediction", "diff"}
            assert view == plain and view["errors"]["rmse"] is not None
        else:
            assert set(view["panels"]) == {"prediction"}
            assert view["note"] == array_items.FORMULA_ITEM
            assert set(view["errors"].values()) == {None}
        given = arrays(client, result, 1, side="input")
        assert set(given["panels"]) == {"input"} and given["note"] is None


def test_gap_outside_the_picture_is_found(tmp_path: Path) -> None:
    """
    間引いた図にも, 今の切り口にも写らない所の外れを, 差が最も大きい所として
    返すことを確かめる関数. チャンネルごとの列が表に無い, チャンネルの多い
    配列の誤差も, 見ているチャンネルの値にする

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    truth = np.zeros((9, 3, 4, 700), dtype=np.float32)
    raw = truth.copy()
    raw[8, 2, 1, 301] = -7
    truth[8, 2, 1, 301] = 1
    raw[1] = 2
    np.savez(tmp_path / "test.npz", y=truth[None])
    channels = [f"c{number}" for number in range(9)]
    meta = {
        "source_path": str(tmp_path / "test.npz"),
        "output_array": {"channel_axis": 0, "channels": channels,
                         "target_shape": list(truth.shape)},
        "truth_metric": {"column": "target"},
    }
    frame = pd.DataFrame({"path": ["x[0]"], "target": ["y[0]"],
                          "rmse": [float(np.sqrt(((raw - truth) ** 2)
                                                 .mean()))]})
    data = Spy([], "x[0]")
    data.file_loader = lambda _: truth  # type: ignore[method-assign]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(array_items, "result_data", lambda *_: (data, None))
        view = array_items.output_view(meta, frame, 0, None, raw, 8, [0])
        other = array_items.output_view(meta, frame, 0, None, raw, 1, [0])
        same = array_items.output_view(meta, frame, 0, None, raw, 0, [0])
    diff = view["panels"]["diff"]
    assert diff["reduced"] and diff["slice"] == [0]
    assert not np.any(diff["values"])
    assert view["gap"] == {"place": [2, 1, 301], "target": 1.0,
                           "prediction": -7.0, "diff": -8.0}
    assert view["errors"]["rmse"] == pytest.approx(8 / np.sqrt(3 * 4 * 700))
    # 正解が全て 0 のチャンネルの相対 L2 誤差は求められない
    assert other["errors"] == {"rmse": 2.0, "mae": 2.0, "relative_l2": None}
    # 予測が正解と同じチャンネルには, 外れた所が無い
    assert same["gap"] is None and same["errors"]["rmse"] == 0


def test_dataset_without_array_target(
    tmp_path: Path, client: TestClient
) -> None:
    """
    正解が数値の配列でないデータセットの説明は array_target が空なことを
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
    (tmp_path / "dataset.yaml").write_text(json.dumps({
        "format_version": 1, "kind": "table", "target": "price"
    }), encoding="utf-8")
    described = client.get(
        "/api/datasets/describe", params={"path": str(tmp_path)}
    ).json()
    assert described["array_target"] is None


def test_each_run_comes_back_as_one_file(
    client: TestClient, tmp_path: Path
) -> None:
    """
    1 回の計算の全ての時刻を 1 つの .npy に並べて渡すと, 予測も計算ごとに 1 つの
    .npy で受け取れる. 時刻ごとの入力と正解も画面に並ぶ
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    source, counts = tmp_path / "flow", [3, 2]
    given = [fields(count, 10 + run) for run, count in enumerate(counts)]
    for side in ("input", "target"):
        (source / side).mkdir(parents=True)
        for run, values in enumerate(given):
            np.save(source / side / f"計算{run}.npy", values)
    result = infer(client, bundle, source)
    assert result["output_runs"] == [
        {"name": "計算0", "steps": 3, "empty": 0},
        {"name": "計算1", "steps": 2, "empty": 0},
    ]

    # 渡したファイルと同じ並びで, 値は時刻ごとの予測と同じ
    for run, rows in enumerate(([0, 1, 2], [3, 4])):
        response = client.get(f"/api/results/{result['id']}/runs/{run}/file")
        assert response.status_code == 200, response.text
        assert f"%E7%AE%97{run}.npy" in response.headers["content-disposition"]
        held = np.load(io.BytesIO(response.content))
        assert held.shape == given[run].shape
        assert np.array_equal(
            held, np.stack([predicted(client, result, row) for row in rows])
        )
    response = client.get(f"/api/results/{result['id']}/runs/2/file")
    assert response.status_code == 404

    # 件の場所に時刻の番号が付いていても, その時刻の配列を読む
    seen = arrays(client, result, 4, side="input")
    assert seen["name"].endswith("計算1.npy[1]") and seen["note"] is None
    assert seen["panels"]["input"]["max"] == pytest.approx(
        given[1][1, 0].max(), rel=1e-5
    )
    assert {"target", "prediction", "diff"} <= set(
        arrays(client, result, 4, side="output")["panels"]
    )
    rewrite(source / "input" / "計算1.npy", x=given[1])
    assert arrays(client, result, 4, side="input")["note"]
    assert arrays(client, result, 0, side="input")["note"] is None
