from pathlib import Path
from typing import Any

import ml_inference
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from test_api import client, linear_spec  # noqa: F401

from ml_provide import reasons

# 気象庁の CSV のように, 先頭に説明の行と補足の行がある表の読み方 (学習の
# ときに ML-EDA の「読み方を決める」で決めたもの)
SHAPE = {
    "header_row": 3,
    "data_start": 6,
    "columns": [0, 1, 3, 5],
    "names": ["date", "a", "b", "rain"],
    "headers": ["年月日", "値 a", "値 b", "降水量"],
    "derive": {"name": "label", "column": "rain", "compare": ">=",
               "value": 1, "positive": "要る", "negative": "要らない"},
}


def write_raw(path: Path, rows: int, extra: bool = False) -> Path:
    """
    気象庁の CSV の形 (説明の行, 地点の行, 項目名の行, 補足の行) の表を
    書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    rows: int
        データの行の数
    extra: bool
        項目を値 b の左に 1 つ足して, 値 b と右の列の位置をずらすか

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # 値 a と値 b は品質情報の列と並ぶ (気象庁の CSV と同じく, 1 つの項目が
    # 2 列以上に分かれる)
    rng = np.random.default_rng(0)
    head = ["年月日", "値 a", "値 a", "値 b", "値 b", "降水量", "降水量"]
    note = ["", "", "品質情報", "", "品質情報", "", "品質情報"]
    if extra:
        head.insert(3, "日照時間")
        note.insert(3, "")
    lines = [
        "ダウンロードした時刻：2026/12/08 21:29:38",
        "",
        "," + ",".join(["東京"] * (len(head) - 1)),
        ",".join(head),
        "," * (len(head) - 1),
        ",".join(note),
    ]
    days = pd.date_range("2026-01-01", periods=rows, freq="D")
    for day in days:
        a, b = rng.normal(size=2)
        rain = max(0.0, a + 0.5 * b + 0.5)
        values = [day.strftime("%Y/%m/%d"), f"{a:.2f}", "8", f"{b:.2f}",
                  "8", f"{rain:.1f}", "8"]
        if extra:
            values.insert(3, "5.0")
        lines.append(",".join(values))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="cp932")

    return path


def raw_bundle(client: TestClient, root: Path) -> str:  # noqa: F811
    """
    気象庁の形の表を読み方を決めて読み, 書き出したデータセットから推論
    パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        学習のプロジェクトを置くディレクトリ

    Returns
    ----------
    bundle_id: str
        作った推論パッケージの id
    """
    # 学習のデータ (作る列 label が目的変数. 日付と降水量は使わない)
    raw = write_raw(root / "train.csv", 40)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["date", "rain"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(raw, **SHAPE), recipe, dataset)
    spec = root / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(2, 2)), encoding="utf-8")
    run = root / "run"
    run.mkdir()
    torch.save(build_model(linear_spec(2, 2), seed=0).state_dict(),
               run / "final_model.pt")
    response = client.post("/api/bundles/create", json={
        "name": "傘", "spec": str(spec), "dataset": str(dataset),
        "weights": str(run),
    })
    assert response.status_code == 201, response.text
    bundle_id = str(response.json()["id"])

    return bundle_id


def test_reading_follows_training(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習のときに決めた読み方 (列の名前の行, データの始まる行, 使う列,
    列の名前, 作る列) で, 推論のファイルもそのまま読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 推論パッケージの説明に読み方が残る
    bundle_id = raw_bundle(client, tmp_path / "project")
    entry = client.get(f"/api/bundles/{bundle_id}").json()
    bundle = ml_inference.load_bundle(entry["path"])
    recorded = bundle.dataset.info["source"]["options"]
    assert {key: recorded[key] for key in SHAPE} == SHAPE

    # 最近の分の同じ形のファイルを, 整えずにそのまま推論できる
    recent = write_raw(tmp_path / "recent.csv", 5)
    frame = reasons.read_input(bundle, recent, None)
    assert list(frame.columns) == ["date", "a", "b", "rain", "label"]
    assert len(frame) == 5

    # 値は正しい位置の列から読み, 作る列は降水量から作る (品質情報の列を
    # 読まない)
    lines = recent.read_text(encoding="cp932").splitlines()[6:]
    cells = [line.split(",") for line in lines]
    assert frame["a"].tolist() == [float(row[1]) for row in cells]
    assert frame["b"].tolist() == [float(row[3]) for row in cells]
    assert frame["rain"].tolist() == [float(row[5]) for row in cells]
    expected = ["要る" if float(row[5]) >= 1 else "要らない" for row in cells]
    assert frame["label"].tolist() == expected
    response = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(recent)}
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()
    assert result["summary"]["rows"] == 5


def test_reading_error_reaches_screen(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    項目が足されて列がずれたファイルは, 列の名前の行が学習のときと違う
    ことと直し方を, 読み込みの文のまま返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    bundle_id = raw_bundle(client, tmp_path / "project")
    entry = client.get(f"/api/bundles/{bundle_id}").json()
    bundle = ml_inference.load_bundle(entry["path"])
    shifted = write_raw(tmp_path / "shifted.csv", 5, extra=True)
    with pytest.raises(ValueError) as caught:
        reasons.read_input(bundle, shifted, None)
    message = str(caught.value)
    assert message.startswith("列の名前の行の左から 4 列目は「日照時間」で、")
    assert "「値 b」" in message and message.endswith("。")
