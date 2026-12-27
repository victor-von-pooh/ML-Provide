"""
推論に要る列に, 正解にしか使わない目的変数を数えないことのテスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_inference
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from test_api import client, linear_spec  # noqa: F401
from test_chains import PROBLEM_ID, chained, create_part, write_part  # noqa: F401

from ml_provide.chains import needed_columns

# 学習に使わない列を落とす手順
DROP = {"op": "drop_columns", "columns": ["date", "label", "other"]}


def daily_rows() -> pd.DataFrame:
    """
    日ごとの表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        date, x, amount と other (x から決まる量), label (量の大小). x は
        2 行ずつ同じ値で, 量は全ての行で違う
    """
    x = np.repeat(np.linspace(1, 3, 20), 2).round(3)
    amount = x * 10 + np.arange(40) / 100
    frame = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=40).strftime("%Y-%m-%d"),
        "x": x, "amount": amount, "other": x * 3 + 1,
        "label": np.where(amount > 20, "Yes", "No"),
    })

    return frame


def bundle_of(root: Path, recipe: dict[str, Any]) -> ml_inference.Bundle:
    """
    レシピで前処理した, 重みを決めた 1 層のモデルの推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        置くディレクトリ
    recipe: dict[str, Any]
        データセットのレシピ

    Returns
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    """
    csv = root / "train.csv"
    daily_rows().to_csv(csv, index=False)
    export_dataset(load_data(csv), {
        "format_version": 1, "target": "amount", "task": "regression",
        "split": {"method": "random", "valid": 0.2, "seed": 0}, **recipe,
    }, root / "dataset")
    info = yaml.safe_load(
        (root / "dataset" / "dataset.yaml").read_text(encoding="utf-8")
    )
    width = len(info["features"])
    outputs = len(info.get("classes") or info.get("targets") or [1])
    spec = root / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(width, outputs)),
                    encoding="utf-8")
    run = root / "run"
    run.mkdir()
    torch.save({
        "nodes.head.weight": torch.arange(
            1.0, outputs * width + 1
        ).reshape(outputs, width),
        "nodes.head.bias": torch.zeros(outputs),
    }, run / "final_model.pt")
    ml_inference.make_bundle(root / "bundle", name="量", spec=spec,
                             dataset=root / "dataset", weights=run)

    return ml_inference.load_bundle(root / "bundle")


def answers_of(
    bundle: ml_inference.Bundle, frame: pd.DataFrame
) -> list[list[Any]]:
    """
    行ごとの状態と予測を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    frame: pd.DataFrame
        推論する表

    Returns
    ----------
    answers: list[list[Any]]
        status と, 予測と確信度の列の値
    """
    result = ml_inference.infer(bundle, frame)["frame"]
    names = ["status", *(
        name for name in result.columns
        if name.startswith("prediction") or name == "confidence"
    )]
    answers: list[list[Any]] = result[names].to_numpy().tolist()

    return answers


@pytest.mark.parametrize(("recipe", "expected"), [
    ({"target": "label", "task": "classification", "steps": [
        {"op": "normalize_text", "columns": ["label"], "lowercase": True},
        {"op": "drop_columns", "columns": ["date", "amount", "other"]},
        {"op": "label_encode", "columns": ["label"]},
    ]}, ["x"]),
    ({"task": "classification", "steps": [
        {"op": "condition", "column": "amount", "compare": ">=", "value": 20},
        DROP,
    ]}, ["x"]),
    ({"steps": [{"op": "log", "columns": ["amount"]}, DROP]}, ["x"]),
    ({"steps": [DROP, {"op": "standardize", "columns": ["x", "amount"]}]},
     ["x"]),
    ({"steps": [DROP, {"op": "minmax", "columns": ["amount"]}]}, ["x"]),
    ({"steps": [{"op": "drop_missing", "columns": ["amount"]},
                {"op": "drop_duplicates", "columns": ["amount"]},
                {"op": "filter_rows", "column": "amount",
                 "compare": "notna"}, DROP]}, ["x"]),
    # 系列と時刻の列は, 後の手順で落としても要る
    ({"steps": [{"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
                {"op": "drop_missing"}, DROP]}, ["date", "x"]),
    ({"steps": [{"op": "lead", "horizon": 2, "mode": "range",
                 "time": "date", "freq": "1D"},
                {"op": "drop_missing"}, DROP]}, ["date", "x"]),
    ({"steps": [{"op": "aggregate_rows", "by": ["date", "label"],
                 "columns": ["x", "amount", "other"]}, DROP]},
     ["date", "x", "other", "label"]),
    # 過去の値の列の前で重複を除くなら, 比べるだけの列も要る
    ({"steps": [{"op": "drop_duplicates", "columns": ["date"]},
                {"op": "lag", "columns": ["x"], "lags": [1]}, DROP]},
     ["date", "x"]),
    # 別の列から作る条件の列
    ({"steps": [{"op": "condition", "column": "other", "compare": ">=",
                 "value": 7, "name": "high"}, DROP]}, ["x", "other"]),
    # 正解の列が複数でも, 欠損を見るだけの手順にはどれも要らない
    ({"targets": ["amount", "other"], "steps": [
        {"op": "drop_missing", "columns": ["amount", "other"]},
        {"op": "drop_columns", "columns": ["date", "label"]},
    ]}, ["x"]),
    # 正解が空でない行だけを残す手順は, 推論では行を減らさない
    ({"steps": [{"op": "drop_missing", "columns": ["amount"]},
                {"op": "filter_rows", "column": "amount",
                 "compare": "notna"},
                {"op": "lag", "columns": ["x"], "lags": [1]}, DROP]}, ["x"]),
    # 重複を除く手順は, 後ろに過去の値の列が無ければ推論ではかけないので, 比べる
    # だけの列も要らない
    ({"steps": [{"op": "drop_duplicates", "columns": ["x", "amount"]}, DROP]},
     ["x"]),
    ({"steps": [{"op": "drop_duplicates", "columns": ["date", "label"]},
                DROP]}, ["x"]),
    ({"steps": [{"op": "lag", "columns": ["x"], "lags": [1]},
                {"op": "drop_duplicates", "columns": ["date"]}, DROP]},
     ["x"]),
], ids=["encode", "condition", "log", "standardize", "minmax", "rows",
        "lead", "range", "aggregate", "once", "made", "several", "known",
        "duplicates", "compared", "duplicates-last"])
def test_rewritten_target_is_not_needed(
    tmp_path: Path, recipe: dict[str, Any], expected: list[str]
) -> None:
    """
    目的変数だけを書き換える手順があっても, 目的変数を要る列に数えず, 要る列
    だけの表でも同じ予測になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    recipe: dict[str, Any]
        データセットのレシピ
    expected: list[str]
        要るはずの列

    Returns
    ----------
    None
    """
    bundle = bundle_of(tmp_path, recipe)
    assert needed_columns(bundle) == expected
    frame = daily_rows()
    assert str(answers_of(bundle, frame[expected])) == str(
        answers_of(bundle, frame)
    )


def test_sold_amount_is_needed_for_demand() -> None:
    """
    レシピの目的変数から別の正解を作るデータセットでは, 元の列を入力に要る列と
    して残すことを確かめる関数

    Returns
    ----------
    None
    """
    bundle: Any = SimpleNamespace(dataset=SimpleNamespace(
        info={"kind": "table", "target": "demand",
              "source": {"columns": ["date", "sold", "x"]}},
        recipe={"target": "sold", "steps": [
            {"op": "drop_columns", "columns": ["date"]}
        ]}
    ))
    assert needed_columns(bundle) == ["sold", "x"]


@pytest.mark.parametrize(("recipe", "expected", "answer", "stops"), [
    # 前の日の量から当てるモデル
    ({"steps": [{"op": "lag", "columns": ["amount"], "lags": [1],
                 "time": "date", "freq": "1D"}, DROP]},
     ["date", "x", "amount"], "amount", True),
    # 正解の列が複数のとき, 2 つ目からは無いと前処理が止まる
    ({"targets": ["amount", "other"], "steps": [
        {"op": "drop_columns", "columns": ["date", "label"]},
        {"op": "standardize", "columns": ["amount", "other"]},
    ]}, ["x", "other"], "other", True),
    # 過去の値の列の前では, 量が無いと x が同じ 2 行を重複とみなす
    ({"steps": [{"op": "drop_duplicates", "columns": ["x", "amount"]},
                {"op": "lag", "columns": ["x"], "lags": [1]},
                {"op": "drop_columns", "columns": ["date", "label"]}]},
     ["x", "amount", "other"], "amount", False),
], ids=["lag", "second", "duplicates"])
def test_target_read_by_steps_is_needed(
    tmp_path: Path, recipe: dict[str, Any], expected: list[str], answer: str,
    stops: bool
) -> None:
    """
    目的変数の値が無いと推論できないか, 違う行の予測を写すレシピでは, 目的変数を
    要る列に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    recipe: dict[str, Any]
        データセットのレシピ
    expected: list[str]
        要るはずの列
    answer: str
        そのうちの正解の列
    stops: bool
        無いと推論が止まるか

    Returns
    ----------
    None
    """
    bundle = bundle_of(tmp_path, recipe)
    assert needed_columns(bundle) == expected
    # (重複とみなした行の予測が違うように, other は全ての行で違う値にする)
    frame = daily_rows().assign(other=np.arange(40.0))
    assert str(answers_of(bundle, frame[expected])) == str(
        answers_of(bundle, frame)
    )
    part = frame.drop(columns=[answer])
    if stops:
        with pytest.raises(ValueError):
            answers_of(bundle, part)
    else:
        assert answers_of(bundle, part) != answers_of(bundle, frame)


# 前の行の x を作る手順
PAST = {"op": "lag", "columns": ["x"], "lags": [1]}

# x が同じ行を 1 つにする手順
ONCE = {"op": "drop_duplicates", "columns": ["x"]}

# 量が少ない行を除く手順
LARGE = {"op": "filter_rows", "column": "amount", "compare": ">",
         "value": 20.2}


@pytest.mark.parametrize(("recipe", "answer", "needed"), [
    # 「休み」の日を除いてから前の営業日の値を読むのと同じ形
    ({"target": "label", "task": "classification", "steps": [
        {"op": "filter_rows", "column": "label", "compare": "!=",
         "value": "休み"}, PAST,
        {"op": "drop_columns", "columns": ["date", "amount", "other"]},
    ]}, "label", True),
    ({"steps": [LARGE, PAST, DROP]}, "amount", True),
    # 除いた行が無いと, 除くはずの行の予測を写す
    ({"steps": [LARGE, ONCE, PAST, {"op": "drop_columns",
                                    "columns": ["date", "label"]}]},
     "amount", True),
    ({"steps": [{"op": "drop_duplicates", "columns": ["amount"]}, PAST,
                DROP]}, "amount", True),
    # 2 つ目の正解が空の行は, ほかの行にとっての過去の行に数えない
    ({"targets": ["amount", "other"], "steps": [
        {"op": "drop_missing", "columns": ["other"]}, PAST,
        {"op": "drop_columns", "columns": ["date", "label"]},
    ]}, "other", True),
    ({"targets": ["amount", "other"], "steps": [
        {"op": "filter_rows", "column": "other", "compare": "notna"}, PAST,
        {"op": "drop_columns", "columns": ["date", "label"]},
    ]}, "other", True),
    # ほかの行の値を使ってから除くなら, 残る行の値は同じ
    ({"steps": [PAST, LARGE, DROP]}, "amount", False),
    ({"steps": [ONCE, LARGE, DROP]}, "amount", False),
    ({"steps": [LARGE, DROP]}, "amount", False),
    ({"targets": ["amount", "other"], "steps": [
        {"op": "filter_rows", "column": "other", "compare": ">", "value": 1},
        {"op": "drop_columns", "columns": ["date", "label"]},
    ]}, "other", False),
    # 過去の値の列が無ければ, 重複とみなす行も自分の値で予測する
    ({"steps": [LARGE, ONCE, {"op": "drop_columns",
                              "columns": ["date", "label"]}]},
     "amount", False),
    ({"targets": ["amount", "other"], "steps": [
        {"op": "drop_missing", "columns": ["amount", "other"]},
        {"op": "drop_duplicates", "columns": ["amount"]},
        {"op": "drop_columns", "columns": ["date", "label"]},
    ]}, "other", False),
    # 正解だけで重複を見る手順は, 正解が無ければ飛ばす. 全ての列が同じ行は,
    # どちらの行の予測を写しても同じ
    ({"steps": [LARGE, {"op": "drop_duplicates", "columns": ["amount"]},
                DROP]}, "amount", False),
    ({"steps": [LARGE, {"op": "drop_duplicates"}, DROP]}, "amount", False),
], ids=["closed", "past", "copied", "answers", "second", "known",
        "past-first", "once-first", "alone", "second-alone", "once-last",
        "partly", "answers-last", "whole"])
def test_target_that_removes_rows(
    tmp_path: Path, recipe: dict[str, Any], answer: str, needed: bool
) -> None:
    """
    目的変数の値で行を除いた後にほかの行の値を使うレシピだけ, 目的変数を要る
    列に数え, 数えないレシピでは予測の値が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    recipe: dict[str, Any]
        データセットのレシピ
    answer: str
        行を除くのに使う正解の列
    needed: bool
        正解の列が要るか

    Returns
    ----------
    None
    """
    bundle = bundle_of(tmp_path, recipe)
    assert (answer in (needed_columns(bundle) or [])) == needed
    # 休みの日, 量が少なく同じ値の行, 2 つ目の正解が空の行のある表 (x が同じ
    # 2 行の 1 行目を選び, 除くかで次の行の値が変わるようにする)
    frame = daily_rows().assign(other=np.arange(40.0) % 7)
    frame.loc[[4, 14, 26], "label"] = "休み"
    frame.loc[[24, 30], "amount"] = 15.0
    frame.loc[[6, 18, 24], "other"] = np.nan
    pairs = zip(answers_of(bundle, frame),
                answers_of(bundle, frame.drop(columns=[answer])), strict=True)
    # 除かれずに両方で予測した行の値
    same = [str(full) == str(part) for full, part in pairs
            if full[0] == part[0]]
    assert len(same) > 5 and all(same) != needed


@pytest.mark.parametrize("answers", [["rain", "label"], ["rain"], ["label"]],
                         ids=["none", "first", "last"])
def test_chain_without_answers(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    answers: list[str]
) -> None:
    """
    目的変数を標準化した前の段と, 番号に変えた最後の段をつなぎ, 正解の列が
    無い表でも推論できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    answers: list[str]
        表から除く正解の列

    Returns
    ----------
    None
    """
    split = {"method": "random", "valid": 0.2, "seed": 0}
    weather = create_part(client, "標準化した天気", write_part(
        tmp_path / "scaled", chained["csv"], {
            "format_version": 1, "target": "rain", "task": "regression",
            "steps": [
                {"op": "drop_columns", "columns": ["c", "label"]},
                {"op": "standardize", "columns": ["a", "b", "rain"]},
            ], "split": split,
        }, 2, 1
    ))
    umbrella = create_part(client, "番号にした傘", write_part(
        tmp_path / "coded", chained["csv"], {
            "format_version": 1, "target": "label",
            "task": "classification", "steps": [
                {"op": "drop_columns", "columns": ["a", "b"]},
                {"op": "label_encode", "columns": ["label"]},
            ], "split": split,
        }, 2, 2
    ))
    found = []
    for name, columns in (("full.csv", []), ("part.csv", answers)):
        source = tmp_path / name
        pd.read_csv(chained["csv"]).drop(columns=columns).to_csv(
            source, index=False
        )
        response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
            "bundles": {"天気": weather, "傘": umbrella},
            "source": str(source),
        })
        assert response.status_code == 201, response.text
        view = response.json()
        rows = client.get(
            f"/api/results/{view['id']}/rows?limit=100"
        ).json()["rows"]
        found.append([
            [row[key] for key in ("status", "rain", "confidence")]
            for row in rows
        ])
        # 使った列の記録にも, 正解の列は入らない
        assert [part["columns"] for part in view["chain"]["parts"]] == [
            ["a", "b"], ["c", "rain"]
        ]
    assert found[1] == found[0]


@pytest.mark.parametrize("steps", [
    [{"op": "lag", "columns": ["rain"], "lags": [1]}],
    [{"op": "filter_rows", "column": "rain", "compare": ">", "value": 0},
     {"op": "lag", "columns": ["a"], "lags": [1]}],
], ids=["past", "removed"])
def test_chain_still_refuses_missing_past(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]]
) -> None:
    """
    前の行の雨の量から当てる段と, 雨の量で行を除いてから前の行の値を読む段
    では, 雨の量が無い表を推論の前に断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        前の段の, 雨の量を読む手順

    Returns
    ----------
    None
    """
    weather = create_part(client, "前の行を使う天気", write_part(
        tmp_path / "lagged", chained["csv"], {
            "format_version": 1, "target": "rain", "task": "regression",
            "steps": [
                *steps, {"op": "drop_columns", "columns": ["c", "label"]},
            ], "split": {"method": "random", "valid": 0.2, "seed": 0},
        }, 3, 1
    ))
    source = tmp_path / "part.csv"
    pd.read_csv(chained["csv"]).drop(columns=["rain"]).to_csv(
        source, index=False
    )
    refused = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": chained["umbrella"]},
        "source": str(source),
    })
    assert refused.status_code == 400
    assert "1 段目「天気」の入力の列 rain がありません" in (
        refused.json()["detail"]
    )


@pytest.mark.parametrize(("steps", "missing"), [
    ([{"op": "standardize", "columns": ["a", "b", "rain"]}], []),
    ([{"op": "lag", "columns": ["rain"], "lags": [1]}], ["rain"]),
    ([{"op": "filter_rows", "column": "rain", "compare": ">", "value": 0},
      {"op": "lag", "columns": ["a"], "lags": [1]}], ["rain"]),
], ids=["rewritten", "past", "removed"])
def test_reading_does_not_ask_for_answers(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], missing: list[str]
) -> None:
    """
    1 つの推論パッケージの読み方の確認でも, 正解にしか使わない列を足りない
    列に数えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        目的変数にかける手順
    missing: list[str]
        足りないと言うはずの列

    Returns
    ----------
    None
    """
    lagged = steps[-1]["op"] == "lag"
    bundle = create_part(client, "天気だけ", write_part(
        tmp_path / "alone", chained["csv"], {
            "format_version": 1, "target": "rain", "task": "regression",
            "steps": [
                *(steps if lagged else []),
                {"op": "drop_columns", "columns": ["c", "label"]},
                *([] if lagged else steps),
            ], "split": {"method": "random", "valid": 0.2, "seed": 0},
        }, 3 if lagged else 2, 1
    ))
    source = tmp_path / "part.csv"
    pd.read_csv(chained["csv"]).drop(columns=["rain"]).to_csv(
        source, index=False
    )
    reading = client.post(f"/api/bundles/{bundle}/reading",
                          json={"source": str(source)}).json()
    assert reading["error"] is None
    assert reading["missing"] == missing
    assert reading["answers"] == ["rain"]
