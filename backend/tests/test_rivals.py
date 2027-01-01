"""
推論の比べる相手 (学習・評価の判定と同じ相手) のテスト
"""

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.problem import applies
from ml_quest.questions import BY_ID
from ml_quest.verdict import UNTESTED_TITLES
from samples import FORECAST_SAMPLE
from test_api import client  # noqa: F401
from test_chains import write_data, write_part
from test_progress import auto, save, stub_needs
from verdict_helpers import write_evaluation

from ml_provide.aheads import ahead_current, ahead_tally
from ml_provide.briefs import (
    aligned_brief,
    brief_of,
    compared_brief,
    rival_points,
    unknown_brief,
    untested_title,
)
from ml_provide.checks import result_check
from ml_provide.class_words import positive_class
from ml_provide.rivals import (
    center_answers,
    chosen_metric,
    current_question,
    current_values,
    original_answers,
    original_quantile,
    table_answers,
    trivial_rows,
    untested_row,
)

# 学習・評価の評価の表の行 (回帰. 指標の無い行と, MAE の列ごとの行)
TABLE_ROWS: list[dict[str, Any]] = [
    {"rows": 4, "better_rows": 3, "worse_rows": 1, "trivial_answer": 10.0,
     "trivial_name": "常に平均値 (10) を返すモデル"},
    {"rows": 4, "better_rows": 2, "worse_rows": 2,
     "trivial_answer": 16.62345, "trivial_name": "常に中央値 (16.62) を返すモデル"},
    {"rows": 4, "better_rows": 2, "worse_rows": 2, "trivial_answer": None,
     "trivial_name": "今のやり方 (前の日と同じ)"},
    {"metric": "mae", "metric_name": "MAE", "column": "temp",
     "value": 1.0, "trivial_value": 2.0, "diff_mean": -1.0, "diff_sd": 0.5,
     "rows": 4, "trivial_name": "常に平均値 (10) を返すモデル"},
    {"metric": "mae", "metric_name": "MAE", "column": "temp",
     "value": 1.0, "trivial_value": 1.5, "diff_mean": -0.5, "diff_sd": 0.5,
     "rows": 4, "trivial_name": "常に中央値 (16.62) を返すモデル"},
    {"metric": "mae", "metric_name": "MAE", "column": "temp",
     "value": 1.0, "trivial_value": 1.2, "diff_mean": -0.2, "diff_sd": 0.5,
     "rows": 4, "trivial_name": "今のやり方 (前の日と同じ)"},
]

# 学習・評価の評価の表の行 (accuracy でなく loss を選んだ分類. 当たりの数
# の行と, loss の行)
LOSS_ROWS: list[dict[str, Any]] = [
    {"rows": 8, "correct": 6, "trivial_correct": 4,
     "trivial_answer": "要らない", "trivial_kind": "constant"},
    {"rows": 8, "correct": 6, "trivial_kind": "constant", "metric": "loss",
     "metric_name": "cross-entropy loss", "column": "label", "value": 0.58,
     "trivial_value": 0.69, "diff_mean": -0.11, "diff_sd": 0.32,
     "trivial_name": "常に学習用の割合 (要らない 50.0%、要る 50.0%) を"
                     "返すモデル"},
]

# 何と比べたかの箇条 (accuracy を選んだ実験と, loss を選んだ実験)
SAME_RIVAL = (
    "比べる相手は、学習・評価の判定と同じ「常に「要らない」を返すモデル」です。"
)
LOSS_RIVAL = (
    "渡した表では、問題の設定で選んだ cross-entropy loss でなく、accuracy で"
    "「常に「要らない」を返すモデル」と比べました。"
)

# 量の比べる相手 (平均値 10 と中央値 16)
AMOUNT_RIVALS: dict[str, Any] = {
    "answers": [
        {"name": "常に平均値 (10) を返すモデル", "answer": 10.0},
        {"name": "常に中央値 (16) を返すモデル", "answer": 16.0},
    ],
    "current": None, "current_name": "今のやり方 (前の日と同じ)",
    "named": "前の日と同じ", "trained_current": False,
}


def amount_frame() -> pd.DataFrame:
    """
    量の予測の表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        正解は 15 から 18, 予測は正解から 0.5 ずれた値
    """
    frame = pd.DataFrame({
        "status": ["ok"] * 4,
        "temp": [15.0, 16.0, 17.0, 18.0],
        "prediction": [15.5, 16.5, 16.5, 17.5],
        "yesterday": [14.0, 15.0, 16.0, 17.0],
    })

    return frame


def test_table_answers() -> None:
    """
    評価の表から, 学習用の値を常に返すモデルだけを, 指標の無い行の
    正確な値で集めることを確かめる関数

    Returns
    ----------
    None
    """
    answers = table_answers(TABLE_ROWS, "temp", amount=True)
    assert answers == [
        {"name": "常に平均値 (10) を返すモデル", "answer": 10.0},
        {"name": "常に中央値 (16.62) を返すモデル", "answer": 16.62345},
    ]
    # 違う列の行は無いので, 指標の無い行から集める
    assert [item["name"] for item in table_answers(
        TABLE_ROWS, "other", amount=True
    )] == ["常に平均値 (10) を返すモデル", "常に中央値 (16.62) を返すモデル"]
    # 分類の名前の無い行は, 学習・評価と同じ名前にする
    plain = [{"rows": 4, "correct": 3, "trivial_correct": 2,
              "trivial_answer": "晴れ"}]
    assert table_answers(plain, "weather", amount=False) == [
        {"name": "常に「晴れ」を返すモデル", "answer": "晴れ"}
    ]


def test_trivial_rows(tmp_path: Path) -> None:
    """
    実験の評価のファイルを, テスト用を先に読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "evaluations"
    folder.mkdir()
    columns = sorted({key for row in TABLE_ROWS for key in row})
    for name, split in (("trivial_test", "test"), ("trivial_valid", "valid")):
        rows = TABLE_ROWS if split == "test" else TABLE_ROWS[:1]
        (folder / f"{name}.json").write_text(json.dumps({
            "name": name, "split": split, "columns": columns, "rows": rows,
        }), encoding="utf-8")
    assert len(trivial_rows(tmp_path)) == len(TABLE_ROWS)
    assert trivial_rows(tmp_path / "nothing") == []


def test_table_answers_from_file(tmp_path: Path) -> None:
    """
    ファイルから読んだ評価の表でも, 指標の無い行から相手を集めることを
    確かめる関数 (他の行にだけある列が None で埋まっている)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # accuracy 以外の指標を選んだ分類 (指標の行の相手はクラスごとの割合を
    # 返すので, 正解の数の行の相手を使う)
    write_evaluation(tmp_path / "loss", "trivial_test", LOSS_ROWS)
    rows = trivial_rows(tmp_path / "loss")
    assert rows is not None and rows[0]["metric"] is None
    assert table_answers(rows, "label", amount=False) == [
        {"name": "常に「要らない」を返すモデル", "answer": "要らない"}
    ]

    # 量は, 名前の丸めた値でなく, 指標の無い行の正確な値を使う
    write_evaluation(tmp_path / "amount", "trivial_test", TABLE_ROWS)
    rows = trivial_rows(tmp_path / "amount")
    assert rows is not None and rows[0]["metric"] is None
    assert [item["answer"] for item in table_answers(
        rows, "temp", amount=True
    )] == [10.0, 16.62345]


def test_chosen_metric() -> None:
    """
    元の実験が分類を accuracy 以外の指標で比べたときだけ, その指標の名前を
    返すことを確かめる関数

    Returns
    ----------
    None
    """
    assert chosen_metric(LOSS_ROWS, "label") == "cross-entropy loss"
    # 別の列の行, accuracy を選んだ表, 指標の行の無い表
    assert chosen_metric(LOSS_ROWS, "other") is None
    accuracy = {**LOSS_ROWS[1], "metric": "accuracy",
                "metric_name": "accuracy"}
    assert chosen_metric([LOSS_ROWS[0], accuracy], "label") is None
    assert chosen_metric(LOSS_ROWS[:1], "label") is None


def test_rival_points_with_chosen_metric() -> None:
    """
    元の実験が別の指標で比べたときは, 学習・評価の判定と同じ相手とは言わず,
    渡した表を何で比べたかを書くことを確かめる関数

    Returns
    ----------
    None
    """
    check: dict[str, Any] = {
        "baseline_name": "常に「要らない」を返すモデル", "rivals": 1,
        "rival_names": ["常に「要らない」を返すモデル"],
        "chosen_metric": "cross-entropy loss",
    }
    assert rival_points(check) == [LOSS_RIVAL]
    # 相手が 2 つあり, 数え直せない相手もあるとき
    more = {**check, "rivals": 2, "uncounted": ["微調整の前の学習済みのモデル"],
            "rival_names": [*check["rival_names"], "今のやり方 (空を見る)"]}
    assert rival_points(more) == [
        "学習・評価の判定の相手のうち、「微調整の前の学習済みのモデル」は渡した"
        "表で数え直せないので比べていません。",
        "渡した表では、問題の設定で選んだ cross-entropy loss でなく、"
        "accuracy で比べました。比べた相手 (「常に「要らない」を返すモデル」、"
        "「今のやり方 (空を見る)」) のうち、最も手強いのは「常に「要らない」"
        "を返すモデル」です。",
    ]


def test_amount_check_uses_hardest_rival() -> None:
    """
    量の確認が, 推論した表の平均でなく, 最も手強い学習用の相手と比べる
    ことを確かめる関数

    Returns
    ----------
    None
    """
    check = result_check(amount_frame(), "temp", "regression",
                         rivals=AMOUNT_RIVALS)
    assert check is not None
    # 平均値 10 の MAE は 6.5, 中央値 16 の MAE は 1.0 で, 中央値が手強い
    assert check["baseline_name"] == "常に中央値 (16) を返すモデル"
    assert check["baseline"] == 1.0
    assert check["value"] == 0.5
    assert check["rivals"] == 2
    assert check["named"] == "前の日と同じ"

    # 相手が無ければ比べない. 相手を残す前の結果は前の数え方
    empty = {**AMOUNT_RIVALS, "answers": []}
    assert result_check(amount_frame(), "temp", "regression",
                        rivals=empty) is None
    legacy = result_check(amount_frame(), "temp", "regression")
    assert legacy is not None and "baseline_name" not in legacy


def test_amount_check_names_position_error() -> None:
    """
    元の実験が平均位置誤差で比べたら, 同じ値を平均位置誤差の名前で返し,
    座標の列を並べた行は比べる列と違うので MAE のままであることを確かめる
    関数

    Returns
    ----------
    None
    """
    from ml_provide.rivals import named_amount

    # 座標の列が 1 つなら, その列の行の指標
    row = {"metric": "position_error", "column": "temp"}
    assert named_amount([row], "temp") == "position_error"
    assert named_amount([{**row, "column": "temp, wind"}], "temp") is None
    assert named_amount([{**row, "metric": "mae"}], "temp") is None

    # 数え方は MAE と同じで, 名前だけ替わる
    plain = result_check(amount_frame(), "temp", "regression",
                         rivals=AMOUNT_RIVALS)
    named = result_check(amount_frame(), "temp", "regression",
                         rivals={**AMOUNT_RIVALS,
                                 "metric": "position_error"})
    assert plain is not None and named is not None
    assert (plain["metric"], named["metric"]) == ("mae", "position_error")
    assert named["value"] == plain["value"]
    assert named["baseline"] == plain["baseline"]


def test_amount_check_with_current() -> None:
    """
    今のやり方を書いた問題では, 今のやり方も相手に入れ, 5 の節の相手と
    比べたことにすることを確かめる関数

    Returns
    ----------
    None
    """
    rivals = {
        **AMOUNT_RIVALS,
        "current": {"type": "column", "column": "yesterday"},
    }
    check = result_check(amount_frame(), "temp", "regression", rivals=rivals)
    assert check is not None
    # 今のやり方の MAE は 1.0 で中央値と同じ. 差の割合も同じなので先の相手
    assert check["rivals"] == 3
    assert check["named"] is None

    # 値を作れない決まりは飛ばす
    broken = {**rivals, "current": {"type": "column", "column": "nothing"}}
    check = result_check(amount_frame(), "temp", "regression", rivals=broken)
    assert check is not None and check["rivals"] == 2


def test_class_check_uses_training_answer() -> None:
    """
    分類の確認が, 学習用の最頻値を常に返すモデルと比べることを確かめる
    関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "status": ["ok"] * 4,
        "weather": ["雨", "雨", "雨", "晴れ"],
        "prediction": ["雨", "雨", "晴れ", "晴れ"],
    })
    rivals = {"answers": [{"name": "常に「晴れ」を返すモデル",
                           "answer": "晴れ"}],
              "current": None, "current_name": "今のやり方", "named": None}
    check = result_check(frame, "weather", "classification", rivals=rivals)
    assert check is not None
    assert check["baseline"] == 0.25
    assert check["baseline_label"] == "晴れ"
    assert check["baseline_name"] == "常に「晴れ」を返すモデル"


def test_brief_names_rival() -> None:
    """
    理由の文と箇条が, 相手の名前と, 5 の節の相手と比べていないことを
    書くことを確かめる関数

    Returns
    ----------
    None
    """
    check = result_check(amount_frame(), "temp", "regression",
                         rivals=AMOUNT_RIVALS)
    assert check is not None
    found = compared_brief({"learned_checked": True}, check)
    assert (
        "常に中央値 (16) を返すモデルの MAE は 1 です。モデルの MAE は、この値を"
        "下回ります。"
    ) in found["reason"]
    assert "同じ 4 件で、常に中央値 (16) を返すモデルの MAE は 1 です。" in (
        found["points"]
    )
    assert (
        "学習・評価の判定と同じ相手 (「常に平均値 (10) を返すモデル」、"
        "「常に中央値 (16) を返すモデル」) のうち、最も手強い「常に中央値 (16) "
        "を返すモデル」と比べました。"
    ) in found["points"]
    # 名前の並びを持たない結果は, 選んだ相手の名前だけを書く
    named_only = compared_brief(
        {"learned_checked": True}, {**check, "rival_names": None}
    )
    assert (
        "学習・評価の判定と同じ相手のうち、最も手強い「常に中央値 "
        "(16) を返すモデル」と比べました。"
    ) in named_only["points"]
    # 問いの題が無い (今のやり方を答えたか, 問いが出ない) ときは 1 文だけ
    assert (
        "問題の設定で答えた比べる相手「前の日と同じ」とは比べていません。"
    ) in found["points"]

    # 今のやり方をまだ答えていない問題は, 答える問いを案内する
    asked = result_check(
        amount_frame(), "temp", "regression",
        rivals={**AMOUNT_RIVALS, "question": "今のやり方をデータでどう書きますか"},
    )
    assert asked is not None
    points = compared_brief({"learned_checked": True}, asked)["points"]
    assert (
        "問題の設定で答えた比べる相手「前の日と同じ」とは比べていません。"
        "その相手とも比べるには、学習・評価の段階で「今のやり方をデータで"
        "どう書きますか」に答えて学習し直し、推論パッケージを作り直して"
        "ください。"
    ) in points


def test_no_rival_brief() -> None:
    """
    正解があるのに相手が無い結果は, そのことを理由に判定できないとする
    ことを確かめる関数

    Returns
    ----------
    None
    """
    meta = {"has_target": True, "check": None,
            "rivals": {**AMOUNT_RIVALS, "answers": []}}
    found = unknown_brief(meta)
    assert "比べる相手" in found["reason"]
    assert "見つかりません" in found["reason"]


def test_ahead_check_uses_rivals() -> None:
    """
    答え合わせの確認も, 残した相手で数え, 文に相手の名前を書くことを
    確かめる関数

    Returns
    ----------
    None
    """
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    frame = pd.DataFrame({
        "status": ["ok"] * 40,
        "date": dates.strftime("%Y-%m-%d"),
        "temp": [15.0 + (i % 4) for i in range(40)],
        "prediction": [15.5 + ((i + 1) % 4) for i in range(40)],
        "target_time": (dates + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    })
    meta: dict[str, Any] = {
        "task": "regression", "check_target": "temp", "has_target": True,
        "ahead": {"horizon": 1, "part": None, "time": "date",
                  "freq": "1D", "target": "temp", "others": []},
        "rivals": AMOUNT_RIVALS,
        "summary": {"predicted": 40, "values": {"mean": 16.5}},
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert check is not None
    assert check["baseline_name"] == "常に中央値 (16) を返すモデル"
    brief = brief_of({**meta, "ahead_tally": tally, "check": check})
    assert brief is not None
    assert "常に中央値 (16) を返すモデルの MAE は " in brief["reason"]


def test_ahead_without_rival() -> None:
    """
    答え合わせで相手が無いときも, 比べた行の数を数え, 相手が無いことを
    理由にすることを確かめる関数

    Returns
    ----------
    None
    """
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    frame = pd.DataFrame({
        "status": ["ok"] * 40,
        "date": dates.strftime("%Y-%m-%d"),
        "temp": [15.0 + (i % 4) for i in range(40)],
        "prediction": [15.5 + ((i + 1) % 4) for i in range(40)],
        "target_time": (dates + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    })
    meta: dict[str, Any] = {
        "task": "regression", "check_target": "temp", "has_target": True,
        "ahead": {"horizon": 1, "part": None, "time": "date",
                  "freq": "1D", "target": "temp", "others": []},
        "rivals": {**AMOUNT_RIVALS, "answers": []},
        "summary": {"predicted": 40, "values": {"mean": 16.5}},
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert check is None and tally["rows"] == 39
    brief = brief_of({**meta, "ahead_tally": tally, "check": check})
    assert brief is not None and brief["verdict"] == "unknown"
    assert "見つかりません" in brief["reason"]


def test_predict_uses_experiment_table(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論すると, 元の実験の評価の表の相手を結果に残し, 答え合わせをその
    相手と比べることを確かめる関数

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
    # 3 日先の雨の量を当てる推論パッケージと, 元の実験の評価の表
    csv = write_data(tmp_path / "data", True)
    paths = write_part(tmp_path / "rain", csv, {
        "format_version": 1, "target": "rain", "task": "regression",
        "steps": [
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["c", "label", "date"]},
            {"op": "standardize", "columns": "auto"},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2, 1)
    write_evaluation(paths["run"], "trivial_test", [
        {"rows": 8, "better_rows": 6, "worse_rows": 2,
         "trivial_answer": 0.05,
         "trivial_name": "常に平均値 (0.05) を返すモデル"},
        {"rows": 8, "better_rows": 6, "worse_rows": 2,
         "trivial_answer": -0.1,
         "trivial_name": "常に中央値 (-0.1) を返すモデル"},
    ])
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    response = client.post("/api/bundles/create", json={
        "name": "雨の量", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert response.status_code == 201, response.text
    bundle = response.json()["id"]

    # 学習に使った行と見分けるため, 学習で削除する列 c だけを替える
    source = tmp_path / "new.csv"
    fresh = pd.read_csv(csv)
    fresh["c"] = fresh["c"] + 1000
    fresh.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["check"]["rows"] == 37
    assert view["check"]["rivals"] == 2
    assert view["check"]["baseline_name"] in (
        "常に平均値 (0.05) を返すモデル", "常に中央値 (-0.1) を返すモデル"
    )
    assert f"{view['check']['baseline_name']}の MAE は " in (
        view["brief"]["reason"]
    )


def test_predict_names_untested_rival(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習で今のやり方と比べなかった実験の推論パッケージでは, 問題をつないで
    いなくても, ML-Quest が書いた比べる相手と比べていないことを理由の箇条
    に書くことを確かめる関数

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
    csv = write_data(tmp_path / "data", True)
    paths = write_part(tmp_path / "rain", csv, {
        "format_version": 1, "target": "rain", "task": "regression",
        "steps": [
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["c", "label", "date"]},
            {"op": "standardize", "columns": "auto"},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2, 1)
    write_evaluation(paths["run"], "trivial_test", [
        {"rows": 8, "better_rows": 6, "worse_rows": 2,
         "trivial_answer": 0.05,
         "trivial_name": "常に平均値 (0.05) を返すモデル"},
        {"rows": 8, "better_rows": 6, "worse_rows": 2,
         "trivial_answer": -0.1,
         "trivial_name": "常に中央値 (-0.1) を返すモデル"},
    ])
    write_evaluation(paths["run"], "current_untested", [{
        "name": "3 日後も前の日と同じと答える",
        "question": "今のやり方をデータでどう書きますか",
        "reason": "今のやり方をデータで書いていないため",
    }])
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    response = client.post("/api/bundles/create", json={
        "name": "雨の量", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert response.status_code == 201, response.text
    bundle = response.json()["id"]

    source = tmp_path / "new.csv"
    fresh = pd.read_csv(csv)
    fresh["c"] = fresh["c"] + 1000
    fresh.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["check"]["named"] == "3 日後も前の日と同じと答える"
    assert view["check"]["rival_names"] == [
        "常に平均値 (0.05) を返すモデル", "常に中央値 (-0.1) を返すモデル"
    ]
    points = view["brief"]["points"]
    assert (
        "学習・評価の判定と同じ相手 (「常に平均値 (0.05) を返す"
        "モデル」、「常に中央値 (-0.1) を返すモデル」) のうち、最も手強い"
        f"「{view['check']['baseline_name']}」と比べました。"
    ) in points
    assert (
        "問題の設定で答えた比べる相手「3 日後も前の日と同じと答える」とは"
        "比べていません。その相手とも比べるには、学習・評価の段階で「今の"
        "やり方をデータでどう書きますか」に答えて学習し直し、推論パッケージ"
        "を作り直してください。"
    ) in points
    # 何を上回ったかの見出しは当てになるときだけ (test_untested_title)
    assert view["brief"]["verdict"] == "unreliable"
    assert "title" not in view["brief"]


def test_untested_row(tmp_path: Path) -> None:
    """
    今のやり方と比べなかったことの評価を, 判定の表と同じ分割のときだけ
    読むことを確かめる関数 (ml_quest.verdict の untested_note と同じ)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run = tmp_path / "run"
    row = {"name": " 前の日と同じ ", "question": "", "reason": "理由"}
    write_evaluation(run, "current_untested", [row])
    # 判定の表が無ければ読まない
    assert untested_row(run) is None
    write_evaluation(run, "trivial_test", TABLE_ROWS)
    assert untested_row(run) == {"name": "前の日と同じ", "question": ""}
    # 判定の表と分割が違えば読まない
    write_evaluation(run, "current_untested", [row], split="valid")
    assert untested_row(run) is None


def lead_frame() -> pd.DataFrame:
    """
    3 日先の量を答える予測の表を作る関数 (答え合わせ用)

    Returns
    ----------
    frame: pd.DataFrame
        行 t は決める日で, 正解の列はその日の値 (100 から 1 ずつ増える).
        答えの日は 3 日後
    """
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    frame = pd.DataFrame({
        "status": ["ok"] * 40,
        "date": dates.strftime("%Y-%m-%d"),
        "rain": [100.0 + i for i in range(40)],
        "prediction": [103.5 + i for i in range(40)],
        "target_time": (dates + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
    })

    return frame


# 3 日先を答える答え合わせのずらし方
LEAD_RULE: dict[str, Any] = {
    "horizon": 3, "part": None, "time": "date", "freq": "1D",
    "target": "rain", "others": [],
}


def lead_rivals(current: dict[str, Any]) -> dict[str, Any]:
    """
    今のやり方だけを持つ比べる相手を作る関数

    Parameters
    ----------
    current: dict[str, Any]
        今のやり方の決まり (time, by, freq, target は足す)

    Returns
    ----------
    rivals: dict[str, Any]
        rival_spec の形
    """
    rivals = {
        "answers": [],
        "current": {"time": "date", "by": [], "freq": "86400s",
                    "target": "rain", **current},
        "current_name": "今のやり方", "named": None,
    }

    return rivals


def test_ahead_current_uses_decide_day() -> None:
    """
    答え合わせの今のやり方は, 決める日までに分かる値で作ることを確かめる
    関数 (ML-Quest の学習のスクリプトの, 何期も先を当てる場合と同じ)

    Returns
    ----------
    None
    """
    frame = lead_frame()
    # 1 期前は, 答えの日の 1 期前が決める日より後なので, 決める日の値
    lag1 = ahead_current(frame, "rain", LEAD_RULE,
                         lead_rivals({"type": "lag", "periods": 1}))
    assert lag1 is not None
    assert lag1.tolist() == frame["rain"].tolist()

    # 5 期前は, 答えの日 (t + 3) の 5 期前 (t - 2) の値
    lag5 = ahead_current(frame, "rain", LEAD_RULE,
                         lead_rivals({"type": "lag", "periods": 5}))
    assert lag5 is not None
    assert lag5.iloc[2:].tolist() == frame["rain"].iloc[:-2].tolist()
    assert lag5.iloc[:2].isna().all()

    # 平均は決める日の時点の値 (実際の値に置き換えた表では作らない)
    rule = lead_rivals({"type": "mean", "periods": 2})
    mean = ahead_current(frame, "rain", LEAD_RULE, rule)
    assert mean is not None
    assert mean.equals(current_values(frame, rule["current"], "rain"))

    # 答え合わせの数: 1 期前の今のやり方 (決める日の値) と比べ, 行の数は
    # 答え合わせできた全ての行
    meta: dict[str, Any] = {
        "task": "regression", "check_target": "rain", "has_target": True,
        "ahead": LEAD_RULE,
        "rivals": lead_rivals({"type": "lag", "periods": 1}),
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert check is not None and tally["rows"] == 37
    # 決める日の値は答えの日の値より 3 小さいので, MAE は 3
    assert check["baseline"] == 3.0
    assert check["baseline_name"] == "今のやり方"


def test_ahead_rows_with_current() -> None:
    """
    今のやり方を作れない行があっても, 答え合わせできた行の数は減らさない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    frame = lead_frame()
    rivals = lead_rivals({"type": "lag", "periods": 10})
    rivals["answers"] = [{"name": "常に平均値 (0) を返すモデル",
                          "answer": 0.0}]
    meta: dict[str, Any] = {
        "task": "regression", "check_target": "rain", "has_target": True,
        "ahead": LEAD_RULE, "rivals": rivals,
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert check is not None and check["baseline_name"] == "今のやり方"
    # 今のやり方は 7 行目からしか作れないが, 答え合わせできたのは 37 行
    assert check["rows"] == 30
    assert tally["rows"] == 37


def test_class_check_with_current() -> None:
    """
    分類でも, 行動したかの列で書いた今のやり方を相手に入れ, 今のやり方と
    比べたときは答えた相手と比べていない文を出さないことを確かめる関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "status": ["ok"] * 6,
        "weather": ["雨", "雨", "晴れ", "晴れ", "雨", "晴れ"],
        "prediction": ["雨", "晴れ", "晴れ", "晴れ", "雨", "雨"],
        "carried": ["yes", "yes", "no", "no", "yes", "no"],
    })
    rivals: dict[str, Any] = {
        "answers": [{"name": "常に「晴れ」を返すモデル", "answer": "晴れ"}],
        "current": {"type": "column", "column": "carried",
                    "positive": "雨", "other": "晴れ"},
        "current_name": "今のやり方 (空を見て決める)",
        "named": "空を見て決める", "question": "今のやり方をデータでどう書きますか",
    }
    check = result_check(frame, "weather", "classification", rivals=rivals)
    assert check is not None
    assert check["rivals"] == 2
    # 今のやり方は全て当たるので, 最も手強い相手は今のやり方
    assert check["baseline_name"] == "今のやり方 (空を見て決める)"
    assert check["baseline"] == 1.0
    assert check["named"] is None
    found = compared_brief({"learned_checked": True}, check)
    assert not any("とは比べていません" in point for point in found["points"])


def test_broken_table_is_unknown(tmp_path: Path) -> None:
    """
    評価の表の形が崩れているときは, 学習・評価と同じく判定できないと
    することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_evaluation(tmp_path, "trivial_test", TABLE_ROWS)
    path = tmp_path / "evaluations" / "trivial_test.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["rows"] = []
    path.write_text(json.dumps(content), encoding="utf-8")
    assert trivial_rows(tmp_path) is None

    meta = {"has_target": True, "check": None,
            "rivals": {**AMOUNT_RIVALS, "answers": [], "broken": True}}
    found = unknown_brief(meta)
    assert "形が崩れている" in found["reason"]


def test_center_answers_needs_column() -> None:
    """
    正解の列が複数の推論パッケージで, 並びに無い列には別の列の中心を
    使わないことを確かめる関数

    Returns
    ----------
    None
    """
    bundle: Any = SimpleNamespace(
        info={"model": {"target_scale": {"center": [1.0, 2.0]}}},
        dataset=SimpleNamespace(info={"targets": ["a", "b"]}),
    )
    assert center_answers(bundle, "b")[0]["answer"] == 2.0
    assert center_answers(bundle, "c") == []


def recipe_bundle(*steps: dict[str, Any]) -> Any:
    """
    目的の列 y を変える手順だけを持つ, 推論パッケージの代わりを作る関数

    Parameters
    ----------
    *steps: dict[str, Any]
        レシピの手順

    Returns
    ----------
    bundle: Any
        推論パッケージの代わり
    """
    bundle = SimpleNamespace(
        dataset=SimpleNamespace(recipe={"steps": list(steps)})
    )

    return bundle


LOG = {"op": "log", "columns": ["y"]}
SCALE = {"op": "standardize", "state": {"values": {"y": [100.0, 20.0]}}}


@pytest.mark.parametrize(("steps", "expected", "lost"), [
    # 変えていなければ, 名前も値もそのまま
    ((), [("常に平均値 (2) を返すモデル", 2.0),
          ("常に列ごとの中央値 (1.5) を返すモデル", 1.5),
          ("名前の違う相手 (9)", 1.0)], []),
    (({"op": "log", "columns": ["x"]},),
     [("常に平均値 (2) を返すモデル", 2.0),
      ("常に列ごとの中央値 (1.5) を返すモデル", 1.5),
      ("名前の違う相手 (9)", 1.0)], []),
    # 足し算と掛け算だけなら, どれも戻せる
    ((SCALE,), [("常に平均値 (140) を返すモデル", 140.0),
                ("常に列ごとの中央値 (130) を返すモデル", 130.0),
                ("名前の違う相手 (9)", 120.0)], []),
    # 対数が入れば, 中央値だけ
    ((LOG,), [("常に列ごとの中央値 (3.482) を返すモデル", math.expm1(1.5))],
     ["常に平均値 (2) を返すモデル", "名前の違う相手 (9)"]),
    ((LOG, {**SCALE, "state": {"values": {"y": [3.0, 0.5]}}}),
     [("常に列ごとの中央値 (41.52) を返すモデル", math.expm1(3.75))],
     ["常に平均値 (2) を返すモデル", "名前の違う相手 (9)"]),
    # 有限の値に戻せない
    ((LOG, SCALE), [], ["常に平均値 (2) を返すモデル",
                        "常に列ごとの中央値 (1.5) を返すモデル",
                        "名前の違う相手 (9)"]),
], ids=["none", "input", "scale", "log", "log-scale", "overflow"])
def test_original_answers(
    steps: tuple[dict[str, Any], ...], expected: list[tuple[str, float]],
    lost: list[str]
) -> None:
    """
    目的の値を変えて学習したとき, 元の単位に戻しても名前と中身が合う相手だけ
    を残し, 名前の中の値も戻すことを確かめる関数

    Parameters
    ----------
    steps: tuple[dict[str, Any], ...]
        レシピの手順
    expected: list[tuple[str, float]]
        残る相手の名前と値
    lost: list[str]
        外す相手の名前

    Returns
    ----------
    None
    """
    # (有限に戻せない例は, 戻すと exp(1000) を超える)
    big = 50.0 if not expected else 1.0
    answers = [
        {"name": "常に平均値 (2) を返すモデル", "answer": 2.0 * big},
        {"name": "常に列ごとの中央値 (1.5) を返すモデル",
         "answer": 1.5 * big},
        {"name": "名前の違う相手 (9)", "answer": 1.0 * big},
    ]
    with np.errstate(over="ignore"):
        kept, missed = original_answers(recipe_bundle(*steps), "y", answers)
    assert [item["name"] for item in kept] == [name for name, _ in expected]
    assert [item["answer"] for item in kept] == pytest.approx(
        [value for _, value in expected]
    )
    assert missed == lost


def test_original_answers_keep_plain_names() -> None:
    """
    目的の値を変えずに学習していれば, 値が 2 つ以上ある名前も書き換えない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    answers = [{"name": "常に列ごとの平均値 (1, 2) を返すモデル",
                "answer": 1.0}]
    found = original_answers(recipe_bundle(), "y", answers)
    assert found == (answers, [])


def test_original_quantile() -> None:
    """
    学習用の分位点を常に答える相手の値を, 対数でも標準化でも元の単位に戻し,
    戻せなければ使わないことを確かめる関数

    Returns
    ----------
    None
    """
    quantile = {
        "name": "常に学習用データの 75% 分位点 (2) を答える場合",
        "answer": 2.0, "level": 0.75,
    }
    assert original_quantile(recipe_bundle(), "y", quantile) is quantile
    assert original_quantile(recipe_bundle(LOG), "y", None) is None
    for step, name, value in (
        (LOG, "常に学習用データの 75% 分位点 (6.389) を答える場合",
         math.expm1(2.0)),
        (SCALE, "常に学習用データの 75% 分位点 (140) を答える場合", 140.0),
    ):
        found = original_quantile(recipe_bundle(step), "y", quantile)
        assert found == {"name": name, "level": 0.75,
                         "answer": pytest.approx(value)}
    with np.errstate(over="ignore"):
        assert original_quantile(
            recipe_bundle(LOG), "y", {**quantile, "answer": 1000.0}
        ) is None


def test_positive_class_reads_written_value_first(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題に書いた陽性クラスを, まずデータに書いてある値として読み, 無い
    ときだけ学習のときの番号として読むことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle: Any = SimpleNamespace(form="class", classes=["0", "1"])
    monkeypatch.setattr("ml_provide.class_words.class_names",
                        lambda _: ["1", "2"])
    for value, label in (("1", "0"), (1, "0"), (1.0, "0"), ("2", "1"),
                         ("0", "0"), ("3", None), (None, None), ("", None)):
        assert positive_class(bundle, value) == label


@pytest.mark.parametrize(("table", "point"), [
    ([{"rows": 8, "correct": 6, "trivial_correct": 4,
       "trivial_answer": "要らない",
       "trivial_name": "常に「要らない」を返すモデル"}], SAME_RIVAL),
    (LOSS_ROWS, LOSS_RIVAL),
], ids=["accuracy", "loss"])
def test_predict_class_actions_with_table(
    client: TestClient, tmp_path: Path,  # noqa: F811
    table: list[dict[str, Any]], point: str
) -> None:
    """
    分類の推論パッケージを評価の表のある実験から作り, 振り分けて推論すると,
    選んだ指標によらず学習用の最頻値を返すモデルと比べ, 行動の数も数える
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    table: list[dict[str, Any]]
        実験の評価の表の行
    point: str
        何と比べたかの箇条

    Returns
    ----------
    None
    """
    csv = write_data(tmp_path / "data", False)
    paths = write_part(tmp_path / "umbrella", csv, {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["a", "b", "c"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 1, 2)
    write_evaluation(paths["run"], "trivial_test", table)
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    response = client.post("/api/bundles/create", json={
        "name": "傘", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert response.status_code == 201, response.text
    bundle = response.json()["id"]

    # 学習に使った行と見分けるため, 学習で削除する列 c だけを替える
    source = tmp_path / "new.csv"
    fresh = pd.read_csv(csv)
    fresh["c"] = fresh["c"] + 1000
    fresh.to_csv(source, index=False)
    triage = {"type": "triage", "positive": "要る", "miss_cost": 5,
              "false_alarm_cost": 1}
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(source), "decision": triage})
    assert response.status_code == 201, response.text
    view = response.json()
    check = view["check"]
    assert check["baseline_name"] == "常に「要らない」を返すモデル"
    assert check["baseline_label"] == "要らない"
    assert check["rivals"] == 1
    assert check["actions"]["rows"] == check["rows"]
    assert [
        item for item in view["brief"]["points"]
        if item in (SAME_RIVAL, LOSS_RIVAL)
    ] == [point]


def test_question_only_when_unanswered() -> None:
    """
    今のやり方をデータで答えた問題では, 答える問いを返さないことを
    確かめる関数 (答えたのに使えない今のやり方で, もう一度答えるよう案内
    しないため. ML-Quest の untested_code と同じ)

    Returns
    ----------
    None
    """
    base = ml_quest.answer(
        ml_quest.new_problem("傘"), "ml.baseline", "前の日と同じ"
    )
    question = BY_ID["action.current"]
    shown = applies(base, question)
    assert current_question(base) == (question["title"] if shown else None)
    # 分類で k 期前を答えたなど, 答えたが使えない今のやり方
    answered = ml_quest.answer(
        base, "action.current", {"type": "lag", "periods": 1}
    )
    assert current_question(answered) is None



def test_auto_linked_problem_names_rival(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    自動の登録で問題につないだ推論パッケージで推論すると, 結論の型が最新の
    答えになっても, 問題の設定で答えた比べる相手と比べていないことを理由
    の箇条から落とさず, 問題の値も結果に入ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    # 3 日先を当てる段が 1 つの問題の, 学習した実験 (今のやり方は答えて
    # いないので, 学習で今のやり方と比べなかったことの評価は無い)
    csv = write_data(tmp_path / "data", True)
    project = tmp_path / "rain"
    paths = write_part(project, csv, {
        "format_version": 1, "target": "rain", "task": "regression",
        "steps": [
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["c", "label", "date"]},
            {"op": "standardize", "columns": "auto"},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2, 1)
    write_evaluation(paths["run"], "trivial_test", [{
        "rows": 8, "better_rows": 6, "worse_rows": 2,
        "trivial_answer": 0.05,
        "trivial_name": "常に平均値 (0.05) を返すモデル",
    }])
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    made = client.post("/api/bundles/create", json={
        "name": "雨の量", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert made.status_code == 201, made.text
    shutil.copytree(made.json()["path"], paths["run"] / "inference")
    assert client.delete(f"/api/bundles/{made.json()['id']}").is_success
    problem = example_problem(FORECAST_SAMPLE)
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "rain"
    part.pop("series_by")
    part["horizon"] = 3
    part["baseline"] = "3 日後も前の日と同じと答える"
    problem["information"] = {
        "columns": ["date", "a", "b", "c", "rain", "label"],
        "known": ["a", "b"], "unknown": ["c"],
    }
    save(tmp_path, "aaaaaaaaaaaa", problem, project)
    stub_needs(monkeypatch, True)

    # 学習・評価の次にすることから開いたときの登録で, 問題につなぐ
    body = auto(client, "aaaaaaaaaaaa").json()
    assert body["created"] is True
    bundle = body["bundle"]
    assert bundle["problem_note"] is None and bundle["problem"]

    source = tmp_path / "new.csv"
    fresh = pd.read_csv(csv)
    fresh["c"] = fresh["c"] + 1000
    fresh.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    view = response.json()
    # 推論は問題を読んでいる (問題の値と, 問題で答えた比べる相手の名前)
    assert view["problem_info"]["id"] == "aaaaaaaaaaaa"
    assert view["problem_info"]["baseline"] == "3 日後も前の日と同じと答える"
    assert view["check"]["named"] == "3 日後も前の日と同じと答える"
    # 結論の型は最新の答えで, 集計を先頭に足しても元の箇条を落とさない
    points = view["brief"]["points"]
    assert view["brief"].get("latest") is not None
    assert points[0].startswith("推論した全体では、")
    assert (
        "比べる相手は、学習・評価の判定と同じ「常に平均値 (0.05) を返す"
        "モデル」です。"
    ) in points
    assert (
        "問題の設定で答えた比べる相手「3 日後も前の日と同じと答える」とは"
        "比べていません。その相手とも比べるには、学習・評価の段階で「今の"
        "やり方をデータでどう書きますか」に答えて学習し直し、推論パッケージ"
        "を作り直してください。"
    ) in points


def test_untested_title() -> None:
    """
    答えた比べる相手と比べずに当てになるとした要約にだけ, 何を上回ったか
    の見出しを足すことを確かめる関数 (ML-Quest の判定と同じ文)

    Returns
    ----------
    None
    """
    untested = (
        "問題の設定で答えた比べる相手「前の日と同じ」とは比べていません。"
    )
    brief = {"verdict": "reliable", "points": ["MAE は 1 です。", untested]}
    assert untested_title(brief) == {
        **brief, "title": UNTESTED_TITLES["good"]
    }
    # 当てにならない要約と, 答えた相手と比べた要約は変えない
    for kept in (
        {**brief, "verdict": "unreliable"},
        {**brief, "verdict": "unknown"},
        {"verdict": "reliable", "points": ["MAE は 1 です。"]},
    ):
        assert untested_title(kept) == kept
    assert untested_title(None) is None
    # 学習の評価で確かさを下げた要約からは外す (見出しは当てになるときだけ)
    titled = untested_title(brief)
    assert titled is not None
    lowered = aligned_brief(
        titled, {"level": "unclear", "title": "注意", "text": ""}
    )
    assert lowered is not None
    assert lowered["verdict"] == "unknown"
    assert "title" not in lowered
