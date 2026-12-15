"""
推論の比べる相手 (学習・評価の判定と同じ相手) のテスト
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chains import write_data, write_part
from verdict_helpers import write_evaluation

from ml_provide.aheads import ahead_tally
from ml_provide.briefs import brief_of, compared_brief, unknown_brief
from ml_provide.checks import result_check
from ml_provide.rivals import table_answers, trivial_rows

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

# 量の比べる相手 (平均値 10 と中央値 16)
AMOUNT_RIVALS: dict[str, Any] = {
    "answers": [
        {"name": "常に平均値 (10) を返すモデル", "answer": 10.0},
        {"name": "常に中央値 (16) を返すモデル", "answer": 16.0},
    ],
    "current": None, "current_name": "今のやり方 (前の日と同じ)",
    "named": "前の日と同じ",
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
    assert "常に中央値 (16) を返すモデルの MAE (1) を下回ります。" in found[
        "reason"
    ]
    assert "同じ 4 件で、常に中央値 (16) を返すモデルの MAE は 1 になる。" in (
        found["points"]
    )
    assert (
        "比べる相手は、学習・評価の判定と同じ 2 つの相手のうち、最も手強い"
        "相手にした。"
    ) in found["points"]
    assert (
        "問題の 5 の節に書いた比べる相手 (前の日と同じ) とは比べていない。"
        "今のやり方をデータで書くと比べる。"
    ) in found["points"]


def test_no_rival_brief() -> None:
    """
    正解があるのに相手が無い結果は, そのことを理由に確認できないとする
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
    assert "常に中央値 (16) を返すモデルの MAE (" in brief["reason"]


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
    assert f"{view['check']['baseline_name']}の MAE (" in (
        view["brief"]["reason"]
    )
