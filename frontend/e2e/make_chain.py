"""
画面の E2E テスト用に, 段に分けた問題 (傘を持っていくか) と, 段ごとの学習の
プロジェクトの実験を作る

1 段目「天気」は, 日ごとの気象の記録から 3 日後の雨の量を当てる. 2 段目
「傘」は, 雨の量と湿度から傘が要るかを決める. 条件を変えて比べられるように,
傘の段は湿度を使う実験と, 雨の量だけを使う実験の 2 つを作る. 実験は ML-Found
と同じく出力先の下 (outputs/<名前>/<日付>/<時刻>) に run.json と重みを置く.
推論パッケージの登録と推論は, テストが画面と API から行う
"""

import json
import sys
from pathlib import Path
from typing import Any

import ml_quest
import numpy as np
import pandas as pd
import torch
import yaml
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

# 問題の識別子 (ML-Pathfinder の保存場所のディレクトリの名前)
PROBLEM_ID = "a1b2c3d4e5f6"

# 課題の答え (段に共通)
COMMON = {
    "issue.owner": "自分",
    "issue.pain": "傘を持っていくかを毎回迷う",
    "issue.current": "前の日の天気予報を見て決める",
    "issue.kpi.name": "傘の判断を外した日の割合",
    "issue.kpi.better": "lower",
    "decomposition": [{"cause": "先の天気が分からない",
                       "lever": "先の状態から傘が要るかを決める",
                       "ml": True}],
    "action.what": "折り畳み傘を持っていくか",
    "action.who": "自分",
    "action.when": "前の夜",
    "ml.use": True,
    "ml.reason": "先の降水を今のやり方で追えない",
    "verification.method": "backtest",
    "verification.backtest": "過去 1 年で外れの割合を比べる",
    "verification.success": "外れの割合が今のやり方より小さい",
    "operation.review": "月に 1 回",
    "operation.approver": "自分",
    "operation.stop": "外れが増えたら止める",
    "operation.remeasure": "月に 1 回",
    "information.columns": ["date", "humidity", "pressure", "rain", "label"],
}

# 1 段目 (3 日後の雨の量) の答え
WEATHER = {
    "ml.parts.0.role": "predict", "ml.parts.0.unit": "row",
    "ml.parts.0.output": "value", "ml.parts.0.target.source": "column",
    "ml.parts.0.target.kind": "column", "ml.parts.0.method": "scratch",
    "ml.parts.0.task": "regression",
    "ml.parts.0.target.column": "rain",
    "information.known": ["humidity", "pressure"],
    "information.unknown": ["label"],
    "ml.parts.0.what": "雨の量",
    "ml.parts.0.item": "日ごとの 1 行",
    "ml.parts.0.baseline": "前の日と同じ",
    "ml.parts.0.evaluation.metric": "mae",
    "ml.parts.0.evaluation.link": "雨の量の誤差が小さいほど判断が当たる",
}

# 2 段目 (傘が要るか) の答え
UMBRELLA = {
    "ml.parts.1.role": "predict", "ml.parts.1.unit": "row",
    "ml.parts.1.output": "class", "ml.parts.1.target.source": "column",
    "ml.parts.1.target.kind": "column", "ml.parts.1.method": "scratch",
    "ml.parts.1.information.columns": [
        "date", "humidity", "pressure", "rain", "label"
    ],
    "ml.parts.1.task": "classification",
    "ml.parts.1.target.column": "label",
    "ml.parts.1.positive": "要る",
    "ml.parts.1.information.known": ["rain", "humidity"],
    "ml.parts.1.information.unknown": ["pressure"],
    "ml.parts.1.from": [{"part": "天気", "output": "rain", "column": "rain"}],
    "ml.parts.1.what": "傘が要るか",
    "ml.parts.1.item": "日ごとの 1 行",
    "ml.parts.1.baseline": "予報で雨なら持っていく",
    "ml.parts.1.evaluation.metric": "accuracy",
    "ml.parts.1.evaluation.link": "判断の外れが減る",
    "action.part": "傘",
    "action.decision": {"type": "triage", "miss_cost": 5,
                        "false_alarm_cost": 1},
    "action.terms.action": "に傘を持っていく",
    "action.terms.unit": "日",
}


def linear_spec(width: int, outputs: int) -> dict[str, Any]:
    """
    全結合の 1 層のモデルの定義を返す関数

    Parameters
    ----------
    width: int
        入力の列の数
    outputs: int
        出力の幅

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, width]}},
        "nodes": {
            "head": {
                "unit": "nn.Linear",
                "params": {"in_features": width, "out_features": outputs},
                "inputs": "x",
            }
        },
        "outputs": {"logits": "head"},
    }

    return spec


def write_data(root: Path) -> Path:
    """
    日ごとの気象の記録の表を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    csv: Path
        表の CSV (date, humidity, pressure, rain, label)
    """
    # 雨の量は湿度が高く気圧が低いほど多い. 傘は雨の量が 1 以上で要る
    rng = np.random.default_rng(0)
    rows = 60
    humidity = rng.uniform(40, 95, rows)
    pressure = rng.uniform(995, 1025, rows)
    rain = np.clip(
        (humidity - 60) / 5 - (pressure - 1010) / 4 + rng.normal(0, 1, rows),
        0, None
    ).round(1)
    frame = pd.DataFrame({
        "date": pd.date_range("2026-11-01", periods=rows).strftime("%Y-%m-%d"),
        "humidity": humidity.round(1), "pressure": pressure.round(1),
        "rain": rain, "label": np.where(rain >= 1, "要る", "要らない"),
    })
    root.mkdir(parents=True, exist_ok=True)
    csv = root / "weather.csv"
    frame.to_csv(csv, index=False)

    return csv


def write_run(
    project: Path, csv: Path, recipe: dict[str, Any], width: int,
    outputs: int, run: str, weight: list[list[float]]
) -> dict[str, str]:
    """
    段の学習のプロジェクトに, データセット, 定義, 重みの実験を置く関数

    Parameters
    ----------
    project: Path
        段の学習のプロジェクト
    csv: Path
        表の CSV
    recipe: dict[str, Any]
        データセットのレシピ
    width: int
        入力の列の数
    outputs: int
        出力の幅
    run: str
        出力先からの実験の場所 (<名前>/<日付>/<時刻>)
    weight: list[list[float]]
        全結合の重み (出力ごとの行. 学習の代わりに決めた値で, 結果が
        条件で変わるようにする)

    Returns
    ----------
    paths: dict[str, str]
        推論パッケージを作る API に渡す dataset, spec, weights の場所
    """
    dataset = project / "datasets" / run.replace("/", "-")
    export_dataset(load_data(csv), recipe, dataset)
    spec = dataset / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(width, outputs)),
                    encoding="utf-8")
    place = project / "outputs" / run
    place.mkdir(parents=True)
    (place / "run.json").write_text('{"status": "completed"}',
                                    encoding="utf-8")
    state = build_model(linear_spec(width, outputs), seed=0).state_dict()
    for key in state:
        if key.endswith("weight"):
            state[key] = torch.tensor(weight, dtype=state[key].dtype)
        elif key.endswith("bias"):
            state[key] = torch.zeros_like(state[key])
    torch.save(state, place / "final_model.pt")
    paths = {"dataset": str(dataset), "spec": str(spec),
             "weights": str(place)}

    return paths


def write_jma(path: Path, frame: pd.DataFrame) -> Path:
    """
    日ごとの気象の記録を, 気象庁のサイトから落とした CSV の形で書く関数

    先頭に説明の行と地点の行があり, 項目名の行の後に空の行と品質情報の
    行が続く. 項目は品質情報の列と並び, 文字コードは Shift_JIS

    Parameters
    ----------
    path: Path
        書くファイル
    frame: pd.DataFrame
        日ごとの気象の記録 (date, humidity, pressure, rain)

    Returns
    ----------
    path: Path
        書いたファイル
    """
    head = ["年月日", "平均湿度(％)", "平均湿度(％)", "平均現地気圧(hPa)",
            "平均現地気圧(hPa)", "降水量の合計(mm)", "降水量の合計(mm)"]
    note = ["", "", "品質情報", "", "品質情報", "", "品質情報"]
    lines = [
        "ダウンロードした時刻：2026/12/08 21:29:38",
        "",
        "," + ",".join(["東京"] * (len(head) - 1)),
        ",".join(head),
        "," * (len(head) - 1),
        ",".join(note),
    ]
    for _, row in frame.iterrows():
        stamp = pd.Timestamp(row["date"])
        day = f"{stamp.year}/{stamp.month}/{stamp.day}"
        lines.append(f"{day},{row['humidity']},8,{row['pressure']},8,"
                     f"{row['rain']},8")
    path.write_text("\n".join(lines) + "\n", encoding="cp932")

    return path


def main(work: Path) -> None:
    """
    段に分けた問題, 段ごとの実験, 推論するデータを作る関数

    Parameters
    ----------
    work: Path
        作業用の保存場所 (pathfinder/problems の下に問題を置く)

    Returns
    ----------
    None
    """
    root = work / "chain"
    csv = write_data(root)
    problem = ml_quest.new_problem("傘を持っていくか")
    for key, value in {**COMMON, **WEATHER}.items():
        problem = ml_quest.answer(problem, key, value)
    problem = ml_quest.add_part(problem, "傘")
    problem = ml_quest.answer(problem, "ml.parts.0.id", "天気")
    for key, value in UMBRELLA.items():
        problem = ml_quest.answer(problem, key, value)
    errors = [item for item in ml_quest.check(problem)
              if item["level"] == "error"]
    assert not errors, errors

    # 天気の段は 3 日先の雨の量. 傘の段は湿度ありと雨の量だけの 2 つ
    lead = [{"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"}]
    split = {"method": "random", "valid": 0.2, "seed": 0}
    places = {
        "weather": write_run(root / "weather", csv, {
            "format_version": 1, "target": "rain", "task": "regression",
            "steps": [*lead,
                      {"op": "drop_columns", "columns": ["label", "date"]},
                      {"op": "standardize", "columns": "auto"}],
            "split": split,
        }, 2, 1, "weather/2026-12-08/09-00-00", [[0.8, -0.8]]),
        "umbrella": write_run(root / "umbrella", csv, {
            "format_version": 1, "target": "label",
            "task": "classification",
            "steps": [{"op": "drop_columns",
                       "columns": ["pressure", "date"]},
                      {"op": "standardize", "columns": "auto"}],
            "split": split,
        }, 2, 2, "umbrella/2026-12-08/10-00-00", [[-1, -1], [1, 1]]),
        "rain_only": write_run(root / "umbrella", csv, {
            "format_version": 1, "target": "label",
            "task": "classification",
            "steps": [{"op": "drop_columns",
                       "columns": ["humidity", "pressure", "date"]},
                      {"op": "standardize", "columns": "auto"}],
            "split": split,
        }, 1, 2, "umbrella/2026-12-08/11-00-00", [[-2], [2]]),
    }
    for part, place in zip(problem["ml"]["parts"],
                           (root / "weather", root / "umbrella"),
                           strict=True):
        part["project"] = {"path": str(place.resolve())}
    folder = work / "pathfinder" / "problems" / PROBLEM_ID
    folder.mkdir(parents=True)
    ml_quest.save_problem(problem, folder / "problem.yaml")

    # 推論するデータ (直近の 30 日) と, 同じ日を気象庁の CSV の形で書いた
    # もの, テストが読む場所
    source = root / "recent.csv"
    pd.read_csv(csv).tail(30).to_csv(source, index=False)
    jma = write_jma(root / "jma.csv", pd.read_csv(csv).tail(30))
    (root / "places.json").write_text(json.dumps(
        {**places, "source": str(source), "jma": str(jma),
         "problem": PROBLEM_ID},
        ensure_ascii=False
    ), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
