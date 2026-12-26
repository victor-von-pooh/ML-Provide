"""
評価で測ったモデルと比べる相手を, 同じ件, 同じ単位, 同じクラスで比べること
のテスト
"""

import os
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from test_api import client  # noqa: F401
from test_measurements import (
    AMOUNT_TABLE,
    CHOOSE,
    CREATED,
    PROBLEM,
    USABLE,
    add_amount,
    add_class,
    add_model,
    amount_problem,
    amount_rows,
    class_problem,
    evaluation_of,
    kept_in,
    post,
    refused,
    saved,
)
from test_progress import save
from verdict_helpers import write_evaluation

from ml_provide import measure as measure_module
from ml_provide import measurements as measurements_module
from ml_provide.measure import aligned
from ml_provide.rivals import UNIT_NOTE, rival_spec
from ml_provide.store import Store


def constant_table(answers: dict[str, float]) -> list[dict[str, Any]]:
    """
    学習用の値を常に返すモデルの, 量の評価の表の行を作る関数

    Parameters
    ----------
    answers: dict[str, float]
        名前 (平均値や中央値) から返す値

    Returns
    ----------
    rows: list[dict[str, Any]]
        評価の表の行
    """
    rows = [{
        "rows": 9, "better_rows": 5, "worse_rows": 4, "trivial_answer": value,
        "trivial_name": f"常に{name} ({value:.4g}) を返すモデル",
    } for name, value in answers.items()]

    return rows


def error_of(answer: Any, truth: pd.Series) -> float:
    """
    MAE を手計算する関数

    Parameters
    ----------
    answer: Any
        答え (1 つの値か列)
    truth: pd.Series
        正解

    Returns
    ----------
    error: float
        差の絶対値の平均
    """
    error = float((answer - truth).abs().mean())

    return error


def main_value(view: Optional[dict[str, Any]]) -> tuple[float, int]:
    """
    測った結果の主な項目の値と件の数を返す関数

    Parameters
    ----------
    view: Optional[dict[str, Any]]
        測った結果

    Returns
    ----------
    main: tuple[float, int]
        値と件の数
    """
    assert view is not None
    main = view["metrics"][0]

    return main["value"], main["count"]


def answered(api: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """
    番号から答えを求める API を呼び, 返ってきた中身を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    body: dict[str, Any]
        リクエスト

    Returns
    ----------
    view: dict[str, Any]
        返ってきた中身
    """
    response = api.post("/api/measurements/answer", json=body)
    assert response.status_code == 200, response.text
    view: dict[str, Any] = response.json()

    return view


def numbers_of(view: dict[str, Any]) -> dict[str, Any]:
    """
    測ったときの返事から, 番号から答えを求める API に渡す番号を作る関数

    Parameters
    ----------
    view: dict[str, Any]
        測る API の返事

    Returns
    ----------
    numbers: dict[str, Any]
        measurement, simple と, 測れた current, other の番号
    """
    numbers = {
        "measurement": view["measurement"]["id"],
        "simple": view["simple"]["candidates"],
    }
    for name in ("current", "other"):
        if view[name] is not None and view[name]["measurement"] is not None:
            numbers[name] = view[name]["measurement"]["id"]

    return numbers


def weights_file(api: TestClient, bundle: str) -> Path:
    """
    登録した推論パッケージの重みのファイルを返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id

    Returns
    ----------
    path: Path
        重みのファイル
    """
    place = Path(api.get(f"/api/bundles/{bundle}").json()["path"])

    return next(place.rglob("*.pt"))


def rebuild(path: Path, bias: float) -> None:
    """
    量の推論パッケージを, x に bias を足した値を答えるものに作り直す関数

    Parameters
    ----------
    path: Path
        重みのファイル
    bias: float
        足す値

    Returns
    ----------
    None
    """
    torch.save({"nodes.head.weight": torch.tensor([[1.0]]),
                "nodes.head.bias": torch.tensor([bias])}, path)


def test_simple_is_chosen_on_model_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    評価の表の多くを学習に使ったモデルでは, モデルが測れた件だけで簡単な
    やり方を選んで比べ, 前のモデルとの差には同じ件での双方の値が付くことを
    確かめる関数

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
    # 学習に使った 240 行は中央値に近い値が多く, 使っていない 60 行は平均値に
    # 近い
    random = np.random.default_rng(11)
    learned = pd.DataFrame({"x": np.arange(240.0)})
    learned["y"] = np.where(
        np.arange(240) % 10 < 8, 10.0, 60.0
    ) + random.normal(0, 0.5, 240).round(2)
    fresh = pd.DataFrame({"x": np.arange(1000.0, 1060.0)})
    fresh["y"] = 22.0 + random.normal(0, 1, 60).round(2)
    learned["h"] = (learned["y"] + random.normal(0, 1, 240)).round(2)
    random.normal(0, 1, 60)
    fresh["h"] = (fresh["y"] + random.normal(0, 4.5, 60)).round(2)
    rows = pd.concat([learned, fresh]).reset_index(drop=True)
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    centers = {"平均値": learned["y"].mean(), "中央値": learned["y"].median()}
    recipe = {"target": "y", "task": "regression",
              "steps": [{"op": "drop_columns", "columns": ["x"]}]}
    table = constant_table(centers)
    new = add_model(client, tmp_path, "後", learned, recipe, [[1.0]], [0.0],
                    table)
    old = add_model(client, tmp_path, "前", learned + 5000.0, recipe,
                    [[1.0]], [1.5], table)
    evaluation = evaluation_of(csv)
    view = post(client, new, evaluation, question=USABLE, other_bundle=old)

    # 手計算 (使っていない 60 行. 全ての行では中央値の方が良い)
    truth = fresh["y"]
    model = error_of(fresh["h"], truth)
    errors = {name: error_of(value, truth) for name, value in centers.items()}
    everywhere = {name: error_of(value, rows["y"])
                  for name, value in centers.items()}
    assert (round(model, 2), round(errors["平均値"], 2),
            round(errors["中央値"], 2)) == (4.19, 2.08, 11.87)
    assert round(everywhere["中央値"], 2) == 10.58 < everywhere["平均値"]

    assert main_value(view["measurement"]) == (pytest.approx(model), 60)
    simple = view["simple"]["measurement"]
    assert "平均値" in simple["subject"]["name"]
    assert main_value(simple) == (pytest.approx(errors["平均値"]), 60)
    assert simple["left_out"] == {"failed": 0, "unlabeled": 0, "learned": 0}
    assert view["answer"]["level"] == "bad"
    assert "簡単なやり方より悪い" in view["answer"]["reasons"][0]

    # 前のモデルとの差と, 同じ 60 行での双方の値
    before = error_of(fresh["h"] + 1.5, truth)
    gap = view["gap"]
    assert (gap["measurement"], gap["other"], gap["value"]) == (
        pytest.approx((model, before, model - before))
    )
    assert gap["value"] < 0 and gap["count"] == 60
    assert main_value(view["other"]["measurement"]) == (
        pytest.approx(error_of(rows["h"] + 1.5, rows["y"])), 300
    )

    # 残した結果は, 測れた全ての行の値のまま
    found = {}
    for number in view["simple"]["candidates"]:
        kept = client.get(f"/api/measurements/{number}").json()
        assert len(kept["items"]) == 300
        found[kept["subject"]["name"][2:5]] = main_value(kept)[0]
    assert found == pytest.approx(everywhere)

    # 番号からも, 測ったときと同じ返事 (今のやり方は番号が無いので渡さない)
    assert answered(
        client, {"question": USABLE, **numbers_of(view)}
    ) == {**view, "current": None}

    # 全ての行を測れたモデルは, 残した同じ候補から中央値を選ぶ
    count = len(saved(client))
    turned = post(client, old, evaluation, question=USABLE)
    assert turned["simple"]["candidates"] == view["simple"]["candidates"]
    assert main_value(turned["simple"]["measurement"]) == (
        pytest.approx(everywhere["中央値"]), 300
    )
    assert len(saved(client)) == count

    # 渡す順を入れ替えても, 差の双方の値は同じ 60 行のもの
    gap = post(client, old, evaluation, other_bundle=new)["gap"]
    assert (gap["measurement"], gap["other"], gap["value"]) == (
        pytest.approx((before, model, before - model))
    )


def test_line_is_compared_on_model_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    簡単なやり方が使ってよい線に届くかを, モデルが測れた件だけで決め, 今の
    やり方の値も同じ件のものを返すことを確かめる関数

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
    # 学習に使った易しい 150 行と, 使っていない難しい 50 行
    random = np.random.default_rng(0)
    learned = pd.DataFrame({
        "x": np.arange(150.0), "y": 100 + random.normal(0, 1, 150).round(3)
    })
    learned["guess"] = learned["y"] + random.normal(0, 0.5, 150).round(3)
    learned["hint"] = learned["y"] - 100
    fresh = pd.DataFrame({
        "x": np.arange(1000.0, 1050.0),
        "y": 100 + random.choice([-20, 20], 50)
        + random.normal(0, 1, 50).round(3),
    })
    fresh["guess"] = fresh["y"] + random.normal(0, 14, 50).round(3)
    fresh["hint"] = fresh["y"] - 100 + random.normal(0, 8, 50).round(3)
    rows = pd.concat([learned, fresh]).reset_index(drop=True)
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    center = learned["y"].mean()
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_model(
        client, tmp_path, "量", learned,
        {"target": "y", "task": "regression",
         "steps": [{"op": "drop_columns", "columns": ["guess", "x"]}]},
        [[1.0]], [100.0], constant_table({"平均値": center}), problem
    )
    view = post(client, bundle, evaluation_of(csv),
                question={**USABLE, "line": 10.0})

    # 手計算 (全ての行と, 使っていない 50 行)
    pairs = {name: (error_of(answer, rows["y"]),
                    error_of(answer.iloc[150:], fresh["y"].set_axis(
                        range(150, 200)
                    )))
             for name, answer in (
                 ("current", rows["guess"]),
                 ("simple", pd.Series(center, index=rows.index)),
             )}
    assert [round(value, 2) for value in pairs["simple"]] == [5.63, 20.16]
    assert [round(value, 2) for value in pairs["current"]] == [3.22, 11.59]
    model = error_of(100 + fresh["hint"], fresh["y"])
    assert round(model, 2) == 6.56

    assert main_value(view["measurement"]) == (pytest.approx(model), 50)
    for name, (_, expected) in pairs.items():
        assert main_value(view[name]["measurement"]) == (
            pytest.approx(expected), 50
        )
    assert view["answer"]["label"] == "使ってよい"
    assert not any("簡単なやり方でも同じ線に届きます" in text
                   for key in ("reasons", "missing", "limits")
                   for text in view["answer"][key])
    # 番号からも, 測ったときと同じ返事
    assert answered(client, {
        "question": {**USABLE, "line": 10.0}, **numbers_of(view)
    }) == view


def test_unpredicted_rows_are_not_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    先の期を当てるモデルが予測できない最初の行を, 簡単なやり方でも数えない
    ことを確かめる関数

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
    # 2 日先を当てるモデルと, 予測できない 2 行だけが大きい表
    random = np.random.default_rng(8)
    truth = 50 + 10 * np.sin(np.arange(40)) + random.normal(0, 1, 40)
    truth[:2] = [5000.0, 4000.0]
    rows = pd.DataFrame({
        "day": pd.date_range("2026-01-01", periods=40).strftime("%Y-%m-%d"),
        "x": np.arange(40.0), "y": truth.round(2),
    })
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    train = pd.DataFrame({
        "day": pd.date_range("2020-01-01", periods=30).strftime("%Y-%m-%d"),
        "x": np.arange(30.0) + 900, "y": 50.0 + np.arange(30),
    })
    bundle = add_model(client, tmp_path, "先", train, {
        "target": "y", "task": "regression", "steps": [
            {"op": "lead", "horizon": 2, "time": "day", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["day"]},
        ],
    }, [[0.0]], [52.0], constant_table({"平均値": 50.0}))
    view = post(client, bundle, evaluation_of(csv),
                question={**USABLE, "line": 20.0})
    expected = error_of(50.0, rows["y"].iloc[2:])
    assert round(expected, 2) == 6.47
    assert round(error_of(50.0, rows["y"]), 2) == 228.65
    assert main_value(view["measurement"])[1] == 38
    assert view["measurement"]["left_out"]["failed"] == 2
    assert main_value(view["simple"]["measurement"]) == (
        pytest.approx(expected), 38
    )
    assert any("簡単なやり方でも同じ線に届きます" in text
               for text in [*view["answer"]["reasons"],
                            *view["answer"]["limits"]])


def test_missing_current_is_counted_on_model_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    今のやり方が答えられなかった件を, モデルが測れた件のうち何件かで知らせる
    ことを確かめる関数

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
    # 学習に使った 12 行のうち 3 行と, 使っていない 40 行のうち 2 行が空
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    learned = amount_rows(12)[["x", "guess", "y"]] + 1000.0
    learned.loc[:2, "guess"] = np.nan
    bundle = add_model(
        client, tmp_path, "量", learned,
        {"target": "y", "task": "regression",
         "steps": [{"op": "drop_columns", "columns": ["guess"]}]},
        [[1.0]], [0.0], AMOUNT_TABLE, problem
    )
    fresh = amount_rows()[["x", "guess", "y"]]
    fresh.loc[[5, 7], "guess"] = np.nan
    csv = tmp_path / "rows.csv"
    pd.concat([fresh, learned]).to_csv(csv, index=False)
    view = post(client, bundle, evaluation_of(csv), question=USABLE)
    current = view["current"]["measurement"]
    assert main_value(view["measurement"])[1] == 40
    assert main_value(current) == (
        pytest.approx(error_of(fresh["guess"], fresh["y"])), 38
    )
    assert current["left_out"] == {"failed": 2, "unlabeled": 0, "learned": 0}
    assert current["notes"] == [
        "モデルが測れた 40 行のうち 2 行は、答えを作れなかったので比べていま"
        "せん。"
    ]
    kept = client.get(f"/api/measurements/{current['id']}").json()
    assert kept["left_out"]["failed"] == 5
    assert kept["metrics"][0]["count"] == 47


def test_other_setting_is_told_everywhere(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    測り方の違う結果の番号を今のやり方か簡単なやり方として渡すと, 値も答えも
    出さずに同じ理由を返し, 前のモデルとの差は出すことを確かめる関数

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
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    old = add_amount(client, tmp_path, "前", 3.0)
    new = add_amount(client, tmp_path, "後", 0.5)
    evaluation = evaluation_of(csv)
    view = post(client, new, evaluation, question=USABLE, other_bundle=old)
    by_day = post(client, new, evaluation, id_column="day")
    reason = measure_module.OTHER_SETTING.format(name="件を見分ける列")
    numbers = numbers_of(view)
    for name in ("current", "simple"):
        found = answered(client, {
            "question": USABLE, **numbers,
            name: numbers_of(by_day)["simple"][0],
        })
        assert found[name]["measurement"] is None
        assert found[name]["reason"] == reason
        assert found["answer"] is None and found["answer_reason"] == reason
        assert found["gap"] == view["gap"] is not None
        # 「どれにするか」の答えは, 今のやり方と簡単なやり方に頼らない
        chosen = answered(client, {
            "question": CHOOSE, **numbers,
            name: numbers_of(by_day)["simple"][0],
        })
        assert chosen[name]["reason"] == reason
        assert chosen["answer"]["answer"] == "first"

    # 評価のデータの中身が違う結果も, 値を出さない
    changed = amount_rows()
    changed["y"] += 1.0
    changed.to_csv(csv, index=False)
    later = numbers_of(post(client, new, evaluation))
    found = answered(client, {
        "question": USABLE, **numbers, "simple": later["simple"],
    })
    assert found["simple"]["measurement"] is None
    assert "評価のデータの中身が変わっている" in found["simple"]["reason"]
    assert found["answer_reason"] == found["simple"]["reason"]


def test_all_rows_were_learned(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    評価の行を全て学習に使っていて, モデルを 1 件も測れなければ, 簡単な
    やり方の値も出さずに理由を返すことを確かめる関数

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
    bundle = add_amount(client, tmp_path)
    csv = tmp_path / "量" / "train.csv"
    view = post(client, bundle, evaluation_of(csv), question=USABLE)
    assert view["measurement"]["left_out"]["learned"] == 12
    main = view["measurement"]["metrics"][0]
    assert main["value"] is None and main["reason"]
    assert view["simple"]["measurement"] is None
    assert view["simple"]["reason"] == main["reason"]
    assert len(view["simple"]["candidates"]) == 2
    assert view["answer"]["level"] == "unknown"


def test_logged_target_keeps_unit(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    目的の値を対数にして学習したモデルでは, 元の単位に正しく戻せる中央値だけ
    と比べ, 外した平均値を知らせることを確かめる関数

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
    random = np.random.default_rng(5)
    x = random.normal(3.9, 0.6, 121).round(3)
    rows = pd.DataFrame({"x": x[:60], "y": np.expm1(
        x[:60] + random.normal(0, 0.3, 60)
    ).round(2)})
    train = pd.DataFrame({"x": x[60:] + 10.0, "y": np.expm1(x[60:]).round(2)})
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    logged = np.log1p(train["y"])
    recipe = {"target": "y", "task": "regression",
              "steps": [{"op": "log", "columns": ["y"]}]}
    centers = {"平均値": logged.mean(), "中央値": logged.median()}
    bundle = add_model(client, tmp_path, "対数", train, recipe, [[1.0]],
                       [0.0], constant_table(centers))
    view = post(client, bundle, evaluation_of(csv), question=USABLE)

    # 元の値の中央値での値. 対数のままの値では, 大差に見える
    center = train["y"].median()
    simple = view["simple"]["measurement"]
    assert simple["subject"]["name"] == (
        f"常に中央値 ({center:.4g}) を返すモデル"
    )
    assert simple["subject"]["answer"] == pytest.approx(center)
    value = error_of(center, rows["y"])
    assert main_value(simple) == (pytest.approx(value), 60)
    assert error_of(centers["中央値"], rows["y"]) > value * 1.5
    assert len(view["simple"]["candidates"]) == 1
    lost = f"常に平均値 ({centers['平均値']:.4g}) を返すモデル"
    assert simple["notes"] == [UNIT_NOTE.format(
        names=f"「{lost}」", where="評価のデータ"
    )]
    assert view["measurement"]["notes"] == []

    # 今の推論の画面の比べる相手も, 同じ単位と値
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(csv)})
    check = response.json()["check"]
    assert check["baseline_name"] == simple["subject"]["name"]
    assert check["baseline"] == pytest.approx(value, rel=1e-3)
    assert check["unrestored"] == [lost]
    assert "uncounted" not in check

    # 損で比べる相手 (学習用の分位点を常に答える) も元の単位
    write_evaluation(tmp_path / "対数" / "run", "decision_test", [{
        "trivial_answer": 4.0,
        "trivial_name": "常に学習用データの 75% 分位点 (4) を答える場合",
    }])
    path = client.get(f"/api/bundles/{bundle}").json()["path"]
    spec = rival_spec(Store(kept_in(client).parent), bundle,
                      ml_inference.load_bundle(path),
                      {"bundle": {"path": path}}, "y")
    assert spec["quantile"] == {
        "name": "常に学習用データの 75% 分位点 (53.6) を答える場合",
        "percent": 75, "answer": pytest.approx(np.expm1(4.0)),
    }

    # 平均値しか無ければ, 測らずに理由を返す
    only = add_model(client, tmp_path, "平均だけ", train, recipe, [[1.0]],
                     [0.0], constant_table({"平均値": centers["平均値"]}))
    view = post(client, only, evaluation_of(csv), question=USABLE)
    assert view["simple"] == {
        "measurement": None, "reason": measure_module.NO_UNIT,
        "candidates": [],
    }
    assert view["answer"]["level"] == "unknown"


@pytest.mark.parametrize("turned", [True, False])
def test_logged_model_is_judged_by_rest(
    client: TestClient, tmp_path: Path, turned: bool  # noqa: F811
) -> None:
    """
    目的の値を対数にして学習したモデルが, 渡した表で残った相手に大きく負けたら,
    学習のときの評価が良くても「当てにならない」と結論を出し, 勝てば学習の
    ときの判定のままにすることを確かめる関数

    平均値を比べる相手から外したことは, 数え直せないからでなく, 元の単位に
    戻せないからだと知らせる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    turned: bool
        渡した表で x と y の関係が逆になったか

    Returns
    ----------
    None
    """
    random = np.random.default_rng(0)
    count = 200
    train = pd.DataFrame({
        "x": random.uniform(1, 4, count).round(4),
        "day": pd.date_range("2025-01-01", periods=count).strftime("%Y-%m-%d"),
    })
    train["y"] = np.expm1(train["x"] + random.normal(0, 0.2, count)).round(3)
    train["now"] = (
        train["y"] * np.exp(random.normal(0, 0.5, count))
    ).round(3)
    # 学習のときの評価では, 60 行のうち 55 行で勝っている
    logged = np.log1p(train["y"])
    table = [
        {**row, "rows": 60, "better_rows": 55, "worse_rows": 5}
        for row in constant_table({"平均値": logged.mean(),
                                   "中央値": logged.median()})
    ]
    rows = pd.DataFrame({
        "x": random.uniform(1, 4, 100).round(4),
        "day": pd.date_range("2026-01-01", periods=100).strftime("%Y-%m-%d"),
    })
    noise = random.normal(0, 0.2, 100)
    rows["y"] = np.expm1(
        (5 - rows["x"] if turned else rows["x"]) + noise
    ).round(3)
    rows["now"] = (rows["y"] * np.exp(
        random.normal(0, 0.2 if turned else 0.9, 100)
    )).round(3)
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    problem = example_problem("総菜を作る量")
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "y"
    part["time_column"] = "day"
    part.pop("series_by")
    problem["information"] = {
        "columns": ["x", "day", "now", "y"], "known": ["x"], "unknown": [],
    }
    problem = ml_quest.answer(problem, "action.current",
                              {"type": "column", "column": "now"})
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})
    steps = [{"op": "drop_columns", "columns": ["now", "day"]},
             {"op": "log", "columns": ["y"]}]
    bundle = add_model(
        client, tmp_path, "対数", train,
        {"target": "y", "task": "regression", "steps": steps}, [[1.0]], [0.0],
        table, PROBLEM
    )
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(csv)})
    assert response.status_code == 201, response.text
    check, brief = (response.json()[key] for key in ("check", "brief"))
    center = f"常に中央値 ({train['y'].median():.4g}) を返すモデル"
    lost = table[0]["trivial_name"]
    model = error_of(np.expm1(rows["x"]), rows["y"])
    assert check["value"] == pytest.approx(model, rel=1e-3)
    assert check["unrestored"] == [lost]
    assert center in check["rival_names"] and len(check["rival_names"]) == 2
    if turned:
        # モデル 21.48, いつも中央値 11.15, 今のやり方 1.98
        best = error_of(rows["now"], rows["y"])
        rest = error_of(train["y"].median(), rows["y"])
        assert [round(value, 2) for value in (model, rest, best)] == [
            21.48, 11.15, 1.98
        ]
        assert check["baseline"] == pytest.approx(best, rel=1e-3)
        assert (brief["level"], brief["verdict"]) == ("bad", "unreliable")
    else:
        assert (brief["level"], brief["verdict"]) == ("good", "reliable")
        assert brief["basis"] == "experiment"
    assert UNIT_NOTE.format(names=f"「{lost}」", where="渡した表") in (
        brief["points"]
    )
    joined = "".join(brief["points"])
    assert "数え直せ" not in joined
    assert "学習・評価の判定と同じ相手" not in joined


@pytest.mark.parametrize("step", ["standardize", "minmax"])
def test_scaled_target_keeps_unit(
    client: TestClient, tmp_path: Path, step: str  # noqa: F811
) -> None:
    """
    目的の値を標準化か 0 から 1 の範囲に直して学習したモデルでは, 平均値も
    中央値も元の単位に戻して比べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    step: str
        目的の値の変え方

    Returns
    ----------
    None
    """
    train = amount_rows(12)[["x", "y"]]
    train.loc[11, "y"] = 90.0
    shift, scale = (
        (train["y"].mean(), train["y"].std()) if step == "standardize"
        else (train["y"].min(), train["y"].max() - train["y"].min())
    )
    centers = {"平均値": train["y"].mean(), "中央値": train["y"].median()}
    train["x"] += 1000.0
    rows = amount_rows()
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    bundle = add_model(
        client, tmp_path, "量", train,
        {"target": "y", "task": "regression",
         "steps": [{"op": step, "columns": ["y"]}]},
        [[1.0]], [0.0], constant_table({
            name: (value - shift) / scale for name, value in centers.items()
        })
    )
    view = post(client, bundle, evaluation_of(csv))
    found = {}
    for number in view["simple"]["candidates"]:
        kept = client.get(f"/api/measurements/{number}").json()
        found[kept["subject"]["name"]] = main_value(kept)[0]
    expected = {
        f"常に{name} ({value:.4g}) を返すモデル": error_of(value, rows["y"])
        for name, value in centers.items()
    }
    assert found == pytest.approx(expected, rel=1e-5)
    assert view["simple"]["measurement"]["notes"] == []


def shop_rows(kinds: dict[str, int], start: float = 0.0) -> pd.DataFrame:
    """
    種類ごとの件の数を決めた, 分類の表を作る関数

    Parameters
    ----------
    kinds: dict[str, int]
        種類から件の数
    start: float = 0.0
        x の最初の値

    Returns
    ----------
    frame: pd.DataFrame
        x (入力), called (今のやり方の列), label (正解)
    """
    label = np.repeat(list(kinds), list(kinds.values()))
    x = np.arange(len(label), dtype=float)
    frame = pd.DataFrame({
        "x": x + start, "called": np.where(x % 3 == 0, "済", "未"),
        "label": label,
    })

    return frame


def add_encoded(
    api: TestClient, root: Path, name: str, kinds: list[str],
    problem: Optional[str] = None
) -> str:
    """
    クラスを番号に変えて学習し, いつも番号の 0 を答える推論パッケージを登録
    する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str
        名前
    kinds: list[str]
        学習用のデータの種類
    problem: Optional[str] = None
        つなぐ問題の識別子

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    count = len(kinds)
    bundle = add_model(
        api, root, name, shop_rows(dict.fromkeys(kinds, 5), 1000.0),
        {"target": "label", "task": "classification", "steps": [
            {"op": "drop_columns", "columns": ["called"]},
            {"op": "label_encode", "columns": ["label"]},
        ]},
        [[0.0]] * count, [1.0, *[0.0] * (count - 1)],
        [{"rows": 9, "correct": 5, "trivial_correct": 4,
          "trivial_answer": "0", "trivial_kind": "constant"}], problem
    )

    return bundle


def test_encoded_simple_is_not_mixed_up(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    番号の 0 が別の種類を指す 2 つのモデルを続けて測っても, 簡単なやり方に
    前のモデルの結果を返さないことを確かめる関数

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
    csv = tmp_path / "rows.csv"
    shop_rows({"オンライン": 109, "店舗": 52, "電話": 39}).to_csv(
        csv, index=False
    )
    evaluation = evaluation_of(csv, "accuracy", "higher")
    two = add_encoded(client, tmp_path, "2 種類", ["店舗", "電話"])
    three = add_encoded(client, tmp_path, "3 種類",
                        ["オンライン", "店舗", "電話"])
    for bundle, kind, value in (
        (two, "店舗", 0.26), (three, "オンライン", 0.545)
    ):
        simple = post(client, bundle, evaluation)["simple"]["measurement"]
        assert simple["subject"]["answer"] == kind
        assert simple["subject"]["name"] == f"常に「{kind}」を返すモデル"
        assert main_value(simple) == (pytest.approx(value), 200)


@pytest.mark.parametrize("positive", ["b", "1"])
def test_encoded_current_is_not_mixed_up(
    client: TestClient, tmp_path: Path, positive: str  # noqa: F811
) -> None:
    """
    番号の 0 が別の種類を指す 2 つのモデルを続けて測っても, 分類の今の
    やり方に前のモデルの結果を返さないことを, 当たりのクラスを値で書いた
    問題と番号で書いた問題で確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    positive: str
        問題に書いた当たりのクラス

    Returns
    ----------
    None
    """
    rows = shop_rows({"a": 30, "aa": 10, "b": 20})
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    problem = class_problem(
        tmp_path, {"type": "column", "column": "called"}, positive
    )
    evaluation = evaluation_of(csv, "accuracy", "higher")
    for kind in ("a", "aa"):
        bundle = add_encoded(client, tmp_path, kind, [kind, "b"], problem)
        current = post(client, bundle, evaluation)["current"]
        assert current["reason"] is None
        answers = np.where(rows["called"] == "済", "b", kind)
        assert main_value(current["measurement"]) == (
            pytest.approx((answers == rows["label"]).mean()), 60
        )
        rule = current["measurement"]["subject"]["rule"]
        assert (rule["positive"], rule["other"]) == ("b", kind)


def test_current_needs_two_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    3 種類で学習したモデルでは, 今のやり方の印の無い行がどの種類かを決め
    られないので, 測らずに理由を返すことを確かめる関数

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
    csv = tmp_path / "rows.csv"
    shop_rows({"a": 30, "aa": 10, "b": 20}).to_csv(csv, index=False)
    problem = class_problem(
        tmp_path, {"type": "column", "column": "called"}, "b"
    )
    bundle = add_encoded(client, tmp_path, "3 種類", ["a", "aa", "b"],
                         problem)
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"))
    assert view["current"] == {
        "measurement": None, "reason": measure_module.CLASS_CURRENT
    }


@pytest.mark.parametrize(("names", "positive", "hit"), [
    (("1", "2"), "1", "1"),
    (("1", "2"), "2", "2"),
    # どちらの値でもないので, 番号として読む
    (("1", "2"), "0", "1"),
    (("継続", "解約"), "解約", "解約"),
    (("継続", "解約"), "1", "解約"),
])
def test_positive_is_read_the_same_way(
    client: TestClient, tmp_path: Path,  # noqa: F811
    names: tuple[str, str], positive: str, hit: str
) -> None:
    """
    問題に書いた当たりのクラスを, まずデータに書いてある値として読み, 今の
    やり方と再現率で同じクラスを指すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        データに書いてある 2 つの値 (番号の 0 と 1 の順)
    positive: str
        問題に書いた当たりのクラス
    hit: str
        指しているデータの値

    Returns
    ----------
    None
    """
    rows = shop_rows({names[0]: 40, names[1]: 20})
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    problem = class_problem(
        tmp_path, {"type": "column", "column": "called"}, positive
    )
    bundle = add_encoded(client, tmp_path, "番号", list(names), problem)
    guard = [{"name": "recall", "better": "higher", "line": 0.1}]
    view = post(client, bundle,
                evaluation_of(csv, "accuracy", "higher", guards=guard))
    called, truth = rows["called"] == "済", rows["label"] == hit
    current = view["current"]["measurement"]
    assert current["subject"]["reading"]["positive"] == hit
    assert [item["value"] for item in current["metrics"]] == pytest.approx([
        (called == truth).mean(), called[truth].mean()
    ])
    # いつも番号の 0 と答えるモデルの再現率
    assert view["measurement"]["metrics"][1]["value"] == (
        1.0 if hit == names[0] else 0.0
    )


def test_positive_from_conclusion_uses_written_name(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージの結論の決め方の陽性のクラスは学習のときの番号なので,
    データに書いてある名前に戻して測ることを確かめる関数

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
    csv = tmp_path / "rows.csv"
    shop_rows({"1": 40, "2": 20}).to_csv(csv, index=False)
    bundle = add_encoded(client, tmp_path, "番号", ["1", "2"])
    path = weights_file(client, bundle).parent / "inference.yaml"
    info = yaml.safe_load(path.read_text(encoding="utf-8"))
    info["conclusion"] = {"positive": "1", "threshold": 0.5}
    path.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    view = post(client, bundle, evaluation_of(csv, "recall", "higher"))
    # (番号の 1 は, データの 2)
    assert view["measurement"]["subject"]["reading"]["positive"] == "2"


def test_unknown_positive_is_told_with_names(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    当たりのクラスがどのクラスでもなければ, データに書いてある名前を挙げて
    断ることを確かめる関数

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
    csv = tmp_path / "rows.csv"
    shop_rows({"継続": 4, "解約": 2}).to_csv(csv, index=False)
    problem = class_problem(
        tmp_path, {"type": "column", "column": "called"}, "退会"
    )
    bundle = add_encoded(client, tmp_path, "番号", ["継続", "解約"], problem)
    detail = refused(client, bundle, evaluation_of(csv, "recall", "higher"))
    assert "陽性のクラス 退会 がありません" in detail
    assert "継続、解約" in detail


def test_bundle_rebuilt_while_waiting(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    順番を待つ間に推論パッケージが作り直されたら, 測るモデルも比べるモデルも
    新しいもので測ることを確かめる関数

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
    csv = tmp_path / "rows.csv"
    rows = amount_rows()
    rows.to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    new = add_amount(client, tmp_path, "後", 1.0)
    old = add_amount(client, tmp_path, "前", 2.0)
    # 2 つとも一度使って, メモリーに載せておく
    post(client, new, evaluation, other_bundle=old)
    files = [weights_file(client, bundle) for bundle in (new, old)]
    lock = measurements_module.PREDICT_LOCK

    class Waited:
        def __enter__(self) -> None:
            lock.acquire()
            for file, bias in zip(files, (5.0, 7.0), strict=True):
                rebuild(file, bias)

        def __exit__(self, *_: object) -> None:
            lock.release()

    monkeypatch.setattr(measurements_module, "PREDICT_LOCK", Waited())
    view = post(client, new, evaluation, other_bundle=old)
    monkeypatch.undo()
    for found, bias in ((view["measurement"], 5.0),
                        (view["other"]["measurement"], 7.0)):
        assert main_value(found)[0] == pytest.approx(
            error_of(rows["x"] + bias, rows["y"])
        )
    assert post(client, new, evaluation, other_bundle=old) == view


def test_bundle_rebuilt_while_measuring(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    測っている間に推論パッケージが作り直されたら, 結果を残さずに断り, 比べる
    モデルなら測れなかった理由にすることを確かめる関数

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
    csv = tmp_path / "rows.csv"
    rows = amount_rows()
    rows.to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    new = add_amount(client, tmp_path, "後", 1.0)
    old = add_amount(client, tmp_path, "前", 2.0)
    original = ml_inference.measure_bundle
    file = weights_file(client, old)

    def slow(bundle: Any, *args: Any, **options: Any) -> Any:
        counted = original(bundle, *args, **options)
        if file.is_relative_to(bundle.path):
            rebuild(file, 7.0)
        return counted

    monkeypatch.setattr(ml_inference, "measure_bundle", slow)
    assert refused(client, old, evaluation) == measure_module.REBUILT
    rebuild(file, 2.0)
    view = post(client, new, evaluation, question=CHOOSE, other_bundle=old)
    assert main_value(view["measurement"])[1] == 40
    assert view["other"] == {
        "measurement": None, "reason": measure_module.REBUILT
    }
    assert view["answer"] is None and view["gap"] is None
    monkeypatch.undo()

    # もう一度測れば, 作り直した後のモデルの値
    again = post(client, new, evaluation, other_bundle=old)["other"]
    assert main_value(again["measurement"])[0] == pytest.approx(
        error_of(rows["x"] + 7.0, rows["y"])
    )


@pytest.mark.parametrize("times", [1, 99])
def test_bundle_rebuilt_while_opening(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, times: int
) -> None:
    """
    推論パッケージを開いてから中身の印を取るまでに作り直されたら開き直し,
    作り直しが続けば断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    times: int
        作り直される回数

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    rows = amount_rows()
    rows.to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    bundle = add_amount(client, tmp_path, "量", 1.0)
    # 一度使って, メモリーに載せておく
    post(client, bundle, evaluation)
    file = weights_file(client, bundle)
    original = measure_module.bundle_mark
    left = [times]

    def marked(path: Path, weights: Optional[Path]) -> str:
        if left[0]:
            left[0] -= 1
            rebuild(file, 5.0 + left[0])
        return original(path, weights)

    monkeypatch.setattr(measure_module, "bundle_mark", marked)
    if times > 1:
        assert refused(client, bundle, evaluation) == measure_module.REBUILT
        return
    view = post(client, bundle, evaluation)
    assert main_value(view["measurement"])[0] == pytest.approx(
        error_of(rows["x"] + 5.0, rows["y"])
    )


def test_gap_tells_unchecked_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習に使った件を確かめられないモデルがあれば, 差がどちらに有利かもしれな
    いかを差に添えることを確かめる関数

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
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    new = add_amount(client, tmp_path, "後", 1.0)
    old = add_amount(client, tmp_path, "前", 2.0)
    first = post(client, new, evaluation, other_bundle=old)
    assert first["gap"]["notes"] == []
    for file in weights_file(client, old).parent.rglob("*learned*"):
        file.unlink()
    asked = {"question": CHOOSE, "other_bundle": old}
    view = post(client, new, evaluation, **asked)
    assert view["other"]["measurement"]["learned_checked"] is False
    assert view["gap"]["notes"] == [measure_module.UNCHECKED_OTHER]
    turned = post(client, old, evaluation, question=CHOOSE, other_bundle=new)
    assert turned["gap"]["notes"] == [measure_module.UNCHECKED_RESULT]
    assert view["gap"]["value"] == first["gap"]["value"]


def test_refuses_file_like_prediction(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読む権限の無いファイルと, 表のモデルに渡したフォルダを, 推論と同じ文で,
    中身を読む前に断ることを確かめる関数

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
    bundle = add_amount(client, tmp_path)
    closed = tmp_path / "closed.csv"
    amount_rows().to_csv(closed, index=False)
    closed.chmod(0)
    if os.access(closed, os.R_OK):
        pytest.skip("権限によらず読めるユーザー")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "rows.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    original = measure_module.path_version

    def version(path: Path) -> str:
        assert path != folder
        mark: str = original(path)
        return mark

    monkeypatch.setattr(measure_module, "path_version", version)
    for source in (closed, folder):
        response = client.post(f"/api/bundles/{bundle}/predict",
                               json={"source": str(source)})
        assert response.status_code == 400
        detail = refused(client, bundle, evaluation_of(source))
        assert detail == response.json()["detail"]
        assert detail.endswith("。")
    closed.chmod(0o644)


def test_lost_problem_is_told(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    つないだ問題のファイルが, 別の問題に変わったか, 壊れたか, 無くなったら,
    つないでいないのとは別の理由を返すことを確かめる関数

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
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_amount(client, tmp_path, problem=problem)
    assert post(client, bundle, evaluation)["current"]["reason"] is None
    save(tmp_path, PROBLEM, {
        **example_problem("総菜を作る量"),
        "created_at": CREATED.replace("2026", "2025"),
    })
    missed = {"measurement": None, "reason": measure_module.LOST_PROBLEM}
    assert post(client, bundle, evaluation)["current"] == missed
    files = [path for path in tmp_path.rglob("*")
             if path.is_file() and PROBLEM in str(path)]
    assert files
    for file in files:
        file.write_text("{", encoding="utf-8")
    assert post(client, bundle, evaluation)["current"] == missed
    for file in files:
        file.unlink()
    assert post(client, bundle, evaluation)["current"] == missed


def test_aligned_keeps_same_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    全ての件を双方が測れた結果は, そろえても値と信頼区間が変わらないことを
    確かめる関数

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
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path, table=AMOUNT_TABLE)
    guard = [{"name": "rmse", "better": "lower", "line": 5.0}]
    view = post(client, bundle, evaluation_of(csv, guards=guard),
                group_column="member")
    result, simple = (
        client.get(f"/api/measurements/{number}").json() for number in (
            view["measurement"]["id"], view["simple"]["measurement"]["id"]
        )
    )
    assert aligned(simple, result) == simple


def test_class_bundle_keeps_written_answers(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    クラスを番号に変えずに学習したモデルでは, 簡単なやり方と今のやり方の名前
    と答えが今までどおりなことを確かめる関数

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
    rows = shop_rows({"no": 40, "yes": 20})
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    bundle = add_class(client, tmp_path, problem=problem)
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"))
    simple = view["simple"]["measurement"]["subject"]
    assert (simple["name"], simple["answer"]) == (
        "常に「no」を返すモデル", "no"
    )
    rule = view["current"]["measurement"]["subject"]["rule"]
    assert (rule["positive"], rule["other"]) == ("yes", "no")
