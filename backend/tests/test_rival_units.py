"""
学習・評価の評価の表の値が, 目的の値の元の単位で書かれているか, 前処理の後の
単位で書かれているかを見分けて, 比べる相手を作ることのテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_eda import load_dataset
from ml_quest import EXPORTED_UNIT, ORIGINAL_UNIT, REBUILT_UNIT
from test_api import client  # noqa: F401
from test_measure_rivals import constant_table, error_of, main_value
from test_measurements import USABLE, add_model, evaluation_of, kept_in, post
from verdict_helpers import write_evaluation

from ml_provide.measure import NO_UNIT
from ml_provide.rivals import rival_spec, table_unit
from ml_provide.store import Store

# 今の ML-Provide が知らない, 値の単位の書き方
OTHER_UNIT = "別の単位"

# 目的の値の変え方 (学習のレシピの手順)
CLIP = {"op": "clip", "columns": ["y"]}
LOG = {"op": "log", "columns": ["y"]}
SCALE = {"op": "standardize", "columns": ["y"]}
RANGE = {"op": "minmax", "columns": ["y"]}


def errors_table(unit: Optional[str] = ORIGINAL_UNIT) -> list[dict[str, Any]]:
    """
    列ごとのずれの表の行を作る関数

    Parameters
    ----------
    unit: Optional[str] = ORIGINAL_UNIT
        値の単位 (None なら, 単位を書かない前の表の形)

    Returns
    ----------
    rows: list[dict[str, Any]]
        評価の表の行
    """
    row = {"column": "y", "mae": 1.0, "trivial_mae": 2.0, "rows": 9}
    rows = [row if unit is None else {**row, "value_unit": unit}]

    return rows


def skewed_rows(count: int, start: float) -> pd.DataFrame:
    """
    平均値と中央値の離れた, 量の表を作る関数

    Parameters
    ----------
    count: int
        行の数
    start: float
        x に足す値 (学習用と評価の行が重ならないように変える)

    Returns
    ----------
    frame: pd.DataFrame
        x (入力) と y (正解)
    """
    random = np.random.default_rng(count)
    x = random.normal(2.0, 0.8, count).clip(0.5).round(3)
    y = np.expm1(x + random.normal(0, 0.1, count)).round(3)
    frame = pd.DataFrame({"x": x + start, "y": y})

    return frame


def add_logged(
    api: TestClient, root: Path, name: str, steps: list[dict[str, Any]],
    original: bool
) -> tuple[str, dict[str, float]]:
    """
    目的の値を変えて学習した実験と評価の表を作り, 推論パッケージを登録する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str
        名前
    steps: list[dict[str, Any]]
        目的の値の変え方
    original: bool
        評価の表の値を元の単位で書くか (前の実験は前処理の後の単位で書く)

    Returns
    ----------
    made: tuple[str, dict[str, float]]
        推論パッケージの id と, 学習用の行から数えた元の単位の値 (平均値,
        中央値, 75% 分位点)
    """
    # (奇数の行なので, 中央値も 75% 分位点も行の値そのもの)
    train = skewed_rows(61, 100.0)
    bundle = add_model(api, root, name, train, {
        "target": "y", "task": "regression", "steps": steps,
    }, [[1.0]], [0.0])
    truth = train["y"]
    if CLIP in steps:
        low, high = truth.quantile([0.25, 0.75])
        wide = (high - low) * 1.5
        truth = truth.clip(low - wide, high + wide)
    changed = load_dataset(root / name / "dataset").frames["train"]["y"]
    centers, written = ({
        "平均値": float(values.mean()), "中央値": float(values.median()),
        "分位点": float(values.quantile(0.75)),
    } for values in (truth, truth if original else changed))

    # 学習のスクリプトが書く 3 つの表
    run = root / name / "run"
    quantile = written["分位点"]
    write_evaluation(run, "trivial_test", constant_table({
        label: written[label] for label in ("平均値", "中央値")
    }))
    write_evaluation(run, "target_errors_test", errors_table(
        ORIGINAL_UNIT if original else None
    ))
    write_evaluation(run, "decision_test", [{
        "trivial_answer": quantile, "trivial_name": (
            f"常に学習用データの 75% 分位点 ({quantile:.4g}) を答える場合"
        ),
    }])

    return bundle, centers


def spec_of(api: TestClient, bundle: str) -> dict[str, Any]:
    """
    推論パッケージの比べる相手を求める関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id

    Returns
    ----------
    spec: dict[str, Any]
        rival_spec の値
    """
    path = api.get(f"/api/bundles/{bundle}").json()["path"]
    spec = rival_spec(Store(kept_in(api).parent), bundle,
                      ml_inference.load_bundle(path),
                      {"bundle": {"path": path}}, "y")

    return spec


@pytest.mark.parametrize(("name", "units", "expected"), [
    ("target_errors_test", [ORIGINAL_UNIT], ORIGINAL_UNIT),
    ("target_errors_valid", [ORIGINAL_UNIT], ORIGINAL_UNIT),
    ("target_errors_test", [EXPORTED_UNIT], EXPORTED_UNIT),
    ("target_errors_test", [REBUILT_UNIT], REBUILT_UNIT),
    # 前の実験の表には, 単位の列が無い
    ("target_errors_test", [None], EXPORTED_UNIT),
    # 列ごとのずれの表が無い
    ("trivial_test", [ORIGINAL_UNIT], EXPORTED_UNIT),
    # 知らない単位と, どれか決まらない単位
    ("target_errors_test", [OTHER_UNIT], None),
    ("target_errors_test", [ORIGINAL_UNIT, None], None),
    ("target_errors_test", [ORIGINAL_UNIT, REBUILT_UNIT], None),
])
def test_table_unit(
    tmp_path: Path, name: str, units: list[Optional[str]],
    expected: Optional[str]
) -> None:
    """
    列ごとのずれの表に書いた単位だけで単位を見分け, 知らない単位をどちらかと
    決めつけないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        評価の名前
    units: list[Optional[str]]
        表の行ごとの単位
    expected: Optional[str]
        見分けた単位

    Returns
    ----------
    None
    """
    assert table_unit(tmp_path, "y") == EXPORTED_UNIT
    rows = [row for unit in units for row in errors_table(unit)]
    write_evaluation(tmp_path, name, rows, name.rsplit("_", 1)[1])
    assert table_unit(tmp_path, "y") == expected


def test_table_unit_is_per_column(tmp_path: Path) -> None:
    """
    正解の列が複数なら, 比べる列の行に書いた単位を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    other = {**errors_table(OTHER_UNIT)[0], "column": "z"}
    write_evaluation(tmp_path, "target_errors_test",
                     [*errors_table(), other])
    assert table_unit(tmp_path, "y") == ORIGINAL_UNIT
    assert table_unit(tmp_path, "z") is None


@pytest.mark.parametrize("original", [True, False])
@pytest.mark.parametrize("steps", [
    [], [LOG], [SCALE], [RANGE], [CLIP], [LOG, SCALE], [CLIP, LOG, SCALE],
], ids=["none", "log", "scale", "range", "clip", "log-scale", "all"])
def test_answers_are_original_unit(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], original: bool
) -> None:
    """
    評価の表がどちらの単位で書かれていても, 比べる相手の値と名前の中の数が,
    学習用の行から数えた元の単位の値になることを確かめる関数

    対数にすると平均値だけは元の単位に戻せないので, 前の実験では外し, 元の
    単位で書かれた実験では残す

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        目的の値の変え方
    original: bool
        評価の表の値を元の単位で書いたか

    Returns
    ----------
    None
    """
    bundle, centers = add_logged(client, tmp_path, "量", steps, original)
    spec = spec_of(client, bundle)
    lost = LOG in steps and not original
    labels = ["中央値"] if lost else ["平均値", "中央値"]
    assert [item["name"] for item in spec["answers"]] == [
        f"常に{label} ({centers[label]:.4g}) を返すモデル" for label in labels
    ]
    assert [item["answer"] for item in spec["answers"]] == pytest.approx(
        [centers[label] for label in labels], rel=1e-5
    )
    assert len(spec["unrestored"]) == int(lost)
    quantile = centers["分位点"]
    assert spec["quantile"] == {
        "name": f"常に学習用データの 75% 分位点 ({quantile:.4g}) を答える場合",
        "percent": 75, "answer": pytest.approx(quantile, rel=1e-5),
    }


def test_answer_ignores_written_unit(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    同じモデルなら, 評価の表がどちらの単位で書かれていても, 推論の画面の比べる
    相手も, 評価で測った「使ってよいか」の答えも同じになることを確かめる関数

    元の単位の表の値をもう一度戻すと, 相手がおかしな値になり, 中央値に負けて
    いるモデルでも大差で勝って見える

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
    # 評価の行では x と y の関係が無く, モデルは中央値に少し負ける
    rows = skewed_rows(80, 0.0)
    rows["x"] = rows["x"].to_numpy()[::-1]
    csv = tmp_path / "rows.csv"
    rows.to_csv(csv, index=False)
    model = error_of(np.expm1(rows["x"]), rows["y"])
    found = []
    for original in (True, False):
        bundle, centers = add_logged(client, tmp_path, f"量{original:d}",
                                     [LOG], original)
        center = centers["中央値"]
        value = error_of(center, rows["y"])
        assert value < model < error_of(np.expm1(center), rows["y"]) / 10
        view = post(client, bundle, evaluation_of(csv), question=USABLE)
        rival = view["simple"]["measurement"]
        assert rival["subject"]["name"] == (
            f"常に中央値 ({center:.4g}) を返すモデル"
        )
        assert main_value(rival) == (pytest.approx(value, rel=1e-5), 80)
        response = client.post(f"/api/bundles/{bundle}/predict",
                               json={"source": str(csv)})
        assert response.status_code == 201, response.text
        check = response.json()["check"]
        assert check["baseline_name"] == rival["subject"]["name"]
        assert check["baseline"] == pytest.approx(value, rel=1e-3)
        found.append(view["answer"]["label"])
    assert found == ["使えない", "使えない"]


def test_center_is_always_restored(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    判定の表が無く, 推論パッケージの標準化の中心を相手にするときは, 中心が
    いつも前処理の後の単位なので, 元の単位で書かれた実験でも元の単位に戻す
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
    bundle, centers = add_logged(client, tmp_path, "量", [SCALE], True)
    (tmp_path / "量" / "run" / "evaluations" / "trivial_test.json").unlink()
    path = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    loaded = ml_inference.load_bundle(path)
    loaded.info["model"]["target_scale"] = {"center": 0.0, "scale": 1.0}
    spec = rival_spec(Store(kept_in(client).parent), bundle, loaded,
                      {"bundle": {"path": str(path)}}, "y")
    mean = centers["平均値"]
    assert spec["answers"] == [{
        "name": f"常に平均値 ({mean:.4g}) を返すモデル",
        "answer": pytest.approx(mean, rel=1e-5),
    }]


@pytest.mark.parametrize("unread", [True, False])
def test_unknown_unit_uses_no_table(
    client: TestClient, tmp_path: Path, unread: bool  # noqa: F811
) -> None:
    """
    評価の表の値の単位が分からなければ, 元の単位とも前処理の後の単位とも
    みなさず, 比べる相手から外して知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    unread: bool
        列ごとのずれの表が崩れていて読めないか (偽なら, 知らない単位)

    Returns
    ----------
    None
    """
    bundle, centers = add_logged(client, tmp_path, "量", [SCALE], True)
    run = tmp_path / "量" / "run"
    if unread:
        path = run / "evaluations" / "target_errors_test.json"
        path.write_text(json.dumps({"rows": "崩れた表"}), encoding="utf-8")
    else:
        write_evaluation(run, "target_errors_test", errors_table(OTHER_UNIT))
    lost = [f"常に{label} ({centers[label]:.4g}) を返すモデル"
            for label in ("平均値", "中央値")]
    spec = spec_of(client, bundle)
    assert (spec["answers"], spec["quantile"]) == ([], None)
    assert spec["unrestored"] == lost

    # 評価で測っても, 相手がいないまま「使ってよい」とは答えない
    csv = tmp_path / "rows.csv"
    skewed_rows(80, 0.0).to_csv(csv, index=False)
    view = post(client, bundle, evaluation_of(csv), question=USABLE)
    assert view["simple"]["reason"] == NO_UNIT
    assert view["answer"]["level"] == "unknown"
