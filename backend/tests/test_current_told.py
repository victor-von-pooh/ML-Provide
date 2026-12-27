"""
今のやり方が最も手強い相手でないときに, 今のやり方の数を伝えることのテスト
"""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_current_method import (
    GUESS,
    GUESS_NAME,
    STRONG,
    UNTESTED,
    amount_meta,
    predicted,
    split_amount,
)
from test_quantity_check import QUANTITY, frame_of, rivals_of
from verdict_helpers import write_evaluation

from ml_provide.briefs import (
    FRESH_WHY,
    UNCHANGED,
    brief_of,
    current_points,
    trimmed_points,
)
from ml_provide.checks import amount_check, class_check, result_check

# 最も手強い相手の名前
MIDDLE = "常に中央値 (10) を返すモデル"


@pytest.mark.parametrize(("check", "point"), [
    ({"metric": "mae", "current_row": {
        "value": 3.709, "current": 4.531, "rows": 216,
    }}, "同じ 216 件で、今のやり方の MAE は 4.531 です。"),
    ({"metric": "mae", "current_row": {
        "value": 3.5, "current": 4.531, "rows": 120,
    }}, "値がある 120 件で、今のやり方の MAE は 4.531、モデルは 3.5 です。"),
    ({"metric": "accuracy", "current_row": {
        "value": 0.9, "current": 0.75, "rows": 216,
    }}, "同じ 216 件で、今のやり方の accuracy は 75% です。"),
    ({"metric": "loss", "current_row": {
        "value": 1200.0, "current": 3400.0, "rows": 216,
    }}, "同じ 216 件で、今のやり方の損は 3,400 です。"),
])
def test_current_points(check: dict[str, Any], point: str) -> None:
    """
    今のやり方の数を, 指標の名前と件数を付けて伝えることを確かめる関数

    Parameters
    ----------
    check: dict[str, Any]
        確認の指標と, 今のやり方と比べた数
    point: str
        名前の後の文

    Returns
    ----------
    None
    """
    found = current_points({"rows": 216, "current_name": GUESS_NAME, **check})
    assert found == [f"{GUESS_NAME} とも比べました。{point}"]


def test_without_current_row() -> None:
    """
    今のやり方の数を残していない確認では, 数を伝えないことを確かめる関数

    Returns
    ----------
    None
    """
    assert current_points({"metric": "mae", "current_name": None}) == []
    meta = amount_meta(5.0)
    brief = brief_of(meta)
    assert brief is not None
    assert not any("とも比べました。" in point for point in brief["points"])


def test_checks_keep_current_row() -> None:
    """
    量と分類の確認に, 今のやり方が最も手強い相手でないときだけ, 同じ行で
    数えた数を残すことを確かめる関数

    Returns
    ----------
    None
    """
    truth = pd.Series([9.0, 10.0, 11.0, 12.0])
    guess = truth + 0.5
    rivals = {
        "answers": [{"name": MIDDLE, "answer": 10.0}],
        "current": GUESS, "current_name": GUESS_NAME,
    }
    weak = pd.Series([19.0, 20.0, None, None], dtype=float)
    check = amount_check(truth, guess, "y", rivals, weak)
    assert check is not None and check["baseline_name"] == MIDDLE
    assert check["current_row"] == {"value": 0.5, "current": 10.0, "rows": 2}
    check = amount_check(truth, guess, "y", rivals, truth)
    assert check is not None and check["baseline_name"] == GUESS_NAME
    assert "current_row" not in check
    check = amount_check(truth, guess, "y", rivals)
    assert check is not None and "current_row" not in check

    labels = pd.Series(["a", "a", "a", "b"])
    check = class_check(
        labels, labels, "y",
        {**rivals, "answers": [{"name": MIDDLE, "answer": "a"}]},
        pd.Series(["b", "b", "b", "b"])
    )
    assert check is not None and check["baseline_name"] == MIDDLE
    assert check["current_row"] == {"value": 1.0, "current": 0.25, "rows": 4}


def test_loss_check_keeps_current_row() -> None:
    """
    置いた量の損で比べる確認にも, 今のやり方が最も手強い相手でなければ,
    同じ行で数えた損を残すことを確かめる関数

    Returns
    ----------
    None
    """
    # (今のやり方はいつも 60 を置き, 余りの損が大きい)
    level = [3.0, 5.0, 8.0, 2.0, 7.0, 4.0, 6.0, 5.0, 9.0, 1.0]
    check = result_check(
        frame_of(level), "demand", "regression", QUANTITY,
        {**rivals_of(), "current_name": GUESS_NAME},
        current=pd.Series([60.0] * 10)
    )
    assert check is not None and check["metric"] == "loss"
    assert check["baseline_name"] != GUESS_NAME
    assert check["current_row"] == {
        "value": 0.0, "current": 600.0 - sum(level), "rows": 10
    }


def test_split_tells_current_amount(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習のときに今のやり方と比べていない実験を分割で比べたとき, 今のやり方の
    数と件数を必ず伝えることを確かめる関数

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
    bundle = split_amount(client, tmp_path, {"type": "lag", "periods": 40})
    run = tmp_path / "元" / "run"
    write_evaluation(run, "trivial_test", STRONG)
    write_evaluation(run, "current_untested", [UNTESTED])
    view = predicted(client, bundle)
    points = view["brief"]["points"]
    assert view["brief"]["level"] == "unclear"
    # (40 行前の値がある 10 行でだけ比べられる)
    assert points[-1] == (
        f"値がある 10 件で、{GUESS_NAME} の MAE は 40.7、モデルは 0.7 ですが、"
        f"{FRESH_WHY}{UNCHANGED}"
    )
    # 他の断りで箇条が上限を超えても残る
    more = [f"断り {number} は数えていません" for number in range(6)]
    assert points[-1] in trimmed_points([*points, *more])
