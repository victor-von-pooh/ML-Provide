"""
重複とみなして, 重複する行の予測を入れた行の数を, 結果に残すことのテスト
"""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chains import PROBLEM_ID, chained, create_part, write_part  # noqa: F401
from test_measurements import add_model

# a が同じ行を 1 つにする手順と, 前の行の b を作る手順
ONCE = {"op": "drop_duplicates", "columns": ["a"]}
PAST = {"op": "lag", "columns": ["b"], "lags": [1]}


def visits() -> pd.DataFrame:
    """
    a が同じ行のある表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        a, b と y. 3 行目と 5 行目は a が 2 行目と同じで b が違い, 6 行目は
        a も b も 2 行目と同じ
    """
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 2.0, 3.0, 2.0, 2.0],
        "b": [10.0, 20.0, 21.0, 30.0, 22.0, 20.0],
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })

    return frame


@pytest.mark.parametrize(("steps", "count"), [
    ([ONCE, PAST], 2), ([PAST, ONCE], None), ([ONCE], None),
], ids=["before-lag", "after-lag", "alone"])
def test_result_keeps_copied_rows(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], count: int | None
) -> None:
    """
    重複する行の予測を入れた行の数を, 推論した直後にも後から開いたときにも返し,
    1 行も無ければ数を付けないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        前処理の手順
    count: int | None
        結果に残るはずの数

    Returns
    ----------
    None
    """
    width = 3 if PAST in steps else 2
    bundle = add_model(client, tmp_path, "来店", visits(), {
        "target": "y", "task": "regression", "steps": steps,
    }, [[0.0, 1.0, 0.0][:width]], [0.0])
    csv = tmp_path / "rows.csv"
    visits().drop(columns="y").to_csv(csv, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(csv)})
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["copied_rows"] == count
    opened = client.get(f"/api/results/{view['id']}").json()
    assert opened["copied_rows"] == count

    # 数えた行だけが, 自分の b でなく重複する行の b で予測されている
    rows = client.get(f"/api/results/{view['id']}/rows").json()["rows"]
    # (1 行目は前の行が無いので予測しない)
    changed = [row for row in rows
               if row["status"] == "ok" and row["prediction"] != row["b"]]
    assert len(changed) == (count or 0)


@pytest.mark.parametrize(("steps", "column"), [
    ([{"op": "drop_missing", "columns": ["b"]}, ONCE, PAST], "b"),
    ([ONCE, {"op": "lag", "columns": ["y"], "lags": [1]}], "y"),
], ids=["blank-first", "unknown-first"])
def test_copied_rows_take_a_row_above(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], column: str
) -> None:
    """
    重複する行のうち表で最初の行の値が空でも, 重複とみなした行に入るのは表で上に
    ある行の予測なことを確かめる関数

    画面の知らせは「表で上にある行の予測」と書く. 最初の行の予測とは限らない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        前処理の手順
    column: str
        2 行目 (重複する行のうち最初の行) を空にする列

    Returns
    ----------
    None
    """
    # b をそのまま答えるモデルに, 2 行目だけ値の空いた表を渡す
    bundle = add_model(client, tmp_path, "来店", visits(), {
        "target": "y", "task": "regression", "steps": steps,
    }, [[0.0, 1.0, 0.0]], [0.0])
    frame = visits()
    frame.loc[1, column] = None
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(csv)})
    assert response.status_code == 201, response.text
    view = response.json()

    # 5 行目と 6 行目に入るのは, 2 行目ではなく 3 行目の予測
    assert view["copied_rows"] == 2
    rows = client.get(f"/api/results/{view['id']}/rows").json()["rows"]
    assert [row["prediction"] for row in rows[2:]] == [21, 30, 21, 21]
    assert rows[1]["prediction"] != 21


def test_chain_keeps_copied_rows_of_each_part(
    client: TestClient, chained: dict[str, Any], tmp_path: Path  # noqa: F811
) -> None:
    """
    段をつないだ結果では, 前の段で重複する行の予測を入れた行の数も, 段ごとの記録
    に残ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    weather = create_part(client, "重複を除く天気", write_part(
        tmp_path / "once", chained["csv"], {
            "format_version": 1, "target": "rain", "task": "regression",
            "steps": [ONCE, PAST,
                      {"op": "drop_columns", "columns": ["c", "label"]}],
            "split": {"method": "random", "valid": 0.2, "seed": 0},
        }, 3, 1
    ))
    # 4 行目の a を 2 行目と同じにする (元の表の a は全ての行で違う)
    frame = pd.read_csv(chained["csv"])
    frame.loc[3, "a"] = frame.loc[1, "a"]
    source = tmp_path / "rows.csv"
    frame.to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": chained["umbrella"]},
        "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["copied_rows"] is None
    opened = client.get(f"/api/results/{view['id']}").json()
    for shown in (view, opened):
        assert [part["copied_rows"] for part in shown["chain"]["parts"]] == [
            1, None
        ]
