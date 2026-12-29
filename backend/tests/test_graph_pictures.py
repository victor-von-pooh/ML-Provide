"""
グラフの答えの図と値を渡す API のテスト
"""
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_formula_values import client
from test_skips import graph_bundle, write_towns

from ml_provide.graph_pictures_api import (
    NO_PICTURES,
    answer_columns,
    values_at,
)

__all__ = ["client"]


@pytest.mark.parametrize("columns, found", [
    (["町", "長さ (入力)", "status", "長さ"], ["長さ"]),
    # 番号の付いた列は, 1 行に 2 つ以上の値があるときだけ使う
    (["長さ 0", "status", "長さ"], ["長さ"]),
    (["長さの和", "長さ 0", "長さ 1", "長さ 1 (入力)"], ["長さ 0", "長さ 1"]),
    (["長さ 0 実部", "長さ 0 虚部"], ["長さ 0 実部", "長さ 0 虚部"]),
    (["町", "status"], []),
])
def test_answer_columns(columns: list[str], found: list[str]) -> None:
    """
    渡した表の列を混ぜずに, 求めた値の列だけを選ぶことを確かめる関数

    Parameters
    ----------
    columns: list[str]
        答えの表の列
    found: list[str]
        求めた値の列

    Returns
    ----------
    None
    """
    assert answer_columns("長さ", columns) == found


def test_values_keep_order() -> None:
    """
    値を行の順に並べ, 推論しなかった行, 有限でない値と, 表に無い行を None にする
    ことを確かめる関数

    Returns
    ----------
    None
    """
    values = pd.Series([0.5, None, float("inf"), 2.0])
    assert values_at(values, [3, 0, 1, 2, 9]) == [2.0, 0.5, None, None, None]


def predicted(
    client: TestClient, root: Path, count: int, broken: tuple[int, ...]
) -> dict[str, Any]:
    """
    町の表を推論する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    count: int
        町の数
    broken: tuple[int, ...]
        1 本の道の長さが空の町の番号

    Returns
    ----------
    result: dict[str, Any]
        結果のまとめ
    """
    added = client.post(
        "/api/bundles", json={"path": str(graph_bundle(root))}
    ).json()
    fresh = write_towns(root / "fresh", count, broken)
    result: dict[str, Any] = client.post(
        f"/api/bundles/{added['id']}/predict", json={"source": str(fresh)}
    ).json()

    return result


def test_graphs_of_result(client: TestClient, tmp_path: Path) -> None:
    """
    図の頂点の順の値が, 結果の表の同じ頂点の行の値と合い, 推論しなかった町は理由
    と図だけがあることを確かめる関数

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
    result = predicted(client, tmp_path, 4, (2,))
    assert result["graph_pictures"] is True
    place = f"/api/results/{result['id']}"
    view = client.get(f"{place}/graphs").json()
    assert (view["table"], view["count"]) == ("nodes", 4)
    column, = view["columns"]
    assert column == result["formula"]["name"]
    assert [graph["name"] for graph in view["graphs"]] == [
        f"町{town}" for town in range(4)
    ]

    rows = client.get(f"{place}/rows", params={"limit": 50}).json()["rows"]
    kept = {(row["町"], row["交差点"]): row[column] for row in rows}
    for graph in view["graphs"]:
        picture, values = graph["picture"], graph["values"][column]
        assert len(picture["x"]) == len(picture["y"]) == graph["nodes"] == 3
        assert values == [
            kept[graph["name"], spot] for spot in picture["names"]
        ]
        ends = {(picture["names"][start], picture["names"][end])
                for start, end in zip(picture["from"], picture["to"],
                                      strict=True)}
        assert ends == {("駅前", "市場"), ("駅前", "港")}
    broken = view["graphs"].pop(2)
    assert "空の値" in broken["reason"]
    assert broken["values"][column] == [None] * 3
    for graph in view["graphs"]:
        assert graph["reason"] == ""
        assert None not in graph["values"][column]


def test_old_result_has_no_graphs(
    client: TestClient, tmp_path: Path
) -> None:
    """
    図の記録の無い前の結果では, 図のファイルが残っていても図があると言わないこと
    を確かめる関数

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
    result = predicted(client, tmp_path, 1, ())
    note, = tmp_path.rglob("result.yaml")
    text = note.read_text(encoding="utf-8")
    before, after = text.split("\ngraphs:\n")
    left = [line for line in after.splitlines() if not line.startswith(" ")]
    note.write_text("\n".join([before, *left]) + "\n", encoding="utf-8")

    place = f"/api/results/{result['id']}"
    assert client.get(place).json()["graph_pictures"] is False
    response = client.get(f"{place}/graphs")
    assert response.status_code == 404
    assert response.json()["detail"] == NO_PICTURES
