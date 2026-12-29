"""
推論しなかった件の理由とグラフの名前を, 結果の先頭に件数と一緒に出すことのテスト
"""
import json
from pathlib import Path
from typing import Any

import ml_inference
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, graph_recipe, load_data
from test_formula_values import client, train, write_pictures

from ml_provide.briefs import (
    NOTHING_NEXT,
    NOTHING_REASON,
    aligned_brief,
    brief_of,
)
from ml_provide.skips import (
    SHOWN,
    SHOWN_NAMES,
    graphs_text,
    skip_reasons,
    skip_text,
    skipped_graphs,
)

__all__ = ["client"]

# 町ごとの道の網で, 交差点に届く道の長さの和を求める式
ROADS = {
    "format_version": 4, "name": "届く道", "formula": "sum_at(長さ, 終点, 駅)",
    "inputs": {
        "駅": {"shape": [2], "dtype": "float32", "source": "駅",
              "table": "nodes"},
        "長さ": {"shape": [2], "dtype": "float32", "source": "長さ",
               "table": "edges"},
        "終点": {"shape": [2], "dtype": "int64", "source": "dst",
               "table": "edges", "points_to": "nodes"},
    },
    "models": {},
    "outputs": {"value": {"shape": [2], "dtype": "float32",
                          "table": "nodes"}},
}


def write_towns(folder: Path, count: int, broken: tuple[int, ...]) -> Path:
    """
    町ごとに 3 つの交差点と 2 本の道がある, 交差点の表と道の表を書く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    count: int
        町の数
    broken: tuple[int, ...]
        1 本の道の長さが空の町の番号

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    folder.mkdir(parents=True)
    spots = [(f"町{town}", spot, float(spot == "駅前"))
             for town in range(count) for spot in ("駅前", "市場", "港")]
    roads = [(f"町{town}", "駅前", end, None if (
        town in broken and end == "港"
    ) else town + length) for town in range(count)
             for end, length in (("市場", 0.5), ("港", 1.5))]
    pd.DataFrame(spots, columns=["町", "交差点", "駅"]).to_csv(
        folder / "nodes.csv", index=False
    )
    pd.DataFrame(roads, columns=["町", "始点", "終点", "長さ"]).to_csv(
        folder / "edges.csv", index=False
    )

    return folder


def graph_bundle(root: Path) -> Path:
    """
    交差点ごとの値を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    data = load_data(write_towns(root / "towns", 12, ()), loader="graph",
                     graph_column="町", node_column="交差点")
    export_dataset(data, graph_recipe(data), root / "dataset")
    run = root / "project" / "outputs" / "roads" / "1" / "10-00-00"
    (run / "formulas").mkdir(parents=True)
    (run / "formulas" / "1.yaml").write_text(json.dumps(ROADS),
                                             encoding="utf-8")
    torch.save({}, run / "formulas" / "weights.pt")
    (run / "formulas" / "index.json").write_text(json.dumps({
        "format_version": 1, "weights": "weights.pt", "formulas": [{
            "name": ROADS["name"], "formula": ROADS["formula"],
            "spec": "1.yaml", "reason": None
        }]
    }), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({"status": "completed"}),
                                  encoding="utf-8")
    rows = ml_inference.make_formula_bundles(run / "inference", run,
                                             root / "dataset")
    assert rows[0]["bundle"] == "1", rows[0]["reason"]

    return run / "inference" / "1"


def test_reasons_are_counted() -> None:
    """
    推論しなかった行の理由だけを, 多い順に SHOWN 個まで数えることを確かめる
    関数

    Returns
    ----------
    None
    """
    texts = [None, "b。", "a。", "a。", "c。", "d。", "d。", "", "残した。"]
    frame = pd.DataFrame({
        "status": ["ok", *["skipped"] * 7, "ok"], "reason": texts
    })
    found = skip_reasons(frame)
    assert found == [
        {"reason": "a。", "count": 2}, {"reason": "d。", "count": 2},
        {"reason": "b。", "count": 1},
    ]
    assert len(found) == SHOWN
    assert skip_reasons(frame[["status"]]) == []
    assert skip_reasons(frame.iloc[:1]) == []


@pytest.mark.parametrize("counts, skipped, text", [
    ([], 3, ""),
    ([("形が違います。", 3)], 3, "理由: 形が違います。"),
    ([("形が違います。", 2)], 3,
     "理由: 2 件は「形が違います」。ほかの 1 件の理由は「詳しく見る」の中の表に"
     "あります。"),
    ([("形が違います。", 1200), ("文が空です。", 1)], 1201,
     "理由: 1,200 件は「形が違います」、1 件は「文が空です」。"),
])
def test_reasons_are_told(
    counts: list[tuple[str, int]], skipped: int, text: str
) -> None:
    """
    理由が 1 つならそのまま, 2 つ以上なら件数を付けて言うことを確かめる関数

    Parameters
    ----------
    counts: list[tuple[str, int]]
        理由と件の数
    skipped: int
        推論しなかった件の数
    text: str
        画面に出す文

    Returns
    ----------
    None
    """
    meta = {"skip_reasons": [
        {"reason": reason, "count": count} for reason, count in counts
    ]}
    assert skip_text(meta, skipped) == text
    assert skip_text({}, skipped) == ""


@pytest.mark.parametrize("level", ["good", "bad", "unknown"])
def test_nothing_inferred_is_not_judged(level: str) -> None:
    """
    1 件も推論できなかった結果は, 学習のときの評価の判定が何色でも, 当てに
    なるかを言わないことを確かめる関数

    Parameters
    ----------
    level: str
        元の実験の判定の色

    Returns
    ----------
    None
    """
    meta: dict[str, Any] = {
        "task": "none", "kind": "audio", "output_form": "array",
        "column_output": False,
        "summary": {"rows": 3, "predicted": 0, "skipped": 3},
        "skip_reasons": [{"reason": "形が違います。", "count": 3}],
    }
    brief = aligned_brief(brief_of(meta), {
        "level": level, "title": "判定", "text": "テスト用の 5 件の評価。",
        "measure": "metric",
    }, meta)
    assert brief is not None
    assert (brief["level"], brief["verdict"]) == ("unknown", "unknown")
    assert (brief["reason"], brief["next"]) == (NOTHING_REASON, NOTHING_NEXT)
    assert brief["headline"] == "1 件も推論できなかった"
    assert brief["headline_note"] == (
        "推論しなかったのは 3 件。理由: 形が違います。"
    )


def test_reasons_of_result(client: TestClient, tmp_path: Path) -> None:
    """
    推論した結果の要約に理由が出て, 結果の一覧と開き直した結果でも同じことを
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
    made = train(tmp_path)
    added = client.post("/api/bundles", json={"path": str(made / "4")}).json()
    fresh = write_pictures(tmp_path / "fresh", 3)
    for name in ("1.png", "2.png"):
        whole = (fresh / name).read_bytes()
        (fresh / name).write_bytes(whole[:60])
    place = f"/api/bundles/{added['id']}/predict"
    done = client.post(place, json={"source": str(fresh)}).json()
    note = done["brief"]["headline_note"]
    assert done["brief"]["headline"] == "1 件で「戻した明るさ」を求めた"
    assert note.startswith("推論しなかったのは 2 件。理由: ")
    assert "読めません" in note
    found = client.get(f"/api/results/{done['id']}").json()
    assert found["brief"]["headline_note"] == note
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["headline_note"] == note

    # 1 件も推論できなければ, 見出しでそう言う
    (fresh / "0.png").unlink()
    done = client.post(place, json={"source": str(fresh)}).json()
    brief = done["brief"]
    assert brief["headline"] == "「戻した明るさ」を 1 件も求められなかった"
    assert brief["reason"] == NOTHING_REASON
    assert brief["headline_note"] == note


def test_skipped_graphs_are_listed() -> None:
    """
    推論しなかった行のあるグラフの名前を, 表の上から SHOWN_NAMES 枚まで集めて枚
    数も数えることと, グラフの答えでない表では集めないことを確かめる関数

    Returns
    ----------
    None
    """
    towns = [f"町{number}" for number in range(9) for _ in range(2)]
    frame = pd.DataFrame({
        "町": [*towns, None], "status": ["ok"] * 4 + ["skipped"] * 15
    })
    formula = {"tables": [
        {"name": "nodes", "item": "町", "answer": True},
        {"name": "edges", "item": "地区", "answer": False},
    ]}
    found = skipped_graphs(frame, formula)
    assert found == {
        "names": [f"町{number}" for number in range(2, 2 + SHOWN_NAMES)],
        "count": 7,
    }
    assert skipped_graphs(frame.iloc[:4], formula) is None
    assert skipped_graphs(frame[["status"]], formula) is None
    assert skipped_graphs(frame[["町"]], formula) is None
    assert skipped_graphs(frame, {}) is None


@pytest.mark.parametrize("names, count, skipped, text", [
    (["新町7"], 1, 16, " (新町7)"),
    (["新町2", "新町7"], 2, 40, " (新町2、新町7)"),
    (["a", "b", "c", "d", "e"], 1200, 9000, " (a、b、c、d、e など 1,200 枚)"),
    # 1 行が 1 枚のグラフの答えでは, 前の文と同じ枚数を繰り返さない
    (["a", "b", "c", "d", "e"], 12, 12, " (a、b、c、d、e など)"),
])
def test_skipped_graphs_are_told(
    names: list[str], count: int, skipped: int, text: str
) -> None:
    """
    推論しなかったグラフが多いときだけ, 名前の後ろに枚数を付けることを確かめる関
    数

    Parameters
    ----------
    names: list[str]
        始めの何枚かの名前
    count: int
        全ての枚数
    skipped: int
        推論しなかった行の数
    text: str
        件数に続ける文

    Returns
    ----------
    None
    """
    graphs = {"names": names, "count": count}
    assert graphs_text({"skipped_graphs": graphs}, skipped) == text
    assert graphs_text({"skipped_graphs": None}, skipped) == ""
    assert graphs_text({}, skipped) == ""


def test_skipped_graphs_of_result(client: TestClient, tmp_path: Path) -> None:
    """
    計算できない町の混ざった表を推論すると, 結論に町の名前が出て, 開き直した結果
    と結果の一覧でも同じことを確かめる関数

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
    made = graph_bundle(tmp_path)
    added = client.post("/api/bundles", json={"path": str(made)}).json()
    fresh = write_towns(tmp_path / "fresh", 8, (3, 6))
    done = client.post(f"/api/bundles/{added['id']}/predict",
                       json={"source": str(fresh)}).json()
    assert done["brief"]["headline"] == "頂点 18 個で「届く道」を求めた"
    note = ("推論しなかったのは頂点 6 個 (町3、町6)。"
            "理由: 辺の列「長さ」に、空の値があります。")
    assert done["brief"]["headline_note"] == note
    found = client.get(f"/api/results/{done['id']}").json()
    assert found["brief"]["headline_note"] == note
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["headline_note"] == note

    # 1 枚も計算できなければ, 見出しでそう言い, 名前も残す
    whole = write_towns(tmp_path / "whole", 2, (0, 1))
    done = client.post(f"/api/bundles/{added['id']}/predict",
                       json={"source": str(whole)}).json()
    assert done["brief"]["headline"] == "「届く道」を 1 件も求められなかった"
    assert done["brief"]["headline_note"].startswith(
        "推論しなかったのは頂点 6 個 (町0、町1)。理由: "
    )
