"""
推論しなかった件の理由を, 結果の先頭に件数と一緒に出すことのテスト
"""
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_formula_values import client, train, write_pictures

from ml_provide.briefs import (
    NOTHING_NEXT,
    NOTHING_REASON,
    aligned_brief,
    brief_of,
)
from ml_provide.skips import SHOWN, skip_reasons, skip_text

__all__ = ["client"]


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
