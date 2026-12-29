import re
from pathlib import Path
from typing import Any

import pandas as pd

from ml_provide.briefs import (
    ANSWERED_HEAD,
    TOTAL_HEAD,
    brief_of,
    latest_brief,
    plain_total,
)
from ml_provide.latest import (
    given_told,
    latest_from,
    result_brief,
    row_answer,
    value_of,
)

# 3 日先の気温, 湿度, 気圧をまとめて当てた予測の表 (最後の 12/10 は先の
# 日の答えのために足した行)
MULTI = pd.DataFrame({
    "date": ["2026-12-08", "2026-12-09", "2026-12-10"],
    "status": ["ok", "ok", "ok"],
    "prediction": [14.1, 14.874171263836843, 12.665468943280757],
    "prediction:temp_mean": [14.1, 14.874171263836843, 12.665468943280757],
    "prediction:humidity": [70.0, 68.64056074224533, 68.86286116141588],
    "prediction:pressure": [1012.0, 1011.65298849926, 1013.3292153997497],
    "target_time": ["2026-12-11", "2026-12-12", "2026-12-13"],
})

# 最新の答えを結論にする, 時系列の予測の結果
META: dict[str, Any] = {
    "task": "forecasting", "column_output": True,
    "conclusion_scope": {"scope": "latest", "time_column": "date"},
    "ahead": {"horizon": 3, "part": None, "time": "date", "freq": "1D",
              "target": "temp_mean", "others": ["humidity", "pressure"],
              "lag": 1, "lag_freq": "1D", "added": 1},
    "problem_terms": {"unit": "日"},
    "summary": {"rows": 3, "predicted": 3, "skipped": 0, "decisions": [],
                "values": {"mean": 13.88, "min": 12.67, "max": 14.87}},
    "targets": ["temp_mean", "humidity", "pressure"],
}


def test_multi_latest(tmp_path: Path) -> None:
    """
    正解の列が複数の結果でも, 最新の答えを列ごとの予測を並べた文にし,
    何日までの値かと, 足した行が件数に入ることを書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    latest = latest_from(tmp_path, META, MULTI)
    assert latest is not None
    assert latest["text"] == (
        "2026-12-13 の答えは temp_mean 12.67、humidity 68.86、pressure 1,013"
    )
    assert latest["note"] == (
        "2026-12-09 までの値から出した答え。推論した 3 日 (先の日の答えの"
        "ために足した 1 日を含む) のうち、日付が最も新しい答え。"
    )


def lead_frame(stores: int) -> pd.DataFrame:
    """
    1 日先から 3 日先までの売上を店ごとに当てた予測の表を作る関数

    Parameters
    ----------
    stores: int
        店の数

    Returns
    ----------
    frame: pd.DataFrame
        2 日分の行の表 (時刻は, いちばん先の日)
    """
    rows = [
        {"date": day, "store": store, "status": "ok",
         "prediction": 100.0 + store,
         **{f"prediction:sales_lead{step}": 100.0 * step + store
            for step in (1, 2, 3)},
         "target_time": last}
        for day, last in (("2026-12-12", "2026-12-15"),
                          ("2026-12-13", "2026-12-16"))
        for store in range(stores)
    ]

    return pd.DataFrame(rows)


# 1 日先から 3 日先までの売上を当てた結果
LEAD_META: dict[str, Any] = {
    "task": "forecasting", "column_output": True, "horizon": 3,
    "conclusion_scope": {"scope": "latest", "time_column": "date",
                         "series_by": []},
}


def test_latest_of_same_time(tmp_path: Path) -> None:
    """
    系列を分ける列を答えていなくても, 最も新しい時刻に行が並んでいれば, 1 行
    の値を全体の答えにせず, 件数で書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    latest = latest_from(tmp_path, LEAD_META, lead_frame(4))
    assert latest is not None
    assert latest["answer"] is None
    assert latest["text"] == "2026-12-16 までの 4 件の答えを出した"
    assert latest["note"] == (
        "推論した行のうち、日付が最も新しい行の答え (4 件)。"
    )
    assert [row["answer"] for row in latest["rows"]] == [
        f"1 期先 {100 + store}、2 期先 {200 + store}、3 期先 {300 + store}"
        for store in range(4)
    ]

    # 1 期先だけなら, 時刻はその期のもの
    one = MULTI.assign(target_time="2026-12-13")
    latest = latest_from(tmp_path, META, one)
    assert latest is not None
    assert latest["text"] == "2026-12-13 の 3 件の答えを出した"


def test_latest_of_all_steps(tmp_path: Path) -> None:
    """
    1 期先からの全てを当てた答えは, 何期先かを値ごとに書き, 時刻がいちばん先
    の期のものだと分かるように書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    latest = latest_from(tmp_path, LEAD_META, lead_frame(1))
    assert latest is not None
    assert latest["text"] == (
        "2026-12-16 までの sales の答えは 1 期先 100、2 期先 200、3 期先 300"
    )

    # 行の数でずらした結果の時刻は予測の起点なので, 「まで」とは書かない
    for stores, text in (
        (1, "2026-12-13 の sales の答えは 1 期先 100、2 期先 200、3 期先 300"),
        (2, "2026-12-13 の 2 件の答えを出した"),
    ):
        latest = latest_from(
            tmp_path, LEAD_META,
            lead_frame(stores).drop(columns="target_time")
        )
        assert latest is not None
        assert latest["text"] == text

    # 全ての期がそろっていない列は, 列の名前のまま書く
    latest = latest_from(
        tmp_path, {**LEAD_META, "horizon": 4}, lead_frame(1)
    )
    assert latest is not None
    assert latest["text"] == (
        "2026-12-16 の答えは sales_lead1 100、sales_lead2 200、"
        "sales_lead3 300"
    )


def test_latest_note_unanswered(tmp_path: Path) -> None:
    """
    答えが出なかった行 (前の段で予測できなかった行) がある結果は, 推論した
    行の数と答えが出た行の数の両方を補足に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    skipped = MULTI.copy()
    skipped.loc[0, "status"] = "skipped"
    latest = latest_from(tmp_path, META, skipped)
    assert latest is not None
    assert latest["note"] == (
        "2026-12-09 までの値から出した答え。推論した 3 日 (先の日の答えの"
        "ために足した 1 日を含む) のうち、答えが出たのは 2 日。その中で"
        "日付が最も新しい答え。"
    )
    assert latest["unanswered"] == 1
    # 理由の箇条の頭も, 何の数かが分かる「答えが出た」にする
    brief = {"decided": "2 日のうち 1 日に傘を持っていく。", "points": ["a"]}
    assert latest_brief(brief, latest)["points"] == [
        "答えが出た 2 日のうち 1 日に傘を持っていく。", "a"
    ]
    full = latest_from(tmp_path, META, MULTI)
    assert full is not None and full["unanswered"] == 0


def test_row_answer_rounds() -> None:
    """
    量の答えは有効数字 4 桁に丸め, クラスの名前は丸めないことを確かめる
    関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"prediction": [12.665468943280757, 12345.0]})
    amount = {"task": "regression"}
    assert row_answer(frame, 0, amount) == ("12.67", False)
    assert row_answer(frame, 1, amount) == ("12,345", False)
    # (数のクラスの名前は, 分類なのでそのまま)
    labels = pd.DataFrame({"prediction": ["12345"]})
    assert row_answer(labels, 0, {"task": "classification"}) == (
        "12345", False
    )
    # 区分 (bands) は最初の列にだけ当たるので, 正解の列が複数なら判断の列
    # より列ごとの予測を答えにする
    banded = MULTI.assign(decision=["暖かい", "暖かい", "寒い"])
    assert row_answer(banded, 2, {"task": "forecasting"}) == (
        "temp_mean 12.67、humidity 68.86、pressure 1,013", False
    )
    # 空と無限大は答えにしない
    for empty in (None, float("nan"), pd.NA, "None", "<NA>", " "):
        assert value_of(empty, True) is None
    assert value_of(float("inf"), True) is None
    assert value_of("-inf", True) is None
    # 列ごとの予測が空の列は並べない
    blank = MULTI.copy()
    blank.loc[2, "prediction:humidity"] = None
    assert row_answer(blank, 2, {"task": "forecasting"}) == (
        "temp_mean 12.67、pressure 1,013", False
    )


def test_plain_total() -> None:
    """
    最新の答えの結果で箇条の先頭に回す集計を常体にし, 正解の列が複数なら
    平均を書かないことを確かめる関数

    Returns
    ----------
    None
    """
    assert plain_total(META) == "推論した全体では、3 日の先の値を予測した。"
    single = {**META, "targets": ["temp_mean"],
              "ahead": {**META["ahead"], "others": []}}
    assert plain_total(single) == (
        "推論した全体では、3 日の先の値を予測した (平均 13.88)。"
    )
    assert plain_total({**single, "decision": {"summary": {}}}) is None
    # 数え方が問題の言葉に無ければ, 最新の答えの補足と同じく件で数える
    bare = {**single, "problem_terms": None}
    assert plain_total(bare) == (
        "推論した全体では、3 件の先の値を予測した (平均 13.88)。"
    )
    labels = {
        **bare, "task": "classification",
        "summary": {"predicted": 3, "decisions": [
            {"decision": "要る", "count": 2}, {"decision": "保留", "count": 1},
        ]},
    }
    assert plain_total(labels) == (
        "推論した全体では、3 件のうち 2 件を「要る」と判断した。保留の 1 件は "
        "accuracy に数えない。"
    )
    # 答えが出なかった行があれば, 量は頭を付けずに答えが出た数を言う
    # (「答えが出た 3 件の値を予測した」と回りくどく読めないように)
    assert plain_total(single, True) == "3 日の答えが出た (平均 13.88)。"
    assert plain_total(META, True) == "3 日の答えが出た。"
    # 分類は「答えが出た」の頭で, 何の数かを言う
    assert plain_total(labels, True) == (
        "答えが出た 3 件のうち 2 件を「要る」と判断した。保留の 1 件は "
        "accuracy に数えない。"
    )
    bare_labels = {**labels, "summary": {"predicted": 3, "decisions": []}}
    assert plain_total(bare_labels) == "推論した全体では、3 件を予測した。"
    assert plain_total(bare_labels, True) == "3 件の答えが出た。"

    # 箇条の先頭は常体の集計 (decided は API のまま)
    brief = {"decided": "3 行の値を予測しました。", "points": ["a"]}
    latest = {"text": "x", "note": "y"}
    found = latest_brief(brief, latest, plain_total(META))
    # (頭は plain_total の文に含むので, latest_brief は重ねない)
    answered = latest_brief(
        brief, {**latest, "unanswered": 1}, plain_total(META, True)
    )
    assert answered["points"] == ["3 日の答えが出た。", "a"]
    assert found["points"] == ["推論した全体では、3 日の先の値を予測した。", "a"]
    assert latest_brief(brief, latest)["points"][0] == (
        "推論した全体では、3 行の値を予測しました。"
    )
    # 全ての行で答えが出たら「推論した全体では」のまま
    assert latest_brief(brief, {**latest, "unanswered": 0})["points"][0] == (
        "推論した全体では、3 行の値を予測しました。"
    )


def test_headline_note_added() -> None:
    """
    先の行を足した結果は, 結論の補足に件数に足した行が入ることを書くこと
    を確かめる関数

    Returns
    ----------
    None
    """
    meta = {**META, "conclusion_scope": None, "check": None,
            "ahead_tally": None}
    brief = brief_of(meta)
    assert brief is not None
    assert str(brief["headline_note"]).endswith(
        "このうち 1 件は、先の日の答えのために足した行。"
    )
    # 足していなければ添えない
    plain = brief_of({**meta, "ahead": {**META["ahead"], "added": 0}})
    assert plain is not None
    assert "足した行" not in str(plain["headline_note"])


def test_latest_unit_default(tmp_path: Path) -> None:
    """
    問題の言葉に数え方が無ければ, ML-Inference の文と同じく件で数えること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    latest = latest_from(tmp_path, {**META, "problem_terms": None}, MULTI)
    assert latest is not None
    assert latest["note"].endswith(
        "推論した 3 件 (先の日の答えのために足した 1 件を含む) のうち、"
        "日付が最も新しい答え。"
    )


def test_total_heads_match_frontend() -> None:
    """
    理由の箇条の先頭の 2 つの頭の文字が, backend と frontend (conclusion.ts
    の TOTAL_HEADS) で同じことを確かめる関数 (食い違うと, 前提を変えて
    試すときに画面が集計の箇条を数え直さないため)

    Returns
    ----------
    None
    """
    source = (
        Path(__file__).parents[2] / "frontend/src/lib/conclusion.ts"
    ).read_text(encoding="utf-8")
    found = re.search(r"const TOTAL_HEADS = \[([^\]]*)\]", source)
    assert found is not None
    heads = re.findall(r"'([^']*)'", found.group(1))
    assert heads == [TOTAL_HEAD, ANSWERED_HEAD]


def test_given_notes_are_told_first(tmp_path: Path) -> None:
    """
    学習した値の範囲の外の行があるか, 音の一部だけから答えた結果では, どの形の結論
    でも, 補足の先頭でそのことを言うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    outside = "計算した行のうち 1 行に、学習した値の範囲の外の列があります。"
    heard = "1 件の音は、先頭の 1 秒だけから答えを出しています。"
    both = {"outside_sentences": [outside], "heard_sentences": [heard]}
    MULTI.to_csv(tmp_path / "predictions.csv", index=False)
    plain = {**META, "conclusion_scope": None}
    acted = {**plain, "decision": {
        "decision": {"type": "quantity"},
        "summary": {"rows": 3, "acting": 2, "amount": 12.0},
    }}
    for meta in (plain, META, acted):
        before = result_brief(tmp_path, meta, brief_of(meta))
        assert before is not None
        note = before["headline_note"] or ""
        assert outside not in note and heard not in note
        for more, first in (({"outside_sentences": [outside]}, outside),
                            (both, f"{heard}{outside}")):
            told = {**meta, **more}
            found = result_brief(tmp_path, told, brief_of(told))
            assert found == {**before, "headline_note": f"{first}{note}"}

    # 伝えることが無いか, 項目の無い前の結果では足さない. 式で求めた結果の範囲の外
    # は, 要約にもう入っている
    empty = {"outside_sentences": [], "heard_sentences": []}
    assert given_told({**plain, **empty}) == given_told(plain) == ""
    assert given_told({"formula": {"name": "向き"}, **both}) == heard
