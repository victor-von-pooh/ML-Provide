import json
from pathlib import Path
from typing import Any

import ml_quest
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest.verdict import Evaluation, verdict_of
from test_api import client, create, write_project  # noqa: F401

from ml_provide.briefs import (
    MAX_POINTS,
    REFERENCE_POINT,
    UNCHECKED_LEARNED,
    UNCLEAR_NEXT,
    action_count_text,
    aligned_brief,
    brief_of,
    chain_brief,
    chain_verdict,
    decision_headline,
    metric_text,
    percent_text,
    safe_brief,
    short_text,
    trimmed_points,
    value_text,
)
from ml_provide.verdict_names import REASON_HEADS

# 図形の写真の仕分け (40 行のうち 34 行を四角と予測した分類の結果)
SORTING: dict[str, Any] = {
    "task": "classification",
    "kind": "table",
    "column_output": True,
    "has_target": True,
    "summary": {
        "rows": 40, "predicted": 40, "skipped": 0,
        "decisions": [
            {"decision": "四角", "count": 34, "share": 0.85},
            {"decision": "丸", "count": 6, "share": 0.15},
        ],
    },
}

# 来店数の予測 (量の結果)
VISITORS: dict[str, Any] = {
    **SORTING,
    "task": "regression",
    "summary": {
        "rows": 300, "predicted": 300, "skipped": 0,
        "decisions": [{"decision": "ふつう", "count": 300, "share": 1}],
        "values": {"mean": 441.55, "sum": 132463.8, "min": 4.2,
                   "max": 900.2},
    },
}

# 4 行のうち 3 行の効果を見積もり, 上位 2 行に配った効果の結果
UPLIFT: dict[str, Any] = {
    "task": "",
    "kind": "uplift",
    "column_output": False,
    "summary": {
        "rows": 4, "predicted": 3, "skipped": 1,
        "top": [{"row": 2, "effect": 0.75}],
        "distribution": {"positive": 2 / 3},
        "evaluations": {"valid": {"qini": 0.139}, "test": {"qini": 0.2}},
        "measured": {"qini": 0.5},
    },
    "decision": {
        "decision": {"type": "treat"}, "summary": {"acted": 2, "budget": 5}
    },
}


def accuracy(
    value: float, baseline: float, rows: int = 40
) -> dict[str, Any]:
    """
    分類の正解の列と比べた確認を返す関数

    Parameters
    ----------
    value: float
        accuracy
    baseline: float
        最も多い答えを選んだ accuracy
    rows: int = 40
        比べた行の数

    Returns
    ----------
    check: dict[str, Any]
        確認
    """
    check = {"metric": "accuracy", "value": value, "baseline": baseline,
             "baseline_label": "四角", "rows": rows}

    return check


def error(value: float, baseline: float) -> dict[str, Any]:
    """
    量の正解の列と比べた確認を返す関数

    Parameters
    ----------
    value: float
        MAE
    baseline: float
        正解の平均を答えた MAE

    Returns
    ----------
    check: dict[str, Any]
        確認
    """
    # 行ごとの差 (モデル − 相手) の平均は MAE の差, 標準偏差は 50
    check = {"metric": "mae", "value": value, "baseline": baseline,
             "baseline_label": None, "rows": 300,
             "diff_mean": value - baseline, "diff_sd": 50.0}

    return check


def test_class_brief() -> None:
    """
    分類の結果の要約が, accuracy と基準で判定し, 決めたことと次にすることを
    添えることを確かめる関数

    Returns
    ----------
    None
    """
    # 基準を上回れば当てになる
    brief = brief_of({**SORTING, "check": accuracy(0.8, 0.35)})
    assert brief == {
        "decided": "40 行のうち 34 行を「四角」と判断しました。",
        "verdict": "reliable",
        "reason": (
            "当てになる。正解の列と比べた accuracy は 80 % (32 / 40) です。"
            "この表で最も多い答え「四角」を常に選んだ場合 (35 %) を上回ります。"
        ),
        "next": "新しい表でも同じ accuracy になるか確認してから使ってください。",
        "points": [
            "渡した表の 40 件で測った accuracy は 80% (32 件が正解) です。",
            "同じ 40 件で、常に「四角」と答えるだけでも 35% になります。",
            "常に同じ答えを選ぶより、よく当たります。",
        ],
        "measures": [{
            "text": "渡した表の 40 件で測った accuracy は 80% (32 件が正解) です。",
            "role": "basis",
        }],
        "headline": "40 件のうち 34 件を「四角」と判断した",
        "headline_note": None,
        "check_level": "good",
        "better_point": "常に同じ答えを選ぶより、よく当たります。",
        "reference_points": [
            "渡した表の 40 件で測った accuracy は 80% (32 件が正解) です。",
            "同じ 40 件で、常に「四角」と答えるだけでも 35% になります。",
            REFERENCE_POINT,
        ],
    }

    # 学習に使った件を見分けられたら, 学習に使っていない件で測ったと言う
    brief = brief_of({
        **SORTING, "check": accuracy(0.8, 0.35), "learned_checked": True
    })
    assert brief is not None
    first = "渡した表の、学習に使っていない 40 件で測った accuracy は 80% (32 件が正解) です。"
    assert brief["points"][0] == first
    assert brief["measures"] == [{"text": first, "role": "basis"}]
    # 見分けられなければ, 学習に使った件が混ざると高く出ると添える
    brief = brief_of({
        **SORTING, "check": accuracy(0.8, 0.35), "learned_checked": False
    })
    assert brief is not None
    assert brief["points"][0].startswith("渡した表の 40 件で測った")
    assert brief["points"][-1] == (
        "この推論パッケージは学習に使った件を見分けられません。学習に使った件"
        "が混ざっていると、accuracy は高く出ます。"
    )

    # 学習に使った件は比べなかったと添える
    brief = brief_of(
        {**SORTING, "check": accuracy(0.8, 0.35), "learned_rows": 255}
    )
    assert brief is not None
    assert brief["reason"].endswith(
        "学習に使った 255 件は当たって当然なので比べていません。"
    )
    assert brief["points"][-1] == "学習に使った 255 件は比べていません。"

    # 明らかに下回れば当てにならず, 学び直しを勧める
    brief = brief_of({**SORTING, "check": accuracy(0.1, 0.35)})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てにならない。正解の列と比べた accuracy は 10 % (4 / 40) です。"
        "この表で最も多い答え「四角」を常に選んだ場合 (35 %) を上回りません。"
    )
    assert brief["next"] == (
        "正解の付け方と使う列を見直してから、学び直してください。"
    )
    assert brief["points"][-1] == "常に同じ答えを選ぶ場合を上回りません。"

    # 下回っても偶然の範囲の差なら, 差がはっきりしない
    brief = brief_of({**SORTING, "check": accuracy(0.3, 0.35)})
    assert brief is not None
    assert (brief["verdict"], brief["check_level"]) == ("unknown", "unclear")
    assert brief["reason"].endswith(
        "上回りません。偶然の範囲の差で、差があるとは言えません。"
    )
    # 正解のある表は既に渡したので, 学び直す文
    assert brief["next"] == UNCLEAR_NEXT
    # 少しでも上回れば当てになる, とはしない
    brief = brief_of({**SORTING, "check": accuracy(0.4, 0.35)})
    assert brief is not None
    assert (brief["verdict"], brief["check_level"]) == ("unknown", "unclear")

    # 基準と同じも当てにならないとは言わず, 差が無いためと添える
    brief = brief_of({**SORTING, "check": accuracy(0.35, 0.35)})
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["reason"].endswith(
        "上回りません。同じでは当てにしてよい差が無いためです。"
    )
    assert "当てになる" not in brief["reason"]
    assert brief["points"][-1] == "同じ値なので、当てにしてよい差がありません。"


def test_better_point_on_unclear() -> None:
    """
    元の実験の判定を結論にしたとき, 推論した表で上回ったという箇条を
    結論の色によらず外し, 数は参考として残すことを確かめる関数

    Returns
    ----------
    None
    """
    meta = {**SORTING, "check": accuracy(0.8, 0.35)}
    better = "常に同じ答えを選ぶより、よく当たります。"
    experiment = {
        "level": "unclear", "title": "比べる相手と差があるとは言えません",
        "text": "テスト用の数の文。", "split": "test", "rows": 225,
        "measure": "metric",
    }
    for level in ("unclear", "bad", "good"):
        found = aligned_brief(
            brief_of(meta), {**experiment, "level": level}, meta
        )
        assert found is not None
        assert found["level"] == level
        assert better not in found["points"]
        assert "better_point" not in found
        assert "check_points" not in found
        # 推論した表の数は残し, その後に参考であることを添える
        assert found["points"][1:] == [
            "渡した表の 40 件で測った accuracy は 80% (32 件が正解) です。",
            "同じ 40 件で、常に「四角」と答えるだけでも 35% になります。",
            REFERENCE_POINT,
        ]


def test_unclear_check_under_good() -> None:
    """
    元の実験が緑で推論した表の判定が黄のとき, 結論を緑にし, 推論した
    表の黄の結びを理由の箇条に出さないことを確かめる関数

    学習の評価で上回った結論と「差があるとは言えません」が並ぶと, 使う
    人はどちらを信じればよいか分からないため. 学習の評価がテスト用の
    45 行で緑, 渡した表の 60 件で黄になった音声の分類の数

    Returns
    ----------
    None
    """
    meta = {**SORTING, "check": accuracy(0.15, 0.1, rows=60)}
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == "unclear"
    experiment = {
        "level": "good", "title": "比べる相手を上回りました",
        "text": "テスト用の数の文。", "split": "test", "rows": 45,
        "measure": "metric",
    }
    found = aligned_brief(brief, experiment, meta)
    assert found is not None
    assert found["level"] == "good"
    assert found["reason"].startswith("当てになる。学習の評価で比べる相手を")
    joined = "".join(found["points"])
    assert "偶然の範囲" not in joined and "差があるとは言えません" not in joined
    assert "よく当たります" not in joined
    assert REFERENCE_POINT in found["points"]
    # 黄の結論でも, 推論した表の黄の結びを重ねて出さない
    found = aligned_brief(brief, {
        **experiment, "level": "unclear",
        "title": "比べる相手と差があるとは言えません",
    }, meta)
    assert found is not None
    assert "偶然の範囲の差で、差があるとは言えません。" not in found["points"]
    # 赤の結論でも, 推論した表の黄の文を並べない
    found = aligned_brief(brief, {
        **experiment, "level": "bad",
        "title": "比べる相手を明らかに下回りました",
    }, meta)
    assert found is not None
    assert found["level"] == "bad"
    assert "偶然の範囲の差で、差があるとは言えません。" not in found["points"]
    # 元の実験の判定が無ければ, 推論した表の判定が結論で, 結びを残す
    found = aligned_brief(brief, {"level": "unknown"}, meta)
    assert found is not None
    assert found["level"] == "unclear"
    assert "偶然の範囲の差で、差があるとは言えません。" in found["points"]
    assert REFERENCE_POINT not in found["points"]


def test_class_brief_held() -> None:
    """
    保留の行を最も多い判断から外し, 保留の行の数を添えることを確かめる
    関数

    Returns
    ----------
    None
    """
    meta = {
        **SORTING,
        "summary": {**SORTING["summary"], "decisions": [
            {"decision": "保留", "count": 20, "share": 0.5},
            {"decision": "四角", "count": 14, "share": 0.35},
            {"decision": "丸", "count": 6, "share": 0.15},
        ]},
        "check": accuracy(0.8, 0.35),
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["decided"] == (
        "40 行のうち 14 行を「四角」と判断しました (保留 20 行は accuracy に"
        "数えません)。"
    )
    assert "保留と判断" not in brief["decided"]
    # 結論のカードの 1 文は常体で件を数え, 保留は補足に回す
    assert brief["headline"] == "40 件のうち 14 件を「四角」と判断した"
    assert brief["headline_note"] == "保留の 20 件は accuracy に数えない。"


def test_class_brief_latin() -> None:
    """
    英字の判断も「」で囲み, 前後の文と区切ることを確かめる関数

    Returns
    ----------
    None
    """
    meta = {
        **SORTING,
        "summary": {**SORTING["summary"], "predicted": 12, "decisions": [
            {"decision": "no", "count": 7, "share": 7 / 12},
            {"decision": "yes", "count": 5, "share": 5 / 12},
        ]},
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["decided"] == "12 行のうち 7 行を「no」と判断しました。"


@pytest.mark.parametrize(
    ("extra", "reason", "next_step"),
    [
        ({"has_target": False, "check": None},
         "渡した表に正解の列がありません。",
         "正解のある表を渡して、当たるかを確認してください。"),
        ({"forecast": True, "check": None},
         "何期も先まで予測した結果は正解の列と 1 行"
         "ずつ比べられません。",
         "正解のある表を渡して、当たるかを確認してください。"),
        ({"horizon": 3, "check": {"value": 1.0, "baseline": 2.0}},
         "各行の予測は 3 期先の値なので、同じ行の正解の列"
         "とは比べられません。",
         "正解のある表を渡して、当たるかを確認してください。"),
        ({"horizon": 2, "targets": ["sales_lead1", "sales_lead2"]},
         "各行の予測は 1 期先から 2 期先までの値なので、同じ行の正解の列"
         "とは比べられません。",
         "正解のある表を渡して、当たるかを確認してください。"),
        ({"chain": {"parts": [{"id": "天気", "horizon": 3},
                              {"id": "傘", "horizon": None}]},
          "check": {"value": 1.0, "baseline": 2.0}},
         "各行の答えは 1 段目「天気」が予測した 3 期先について"
         "の答えなので、同じ行の正解の列とは比べられません。",
         "答えの日付が来たら、その日の観測と比べて確認してください。"),
        ({}, "この結果は確認を数える前に作られました。",
         "同じ表で推論し直すと確認できます。"),
        ({"check": None, "learned_rows": 255},
         "正解と比べられる件は全て学習に使った件です。"
         "学習で見た件は当たって当然なので、比べてもモデルの力は"
         "分かりません。",
         "学習に使っていない件 (テスト用に分けた件や、新しく集めた件) で"
         "推論して、当たるかを確認してください。"),
        ({"check": None},
         "正解の列と比べられる行がありません (全て保留"
         "か、予測できなかった行です)。",
         "結論の決め方で保留を減らして出し直すか、正解のある表を渡して、"
         "当たるかを確認してください。"),
    ],
)
def test_unknown_brief(
    extra: dict[str, Any], reason: str, next_step: str
) -> None:
    """
    正解の列と比べられない分類と量の結果が, 7 通りの理由で確かめられない
    と言うことを確かめる関数

    Parameters
    ----------
    extra: dict[str, Any]
        結果に足す項目 (check を持たない結果は確認を数える前の結果)
    reason: str
        理由の文
    next_step: str
        次にすること

    Returns
    ----------
    None
    """
    for base in (SORTING, VISITORS):
        brief = brief_of({**base, **extra})
        assert brief is not None
        assert brief["verdict"] == "unknown"
        assert (brief["reason"], brief["next"]) == (reason, next_step)
        # 箇条は「、」「。」の文で, 判定の言葉を含まない
        assert brief["points"]
        assert all(point.endswith("。") for point in brief["points"])
        assert not any(". " in point for point in brief["points"])


def test_position_error_brief() -> None:
    """
    元の実験が平均位置誤差で比べた量の結果は, 測った数と相手の数を平均
    位置誤差の名前で出すことを確かめる関数

    Returns
    ----------
    None
    """
    check = {**error(7.25, 72.48), "metric": "position_error",
             "baseline_name": "常に中央値 (107.3) を返すモデル"}
    brief = brief_of({**VISITORS, "check": check})
    assert brief is not None
    assert brief["points"][:3] == [
        "渡した表の 300 件で測った平均位置誤差は 7.25 です。",
        "同じ 300 件で、常に中央値 (107.3) を返すモデルの平均位置誤差は "
        "72.48 です。",
        "常に中央値 (107.3) を返すモデルより、ずれが小さいです。",
    ]
    assert "MAE" not in str(brief)


def test_amount_brief() -> None:
    """
    量の結果の要約が, MAE と基準で判定し, 平均の無い結果は平均を
    出さないことを確かめる関数

    Returns
    ----------
    None
    """
    # 基準を下回れば当てになる
    brief = brief_of({**VISITORS, "check": error(24.54, 165.18)})
    assert brief == {
        "decided": "300 行の値を予測しました (平均 441.55)。",
        "verdict": "reliable",
        "reason": (
            "当てになる。正解の列と比べた MAE は 24.54 です。この表の"
            "正解の平均を常に答えた場合 (165.18) を下回ります。"
        ),
        "next": "新しい表でも同じずれになるか確認してから使ってください。",
        "points": [
            "渡した表の 300 件で測った MAE は 24.54 です。",
            "同じ 300 件で、常に正解の平均を答えると、MAE は 165.18 "
            "になります。",
            "常に平均を答えるより、ずれが小さいです。",
        ],
        "measures": [{
            "text": "渡した表の 300 件で測った MAE は 24.54 です。",
            "role": "basis",
        }],
        "headline": "予測の平均は 441.6",
        "headline_note": "300 件の値を予測した。範囲は 4.2 から 900.2。",
        "check_level": "good",
        "better_point": "常に平均を答えるより、ずれが小さいです。",
        "reference_points": [
            "渡した表の 300 件で測った MAE は 24.54 です。",
            "同じ 300 件で、常に正解の平均を答えると、MAE は 165.18 "
            "になります。",
            REFERENCE_POINT,
        ],
    }

    # 行ごとの差を記録していない前の結果は, 差を確かめられない
    legacy = {
        key: value for key, value in error(24.54, 165.18).items()
        if key not in ("diff_mean", "diff_sd")
    }
    brief = brief_of({**VISITORS, "check": legacy})
    assert brief is not None
    assert (brief["verdict"], brief["check_level"]) == ("unknown", "unknown")
    assert brief["reason"].endswith(
        "行ごとの差を記録していないので、差があるか確認できません。"
    )
    assert brief["next"] == "同じ表で推論し直すと、差があるかを確認できます。"

    # 学習に使った件を見分けられたら, 学習に使っていない件で測ったと言う
    brief = brief_of({
        **VISITORS, "check": error(24.54, 165.18), "learned_checked": True
    })
    assert brief is not None
    first = "渡した表の、学習に使っていない 300 件で測った MAE は 24.54 です。"
    assert brief["points"][0] == first
    assert brief["measures"] == [{"text": first, "role": "basis"}]
    # 比べた件の数が数でなければ, 件数とデータを言わずに数だけ言う
    unknown_rows = {**error(24.54, 165.18), "rows": None}
    brief = brief_of({**VISITORS, "check": unknown_rows})
    assert brief is not None
    assert brief["points"][:2] == [
        "MAE は 24.54 です。",
        "常に正解の平均を答えると、MAE は 165.18 になります。",
    ]

    # 下回らなければ当てにならない
    brief = brief_of({**VISITORS, "check": error(180, 165.18)})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"].endswith("を下回りません。")
    assert brief["next"] == (
        "正解の付け方と使う列を見直してから、学び直してください。"
    )
    assert "当てになる" not in brief["reason"]

    # 予測の平均が無ければ平均を出さない
    meta = {
        **VISITORS,
        "summary": {**VISITORS["summary"], "values": {"mean": None}},
        "check": error(24.54, 165.18),
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["decided"] == "300 行の値を予測しました。"
    assert (brief["headline"], brief["headline_note"]) == (
        "300 件の値を予測した", None
    )

    # 時系列は先の値と言い, 範囲が無ければ件数だけを補足にする
    meta = {
        **VISITORS,
        "task": "forecasting",
        "summary": {**VISITORS["summary"], "values": {"mean": 12.5}},
        "check": error(24.54, 165.18),
    }
    brief = brief_of(meta)
    assert brief is not None
    assert (brief["headline"], brief["headline_note"]) == (
        "予測の平均は 12.5", "300 件の先の値を予測した。"
    )

    # 結論の値は有効数字 4 桁 (大きな値は整数, 小さな値は指数の形)
    assert [short_text(value) for value in (455.39175, 31.1263, 2.5, 12345.6,
                                            0.00001234)] == [
        "455.4", "31.13", "2.5", "12,346", "1.234e-5"
    ]


def test_uplift_brief() -> None:
    """
    効果の結果の要約が, 測れた Qini 係数が全て 0 より大きいかで判定し,
    係数を出さずに言うことを確かめる関数

    Returns
    ----------
    None
    """
    # テストも数え直しも 0 より大きい
    brief = brief_of(UPLIFT)
    assert brief == {
        "decided": "効果の高い 2 行に配る案です。",
        "verdict": "reliable",
        "reason": (
            "当てになる。分けて残した行で確認すると、でたらめに配るより"
            "良い結果でした、渡した表で数え直しても同じでした。"
        ),
        "next": "配る前に少数の人で試験をして、実際の効果を確認してください。",
        "points": [
            "分けて残した行では、でたらめに配るより良いです。",
            "渡した表で数え直すと、でたらめに配るより良いです。",
        ],
        "headline": "効果の高い 2 件に配る",
        "headline_note": "配る数の上限は 5 件です。効果が 0 より大きいのは 66.7% です。",
        "reference_points": [
            "分けて残した行では、でたらめに配るより良いです。",
            "渡した表で数え直した Qini 係数は 0.5 です。",
            REFERENCE_POINT,
        ],
        "better_point": "分けて残した行では、でたらめに配るより良いです。",
    }
    assert "Qini" not in brief["reason"]
    assert not any("Qini" in point for point in brief["points"])
    summary = UPLIFT["summary"]

    # テストが 0 以下なら, 数え直しが良くても当てにならない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {"test": {"qini": -0.118}}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てにならない。分けて残した行で確認すると、でたらめに配るより"
        "良くない結果でした、渡した表で数え直すと良い結果でした。"
    )
    assert brief["next"].startswith(
        "配る前に少数の人で試験をして効果を確認するか"
    )

    # 数え直した値が 0 以下なら, テストが良くても当てにならない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "measured": {"qini": -0.024}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てにならない。分けて残した行で確認すると、でたらめに配るより"
        "良い結果でした、渡した表で数え直すと良くない結果でした。"
    )
    assert "当てになる" not in brief["reason"]

    # テストだけ測れていれば, その行だけで確かめたと添える
    brief = brief_of({**UPLIFT, "summary": {**summary, "measured": None}})
    assert brief is not None
    assert brief["verdict"] == "reliable"
    assert brief["reason"].endswith(
        "渡した表での数え直しは無いので、分けて残した行だけで確認しました。"
    )

    # 数え直しだけ 0 以下
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {}, "measured": {"qini": -0.024}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert "渡した表で数え直すと、でたらめに配るより良くない結果でした" in (
        brief["reason"]
    )
    assert brief["reason"].endswith(
        "分けて残した行の結果は無いので、渡した表で数え直した値だけで"
        "確認しました。"
    )

    # どちらも無ければ確かめられない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {}, "measured": None
    }})
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["next"] == (
        "処置と結果の列のある表を渡して、効果が出ているかを確認してください。"
    )
    assert brief["points"] == [
        "分けて残した行の結果がありません。",
        "渡した表で数え直した値もありません。",
    ]

    # 配る判断が無ければ, 見積もった行の数と決めていないこと
    brief = brief_of({**UPLIFT, "decision": None})
    assert brief is not None
    assert brief["decided"] == (
        "3 行の効果を見積もりました。配る行は決めていません。"
    )
    assert (brief["headline"], brief["headline_note"]) == (
        "3 件の効果を見積もった", "効果が 0 より大きいのは 66.7% です。"
    )
    brief = brief_of({**UPLIFT, "decision": {
        "decision": {"type": "treat"}, "summary": {"acted": 0}
    }})
    assert brief is not None
    assert brief["decided"] == "配る行はありません。"
    assert brief["headline"] == "配る相手はいない"


# 12 行の売れる数を予測し, 5 行の値段を変えた値段の結果
PRICE: dict[str, Any] = {
    "task": "",
    "kind": "price",
    "column_output": False,
    "summary": {
        "rows": 12, "predicted": 12, "skipped": 0,
        "units": {"mean": 41.25, "total": 495},
        "evaluations": {"test": {"mae": 3.5}},
        "measured": {"rows": 12, "excluded": 0, "mae": 2.25, "rmse": 3},
    },
    "decision": {
        "decision": {"type": "price"},
        "summary": {"changed": 5, "raised": 3, "lowered": 2, "gain": 1234.5},
    },
}

# 8 商品の需要を予測し, 6 商品を発注する需要の結果
DEMAND: dict[str, Any] = {
    "task": "",
    "kind": "demand",
    "column_output": False,
    "summary": {
        "rows": 8, "predicted": 8, "skipped": 0, "levels": [0.1, 0.5, 0.9],
        "horizon": 7, "prediction": {"mean": 20.5, "total": 164},
        "evaluations": {
            "test": {"order_cost": 120.0, "baseline_cost": 180.0}
        },
    },
    "decision": {
        "decision": {"type": "order"},
        "summary": {"ordered": 6, "total": 130, "capped": 1},
    },
}


def test_price_brief() -> None:
    """
    値段の結果の要約が, いつも判定できないと言い, 値段の判断の件数と
    売れた数のずれを添えることを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(PRICE)
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["reason"].startswith("値段を変えた後の売れた数は")
    assert brief["decided"] == "12 件のうち 5 件の値段を変える案です。"
    assert (brief["headline"], brief["headline_note"]) == (
        "5 件の値段を変える",
        "上げるのは 3 件、下げるのは 2 件です。見込みの利益が 1,235 増えます"
        " (値段の列と同じ単位)。",
    )
    assert brief["points"] == [
        "値段を変えた後の売れ行きは変えて売るまで分かりません。",
        "渡した表の売れた数との MAE は 2.25 です。",
        "テスト用の分割では、売れた数の MAE は 3.5 です。",
    ]

    # 画面で読む文は「、」「。」
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")

    # 値段を決めていなければ, 予測した件数と今の値段で売れる数
    brief = brief_of({**PRICE, "decision": None})
    assert brief is not None
    assert (brief["headline"], brief["headline_note"]) == (
        "12 件の売れる数を予測した", "今の値段で売れる数の平均は 41.25 です。"
    )
    brief = brief_of({**PRICE, "decision": {
        "decision": {"type": "price"}, "summary": {"changed": 0}
    }})
    assert brief is not None
    assert (brief["headline"], brief["headline_note"]) == (
        "値段を変えるものはない", None
    )


def test_demand_brief() -> None:
    """
    需要の結果の要約が, テスト用の分割の発注の損を前の期間と同じ数の
    発注と比べて判定することを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(DEMAND)
    assert brief is not None
    assert brief["verdict"] == "reliable"
    assert brief["decided"] == "8 件のうち 6 件の商品を発注する案です。"
    assert (brief["headline"], brief["headline_note"]) == (
        "6 件の商品を発注する", "発注の数の和は 130 です。上限に届いた商品は 1 件です。"
    )
    assert brief["points"] == [
        "テスト用の分割では、発注の損は 120 です。",
        "前の期間と同じ数を発注すると、発注の損は 180 になります。",
        "前の期間と同じ数より、損が小さいです。",
    ]
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")
    # 損は実験の評価の表の見出しと同じ名前 (ML-Quest の指標の名前) で呼ぶ
    assert "テスト用の分割で、発注の損 (120) は" in brief["reason"]
    summary = DEMAND["summary"]

    # 損が同じか大きければ当てにならない
    for cost, last in ((180.0, "同じ値なので、当てにしてよい差がありません。"),
                       (200.0, "前の期間と同じ数より、損が大きいか同じです。")):
        brief = brief_of({**DEMAND, "summary": {**summary, "evaluations": {
            "test": {"order_cost": cost, "baseline_cost": 180.0}
        }}})
        assert brief is not None
        assert brief["verdict"] == "unreliable"
        assert brief["points"][-1] == last

    # テスト用の分割の評価が無ければ確かめられず, 発注を決めていなければ
    # 需要の予測の平均
    brief = brief_of({
        **DEMAND, "decision": None,
        "summary": {**summary, "evaluations": {}},
    })
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert (brief["headline"], brief["headline_note"]) == (
        "8 件の商品の需要を予測した", "需要の中央の予測の平均は 20.5 です。"
    )


# 20 行の異常スコアを出し, 3 行を人の確認に回した異常スコアの結果
ANOMALY: dict[str, Any] = {
    "task": "",
    "kind": "anomaly",
    "column_output": False,
    "summary": {
        "rows": 20, "predicted": 20, "skipped": 0, "top": [],
        "beyond_normal": 4,
        "evaluations": {"test": {
            "rows": 50, "anomalies": 5, "k": 10, "precision_at_k": 0.4,
            "average_precision": 0.5,
        }},
    },
    "decision": {
        "decision": {"type": "triage", "capacity": 3},
        "summary": {"rows": 20, "acted": 3, "capacity": 3},
    },
}

# 30 行を 3 個のグループに分けたグループ分けの結果
CLUSTER: dict[str, Any] = {
    "task": "",
    "kind": "table",
    "output_form": "cluster",
    "column_output": False,
    "summary": {
        "rows": 30, "predicted": 30, "skipped": 0, "k": 3,
        "groups": [
            {"group": 0, "rows": 12, "share": 0.4},
            {"group": 1, "rows": 10, "share": 1 / 3},
            {"group": 2, "rows": 8, "share": 8 / 30},
            {"group": "全体", "rows": 30, "share": 1},
        ],
        "stability": {"ari": 0.82, "ari_baseline": 0.61},
        "far": {"quantile": 0.99, "rows": 2, "groups": []},
    },
}


def test_anomaly_brief() -> None:
    """
    異常スコアの結果の要約が, テスト用の分割の上位の異常の割合を
    でたらめに選んだ場合と比べて判定することを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(ANOMALY)
    assert brief is not None
    assert brief["verdict"] == "reliable"
    assert brief["decided"] == "異常スコアの高い 3 件を人の確認に回す案です。"
    assert (brief["headline"], brief["headline_note"]) == (
        "3 件を人の確認に回す",
        "20 件のうち 4 件が異常の疑い。"
        "疑いはスコアが学習の正常な行の上位 1% より高いもの。",
    )
    assert brief["points"] == [
        "テスト用の分割では、上位 10 件のうち 40% が異常です。",
        "でたらめに選ぶと、異常は 10% です。",
        "でたらめに選ぶより、異常を上に並べられます。",
    ]
    summary = ANOMALY["summary"]
    test = summary["evaluations"]["test"]

    # でたらめに選ぶ場合と同じか下なら当てにならない
    for found, last in ((0.1, "同じ値なので、当てにしてよい差がありません。"),
                        (0.05, "でたらめに選ぶ場合を上回りません。")):
        brief = brief_of({**ANOMALY, "summary": {**summary, "evaluations": {
            "test": {**test, "precision_at_k": found}
        }}})
        assert brief is not None
        assert brief["verdict"] == "unreliable"
        assert brief["points"][-1] == last

    # 異常の正解が無ければ確かめられず, 振り分けが無ければ疑いの件数が結論
    brief = brief_of({
        **ANOMALY, "decision": None,
        "summary": {**summary, "evaluations": {
            "test": {**test, "anomalies": 0}
        }},
    })
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["headline"] == "20 件のうち 4 件が異常の疑い"
    assert brief["headline_note"] == (
        "疑いはスコアが学習の正常な行の上位 1% より高いもの。"
    )
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")

    # スコアを出せなかった行があれば, その件数を添える
    brief = brief_of({**ANOMALY, "summary": {**summary, "skipped": 2}})
    assert brief is not None
    assert brief["headline_note"].endswith("スコアを出せなかったのは 2 件。")
    assert "%" in brief["reason"] and " %" not in brief["reason"]


def test_cluster_brief() -> None:
    """
    グループ分けの結果の要約が, いつも判定できないと言い, グループの数と
    最も多いグループ, 中心から遠い行を添えることを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(CLUSTER)
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert (brief["headline"], brief["headline_note"]) == (
        "30 件を 3 個のグループに分けた",
        "最も多いのはグループ 0 で 40% です。中心から遠いものは 2 件です。",
    )
    assert brief["points"] == [
        "グループ分けには正解が無いので、正しさは確認できません。",
        "学習のときに分け直すと、同じグループだった行どうしがまた"
        "同じグループになる度合いは "
        "0.82 (最大 1。列をそのまま分けると 0.61) です。",
        "学習のときより中心から遠いものが 2 件あります。",
    ]

    assert brief["next"] == (
        "グループの代表の行を見て、何のグループかを確認してください。"
    )

    # 音声, 画像, 文を分けた結果は, 比べる相手が無くても分け直したときの値を出し,
    # 次にすることを件の種類に合わせる
    summary = {**CLUSTER["summary"], "stability": {"ari": 0.82}}
    for kind, look in (("audio", "音声を聞いて"), ("image", "画像を見て"),
                       ("text", "文を読んで")):
        brief = brief_of({**CLUSTER, "summary": summary,
                          "grouping": {"kind": kind}})
        assert brief is not None
        assert brief["points"][1] == (
            "学習のときに分け直すと、同じグループだった件どうしがまた"
            "同じグループになる度合いは "
            "0.82 (最大 1) です。"
        )
        assert brief["next"] == (
            f"グループの代表の{look}、何のグループかを確認してください。"
        )
    brief = brief_of({**CLUSTER, "summary": summary})
    assert brief is not None and len(brief["points"]) == 2

    # 遠い行の上限を持たない推論パッケージの結果は, 遠い行に触れない
    summary = {**CLUSTER["summary"], "far": None, "stability": None}
    brief = brief_of({**CLUSTER, "summary": summary})
    assert brief is not None
    assert brief["headline_note"] == "最も多いのはグループ 0 で 40% です。"
    assert len(brief["points"]) == 1

    # 割り当てられなかった行があれば, 全体の件数から言う (表の件数と合う)
    summary = {**CLUSTER["summary"], "rows": 31, "skipped": 1}
    brief = brief_of({**CLUSTER, "summary": summary})
    assert brief is not None
    assert brief["headline"] == "31 件のうち 30 件を 3 個のグループに分けた"
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")


# 4 枚のクエリの写真に似た写真を 3 件ずつ並べた検索の結果
SEARCH: dict[str, Any] = {
    "task": "",
    "kind": "ready",
    "output_form": "ranking",
    "column_output": False,
    "search": {"k": 3},
    "summary": {
        "rows": 5, "predicted": 4, "skipped": 1, "k": 3, "over_latency": 0,
        "evaluation": {
            "k": 3, "recall_at_k": 0.75, "recall_at_k_baseline": 0.5,
            "baseline": "画素のまま",
        },
    },
}

# 6 人のユーザーに上位 2 件ずつ並べたランキングの結果
RANKING: dict[str, Any] = {
    "task": "",
    "kind": "table",
    "output_form": "ranking",
    "column_output": False,
    "summary": {"rows": 6, "predicted": 6, "skipped": 0, "k": 2},
    "ranking": {"k": 2, "metrics": {
        "users": 5, "k": 2, "recall_at_k": 0.4, "ndcg": 0.3
    }},
}


def test_search_brief() -> None:
    """
    検索の結果の要約が, テンプレートの評価の Recall@K を比べる相手と比べて判定する
    ことを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(SEARCH)
    assert brief is not None
    assert brief["verdict"] == "reliable"
    assert (brief["headline"], brief["headline_note"]) == (
        "4 枚の写真に、似た写真を 3 件ずつ並べた", "探せなかった写真は 1 枚です。"
    )
    assert brief["points"] == [
        "テンプレートの評価では、上位 3 件に同じ種類が入った割合は 75% です。",
        "画素のままでは 50% です。",
        "画素のままより、同じ種類をよく見つけます。",
    ]
    summary = SEARCH["summary"]
    brief = brief_of({**SEARCH, "summary": {
        **summary, "evaluation": {
            **summary["evaluation"], "recall_at_k": 0.5
        }
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["points"][-1] == "同じ値なので、当てにしてよい差がありません。"

    assert "%" in brief["reason"] and " %" not in brief["reason"]
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")

    # 種類の無い索引は評価が無く確かめられない
    brief = brief_of({**SEARCH, "summary": {**summary, "evaluation": None}})
    assert brief is not None
    assert brief["verdict"] == "unknown"


def search_verdict(recall: float, ndcg: float) -> dict[str, Any]:
    """
    検索のテンプレートの評価 (search_valid) を, 学習・評価の段階と同じ ML-Quest の
    判定で読んだ元の実験の判定を返す関数

    Parameters
    ----------
    recall: float
        Recall@K (比べる相手は 0.5)
    ndcg: float
        NDCG@K (比べる相手は 0.5)

    Returns
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    """
    columns = [
        "k", "queries", "recall_at_k", "recall_at_k_baseline",
        "recall_at_k_diff", "ndcg_at_k", "ndcg_at_k_baseline",
        "ndcg_at_k_diff",
    ]
    row = {
        "k": 3, "queries": 4, "recall_at_k": recall,
        "recall_at_k_baseline": 0.5, "recall_at_k_diff": recall - 0.5,
        "ndcg_at_k": ndcg, "ndcg_at_k_baseline": 0.5,
        "ndcg_at_k_diff": ndcg - 0.5,
    }
    evaluation = Evaluation(
        name="search_valid", split="valid", kind="table", rows=[row],
        total_rows=1, columns=columns,
        better={"recall_at_k": "higher", "ndcg_at_k": "higher"},
        baseline="画素のまま",
    )
    verdict: dict[str, Any] = verdict_of([evaluation]).to_dict()

    return verdict


@pytest.mark.parametrize(
    ("recall", "ndcg", "level", "label"),
    [
        (0.75, 0.7, "good", "reliable"),
        (0.5, 0.6, "unclear", "unknown"),
        (0.75, 0.4, "bad", "unreliable"),
        (0.25, 0.4, "bad", "unreliable"),
    ],
)
def test_search_brief_follows_experiment(
    recall: float, ndcg: float, level: str, label: str
) -> None:
    """
    検索の結果の結論が, 元の実験の判定 (学習・評価の段階と同じ判定) と
    同じ色になることを確かめる関数

    Parameters
    ----------
    recall: float
        テンプレートの評価の Recall@K
    ndcg: float
        テンプレートの評価の NDCG@K
    level: str
        学習・評価の段階の判定の色
    label: str
        結論のラベルのキー

    Returns
    ----------
    None
    """
    summary = SEARCH["summary"]
    meta = {**SEARCH, "summary": {**summary, "evaluation": {
        **summary["evaluation"], "recall_at_k": recall
    }}}
    verdict = search_verdict(recall, ndcg)
    assert verdict["level"] == level
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None
    assert (found["level"], found["verdict"]) == (level, label)
    assert found["basis"] == "experiment"
    assert found["reason"] == (
        f"{REASON_HEADS[level]}。学習の評価で{verdict['title']}。"
        f"{verdict['text']}"
    )
    # 判定に使った数のデータは, 索引と分けた検証用のクエリと書く
    head = "学習のときの評価 (索引と分けた検証用のクエリの写真): "
    assert found["points"][0] == head + verdict["text"]
    assert found["measures"][0] == {
        "text": head + verdict["text"], "role": "basis"
    }
    # 上回ったことの箇条は, 緑の結論にだけ残す
    better = "画素のままより、同じ種類をよく見つけます。"
    assert (better in found["points"]) == (level == "good")
    assert "better_point" not in found and "behind" not in found
    # 次にすることは学び直す文でなく検索のテンプレートで変えられる所
    nexts = {
        "unclear": "並べた写真を見て、似ているかを確認してください。",
        "bad": (
            "写真の種類の付け方を見直すか、埋め込みを作る学習済みのモデルを"
            "変えて、索引を作り直してください。"
        ),
    }
    if level in nexts:
        assert found["next"] == nexts[level]


def test_search_brief_without_experiment() -> None:
    """
    元の実験の判定が無い (灰) 検索の結果は, 要約の判定のままにすることを
    確かめる関数

    Returns
    ----------
    None
    """
    verdict = {"level": "unknown", "title": "判定できません", "text": None}
    found = aligned_brief(brief_of(SEARCH), verdict, SEARCH)
    assert found is not None
    assert (found["level"], found["verdict"]) == ("good", "reliable")
    assert "basis" not in found and "better_point" not in found
    # 要約が当てにならないときも, 学び直す文でなく検索のテンプレートで変えられる所
    summary = SEARCH["summary"]
    tied = {**SEARCH, "summary": {**summary, "evaluation": {
        **summary["evaluation"], "recall_at_k": 0.5
    }}}
    found = aligned_brief(brief_of(tied), verdict, tied)
    assert found is not None
    assert found["verdict"] == "unreliable"
    assert found["next"] == (
        "写真の種類の付け方を見直すか、埋め込みを作る学習済みのモデルを変えて、"
        "索引を作り直してください。"
    )


def diff_verdict_of(
    name: str, metric: str, value: float, baseline: float, better: str,
    rival: str
) -> dict[str, Any]:
    """
    比べる相手との差の列を持つテスト用の分割の評価を, 学習・評価の段階と
    同じ ML-Quest の判定で読んだ元の実験の判定を返す関数

    Parameters
    ----------
    name: str
        評価の名前 (uplift_test など)
    metric: str
        差を数えた指標の列
    value: float
        モデルの値
    baseline: float
        比べる相手の値
    better: str
        指標の向き (higher か lower)
    rival: str
        比べる相手の名前

    Returns
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    """
    row = {
        metric: value, f"{metric}_baseline": baseline,
        f"{metric}_diff": value - baseline,
    }
    evaluation = Evaluation(
        name=name, split="test", kind="table", rows=[row], total_rows=1,
        columns=list(row), better={metric: better}, baseline=rival,
    )
    verdict: dict[str, Any] = verdict_of([evaluation]).to_dict()

    return verdict


def uplift_case(qini: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    テスト用の分割の Qini 係数を変えた効果の結果と, 元の実験の判定を返す
    関数

    Parameters
    ----------
    qini: float
        テスト用の分割の Qini 係数

    Returns
    ----------
    case: tuple[dict[str, Any], dict[str, Any]]
        result.yaml の中身と元の実験の判定
    """
    summary = UPLIFT["summary"]
    meta = {**UPLIFT, "summary": {**summary, "evaluations": {
        **summary["evaluations"], "test": {"qini": qini}
    }}}
    verdict = diff_verdict_of(
        "uplift_test", "qini", qini, 0.0, "higher", "無作為に配る場合"
    )

    return meta, verdict


def demand_case(cost: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    テスト用の分割の発注の損を変えた需要の結果と, 元の実験の判定を
    返す関数

    Parameters
    ----------
    cost: float
        テスト用の分割の発注の損 (前の期間と同じ数の損は 180)

    Returns
    ----------
    case: tuple[dict[str, Any], dict[str, Any]]
        result.yaml の中身と元の実験の判定
    """
    summary = DEMAND["summary"]
    meta = {**DEMAND, "summary": {**summary, "evaluations": {
        "test": {"order_cost": cost, "baseline_cost": 180.0}
    }}}
    verdict = diff_verdict_of(
        "demand_test", "order_cost", cost, 180.0, "lower",
        "前の期間と同じ数を発注する場合"
    )

    return meta, verdict


def anomaly_case(found: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    テスト用の分割の Precision@K を変えた異常の結果と, 元の実験の判定を
    返す関数

    Parameters
    ----------
    found: float
        テスト用の分割の Precision@K (異常の割合は 0.1)

    Returns
    ----------
    case: tuple[dict[str, Any], dict[str, Any]]
        result.yaml の中身と元の実験の判定
    """
    summary = ANOMALY["summary"]
    meta = {**ANOMALY, "summary": {**summary, "evaluations": {"test": {
        **summary["evaluations"]["test"], "precision_at_k": found
    }}}}
    verdict = diff_verdict_of(
        "anomaly_test", "precision_at_k", found, 0.1, "higher",
        "無作為に K 件を選ぶ場合"
    )

    return meta, verdict


# 効果の結果の, 当てになるとき以外の次にすること
UPLIFT_RETRY = (
    "配る前に少数の人で試験をして効果を確認するか、効果の見える列を"
    "足して学び直してください。"
)

# 型ごとの結果の作り方, 緑, 黄, 赤になる値, 判定の色ごとの次にすること,
# 結論が緑でないときに外す箇条
FOLLOWED: dict[str, Any] = {
    "uplift": (uplift_case, (0.2, 0.0, -0.1), {
        "good": "配る前に少数の人で試験をして、実際の効果を確認してください。",
        "unclear": UPLIFT_RETRY,
        "bad": UPLIFT_RETRY,
    }, None),
    "demand": (demand_case, (120.0, 180.0, 200.0), {
        "good": "発注する前に、新しい期間でも損が小さいか確認してください。",
        "unclear": UNCLEAR_NEXT,
        "bad": "正解の付け方と使う列を見直してから、学び直してください。",
    }, "前の期間と同じ数より、損が小さいです。"),
    "anomaly": (anomaly_case, (0.4, 0.1, 0.05), {
        "good": (
            "人が確認した記録と見比べて、回したものが本当に異常かを"
            "調べてください。"
        ),
        "unclear": UNCLEAR_NEXT,
        "bad": "正解の付け方と使う列を見直してから、学び直してください。",
    }, "でたらめに選ぶより、異常を上に並べられます。"),
}


@pytest.mark.parametrize("kind", ["uplift", "demand", "anomaly"])
@pytest.mark.parametrize(
    ("index", "level", "label"),
    [(0, "good", "reliable"), (1, "unclear", "unknown"),
     (2, "bad", "unreliable")],
)
def test_diff_brief_follows_experiment(
    kind: str, index: int, level: str, label: str
) -> None:
    """
    効果, 需要, 異常の結果の結論が, 元の実験の判定 (学習・評価の段階と
    同じ差の表の判定) と同じ色になることを確かめる関数. 差がちょうど 0
    のときは黄 (差がはっきりしない) にそろう

    Parameters
    ----------
    kind: str
        結果の型
    index: int
        FOLLOWED の値の位置
    level: str
        学習・評価の段階の判定の色
    label: str
        結論のラベルのキー

    Returns
    ----------
    None
    """
    make, values, nexts, better = FOLLOWED[kind]
    meta, verdict = make(values[index])
    assert verdict["level"] == level
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None
    assert (found["level"], found["verdict"]) == (level, label)
    assert found["basis"] == "experiment"
    assert found["reason"] == (
        f"{REASON_HEADS[level]}。学習の評価で{verdict['title']}。"
        f"{verdict['text']}"
    )
    head = "学習のときの評価 (学習に使っていない行): "
    assert found["points"][0] == head + verdict["text"]
    assert found["measures"][0] == {
        "text": head + verdict["text"], "role": "basis"
    }
    assert found["next"] == nexts[level]
    if better is not None:
        assert (better in found["points"]) == (level == "good")
    assert "better_point" not in found


def test_diff_brief_lowers_on_measured_qini() -> None:
    """
    効果で学習の評価が緑でも, 渡した表を使って数え直した Qini 係数が 0 以下
    なら, 結論を黄 (差がはっきりしない) に下げることを確かめる関数

    Returns
    ----------
    None
    """
    worse = (
        "学習の評価では良い結果でしたが、渡した表で数え直すと、でたらめに"
        "配るより良くありません。"
    )
    meta, verdict = uplift_case(0.2)
    assert verdict["level"] == "good"
    for measured, level in ((-0.1, "unclear"), (0.0, "unclear"),
                            (0.5, "good")):
        changed = {**meta, "summary": {**meta["summary"], "measured": {
            "qini": measured
        }}}
        found = aligned_brief(brief_of(changed), verdict, changed)
        assert found is not None
        assert found["level"] == level
        if level == "unclear":
            assert found["verdict"] == "unknown"
            assert found["reason"] == f"{REASON_HEADS['unclear']}。{worse}"
            assert found["points"][0] == worse
            # 同じ中身の数え直しの箇条は, 先頭の 1 回だけ
            assert not any(
                "渡した表で数え直すと" in point
                for point in found["points"][1:]
            )
            assert found["next"] == UPLIFT_RETRY
            assert "title" not in found
        else:
            assert worse not in found["points"]
    # 元の判定が黄と赤のときは, 数え直した値で色を変えない
    for qini, level in ((0.0, "unclear"), (-0.1, "bad")):
        meta, verdict = uplift_case(qini)
        changed = {**meta, "summary": {**meta["summary"], "measured": {
            "qini": -0.1
        }}}
        found = aligned_brief(brief_of(changed), verdict, changed)
        assert found is not None and found["level"] == level


def with_interval(
    meta: dict[str, Any], qini: float, verdict: str
) -> dict[str, Any]:
    """
    渡した表で数え直した Qini 係数とその信頼区間の判定を入れた効果の結果を
    返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        効果の結果
    qini: float
        数え直した Qini 係数
    verdict: str
        信頼区間の判定 (good, chance, bad)

    Returns
    ----------
    changed: dict[str, Any]
        result.yaml の中身
    """
    changed = {
        **meta,
        "summary": {**meta["summary"], "measured": {"qini": qini}},
        "uplift": {"measured_interval": {
            "low": qini - 0.1, "high": qini + 0.1, "level": 0.95,
            "draws": 1000, "seed": 0, "method": "percentile",
            "verdict": verdict,
        }},
    }

    return changed


def test_uplift_brief_with_interval() -> None:
    """
    信頼区間のある効果の結果の要約が, 区間が 0 を含めば差がはっきりしない,
    全て 0 より下なら当てにならないと判定することを確かめる関数

    Returns
    ----------
    None
    """
    chance = "渡した表で数え直すと、でたらめに配る場合との差は偶然の範囲です。"
    # 区間が 0 より上なら当てになる
    brief = brief_of(with_interval(UPLIFT, 0.5, "good"))
    assert brief is not None and brief["verdict"] == "reliable"
    # 0 を含めば, 係数が正でも差がはっきりしない
    brief = brief_of(with_interval(UPLIFT, 0.05, "chance"))
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["reason"] == (
        "分けて残した行で確認すると、でたらめに配るより"
        "良い結果でした、渡した表で数え直すと、でたらめに配る場合との差は"
        "偶然の範囲でした。"
    )
    assert brief["points"][1] == chance
    assert brief["next"] == UPLIFT_RETRY
    # 0 を含めば, 係数が負でも当てにならないとは言わない
    brief = brief_of(with_interval(UPLIFT, -0.05, "chance"))
    assert brief is not None and brief["verdict"] == "unknown"
    # 全て 0 より下なら当てにならない
    brief = brief_of(with_interval(UPLIFT, -0.3, "bad"))
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["points"][1] == (
        "渡した表で数え直すと、でたらめに配るより良くありません。"
    )


def test_uplift_chance_is_unclear_without_experiment() -> None:
    """
    効果で, 数え直した Qini 係数の差が偶然の範囲なら, 元の実験の判定が
    無くても黄 (差がはっきりしない) にし, 灰にしないことを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(with_interval(UPLIFT, 0.05, "chance"))
    assert brief is not None and brief["level"] == "unclear"
    # 元の実験の判定が無い (空か灰) ときも, 黄のまま理由の頭を付ける
    for verdict in ({}, {"level": "unknown"}):
        aligned = aligned_brief(brief, verdict)
        assert aligned is not None
        assert aligned["verdict"] == "unknown"
        assert aligned["level"] == "unclear"
        assert aligned["reason"].startswith(f"{REASON_HEADS['unclear']}。")
    # 数え直した係数が負でも, 区間が 0 を含めば黄
    negative = brief_of(with_interval(UPLIFT, -0.05, "chance"))
    assert negative is not None and negative["level"] == "unclear"


def test_gray_reason_drops_but() -> None:
    """
    灰の理由の文は頭の言葉を付けず, 先頭の「ただし、」も外すことを確かめる
    関数 (前の文が無いのに接続の語で始まるため)

    Returns
    ----------
    None
    """
    brief = {
        "decided": "40 行を予測しました。", "verdict": "unknown",
        "level": "unknown",
        "reason": "ただし、正解の列が無いので比べられません。",
        "next": "正解の列のある表を渡してください。",
    }
    aligned = aligned_brief(brief, {})
    assert aligned is not None
    assert aligned["level"] == "unknown"
    assert aligned["reason"] == "正解の列が無いので比べられません。"


def test_diff_brief_with_measured_interval() -> None:
    """
    効果で, 数え直した Qini 係数の信頼区間が全て 0 より下のときだけ結論を
    赤に下げ, 0 を含むときは元の実験の判定の色のままにすることを確かめる
    関数

    Returns
    ----------
    None
    """
    bad = "渡した表で数え直すと、でたらめに配るより悪く、偶然の差とは言えません。"
    chance = "渡した表で数え直すと、でたらめに配る場合との差は偶然の範囲です。"
    # 緑で区間が 0 を含めば, 係数が負でも緑のまま (偶然の範囲). 渡した表の
    # 判定の文は出さず, 係数と区間を参考の数として出す
    meta, verdict = uplift_case(0.2)
    changed = with_interval(meta, -0.05, "chance")
    found = aligned_brief(brief_of(changed), verdict, changed)
    assert found is not None
    assert (found["level"], found["verdict"]) == ("good", "reliable")
    assert chance not in found["points"]
    assert found["points"][-2:] == [
        "渡した表で数え直した Qini 係数は -0.05 です。95% の信頼区間は "
        "-0.15 から 0.05 です。",
        REFERENCE_POINT,
    ]
    # 元の実験の判定が無ければ, 渡した表の判定が結論で, その文を残す
    found = aligned_brief(brief_of(changed), {"level": "unknown"}, changed)
    assert found is not None and chance in found["points"]
    assert REFERENCE_POINT not in found["points"]
    # 緑でも黄でも, 区間が全て 0 より下なら赤
    for qini, level in ((0.2, "good"), (0.0, "unclear")):
        meta, verdict = uplift_case(qini)
        assert verdict["level"] == level
        changed = with_interval(meta, -0.3, "bad")
        found = aligned_brief(brief_of(changed), verdict, changed)
        assert found is not None
        assert (found["level"], found["verdict"]) == ("bad", "unreliable")
        assert found["reason"] == f"{REASON_HEADS['bad']}。{bad}"
        assert found["points"][0] == bad
        assert not any(
            "渡した表で数え直すと" in point
            for point in found["points"][1:]
        )
        assert found["next"] == UPLIFT_RETRY
        assert "title" not in found
    # 黄で区間が 0 より上でも, 色は上げない. 黄の結論の下に「良いです」も
    # 出さない
    meta, verdict = uplift_case(0.0)
    changed = with_interval(meta, 0.5, "good")
    found = aligned_brief(brief_of(changed), verdict, changed)
    assert found is not None and found["level"] == "unclear"
    assert "渡した表で数え直すと、でたらめに配るより良いです。" not in (
        found["points"]
    )
    assert REFERENCE_POINT in found["points"]


def test_uplift_test_point_follows_conclusion() -> None:
    """
    効果の「分けて残した行では、でたらめに配るより良いです。」の箇条を,
    緑の結論には残し, 黄と赤の結論からは外すことを確かめる関数

    この文は学習の評価と同じ分割の Qini 係数の符号で良し悪しを言うので,
    緑でない結論の下に出すと 2 つ目の判定になるため

    Returns
    ----------
    None
    """
    better = "分けて残した行では、でたらめに配るより良いです。"
    meta, verdict = uplift_case(0.2)
    assert verdict["level"] == "good"
    for changed in (meta, with_interval(meta, -0.05, "chance")):
        found = aligned_brief(brief_of(changed), verdict, changed)
        assert found is not None and better in found["points"]
        for level in ("unclear", "bad"):
            found = aligned_brief(
                brief_of(changed), {**verdict, "level": level}, changed
            )
            assert found is not None and found["level"] == level
            assert better not in found["points"]
    # 数え直しで赤に下げた結論 (区間が全て 0 より下) と, 区間の無い 0 以下
    # で黄に下げた結論からも外す (結論の色を決めなかった方の判定の文のため)
    for changed in (
        with_interval(meta, -0.3, "bad"),
        {**meta, "summary": {**meta["summary"], "measured": {"qini": -0.1}}},
    ):
        found = aligned_brief(brief_of(changed), verdict, changed)
        assert found is not None and found["level"] in ("bad", "unclear")
        assert better not in found["points"]


@pytest.mark.parametrize("kind", ["uplift", "demand", "anomaly"])
def test_diff_brief_without_experiment(kind: str) -> None:
    """
    元の実験の判定が無い (灰. 差の列を書く前の実験) 効果, 需要, 異常の
    結果は, 要約の判定のままにすることを確かめる関数

    Parameters
    ----------
    kind: str
        結果の型

    Returns
    ----------
    None
    """
    make, values, _, _ = FOLLOWED[kind]
    meta, _ = make(values[1])
    verdict = {"level": "unknown", "title": "判定できません", "text": None}
    brief = brief_of(meta)
    found = aligned_brief(brief, verdict, meta)
    assert brief is not None and found is not None
    assert found["verdict"] == brief["verdict"] == "unreliable"
    assert "basis" not in found and "better_point" not in found


@pytest.mark.parametrize(
    ("recall", "level", "label", "next_step"),
    [
        (0.4, "good", "reliable",
         "並べたアイテムを見て、ユーザーに合うかを確認してください。"),
        (0.3, "unclear", "unknown",
         "反応の記録を増やすか、モデルの定義を見直して、学び直して"
         "ください。"),
        (0.2, "bad", "unreliable",
         "反応の記録を増やすか、モデルの定義を見直して、学び直して"
         "ください。"),
    ],
)
def test_ranking_brief_follows_experiment(
    recall: float, level: str, label: str, next_step: str
) -> None:
    """
    ランキングの結果の結論が, 人気順と比べた元の実験の判定 (学習・評価の
    段階と同じ差の表の判定) と同じ色になり, 渡した表の割合を参考と言う
    ことを確かめる関数

    Parameters
    ----------
    recall: float
        学習のときのテスト用の分割の Recall@K (人気順は 0.3)
    level: str
        学習・評価の段階の判定の色
    label: str
        結論のラベルのキー
    next_step: str
        次にすること

    Returns
    ----------
    None
    """
    verdict = diff_verdict_of(
        "ranking_test", "recall_at_k", recall, 0.3, "higher",
        "人気順 (学習用の反応の多い順)"
    )
    assert verdict["level"] == level
    found = aligned_brief(brief_of(RANKING), verdict, RANKING)
    assert found is not None
    assert (found["level"], found["verdict"]) == (level, label)
    assert found["basis"] == "experiment"
    assert found["reason"] == (
        f"{REASON_HEADS[level]}。学習の評価で{verdict['title']}。"
        f"{verdict['text']}"
    )
    assert found["points"][0] == (
        f"学習のときの評価 (学習に使っていない行): {verdict['text']}"
    )
    assert found["next"] == next_step
    # 比べる基準が無いという箇条は, 渡した表の割合は参考という文に替える
    assert "比べる基準が無いので、良し悪しは決めません。" not in found["points"]
    assert (
        "渡した正解の反応の表では人気順と比べていないので、この割合は参考です。"
        in found["points"]
    )
    # 正解の反応の表を渡していない結果も, 学習の評価の色にする. 緑なら,
    # 次にすることは表を選ぶ案内のまま
    meta = {**RANKING, "ranking": {"k": 2}}
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None and found["level"] == level
    assert found["next"] == (
        "推論の画面で正解の反応の表を選ぶと、上位に入った正解の割合を"
        "数えます。" if level == "good" else next_step
    )
    assert "正解の反応の表を渡していません。" in found["points"]


def test_ranking_brief_without_experiment() -> None:
    """
    元の実験の判定が無い (灰) ランキングの結果は, 今までどおり判定できない
    とし, 比べる基準が無いと言うことを確かめる関数

    Returns
    ----------
    None
    """
    verdict = {"level": "unknown", "title": "判定できません", "text": None}
    found = aligned_brief(brief_of(RANKING), verdict, RANKING)
    assert found is not None
    assert (found["level"], found["verdict"]) == ("unknown", "unknown")
    assert "比べる基準が無いので、良し悪しは決めません。" in found["points"]
    assert "basis" not in found


def test_ranking_brief() -> None:
    """
    ランキングの結果の要約が, いつも判定できないと言い, 正解の反応の表で
    数えた割合を添えることを確かめる関数

    Returns
    ----------
    None
    """
    brief = brief_of(RANKING)
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert (brief["headline"], brief["headline_note"]) == (
        "6 人にアイテムを上位 2 件ずつ並べた", "正解の 40% が上位に入りました。"
    )
    assert brief["points"][0] == (
        "正解の反応のある 5 人で数えると、上位に入った正解は 40% です。"
    )
    for key in ("decided", "reason", "next"):
        assert ". " not in brief[key] and brief[key].endswith("。")
    brief = brief_of({**RANKING, "ranking": {"k": 2, "metrics": None}})
    assert brief is not None
    assert brief["points"] == ["正解の反応の表を渡していません。"]
    assert brief["headline_note"] is None

    # 並べた件数が無ければ, 上位の件数を付けずに言う
    brief = brief_of({
        **RANKING, "ranking": {"metrics": None},
        "summary": {"rows": 6, "predicted": 6, "skipped": 0},
    })
    assert brief is not None
    assert brief["headline"] == "6 人にアイテムを並べた"


def test_output_brief() -> None:
    """
    列の出力でない推論パッケージの結果の要約が, 判定できないと言い,
    推論した件数を結論にすることを確かめる関数

    Returns
    ----------
    None
    """
    meta = {
        "task": "segmentation", "kind": "files", "output_form": "mask",
        "column_output": False,
        "summary": {"rows": 10, "predicted": 9, "skipped": 1},
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert (brief["headline"], brief["headline_note"]) == (
        "9 件を推論した", "推論しなかったのは 1 件。"
    )


def test_formula_outside() -> None:
    """
    書いた式で求めた値の結果が, 学習した範囲の外の件があることを, 推論しなか
    った件の数より先に結論で言うことを確かめる関数

    Returns
    ----------
    None
    """
    outside = "渡した 波 のうち 1 件は学習で見た値の範囲の外です。"
    meta = {
        "task": "", "kind": "takes", "output_form": "table",
        "column_output": False,
        "summary": {"rows": 10, "predicted": 9, "skipped": 1},
        "formula": {"name": "向き", "sentences": ["式で求めた値です。"]},
    }
    notes = [
        brief_of({**meta, **more})["headline_note"] for more in (
            {"outside_sentences": [outside]},
            {"outside_sentences": []},
            {},
        )
    ]
    assert notes == [
        f"{outside}推論しなかったのは 1 件。",
        "推論しなかったのは 1 件。",
        "推論しなかったのは 1 件。",
    ]


def test_formula_of_recordings() -> None:
    """
    録音を区間に分けて求めた音の結果が, 区間の数でなく, 渡した録音の数で結論を言い,
    分けていない音の結果は, 今までと同じに件数で言うことを確かめる関数

    Returns
    ----------
    None
    """
    meta = {
        "task": "", "kind": "takes", "output_form": "audio",
        "column_output": False,
        "summary": {
            "rows": 160, "predicted": 160, "skipped": 0, "seconds": 242.6
        },
        "formula": {"name": "低い音", "sentences": ["式で求めた値です。"]},
    }
    parts = brief_of({**meta, "output_runs": [
        {"name": name, "steps": 80, "empty": 0, "seconds": 121.3}
        for name in ("a.wav", "b.wav")
    ]})
    assert parts["headline"] == "録音 2 本の「低い音」を求めた"
    assert parts["decided"] == "録音 2 本の「低い音」を求めました。"
    assert parts["headline_note"] == "出力の音声は合計 242.60 秒。"
    assert brief_of(meta)["headline"] == "160 件で「低い音」を求めた"


@pytest.mark.parametrize("name, answers, left", [
    ("nodes", "頂点 1,200 個", "頂点 30 個"),
    ("edges", "辺 1,200 本", "辺 30 本"),
    ("graphs", "グラフ 1,200 枚", "グラフ 30 枚")
])
def test_formula_of_graphs(name: str, answers: str, left: str) -> None:
    """
    頂点の表と辺の表から求めた結果が, 答えの数を頂点や辺の数で言い, 答えの表に
    行の無いグラフを計算しなかった理由も結論で言うことを確かめる関数

    Parameters
    ----------
    name: str
        答えの並ぶ表の名前
    answers: str
        求めた数の文
    left: str
        推論しなかった数の文

    Returns
    ----------
    None
    """
    told = "グラフ 橋3 は計算しませんでした。頂点がありません。"
    meta = {
        "task": "", "kind": "graph", "output_form": "table",
        "column_output": False,
        "summary": {"rows": 1230, "predicted": 1200, "skipped": 30},
        "formula": {
            "name": "たわみ", "sentences": ["式で求めた値です。"],
            "tables": [{"name": table, "answer": table == name}
                       for table in ("nodes", "edges", "graphs")]
        },
        "skipped_sentences": [told],
    }
    brief = brief_of(meta)
    assert brief["decided"] == f"{answers}で「たわみ」を求めました。"
    assert brief["headline_note"] == f"{told}推論しなかったのは{left}。"

    # 件数に出ないグラフだけを計算しなかったときと, 全て計算しなかったとき
    whole = {"rows": 1200, "predicted": 1200, "skipped": 0}
    assert brief_of({**meta, "summary": whole})["headline_note"] == told
    nothing = brief_of({
        **meta, "summary": {"rows": 0, "predicted": 0, "skipped": 0}
    })
    assert nothing["headline"] == "「たわみ」を 1 件も求められなかった"
    assert nothing["headline_note"] == told


# 列の出力でない結果の, 学習のときの評価の判定 (色ごとの見出しと数の文)
OUTPUT_TITLES = {
    "good": "比べる相手を上回りました",
    "unclear": "比べる相手と差があるとは言えません",
    "bad": "比べる相手を明らかに下回りました",
}
OUTPUT_TEXT = (
    "テスト用の 50 件で、WER は 12.0% でした。微調整の前のモデルは "
    "20.0% です。"
)


@pytest.mark.parametrize("level", ["good", "unclear", "bad"])
def test_output_verdict(level: str) -> None:
    """
    列の出力でない結果の結論が, 元の実験の判定があればその色と理由になり,
    渡したデータで数え直していないことを理由に添えることを確かめる関数

    Parameters
    ----------
    level: str
        元の実験の判定の色

    Returns
    ----------
    None
    """
    meta = {
        "task": "speech_recognition", "kind": "files", "output_form": "text",
        "column_output": False,
        "summary": {"rows": 10, "predicted": 9, "skipped": 1},
    }
    verdict = {"level": level, "title": OUTPUT_TITLES[level],
               "text": OUTPUT_TEXT, "split": "test", "rows": 50}
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None
    reference = (
        "この出力は渡したデータの正解と比べられないので、学習のときの評価で"
        "判定しています。"
    )
    measure = f"学習のときの評価 (学習に使っていない件): {OUTPUT_TEXT}"
    assert (found["level"], found["basis"]) == (level, "experiment")
    assert found["reason"] == (
        f"{REASON_HEADS[level]}。学習の評価で{OUTPUT_TITLES[level]}。"
        f"{OUTPUT_TEXT}"
    )
    assert found["points"] == [measure, reference]
    assert found["measures"] == [{"text": measure, "role": "basis"}]
    assert found["next"] == {
        "good": "出力を見て、思った形になっているかを確認してください。",
        "unclear": (
            "学習に使うデータを増やすか、モデルの定義を見直して、"
            "学び直してください。"
        ),
        "bad": "正解の付け方とモデルの定義を見直してから、学び直してください。",
    }[level]
    # 決めたことは推論した件数のまま
    assert found["headline"] == "9 件を推論した"


def test_output_truth_reference() -> None:
    """
    文と時間の区間の結果で, 渡したデータの正解と比べた数 (truth_metric) を
    参考の数として出し, 元の実験の判定があれば結論はその色のまま, 比べた
    数に学習のときの評価で判定したことを添えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    meta = {
        "task": "none", "kind": "files", "output_form": "text",
        "column_output": False,
        "summary": {"rows": 10, "predicted": 9, "skipped": 1},
        "truth_metric": {
            "metric": "cer", "column": "text", "rows": 5, "skipped": 1,
            "missing": 0, "learned": 3, "numerator": 6, "denominator": 48,
            "value": 0.125, "reason": None,
        },
    }
    measured = (
        "渡したデータの、学習に使っていない 5 件で測った CER は 0.125 です。"
        "学習に使った 3 件と、予測できなかった 1 件は外しました。"
    )

    # 元の実験の判定が無ければ灰. 比べる相手が無いので判定に使わない
    brief = brief_of(meta)
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["reason"] == (
        "比べる相手が無いので判定していません。渡したデータの正解と比べた数は"
        "参考です。"
    )
    assert brief["points"] == [measured]
    assert brief["measures"] == [{"text": measured, "role": "other"}]

    # 元の実験の判定があればその色. 比べた数は参考の数として後ろに並べる
    verdict = {"level": "good", "title": OUTPUT_TITLES["good"],
               "text": OUTPUT_TEXT, "split": "test", "rows": 50}
    found = aligned_brief(brief, verdict, meta)
    assert found is not None
    measure = f"学習のときの評価 (学習に使っていない件): {OUTPUT_TEXT}"
    assert found["level"] == "good"
    assert found["points"] == [
        measure, f"{measured}結論の判定は学習のときの評価で出しています。"
    ]
    assert found["measures"] == [
        {"text": measure, "role": "basis"},
        {"text": measured, "role": "other"},
    ]

    # 学習に使った件を見分けられなければ, 学習に使っていないと言わない
    meta["truth_metric"] = {**meta["truth_metric"], "learned": None}
    brief = brief_of(meta)
    assert brief is not None
    assert brief["points"] == [
        "渡したデータの 5 件で測った CER は 0.125 です。予測できなかった 1 件"
        "は外しました。この推論パッケージは学習に使った件を見分けられない"
        "ので、学習に使った件が混ざっていると CER は低く出ます。"
    ]

    # 比べなかったときは ML-Inference の理由. 元の実験の判定があれば添える
    reason = "渡したデータに正解の文の列 text が無いので、正解と比べていません。"
    meta["truth_metric"] = {
        **meta["truth_metric"], "value": None, "reason": reason
    }
    brief = brief_of(meta)
    assert brief is not None
    assert (brief["reason"], brief["points"]) == (reason, [reason])
    assert "measures" not in brief
    found = aligned_brief(brief, verdict, meta)
    assert found is not None
    assert found["points"] == [
        measure, f"{reason}結論の判定は学習のときの評価で出しています。"
    ]


def test_output_verdict_unknown() -> None:
    """
    元の実験の判定が無い列の出力でない結果と, 値段とグループ分けの結果は,
    学習のときの評価で結論を出さないことを確かめる関数

    Returns
    ----------
    None
    """
    meta = {
        "task": "segmentation", "kind": "files", "output_form": "mask",
        "column_output": False,
        "summary": {"rows": 10, "predicted": 9, "skipped": 1},
    }
    unknown = {"level": "unknown", "title": "判定できません", "text": None}
    found = aligned_brief(brief_of(meta), unknown, meta)
    assert found is not None
    assert (found["level"], found["reason"], found["points"]) == (
        "unknown", "出力が列でないので、正解の列と比べていません。",
        ["出力が列でないので、正解の列と比べていません。"],
    )
    good = {"level": "good", "title": OUTPUT_TITLES["good"],
            "text": OUTPUT_TEXT, "split": "test", "rows": 50}
    for other in (PRICE, CLUSTER):
        kept = aligned_brief(brief_of(other), good, other)
        assert kept is not None and kept["level"] == "unknown"
        assert "basis" not in kept


def test_no_brief() -> None:
    """
    分類, 量, 効果の他の結果と, 列の出力でない結果は要約を持たないことを
    確かめる関数

    Returns
    ----------
    None
    """
    assert brief_of({**SORTING, "check": accuracy(0.8, 0.35)}) is not None
    assert brief_of({**SORTING, "task": "segmentation"}) is None
    assert brief_of({**SORTING, "summary": None}) is None
    assert brief_of({**UPLIFT, "kind": "anomaly", "summary": {}}) is None
    assert brief_of({**PRICE, "summary": {"rows": 1}}) is None
    assert brief_of({**DEMAND, "summary": {"rows": 1}}) is None


def test_broken_check() -> None:
    """
    形の壊れた check の結果は, エラーにせず要約を None にすることを確かめる
    関数

    Returns
    ----------
    None
    """
    assert safe_brief({**SORTING, "check": accuracy(0.8, 0.35)}) is not None
    for check in (
        {"metric": "accuracy", "value": "高い", "baseline": 0.3, "rows": 4},
        {"metric": "accuracy", "value": None, "baseline": 0.3, "rows": 4},
        {"metric": "accuracy", "value": 0.8},
        {"metric": "mae", "value": [1], "baseline": 2},
    ):
        with pytest.raises((KeyError, TypeError, ValueError)):
            brief_of({**SORTING, "check": check})
        assert safe_brief({**SORTING, "check": check}) is None


def test_number_texts() -> None:
    """
    数の書き方が画面の書き方 (大きな値は整数, 小数 4 桁まで, 割合は小数
    1 桁まで) と同じことを確かめる関数

    Returns
    ----------
    None
    """
    assert value_text(1234.5) == "1,235"
    assert value_text(-2500.4) == "-2,500"
    assert value_text(5.0) == "5"
    assert value_text(0.123456) == "0.1235"
    assert value_text(24.54) == "24.54"
    assert value_text(0.000123456) == "1.235e-4"
    assert percent_text(0.8) == "80 %"
    assert percent_text(0.8525) == "85.3 %"
    assert percent_text(0.0025) == "0.3 %"


@pytest.mark.usefixtures("legacy_rivals")
def test_brief_in_results(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    結果のまとめと結果の一覧が, 同じ要約を持つことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 正解の列のある表の分類の結果 (学習に使っていない行の表)
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["fresh"])},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    brief = result["brief"]
    # (判定の言葉から始まる理由. 行の少ない表は差がはっきりしないこともある)
    assert brief["reason"].startswith(REASON_HEADS.get(brief["level"], ""))
    assert brief["decided"].startswith("40 行のうち ")
    assert client.get(f"/api/results/{result['id']}").json()["brief"] == (
        brief
    )
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["brief"] for item in listed] == [brief]

    # 形の壊れた check の結果も, 一覧とまとめは要約を null にして返す
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    meta["check"] = {"metric": "accuracy", "value": "高い"}
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    response = client.get(f"/api/results?bundle={bundle['id']}")
    assert response.status_code == 200
    assert [item["brief"] for item in response.json()] == [None]
    response = client.get(f"/api/results/{result['id']}")
    assert response.status_code == 200
    assert response.json()["brief"] is None


# 結論の 1 文の入力と期待文 (frontend の conclusion.test.ts も同じ表を読む.
# 片方だけ直して, 画面と一覧の文が食い違わないため)
SHARED_CASES = json.loads(
    (Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"
     / "conclusion-cases.json").read_text(encoding="utf-8")
)["cases"]


@pytest.mark.parametrize(
    "case", SHARED_CASES, ids=[case["expected"] for case in SHARED_CASES]
)
def test_decision_headline(case: dict[str, Any]) -> None:
    """
    意思決定の結論の 1 文が, 画面の結論のカードと同じ表の文になることを
    確かめる関数

    Parameters
    ----------
    case: dict[str, Any]
        意思決定の型, 行数, 行動する行数, 問題の言葉, 期待文

    Returns
    ----------
    None
    """
    meta = {
        "decision": {"decision": {"type": case["type"]},
                     "summary": {"rows": case["rows"],
                                 "acting": case["acting"]}},
        "problem_terms": case["terms"],
    }
    assert decision_headline(meta) == case["expected"]


# 正解の列と比べた行動の数の文の入力と期待文 (frontend の conclusion.test.ts
# も同じ表を読む)
SHARED_COUNTS = json.loads(
    (Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"
     / "conclusion-cases.json").read_text(encoding="utf-8")
)["counts"]


def test_shared_particles() -> None:
    """
    画面と共有する表の助詞の組が, ML-Quest の TERMS_PARTICLES と同じことを
    確認する関数 (frontend の conclusion.test.ts は conclusion.ts の組と
    比べる)

    Returns
    ----------
    None
    """
    shared = json.loads(
        (Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"
         / "conclusion-cases.json").read_text(encoding="utf-8")
    )
    assert shared["particles"] == ml_quest.TERMS_PARTICLES


@pytest.mark.parametrize(
    "case", SHARED_COUNTS, ids=[case["expected"] for case in SHARED_COUNTS]
)
def test_action_count_text(case: dict[str, Any]) -> None:
    """
    正解の列と比べた行動の数の文が, 画面の結論のカードと同じ表の文に
    なることを確かめる関数

    Parameters
    ----------
    case: dict[str, Any]
        意思決定の型, 陽性のクラス, 行動の数, 問題の言葉, 期待文

    Returns
    ----------
    None
    """
    found = action_count_text(
        case["type"], case["positive"], case["actions"], case["terms"],
        case["total"],
    )
    assert found == case["expected"]


def test_answer_check_from_actions() -> None:
    """
    正解の列と比べた行動の数のある結果で, 要約の answer_check に結論の
    カードと同じ文が入ることを確かめる関数

    Returns
    ----------
    None
    """
    actions = {
        "rows": 40, "positives": 10, "caught": 6, "missed": 4,
        "false_alarms": 1,
    }
    meta = {
        **SORTING,
        "check": {
            "metric": "accuracy", "value": 0.9, "baseline": 0.75,
            "baseline_label": "丸", "rows": 40, "actions": actions,
        },
        "decision": {
            "decision": {"type": "triage", "positive": "四角"},
            "summary": {"rows": 40, "acting": 7},
        },
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["decided"] == "40 件のうち 7 件を回す。"
    assert brief["answer_check"] == (
        "正解と比べた 40 件のうち、「四角」が正解なのは 10 件。そのうち 6 件は"
        "回す。残りの 4 件は見逃す。回す 7 件の内訳は、当たりが 6 件、空振りが"
        " 1 件。"
    )
    # 数が数でなければ文を作らない (要約の全体は残す)
    broken = {**meta, "check": {**meta["check"], "actions": {"rows": 1}}}
    kept = brief_of(broken)
    assert kept is not None and "answer_check" not in kept
    # 効果を確率の差で渡した選ぶ型は数の文を作らない (画面の文と同じ条件)
    uplift = {**meta, "decision": {
        "decision": {
            "type": "select", "positive": "四角", "effect_kind": "uplift",
        },
        "summary": {"rows": 40, "acting": 7},
    }}
    lifted = brief_of(uplift)
    assert lifted is not None and "answer_check" not in lifted


@pytest.mark.parametrize("summary", [
    {"rows": "多い", "acting": 1}, {"rows": 19, "acting": None}, {},
])
def test_decision_headline_not_numbers(summary: dict[str, Any]) -> None:
    """
    意思決定が無いか, 行数が数字でなければ結論の 1 文を作らないことを
    確かめる関数

    Parameters
    ----------
    summary: dict[str, Any]
        意思決定のまとめ

    Returns
    ----------
    None
    """
    meta = {"decision": {"decision": {"type": "triage"}, "summary": summary}}
    assert decision_headline(meta) is None
    assert decision_headline({"decision": None}) is None


# 段をつないだ傘の結果 (意思決定と問題の言葉がある)
CHAINED: dict[str, Any] = {
    **SORTING,
    "decision": {"decision": {"type": "triage"},
                 "summary": {"rows": 40, "acting": 2}},
    "problem_terms": {"action": "に傘を持っていく", "unit": "日",
                      "verb": "傘を持っていく",
                      "negative": "傘を持っていかない"},
    "chain": {"parts": []},
}


def test_chain_brief() -> None:
    """
    意思決定のある分類の結果は, 要約の決めたことを意思決定の後の答えの文に
    し, 段をつないだ結果だけ答え合わせの数の文を添えることを確かめる関数

    Returns
    ----------
    None
    """
    # 段をつながない結果も, 予測のクラスの内訳でなく意思決定の後の答え
    # (クラスの内訳は結論と逆に読めるため)
    single = brief_of({**CHAINED, "chain": None})
    assert single is not None
    assert single["decided"] == "40 日のうち 2 日に傘を持っていく。"
    assert single["headline_note"] is None
    assert "answer_check" not in single

    # 答え合わせが無ければ, 決めたことだけを直す
    chained = brief_of(CHAINED)
    assert chained is not None
    assert chained["decided"] == "40 日のうち 2 日に傘を持っていく。"
    assert chained["headline"] == "40 日のうち 2 日に傘を持っていく"
    assert chained["headline_note"] is None
    assert "answer_check" not in chained

    # 意思決定の無い段をつないだ結果は, 予測の文のまま
    plain = brief_of({**CHAINED, "decision": None})
    assert plain is not None
    assert plain["decided"] == "40 行のうち 34 行を「四角」と判断しました。"


@pytest.mark.parametrize(("tally", "expected"), [
    ({"rows": 16, "outcomes": {"hit": 6, "pass": 7, "miss": 3,
                               "false_alarm": 0}},
     "答え合わせできた 16 日のうち、当たり 13 日、見逃し 3 日、空振り 0 日です。"),
    # (無いキーは 0 として数える)
    ({"rows": 4, "outcomes": {"hit": 4}},
     "答え合わせできた 4 日のうち、当たり 4 日、見逃し 0 日、空振り 0 日です。"),
    ({"rows": 0, "outcomes": {"hit": 0}}, None),
    ({"rows": 16, "outcomes": {}}, None),
    ({"rows": 16, "outcomes": None}, None),
    # (数でない値は, 答え合わせの文だけを付けない)
    ({"rows": 16, "outcomes": {"hit": "多い"}}, None),
    ({"rows": "多い", "outcomes": {"hit": 1}}, None),
])
def test_chain_brief_answer_check(
    tally: dict[str, Any], expected: Any
) -> None:
    """
    段をつないだ結果の答え合わせの数の文を, 数えられたときだけ付け, 作れ
    なくても要約の全体は残すことを確かめる関数

    Parameters
    ----------
    tally: dict[str, Any]
        ahead_tally
    expected: Any
        answer_check の文 (付けなければ None)

    Returns
    ----------
    None
    """
    found = chain_brief(CHAINED, {"decided": "前の文。", "verdict": "unknown"})
    assert found is not None
    assert "answer_check" not in found
    found = chain_brief(
        {**CHAINED, "ahead_tally": tally},
        {"decided": "前の文。", "verdict": "unknown"},
    )
    assert found is not None
    assert found["decided"] == "40 日のうち 2 日に傘を持っていく。"
    assert found.get("answer_check") == expected


@pytest.mark.parametrize(("number", "text"), [
    (12345.6, "12345.6"),
    (123456.7, "1.235e+5"),
    (0.0005, "5.000e-4"),
    (548.0, "548"),
    (5.352, "5.352"),
    (1013.27, "1013.3"),
    (0.5, "0.5"),
    (-0.00012, "-1.200e-4"),
    (0, "0"),
])
def test_metric_text(number: float, text: str) -> None:
    """
    指標の値を, 画面 (ML-Dashboard と ML-Provide の formatMetric) と同じ
    文字にすることを確かめる関数

    Parameters
    ----------
    number: float
        値
    text: str
        画面と同じ文字

    Returns
    ----------
    None
    """
    assert metric_text(number) == text


def test_trimmed_points_keeps_key_points() -> None:
    """
    理由の箇条が上限を超えても, 先頭と断りの箇条を必ず残し, 残りを元の
    順に足して上限までにすることを確かめる関数

    Returns
    ----------
    None
    """
    learned = UNCHECKED_LEARNED.format(measure="MAE ", direction="小さく")
    points = [
        "推論した全体では、40 日の値を予測した (平均 16.2)。",
        "答え合わせできた日が 7 日と少ないので、まだ判断できません。",
        "temp_mean を 3 日後の実際の値と比べた 7 日で、MAE は 1.01 です。",
        "常に平均値 (16.4) を返すモデルの MAE は 1.20 です。",
        "比べる相手は学習・評価の判定と同じ「常に平均値 (16.4) を返す"
        "モデル」です。",
        "問題の設定で答えた比べる相手「3 日後も前の日と同じと答える」とは"
        "比べていません。",
        learned,
        "まだ分からない 3 日は数えていません (答えの日の実際の値が、渡した"
        "表にまだ無いため)。",
        "答えの日の行が表に無いか、実際の値が空の 2 日は数えていません。",
        "humidity、pressure は実際の値と比べていません。",
    ]
    kept = trimmed_points(points)
    # 断りの箇条だけで上限を超えるので, 先頭と断りの箇条を全て残す
    assert kept == [points[0], *points[5:]]

    # 断りの箇条が少なければ, 残りを元の順に足して上限までにする
    fewer = points[:6] + points[7:8]
    kept = trimmed_points(fewer)
    assert len(kept) == MAX_POINTS
    assert kept == [*fewer[:4], fewer[5], fewer[6]]
    # 上限までなら切らない
    assert trimmed_points(points[:MAX_POINTS]) == points[:MAX_POINTS]

    # 渡した表の数が参考であることの文も落とさない (落ちると, 判定の言葉の
    # 無い数が何の数か分からないため)
    many = [f"箇条 {index}。" for index in range(8)]
    many.insert(7, REFERENCE_POINT)
    kept = trimmed_points(many)
    assert len(kept) == MAX_POINTS and REFERENCE_POINT in kept


def test_chain_verdict_only_for_chain() -> None:
    """
    結論の判定のコピーは, 段をつないだ結果だけに作ることを確かめる関数

    Returns
    ----------
    None
    """
    assert chain_verdict(SORTING, {}) is None
    # 要約を持たない段をつないだ結果も作らない
    assert chain_verdict({"chain": {}}, {}) is None
