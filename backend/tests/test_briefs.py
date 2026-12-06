from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from test_api import client, create, write_project  # noqa: F401

from ml_provide.briefs import (
    brief_of,
    percent_text,
    safe_brief,
    short_text,
    value_text,
)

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
        "evaluations": {"valid": {"qini": 0.139}, "test": {"qini": 0.2}},
        "measured": {"qini": 0.5},
    },
    "decision": {"decision": {"type": "treat"}, "summary": {"acted": 2}},
}


def accuracy(value: float, baseline: float) -> dict[str, Any]:
    """
    分類の正解の列と比べた確認を返す関数

    Parameters
    ----------
    value: float
        正解率
    baseline: float
        最も多い答えを選んだ正解率

    Returns
    ----------
    check: dict[str, Any]
        確認
    """
    check = {"metric": "accuracy", "value": value, "baseline": baseline,
             "baseline_label": "四角", "rows": 40}

    return check


def error(value: float, baseline: float) -> dict[str, Any]:
    """
    量の正解の列と比べた確認を返す関数

    Parameters
    ----------
    value: float
        平均絶対誤差
    baseline: float
        正解の平均を答えた平均絶対誤差

    Returns
    ----------
    check: dict[str, Any]
        確認
    """
    check = {"metric": "mae", "value": value, "baseline": baseline,
             "baseline_label": None, "rows": 300}

    return check


def test_class_brief() -> None:
    """
    分類の結果の要約が, 正解率と基準で判定し, 決めたことと次にすることを
    添えることを確かめる関数

    Returns
    ----------
    None
    """
    # 基準を上回れば当てになる
    brief = brief_of({**SORTING, "check": accuracy(0.8, 0.35)})
    assert brief == {
        "decided": "40 行のうち 34 行を「四角」と判断しました.",
        "verdict": "reliable",
        "reason": (
            "当てになります. 正解の列と比べた正解率は 80 % (32 / 40) で, "
            "この表で最も多い答え「四角」を選んだ場合 (35 %) を上回ります."
        ),
        "next": "新しい表でも同じ正解率になるか確かめてから使ってください.",
        "points": [
            "正解率は 80% (40 件中 32 件)。",
            "いつも「四角」と答えるだけでも 35% になる。",
            "いつも同じ答えを選ぶより、よく当たる。",
        ],
        "headline": "40 件のうち 34 件を「四角」と判断した",
        "headline_note": None,
    }

    # 上回らなければ当てにならず, 学び直しを勧める
    brief = brief_of({**SORTING, "check": accuracy(0.3, 0.35)})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てになりません. 正解の列と比べた正解率は 30 % (12 / 40) で, "
        "この表で最も多い答え「四角」を選んだ場合 (35 %) を上回りません."
    )
    assert brief["next"] == (
        "正解の付け方と使う列を見直してから, 学び直してください."
    )
    assert brief["points"][-1] == "いつも同じ答えを選ぶ場合を上回らない。"

    # 基準と同じも当てにならず, 差が無いためと添える
    brief = brief_of({**SORTING, "check": accuracy(0.35, 0.35)})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"].endswith(
        "上回りません. 同じでは当てにしてよい差が無いためです."
    )
    assert "当てになります" not in brief["reason"]
    assert brief["points"][-1] == "同じ値なので、当てにしてよい差が無い。"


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
        "40 行のうち 14 行を「四角」と判断しました (保留 20 行は正解率に"
        "数えません)."
    )
    assert "保留と判断" not in brief["decided"]
    # 結論のカードの 1 文は常体で件を数え, 保留は補足に回す
    assert brief["headline"] == "40 件のうち 14 件を「四角」と判断した"
    assert brief["headline_note"] == "保留の 20 件は正解率に数えない。"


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
    assert brief["decided"] == "12 行のうち 7 行を「no」と判断しました."


@pytest.mark.parametrize(
    ("extra", "reason", "next_step"),
    [
        ({"has_target": False, "check": None},
         "確認できません. 渡した表に正解の列がありません.",
         "正解のある表を渡して確かめてください."),
        ({"forecast": True, "check": None},
         "確認できません. 何段も先まで予測した結果は, 正解の列と 1 行"
         "ずつ比べられません.",
         "正解のある表を渡して確かめてください."),
        ({"horizon": 3, "check": {"value": 1.0, "baseline": 2.0}},
         "確認できません。各行の予測は 3 期先の値なので、同じ行の正解の列"
         "とは比べられません。",
         "正解のある表を渡して確かめてください."),
        ({}, "確認できません. この結果は確認を数える前に作られました.",
         "同じ表で推論し直すと確認できます."),
        ({"check": None},
         "確認できません. 正解の列と比べられる行がありません (全て保留"
         "か, 予測できなかった行です).",
         "結論の決め方で保留を減らして出し直すか, 正解のある表を渡して"
         "確かめてください."),
    ],
)
def test_unknown_brief(
    extra: dict[str, Any], reason: str, next_step: str
) -> None:
    """
    正解の列と比べられない分類と量の結果が, 5 通りの理由で確かめられない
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


def test_amount_brief() -> None:
    """
    量の結果の要約が, ずれの平均と基準で判定し, 平均の無い結果は平均を
    出さないことを確かめる関数

    Returns
    ----------
    None
    """
    # 基準を下回れば当てになる
    brief = brief_of({**VISITORS, "check": error(24.54, 165.18)})
    assert brief == {
        "decided": "300 行の値を予測しました (平均 441.55).",
        "verdict": "reliable",
        "reason": (
            "当てになります. 正解の列と比べたずれの平均は 24.54 で, この表の"
            "正解の平均を答えた場合 (165.18) を下回ります."
        ),
        "next": "新しい表でも同じずれになるか確かめてから使ってください.",
        "points": [
            "ずれの平均は 24.54。",
            "いつも正解の平均を答えると、ずれの平均は 165.18 になる。",
            "いつも平均を答えるより、ずれが小さい。",
        ],
        "headline": "予測の平均は 441.6",
        "headline_note": "300 件の値を予測した。範囲は 4.2 から 900.2。",
    }

    # 下回らなければ当てにならない
    brief = brief_of({**VISITORS, "check": error(180, 165.18)})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"].endswith("を下回りません.")
    assert brief["next"] == (
        "正解の付け方と使う列を見直してから, 学び直してください."
    )
    assert "当てになります" not in brief["reason"]

    # 予測の平均が無ければ平均を出さない
    meta = {
        **VISITORS,
        "summary": {**VISITORS["summary"], "values": {"mean": None}},
        "check": error(24.54, 165.18),
    }
    brief = brief_of(meta)
    assert brief is not None
    assert brief["decided"] == "300 行の値を予測しました."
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
    効果の結果の要約が, 測れた Qini の係数が全て 0 より大きいかで判定し,
    係数を出さずに言うことを確かめる関数

    Returns
    ----------
    None
    """
    # テストも数え直しも 0 より大きい
    brief = brief_of(UPLIFT)
    assert brief == {
        "decided": "効果の高い 2 行に配る案です.",
        "verdict": "reliable",
        "reason": (
            "当てになります. 分けて残した行で確かめると, でたらめに配るより"
            "良い結果でした, 渡した表で数え直しても同じでした."
        ),
        "next": "配る前に少数の人で試験をして, 実際の効果を確かめてください.",
    }
    assert "Qini" not in brief["reason"]
    summary = UPLIFT["summary"]

    # テストが 0 以下なら, 数え直しが良くても当てにならない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {"test": {"qini": -0.118}}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てになりません. 分けて残した行で確かめると, でたらめに配るより"
        "良くない結果でした, 渡した表で数え直すと良い結果でした."
    )
    assert brief["next"].startswith(
        "配る前に少数の人で試験をして効果を確かめるか"
    )

    # 数え直した値が 0 以下なら, テストが良くても当てにならない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "measured": {"qini": -0.024}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てになりません. 分けて残した行で確かめると, でたらめに配るより"
        "良い結果でした, 渡した表で数え直すと良くない結果でした."
    )
    assert "当てになります" not in brief["reason"]

    # テストだけ測れていれば, その行だけで確かめたと添える
    brief = brief_of({**UPLIFT, "summary": {**summary, "measured": None}})
    assert brief is not None
    assert brief["verdict"] == "reliable"
    assert brief["reason"].endswith(
        "渡した表での数え直しは無いので, 分けて残した行だけで確認しました."
    )

    # 数え直しだけ 0 以下
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {}, "measured": {"qini": -0.024}
    }})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert "渡した表で数え直すと, でたらめに配るより良くない結果でした" in (
        brief["reason"]
    )
    assert brief["reason"].endswith(
        "分けて残した行の結果は無いので, 渡した表で数え直した値だけで"
        "確認しました."
    )

    # どちらも無ければ確かめられない
    brief = brief_of({**UPLIFT, "summary": {
        **summary, "evaluations": {}, "measured": None
    }})
    assert brief is not None
    assert brief["verdict"] == "unknown"
    assert brief["next"] == "処置と結果の列のある表を渡して確かめてください."

    # 配る判断が無ければ, 見積もった行の数と決めていないこと
    brief = brief_of({**UPLIFT, "decision": None})
    assert brief is not None
    assert brief["decided"] == (
        "3 行の効果を見積もりました. 配る行は決めていません."
    )
    brief = brief_of({**UPLIFT, "decision": {
        "decision": {"type": "treat"}, "summary": {"acted": 0}
    }})
    assert brief is not None
    assert brief["decided"] == "配る行はありません."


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
    assert brief_of({**SORTING, "column_output": False}) is None
    assert brief_of({**SORTING, "summary": None}) is None
    assert brief_of({**UPLIFT, "kind": "anomaly"}) is None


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
    # 正解の列のある表の分類の結果
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["csv"])},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    brief = result["brief"]
    assert brief["verdict"] in ("reliable", "unreliable")
    assert brief["reason"].startswith("当てにな")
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
