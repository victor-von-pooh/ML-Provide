from typing import Any

import pandas as pd

from ml_provide.aheads import actual_states, ahead_tally, with_actual
from ml_provide.briefs import brief_of

# 日ごとの傘の表 (3 日先を答える. 11 月 5 日は抜けている)
DATES = ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04",
         "2026-11-06", "2026-11-07"]
UMBRELLA = ["0", "1", "0", "1", "1", "0"]

# 日付で 3 日先へずらす推論パッケージのずらし方
BY_TIME = {"horizon": 3, "part": None, "time": "date"}


def dated_frame(actions: list[str]) -> pd.DataFrame:
    """
    3 日先の答えの予測の表を作る関数

    Parameters
    ----------
    actions: list[str]
        行ごとの行動 (True か False)

    Returns
    ----------
    frame: pd.DataFrame
        date, umbrella, status, prediction, target_time, action の表
    """
    frame = pd.DataFrame({
        "date": DATES, "umbrella": UMBRELLA,
        "status": ["ok"] * len(DATES), "prediction": ["0"] * len(DATES),
        "target_time": [
            str((pd.Timestamp(day) + pd.Timedelta(days=3)).date())
            for day in DATES
        ],
        "action": actions,
    })

    return frame


def test_states_by_time() -> None:
    """
    答えの日付と同じ日付の行の正解を実際の値にし, 表の最後より後の日付は
    まだ分からない, 抜けた日付は実際の値が無いとすることを確かめる関数

    Returns
    ----------
    None
    """
    # 11/1 → 11/4, 11/2 → 11/5 (抜け), 11/3 → 11/6, 11/4 → 11/7, 後は先
    frame = dated_frame(["False"] * len(DATES))
    found = actual_states(frame, "umbrella", BY_TIME)
    assert found is not None
    actual, states = found
    assert list(states) == ["known", "missing", "known", "known",
                            "pending", "pending"]
    assert list(actual[[0, 2, 3]]) == ["1", "1", "0"]


def test_states_by_rows() -> None:
    """
    行でずらすときは h 行後の行の正解を使い, 最後の h 行をまだ分からない
    とすることを確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    found = actual_states(frame, "umbrella", {**BY_TIME, "time": None})
    assert found is not None
    actual, states = found
    assert list(states) == ["known"] * 3 + ["pending"] * 3
    assert list(actual[:3]) == ["1", "1", "0"]


def test_states_cannot_align() -> None:
    """
    同じ日付の行が 2 つ以上ある表と, 正解の列が無い表では合わせないこと
    を確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    twice = frame.assign(date=["2026-11-01"] * len(DATES))
    assert actual_states(twice, "umbrella", BY_TIME) is None
    assert actual_states(frame, "rain", BY_TIME) is None
    kept, rule = with_actual(twice, "umbrella", BY_TIME)
    assert rule is None and "actual" not in kept.columns


def test_tally_and_brief() -> None:
    """
    振り分けの行動を当たり, 見逃し, 空振り, 見送りに分けて損を数え, 要約を
    損で決めて行動の言葉で書くことを確かめる関数

    Returns
    ----------
    None
    """
    # 11/1 (実際 1 で持っていく: 当たり), 11/3 (実際 1 で持たない: 見逃し),
    # 11/4 (実際 0 で持っていく: 空振り)
    frame = dated_frame(["True", "True", "False", "True", "False", "True"])
    meta: dict[str, Any] = {
        "task": "classification", "column_output": True,
        "check_target": "umbrella", "ahead": BY_TIME,
        "summary": {"rows": 6, "predicted": 6, "skipped": 0,
                    "decisions": [{"decision": "0", "count": 6,
                                   "share": 1.0}]},
        "decision": {"decision": {"type": "triage", "positive": 1,
                                  "miss_cost": 5, "false_alarm_cost": 1}},
        "problem_terms": {"verb": "傘を持っていく",
                          "negative": "傘を持っていかない", "unit": "日"},
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert tally == {
        "rows": 3, "pending": 2, "missing": 1,
        "outcomes": {"hit": 1, "miss": 1, "false_alarm": 1, "pass": 0},
        "loss": {"actual": 6.0, "always": 1.0, "never": 10.0},
    }
    assert check is not None and check["rows"] == 3

    # 損 6 は, いつも持っていく場合の損 1 を下回らない
    brief = brief_of({**meta, "ahead_tally": tally, "check": check})
    assert brief is not None
    assert brief["verdict"] == "unreliable"
    assert brief["reason"] == (
        "当てにならない。答え合わせできた 3 日では、見逃し 1 日と空振り 1 日"
        "の損は 6 で、いつも傘を持っていく場合の損 (1) を下回りません。"
    )
    assert "答え合わせできた 3 日のうち、当たり 1 日、見逃し 1 日、空振り 1 日。" in (
        brief["points"]
    )
    assert any("まだ分からない 2 日" in point for point in brief["points"])

    # 答えの日付が全て先なら, 確認できない
    late = {**tally, "rows": 0, "pending": 6, "missing": 0, "outcomes": None,
            "loss": None}
    unknown = brief_of({**meta, "ahead_tally": late, "check": None})
    assert unknown is not None and unknown["verdict"] == "unknown"
    assert "まだありません" in unknown["reason"]


def test_brief_without_decision() -> None:
    """
    意思決定の無い結果は, 何期先の行の正解と比べた正解率で決めることを
    確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES)).drop(columns=["action"])
    meta: dict[str, Any] = {
        "task": "classification", "column_output": True,
        "check_target": "umbrella", "ahead": BY_TIME,
        "summary": {"rows": 6, "predicted": 6, "skipped": 0,
                    "decisions": [{"decision": "0", "count": 6,
                                   "share": 1.0}]},
    }
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert tally["outcomes"] is None and tally["rows"] == 3
    brief = brief_of({**meta, "ahead_tally": tally, "check": check})
    assert brief is not None
    assert "3 期先の行の正解と比べた正解率" in brief["reason"]
