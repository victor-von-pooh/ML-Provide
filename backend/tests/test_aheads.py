from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ml_provide.aheads import (
    actual_states,
    ahead_tally,
    freq_name,
    with_actual,
)
from ml_provide.briefs import REFERENCE_POINT, aligned_brief, brief_of
from ml_provide.chains import answers_of
from ml_provide.latest import basis_text

# 日ごとの傘の表 (3 日先を答える. 11 月 5 日は抜けている)
DATES = ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04",
         "2026-11-06", "2026-11-07"]
UMBRELLA = ["0", "1", "0", "1", "1", "0"]

# 日付で 3 日先へずらす推論パッケージのずらし方
BY_TIME = {"horizon": 3, "part": None, "time": "date", "freq": "1D",
           "target": "umbrella", "others": []}

# 傘を持っていくかを振り分ける問題の言葉と決め方
TRIAGE: dict[str, Any] = {
    "task": "classification", "column_output": True,
    "check_target": "umbrella", "ahead": BY_TIME,
    "summary": {"rows": 6, "predicted": 6, "skipped": 0,
                "decisions": [{"decision": "0", "count": 6, "share": 1.0}]},
    "decision": {"decision": {"type": "triage", "positive": 1,
                              "miss_cost": 5, "false_alarm_cost": 1}},
    "problem_terms": {"verb": "傘を持っていく",
                      "negative": "傘を持っていかない", "unit": "日"},
}


def dated_frame(
    actions: list[str], dates: Optional[list[str]] = None,
    umbrella: Optional[list[str]] = None
) -> pd.DataFrame:
    """
    3 日先の答えの予測の表を作る関数

    Parameters
    ----------
    actions: list[str]
        行ごとの行動 (True か False)
    dates: Optional[list[str]] = None
        行ごとの日付 (省くと DATES)
    umbrella: Optional[list[str]] = None
        行ごとの正解 (省くと UMBRELLA)

    Returns
    ----------
    frame: pd.DataFrame
        date, umbrella, status, prediction, target_time, action の表
    """
    dates = dates or DATES
    frame = pd.DataFrame({
        "date": dates, "umbrella": umbrella or UMBRELLA,
        "status": ["ok"] * len(dates), "prediction": ["0"] * len(dates),
        "target_time": [
            str((pd.Timestamp(day) + pd.Timedelta(days=3)).date())
            for day in dates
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


def test_states_shuffled_rows() -> None:
    """
    行の順が日付の順でない表でも, 日付で合わせて同じ実際の値にすること
    を確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    order = [3, 0, 5, 1, 4, 2]
    shuffled = frame.iloc[order].reset_index(drop=True)
    found = actual_states(shuffled, "umbrella", BY_TIME)
    straight = actual_states(frame, "umbrella", BY_TIME)
    assert found is not None and straight is not None
    assert list(found[1]) == [straight[1].iloc[i] for i in order]
    assert [None if pd.isna(v) else v for v in found[0]] == [
        None if pd.isna(straight[0].iloc[i]) else straight[0].iloc[i]
        for i in order
    ]


def test_states_time_zones() -> None:
    """
    時刻帯の混ざった列と, 時刻帯の有無の違う列でも止まらずに合わせ,
    読めない時刻の列では答え合わせをしないことを確かめる関数

    Returns
    ----------
    None
    """
    # +09:00 と Z の混ざった日時 (同じ時刻) と, 時刻帯の無い答えの日時
    frame = dated_frame(["False"] * 4, dates=DATES[:4],
                        umbrella=UMBRELLA[:4])
    frame["date"] = ["2026-11-01T09:00:00+09:00", "2026-11-02T00:00:00Z",
                     "2026-11-03T09:00:00+09:00", "2026-11-04T00:00:00Z"]
    frame["target_time"] = ["2026-11-04", "2026-11-05", "2026-11-06",
                            "2026-11-07"]
    found = actual_states(frame, "umbrella", BY_TIME)
    assert found is not None
    assert list(found[1]) == ["known", "pending", "pending", "pending"]
    assert found[0].iloc[0] == "1"

    # 日時の型の列 (時刻帯あり) と文字の答えの日時
    typed = frame.assign(date=pd.to_datetime(
        ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    ).tz_localize("Asia/Tokyo").tz_convert("UTC").tz_localize(None)
        .tz_localize("UTC"))
    assert actual_states(typed, "umbrella", BY_TIME) is not None

    # 日時の型で時刻帯の無い列
    naive = frame.assign(date=pd.to_datetime(
        ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"]
    ))
    found = actual_states(naive, "umbrella", BY_TIME)
    assert found is not None and found[0].iloc[0] == "1"


def test_states_naive_answers() -> None:
    """
    入力の日付が時刻帯付きで答えの日付に時刻帯が無いとき, 答えの日付を
    入力の時刻帯の時刻とみなして合わせることを確かめる関数 (協定世界時と
    みなすと 9 時間ずれて, どの行も合わない)

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    frame["date"] = [f"{day}T00:00:00+09:00" for day in DATES]
    found = actual_states(frame, "umbrella", BY_TIME)
    assert found is not None
    assert list(found[1]) == ["known", "missing", "known", "known",
                              "pending", "pending"]
    assert list(found[0][[0, 2, 3]]) == ["1", "1", "0"]

    # 日時の型の列 (日本の時刻帯) と, 時刻帯の無い日時の型の答えの日付
    typed = frame.assign(
        date=pd.to_datetime(DATES).tz_localize("Asia/Tokyo"),
        target_time=pd.to_datetime(list(frame["target_time"])),
    )
    found = actual_states(typed, "umbrella", BY_TIME)
    assert found is not None
    assert list(found[1]) == ["known", "missing", "known", "known",
                              "pending", "pending"]

    # 夏時間のある時刻帯の日時の型の列では, その時刻帯で答えの日付を読む
    # (11/1 は夏時間の -04:00, 11/2 からは -05:00)
    summer = frame.assign(
        date=pd.to_datetime(DATES).tz_localize("America/New_York"),
    )
    found = actual_states(summer, "umbrella", BY_TIME)
    assert found is not None
    assert list(found[1]) == ["known", "missing", "known", "known",
                              "pending", "pending"]

    # 逆に, 入力の日付に時刻帯が無く, 答えの日付が時刻帯付き
    swapped = dated_frame(["False"] * len(DATES)).assign(target_time=[
        f"{(pd.Timestamp(day) + pd.Timedelta(days=3)).date()}T00:00:00+09:00"
        for day in DATES
    ])
    found = actual_states(swapped, "umbrella", BY_TIME)
    assert found is not None
    assert list(found[1])[:4] == ["known", "missing", "known", "known"]


def test_states_added_rows() -> None:
    """
    推論のときに足した先の行を, 答えの日を探す行にも最後の時刻にも入れない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 11/06 までの行と, 足した 11/07 の行 (11/04 の正解は空)
    dates = pd.date_range("2026-11-01", periods=7).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "date": dates,
        "umbrella": ["0", "1", "0", "", "1", "0", None],
        "target_time": (pd.to_datetime(dates) + pd.Timedelta(days=3))
        .strftime("%Y-%m-%d"),
    })

    # 11/04 の行の答え (11/07) は足した行の日だが, 実際の値はまだ無いので
    # 「まだ分からない」. 11/01 の行は, 答えの日 (11/04) の正解が空なので
    # 「実際の値が空」
    found = actual_states(frame, "umbrella", {**BY_TIME, "added": 1})
    assert found is not None
    assert found[1].tolist() == [
        "missing", "known", "known", "pending", "pending", "pending",
        "pending",
    ]
    # (足した行を数えないと, 11/04 の行は「実際の値が空」になってしまう)
    found = actual_states(frame, "umbrella", {**BY_TIME, "added": 0})
    assert found is not None
    assert found[1].value_counts().to_dict() == {
        "pending": 3, "missing": 2, "known": 2,
    }


def test_basis_text() -> None:
    """
    何日までの値から出したかの日付を, 正解をずらす間隔でなく lag の間隔で
    数えることを確かめる関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"date": ["2026-12-09", "2026-12-09 12:00"]})

    def text(ahead: dict[str, Any], row: int = 0) -> Optional[str]:
        """ahead だけを持つ結果で文を作る"""
        return basis_text({"ahead": {"time": "date", **ahead}}, frame, row)

    # 1 週間先を当てても, 前の日の値で答えるなら 1 日前まで
    assert text({"lag": 1, "lag_freq": "1D", "freq": "1W"}) == (
        "2026-12-08 までの値から出した答え。"
    )
    assert text({"lag": 2, "lag_freq": "1h", "freq": "1D"}, 1) == (
        "2026-12-09 10:00:00 までの値から出した答え。"
    )
    # その行の自分の値を読むなら, 行の日まで
    assert text({"lag": 0, "lag_freq": None}) == (
        "2026-12-09 までの値から出した答え。"
    )
    # 数えられない結果と, 前に保存した結果には書かない
    assert text({"lag": None, "lag_freq": None}) is None
    assert text({}) is None


def test_states_cannot_align() -> None:
    """
    同じ日付の行が 2 つ以上ある表, 正解の列が無い表, 時刻の列で合わせ
    ないずらし方では合わせないことを確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    twice = frame.assign(date=["2026-11-01"] * len(DATES))
    assert actual_states(twice, "umbrella", BY_TIME) is None
    assert actual_states(frame, "rain", BY_TIME) is None
    assert actual_states(frame, "umbrella", {**BY_TIME, "time": None}) is None
    kept, rule = with_actual(twice, "umbrella", BY_TIME)
    assert rule is None and "actual" not in kept.columns


def test_tally_and_brief() -> None:
    """
    振り分けの行動を当たり, 見逃し, 空振り, 見送りに分けて損を数え, 比べ
    た数が少なければ, 差がはっきりしないとすることを確かめる関数

    Returns
    ----------
    None
    """
    # 11/1 (実際 1 で持っていく: 当たり), 11/3 (実際 1 で持たない: 見逃し),
    # 11/4 (実際 0 で持っていく: 空振り)
    frame = dated_frame(["True", "True", "False", "True", "False", "True"])
    found = ahead_tally(frame, TRIAGE)
    assert found is not None
    tally, check = found
    assert tally == {
        "rows": 3, "pending": 2, "missing": 1,
        "outcomes": {"hit": 1, "miss": 1, "false_alarm": 1, "pass": 0},
        "loss": {"actual": 6.0, "always": 1.0, "never": 10.0},
    }
    assert check is not None and check["rows"] == 3

    # 3 日では偶然の範囲の差なので, 差があるとは言えない (日数の下限は
    # 置かず, 損の差の検定で決める)
    brief = brief_of({**TRIAGE, "ahead_tally": tally, "check": check})
    assert brief is not None
    assert (brief["verdict"], brief["check_level"]) == ("unknown", "unclear")
    # (続く, 最も手強い相手と比べたことの文は ML-Quest の判定の文のまま)
    assert brief["reason"].startswith(
        "問題の設定で決めた損得で数えると、答え合わせできた "
        "3 日の損は 6 でした。いつも傘を持っていく場合の損は 1 で、差がある"
        "とは言えません。"
    )
    assert brief["next"].startswith("差がはっきりしないので")
    assert brief["points"][2] == (
        "答え合わせできた 3 日のうち、当たり 1 日、見逃し 1 日、空振り 1 日です。"
    )
    # 結論どおりの損が相手より大きいことは, 根拠の先頭に出すために残す
    assert brief["behind"] == (
        "答え合わせできた 3 日では、結論どおりの損がいつも傘を持っていく場合"
        "より大きいですが、日数が少なく差があるとは言えません。"
    )
    assert any("まだ分からない 2 日" in point for point in brief["points"])
    assert any(
        "答えの日の行が表に無いか、実際の値が空の 1 日" in point
        for point in brief["points"]
    )

    # 答えの日付が全て先なら, 判定できない
    late = {**tally, "rows": 0, "pending": 6, "missing": 0, "outcomes": None,
            "loss": None}
    unknown = brief_of({**TRIAGE, "ahead_tally": late, "check": None})
    assert unknown is not None and unknown["verdict"] == "unknown"
    assert "まだありません" in unknown["reason"]


def test_brief_by_loss() -> None:
    """
    損の差を学習・評価の判定と同じ検定で見て, 明らかに小さければ当てに
    なり, 明らかに大きければ当てにならず, 他は差がはっきりしないとすることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 見逃し 1 日の損 5, 空振り 1 日の損 1
    outcomes = {"hit": 8, "miss": 1, "false_alarm": 2, "pass": 29}
    tally = {"rows": 40, "pending": 3, "missing": 0, "outcomes": outcomes,
             "loss": {"actual": 7.0, "always": 31.0, "never": 45.0}}
    brief = brief_of({**TRIAGE, "ahead_tally": tally, "check": None})
    assert brief is not None and brief["verdict"] == "reliable"
    assert brief["check_level"] == "good"
    assert brief["reason"].startswith(
        "当てになる。問題の設定で決めた損得で数えると、答え合わせできた "
        "40 日の損は 7 でした。"
    )
    assert brief["points"][3] == (
        "見逃しと空振りの損は 7 です。常に傘を持っていく場合は 31、"
        "常に傘を持っていかない場合は 45 です。"
    )
    assert "behind" not in brief

    # 損が基準より明らかに大きければ当てにならない
    worse = {**tally, "outcomes": {"hit": 0, "miss": 9, "false_alarm": 20,
                                   "pass": 11},
             "loss": {"actual": 65.0, "always": 31.0, "never": 45.0}}
    brief = brief_of({**TRIAGE, "ahead_tally": worse, "check": None})
    assert brief is not None and brief["verdict"] == "unreliable"
    assert brief["check_level"] == "bad"

    # 損が小さくても偶然の範囲の差なら, 差がはっきりしない
    near = {**tally, "outcomes": {"hit": 4, "miss": 3, "false_alarm": 2,
                                  "pass": 31},
            "loss": {"actual": 17.0, "always": 33.0, "never": 35.0}}
    brief = brief_of({**TRIAGE, "ahead_tally": near, "check": None})
    assert brief is not None and brief["verdict"] == "unknown"
    assert brief["check_level"] == "unclear"
    assert "behind" not in brief

    # 雨の日が無い期間を全て当てた (損 0) は, いつも持っていかない場合と
    # 差が無いので差がはっきりしない
    dry = {**tally, "outcomes": {"hit": 0, "miss": 0, "false_alarm": 0,
                                 "pass": 40},
           "loss": {"actual": 0.0, "always": 40.0, "never": 0.0}}
    brief = brief_of({**TRIAGE, "ahead_tally": dry, "check": None})
    assert brief is not None and brief["verdict"] == "unknown"


def test_brief_by_action_accuracy() -> None:
    """
    損が行ごとに違う振り分けでは, accuracy を予測のクラスでなく行動で
    数え, 当たり, 見逃し, 空振りの数と同じものを数えることを確かめる
    関数

    Returns
    ----------
    None
    """
    # 予測のクラスは全て 0 だが, 行動は 11/1 と 11/3 で持っていく
    # (答えの日は 11/4 と 11/6 で, どちらも傘が要るので当たり. 11/4 の
    # 行の答えの日 11/7 は傘が要らず, 持っていかないので見送り)
    frame = dated_frame(["True", "False", "True", "False", "False",
                         "False"])
    meta = {**TRIAGE, "decision": {"decision": {
        "type": "triage", "positive": 1, "miss_cost": "miss",
        "false_alarm_cost": "alarm",
    }}}
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert tally["loss"] is None
    assert tally["outcomes"] == {
        "hit": 2, "miss": 0, "false_alarm": 0, "pass": 1
    }
    # 予測のクラスで数えると 1/3 だが, 行動で数えると 3 日とも当たり
    action_check = {
        "metric": "accuracy", "value": 1.0, "baseline": 2 / 3,
        "baseline_label": None, "acting": True, "rows": 3,
    }
    assert check == action_check

    # 損が数の振り分けでも, check は行動で数える
    found = ahead_tally(frame, TRIAGE)
    assert found is not None
    assert found[0]["loss"] == {"actual": 0.0, "always": 1.0, "never": 10.0}
    assert found[1] == action_check

    # 理由は当たりの数から出した accuracy と, 行動の言葉の基準を書く
    outcomes = {"hit": 5, "miss": 3, "false_alarm": 2, "pass": 30}
    tally = {"rows": 40, "pending": 0, "missing": 0, "outcomes": outcomes,
             "loss": None}
    brief = brief_of({
        **meta, "ahead_tally": tally,
        "check": {"metric": "accuracy", "value": 35 / 40,
                  "baseline": 32 / 40, "baseline_label": None,
                  "acting": False, "rows": 40},
    })
    # (35 / 40 と 32 / 40 は偶然の範囲の差なので, 差がはっきりしない)
    assert brief is not None and brief["verdict"] == "unknown"
    assert brief["points"][:3] == [
        "答え合わせできた 40 日のうち、当たり 35 日、見逃し 3 日、"
        "空振り 2 日です。",
        "行動で数えた accuracy は、当たりの 35 日を答え合わせできた 40 日"
        "で割った 87.5% です。",
        "常に傘を持っていかない場合 (80%) よりよく当たります。",
    ]
    assert brief["reason"].startswith(
        "見逃しと空振りの損が行ごとに違うので、損でなく "
        "accuracy で判定しました。行動で数えた accuracy は、"
    )
    assert brief["reason"].endswith(
        "偶然の範囲の差で、差があるとは言えません。"
    )

    # 元の実験が緑なら結論は緑で, 答え合わせの大小の文と黄の結びは理由の
    # 箇条に出さず, 数は参考として残す (緑の結論と黄の文を並べないため)
    found = aligned_brief(brief, {
        "level": "good", "title": "比べる相手を上回りました",
        "text": "テスト用の数の文。", "split": "test", "rows": 548,
        "measure": "metric",
    }, {**meta, "ahead_tally": tally, "check": {"metric": "accuracy"}})
    assert found is not None and found["level"] == "good"
    assert "偶然の範囲の差で、差があるとは言えません。" not in found["points"]
    assert found["points"][1:5] == [
        *brief["points"][:2],
        "常に傘を持っていかない場合の accuracy は 80% です。",
        REFERENCE_POINT,
    ]
    assert not any("よく当たります" in point for point in found["points"])


def test_table_matches_tally(tmp_path: Path) -> None:
    """
    正解が 0.0 と 1.0 の列でも, 日付ごとの表の答え合わせが, 上のカードの
    数と同じになることを確認する関数

    数で読んだ表から数えた答え合わせと, 文字で読み直した日付ごとの表を
    比べる. どちらも正解の 1.0 を陽性のクラスと読むかを見る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 答えの日 (入力の日の 3 日後) ごとに, 11/4 (実際 1 で持っていく:
    # 当たり), 11/5 (表に無い), 11/6 (実際 1 で持たない: 見逃し), 11/7
    # (実際 0 で持っていく: 空振り), 11/9 と 11/10 (まだ分からない)
    frame = dated_frame(
        ["True", "True", "False", "True", "False", "True"],
        umbrella=["0.0", "1.0", "0.0", "1.0", "1.0", "0.0"],
    )
    frame["umbrella"] = frame["umbrella"].astype(float)
    frame["action"] = frame["action"] == "True"
    frame["decision"] = "0"
    frame["reason"] = ""
    found = ahead_tally(frame, TRIAGE)
    assert found is not None
    outcomes = found[0]["outcomes"]
    assert outcomes == {"hit": 1, "miss": 1, "false_alarm": 1, "pass": 0}

    # 結果のディレクトリに書き, 日付ごとの表を作り直す
    frame.to_csv(tmp_path / "predictions.csv", index=False)
    meta = {**TRIAGE, "chain": {"parts": [{"index": 0, "horizon": None},
                                          {"index": 1, "horizon": None}]}}
    answers = answers_of(tmp_path, meta)

    # 表の日付は答えの日で, 実際の値と答え合わせの結果もその日の正解から
    # 決まる
    assert [answer["time"] for answer in answers] == list(
        frame["target_time"]
    )
    assert [answer["outcome"] for answer in answers] == [
        "hit", "missing", "miss", "false_alarm", "pending", "pending",
    ]
    assert {
        name: sum(answer["outcome"] == name for answer in answers)
        for name in outcomes
    } == outcomes


def test_tally_counts_learned_and_missing() -> None:
    """
    学習に使った件の行は, まだ分からない行と実際の値が無い行にも数えな
    いことを確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES))
    # 11/2 (実際の値が無い) と 11/6 (まだ分からない) は学習に使った件
    frame["learned"] = ["", "train", "", "", "train", ""]
    found = ahead_tally(frame, TRIAGE)
    assert found is not None
    tally, _ = found
    assert (tally["rows"], tally["pending"], tally["missing"]) == (3, 1, 0)


def test_brief_without_decision() -> None:
    """
    意思決定の無い結果は, 列の名前と何日後かを書いて, 実際の値と比べた
    accuracy で決めることを確かめる関数

    Returns
    ----------
    None
    """
    frame = dated_frame(["False"] * len(DATES)).drop(columns=["action"])
    meta: dict[str, Any] = {
        key: value for key, value in TRIAGE.items()
        if key not in ("decision", "problem_terms")
    }
    meta["ahead"] = {**BY_TIME, "others": ["rain"]}
    found = ahead_tally(frame, meta)
    assert found is not None
    tally, check = found
    assert tally["outcomes"] is None and tally["rows"] == 3
    brief = brief_of({**meta, "ahead_tally": tally, "check": check})
    assert brief is not None
    assert brief["points"][0] == (
        "umbrella を 3 日後の実際の値と比べた 3 件のうち、1 件が当たりました "
        "(33.3%)。"
    )
    assert "rain は実際の値と比べていません。" in brief["points"]


def test_freq_name() -> None:
    """
    ずらす間隔を 1 日, 1 時間, 1 週間の名前にそろえ, 他は元の文字のまま
    にすることを確かめる関数

    Returns
    ----------
    None
    """
    assert [freq_name(freq) for freq in ("86400s", "1D", None, "60min",
                                         "7D", "3D")] == [
        "1D", "1D", "1D", "1H", "1W", "3D"
    ]


def test_brief_boundaries() -> None:
    """
    答え合わせの日数に下限を置かず, 損の差と accuracy を検定で判定し,
    基準と同じ値は差が無いので差がはっきりしないとすることを確かめる関数

    Returns
    ----------
    None
    """
    def verdict(tally: dict[str, Any], check: Any = None,
                meta: Optional[dict[str, Any]] = None) -> str:
        """要約の判定"""
        brief = brief_of({**(meta or TRIAGE), "ahead_tally": tally,
                          "check": check})
        assert brief is not None
        return str(brief["verdict"])

    def triage(rows: int, need: int, actual: float) -> dict[str, Any]:
        """損で決める答え合わせの数 (見逃しは 1 日. 見逃しの損は 5)"""
        outcomes = {"hit": max(need - 1, 0), "miss": min(need, 1),
                    "false_alarm": 0, "pass": rows - need}
        return {"rows": rows, "pending": 0, "missing": 0,
                "outcomes": outcomes,
                "loss": {"actual": actual, "always": float(rows - need),
                         "never": 5.0 * need}}

    # 日数が 30 日より少なくても, 損の差がはっきりすれば当てになる
    short = {"rows": 20, "pending": 0, "missing": 0,
             "outcomes": {"hit": 8, "miss": 0, "false_alarm": 0, "pass": 12},
             "loss": {"actual": 0.0, "always": 12.0, "never": 40.0}}
    assert verdict(short) == "reliable"
    # 損が基準と同じなら, 0 でも 0 でなくても差がはっきりしない
    rainy = {"rows": 30, "pending": 0, "missing": 0,
             "outcomes": {"hit": 30, "miss": 0, "false_alarm": 0, "pass": 0},
             "loss": {"actual": 0.0, "always": 0.0, "never": 150.0}}
    assert verdict(rainy) == "unknown"
    assert verdict(triage(30, 1, 5.0)) == "unknown"

    # 意思決定の無い分類: 基準と同じ accuracy なら, 全て当たっても確認でき
    # ない. 基準より明らかに上なら当てになり, 明らかに下なら当てにならない
    plain: dict[str, Any] = {
        key: value for key, value in TRIAGE.items()
        if key not in ("decision", "problem_terms")
    }
    counts = {"rows": 30, "pending": 0, "missing": 0, "outcomes": None,
              "loss": None}
    full = {"metric": "accuracy", "value": 1.0, "baseline": 1.0,
            "baseline_label": "0", "rows": 30}
    assert verdict(counts, full, plain) == "unknown"
    brief = brief_of({**plain, "ahead_tally": counts, "check": full})
    assert brief is not None
    assert "と同じく全て当たったので、差がありません。" in brief["reason"]
    assert verdict(counts, {**full, "baseline": 0.5}, plain) == "reliable"
    half = {**full, "value": 0.5, "baseline": 0.5}
    assert verdict(counts, half, plain) == "unknown"
    assert verdict(counts, {**half, "value": 0.1}, plain) == "unreliable"
    assert verdict(counts, {**half, "value": 0.4}, plain) == "unknown"

    # 量: ずれが基準と同じなら, 0 でも差がはっきりしない
    amount = {**plain, "task": "regression"}
    zero = {"metric": "mae", "value": 0.0, "baseline": 0.0,
            "baseline_label": None, "rows": 30, "diff_mean": 0.0,
            "diff_sd": 0.0}
    assert verdict(counts, zero, amount) == "unknown"
    brief = brief_of({**amount, "ahead_tally": counts, "check": zero})
    assert brief is not None
    assert "と同じくずれが無いので、差がありません。" in brief["reason"]
    better = {**zero, "value": 1.0, "baseline": 2.0, "diff_mean": -1.0,
              "diff_sd": 1.0}
    assert verdict(counts, better, amount) == "reliable"


# 元の実験の損の差の判定 (テスト用の 548 日. 傘の課題の 2 段目の形)
GOOD_DECISION: dict[str, Any] = {
    "level": "good", "title": "比べる相手を上回りました",
    "text": "問題の設定で決めた損得で数えると、テスト用の 548 日の損は 174 "
            "でした。",
    "chance": None, "reason": None, "split": "test", "rows": 548,
    "p_value": 0.001, "columns": [], "measure": "decision",
    "metric_verdict": None,
}


def test_conclusion_order() -> None:
    """
    結論の判定は元の実験の判定の色で決め, 答え合わせは赤のときだけ下げ,
    黄で負けたことは根拠の先頭に出すことを確かめる関数

    Returns
    ----------
    None
    """
    # 答え合わせできた 3 日で負けたが黄: 結論はテスト用の分割の緑
    tally = {
        "rows": 3, "pending": 0, "missing": 0,
        "outcomes": {"hit": 1, "miss": 1, "false_alarm": 1, "pass": 0},
        "loss": {"actual": 6.0, "always": 1.0, "never": 10.0},
    }
    meta = {**TRIAGE, "ahead_tally": tally, "check": None}
    found = aligned_brief(brief_of(meta), GOOD_DECISION, meta)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("reliable", "good")
    assert found["reason"] == (
        "当てになる。学習の評価で比べる相手を上回りました。"
        + GOOD_DECISION["text"]
    )
    assert found["points"][0] == (
        "答え合わせできた 3 日では、結論どおりの損がいつも傘を持っていく場合"
        "より大きいですが、日数が少なく差があるとは言えません。判定は"
        "テスト用の 548 日で出しています。"
    )
    # (判定に使った数は先頭の文が言うので, 参考であることの文は重ねない)
    assert REFERENCE_POINT not in found["points"]
    assert found["measures"][0]["role"] == "basis"
    assert found["basis"] == "experiment"
    assert "behind" not in found

    # 元の実験が赤なら, 答え合わせで負けた文は先頭に足さない (赤の結論は
    # 負けたことを既に言っている)
    meta = {**TRIAGE, "ahead_tally": tally, "check": None}
    bad = {**GOOD_DECISION, "level": "bad",
           "title": "比べる相手を明らかに下回りました"}
    found = aligned_brief(brief_of(meta), bad, meta)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("unreliable", "bad")
    assert not found["points"][0].startswith("答え合わせできた 3 日では")
    assert "behind" not in found

    # 答え合わせで明らかに負ければ, 結論を下げる
    worse = {
        "rows": 40, "pending": 0, "missing": 0,
        "outcomes": {"hit": 0, "miss": 9, "false_alarm": 20, "pass": 11},
        "loss": {"actual": 65.0, "always": 31.0, "never": 45.0},
    }
    meta = {**TRIAGE, "ahead_tally": worse, "check": None}
    found = aligned_brief(brief_of(meta), GOOD_DECISION, meta)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("unreliable", "bad")
    assert found["reason"].startswith("当てにならない。問題の設定で決めた")
    assert "basis" not in found

    # 元の実験が黄なら, 答え合わせが緑でも差がはっきりしない
    good = {
        "rows": 40, "pending": 0, "missing": 0,
        "outcomes": {"hit": 8, "miss": 1, "false_alarm": 2, "pass": 29},
        "loss": {"actual": 7.0, "always": 31.0, "never": 45.0},
    }
    meta = {**TRIAGE, "ahead_tally": good, "check": None}
    unclear = {**GOOD_DECISION, "level": "unclear",
               "title": "比べる相手と差があるとは言えません"}
    found = aligned_brief(brief_of(meta), unclear, meta)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("unknown", "unclear")
    assert found["reason"].startswith(
        "差がはっきりしない。学習の評価で比べる相手と差があるとは言えません。"
    )

    # 元の実験の判定が無ければ, 答え合わせの判定のまま
    gray = {**GOOD_DECISION, "level": "unknown", "text": None}
    found = aligned_brief(brief_of(meta), gray, meta)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("reliable", "good")

    # 段をつないだ結果は, この段の判定でなく答え合わせで決める
    chained = {**meta, "ahead_tally": tally, "chain": {"parts": []}}
    found = aligned_brief(brief_of(chained), GOOD_DECISION, chained)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("unknown", "unclear")


def test_conclusion_changed_terms() -> None:
    """
    決め直して残した損得が学習のときと違えば, 損の差の判定を使わずに灰に
    することを確かめる関数 (件数の上限だけの違いは使う)

    Returns
    ----------
    None
    """
    tally = {
        "rows": 40, "pending": 0, "missing": 0,
        "outcomes": {"hit": 8, "miss": 1, "false_alarm": 2, "pass": 29},
        "loss": {"actual": 7.0, "always": 31.0, "never": 45.0},
    }
    trained = {"type": "triage", "positive": 1, "miss_cost": 5,
               "false_alarm_cost": 1}
    meta = {**TRIAGE, "ahead_tally": tally, "check": None,
            "trained_decision": trained}
    found = aligned_brief(brief_of(meta), GOOD_DECISION, meta)
    assert found is not None and found["verdict"] == "reliable"

    changed = {**meta, "decision": {"decision": {**trained, "miss_cost": 3}}}
    found = aligned_brief(brief_of(changed), GOOD_DECISION, changed)
    assert found is not None
    assert (found["verdict"], found["level"]) == ("unknown", "unknown")
    assert found["reason"] == (
        "決め直した損得では、まだ判定していません。問題の設定に"
        "反映して学習し直すと判定が出ます。"
    )

    # 件数の上限は境目に入らないので, 違っても判定を使う
    limited = {**meta, "decision": {"decision": {**trained, "capacity": 3}}}
    found = aligned_brief(brief_of(limited), GOOD_DECISION, limited)
    assert found is not None and found["verdict"] == "reliable"
    # 指標で判定した実験は, 損得を変えても判定が変わらないので使う
    metric = {**GOOD_DECISION, "measure": "metric"}
    found = aligned_brief(brief_of(changed), metric, changed)
    assert found is not None and found["verdict"] == "reliable"


def test_loss_tally_as_reference() -> None:
    """
    答え合わせを損で数えた結果で, 元の実験の判定を結論にしたとき, 答え
    合わせの損の差の判定の文と偶然の見込みを出さず, 損の数を参考として
    出すことを確かめる関数 (ML-Studio の R33 の「参考の数」)

    Returns
    ----------
    None
    """
    outcomes = {"hit": 4, "miss": 3, "false_alarm": 2, "pass": 31}
    losses = (
        "見逃しと空振りの損は 17 です。常に傘を持っていく場合は 33、"
        "常に傘を持っていかない場合は 35 です。"
    )
    # 損は小さいが偶然の範囲 (黄) の答え合わせと, 緑の学習の評価
    near = {"rows": 40, "pending": 0, "missing": 0, "outcomes": outcomes,
            "loss": {"actual": 17.0, "always": 33.0, "never": 35.0}}
    meta = {**TRIAGE, "ahead_tally": near, "check": None}
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == "unclear"
    found = aligned_brief(brief, GOOD_DECISION, meta)
    assert found is not None and found["level"] == "good"
    joined = "".join(found["points"])
    assert "差があるとは言えません" not in joined
    assert "偶然" not in joined
    assert losses in found["points"]
    assert found["points"].index(REFERENCE_POINT) == (
        found["points"].index(losses) + 1
    )

    # 損が明らかに小さい (緑) 答え合わせと, 黄の学習の評価
    tally = {**near, "outcomes": {"hit": 8, "miss": 1, "false_alarm": 2,
                                  "pass": 29},
             "loss": {"actual": 7.0, "always": 31.0, "never": 45.0}}
    meta = {**TRIAGE, "ahead_tally": tally, "check": None}
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == "good"
    unclear = {**GOOD_DECISION, "level": "unclear",
               "title": "比べる相手と差があるとは言えません"}
    found = aligned_brief(brief, unclear, meta)
    assert found is not None and found["level"] == "unclear"
    joined = "".join(found["points"][1:])
    assert "損が小さくなります" not in joined
    assert "偶然" not in joined
    assert REFERENCE_POINT in found["points"]


def test_ahead_accuracy_not_same_measure() -> None:
    """
    答え合わせの accuracy が学習の評価と件数も値も同じでも, 同じ数と
    見なさず, 答え合わせの文を残すことを確かめる関数

    答え合わせは答えの日の実際の値で数えるので, 学習の評価と同じ行には
    ならない. 同じ数と見なすと, 先頭の答え合わせの 2 つの文が外れ, 相手の
    値だけが残るため

    Returns
    ----------
    None
    """
    outcomes = {"hit": 5, "miss": 3, "false_alarm": 2, "pass": 30}
    tally = {"rows": 40, "pending": 0, "missing": 0, "outcomes": outcomes,
             "loss": None}
    check = {"metric": "accuracy", "value": 35 / 40, "baseline": 32 / 40,
             "baseline_label": None, "acting": False, "rows": 40}
    meta = {**TRIAGE, "ahead_tally": tally, "check": check}
    verdict = {
        "level": "good", "title": "比べる相手を上回りました",
        "split": "test", "rows": 40, "measure": "metric",
        "text": "テスト用の 40 行で、accuracy は 87.5% (35/40) でした。"
                "同じ 40 行で、常に「no」を返すモデル (80.0%) を上回りました。",
    }
    brief = brief_of(meta)
    assert brief is not None
    found = aligned_brief(brief, verdict, meta)
    assert found is not None
    assert found["points"][1:] == [
        *brief["points"][:2],
        "常に傘を持っていかない場合の accuracy は 80% です。",
        REFERENCE_POINT,
    ]
