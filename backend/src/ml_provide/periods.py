"""
期間で測った結果どうしを, どちらのモデルも学習に使っていない期間にそろえる

「時間とともに進むデータ」の評価では, 推論パッケージごとに, 学習に使っていない
いちばん新しい期間を選んで測る (ml_inference.recent_period). いつまでのデータで
学習したかが違えば期間の長さも違うので, 比べるときに, どちらも学習に使っていない
期間の件だけにする.

1 週間などのまとまりは, 両方で測れる最後の時刻から区切り直す. 休業日の行を前処理で
除くかどうかが違うと, 測れる最後の時刻も違うことがあるため. 区切り直すと, 結果
ごとの期間には 1 つ分に足りずに入らなかった日も使えることがあるので, 結果にはその
日の件も残してある (recut)
"""

import re
from collections.abc import Sequence
from typing import Any, Optional

import ml_quest
import pandas as pd
from ml_inference.recent import FORM_KEYS, OTHER_FORM, PERIOD_GROUP
from ml_quest.conclusion import FEW_COUNTED, FEW_COUNTED_GROUPS
from ml_quest.measurement import FEW_GROUPS, FEW_ITEMS

# 期間で測る評価の測り方
PERIOD_METHOD = "moving"

# 1 週間の日数
WEEK_DAYS = 7

# 期間を切りそろえるための記録の名前 (ml_inference.measure_bundle の recut)
RECUT = "recut"

# 期間で測れない理由と, 比べられない理由 (画面の文)
WHOLE_PERIOD = (
    "「時間とともに進むデータ」で測る評価では、学習に使っていない期間をデータ"
    "から選んで測ります。行を外さずに、学習に使った行も入ったデータを渡して"
    "ください。"
)
NO_SHARED = (
    "どちらのモデルも学習に使っていない期間が、比べるのに要る {days}分に足りま"
    "せん。新しい日付のデータが増えてから測り直してください。"
)

# 比べる相手の値を, どの期から取ったかを知らせる文. 学習の段階は, まだ分からない
# 値も使うか, 予測を出す期の値で代えるので, 今のやり方の数が合わないことがある
PAST_KNOWN = (
    "{way}には、予測を出す時点でまだ分からない値があります。分かっている値に"
    "なるまで {periods} 期ずつさかのぼり、当てる期から数えて{backs}の値と比べ"
    "ました。"
)
PAST_LATEST = (
    "{way}は、予測を出す時点で分かっている一番新しい値 (予測を出す期から数えて "
    "{lag} 期前) と比べました。"
)
PAST_MEAN = (
    "今のやり方の「直前の {periods} 期の平均」は、予測を出す時点で分かっている "
    "{lag} 期前までの {periods} 期の平均と比べました。"
)
UNLIKE_LEARNED = "使った値が違うので、学習の画面の数とは合わないことがあります。"
SEASON_FOUND = (
    "学習に使った時期の値に {periods} 期ごとの繰り返しがあるので、前の周期の"
    "同じ所の値と比べました。"
)
SEASON_NONE = (
    "学習に使った時期の値にはっきりした繰り返しが無いので、直前の値と比べまし"
    "た。"
)

# 列で書いた今のやり方に添える文 (学習・評価の段階が評価の表に添える文と同じ)
AHEAD_COLUMN = (
    "今のやり方には、{span} 期先の行の「{column}」の値を使いました。予測の時点"
    "より後に決めた値なら、今のやり方のほうが新しい情報を使っているので、今の"
    "やり方に有利な比べです。"
)

# 予測する先が 1 日に満たないときに, 答えの限界と差に添える文
NARROW = (
    "予測する先が 1 日より短いので、1 日ごとのまとまりで数えました。外れ方が何日"
    "も続くと、信頼区間は実際より狭めに出ます。"
)

# 件の数やまとまりの数で書いた ML-Quest の文と, 期間の長さで言い直した文. 件は
# 自分では増やせず, 日が進んでデータが増えるのを待つことになるため. 系列が 1 つの
# 週ごとの記録などでは, まとまりに 1 件ずつしか入らず, 件の数の文になる
MORE_ITEMS = "測る件数を増やすと、はっきりします。"
MORE_DAYS = "新しい日付のデータが増えてから測り直すと、はっきりします。"
FEW_BLOCKS = [re.compile(
    re.escape(text.format(
        place="", count="COUNT", needed="NEEDED", unit="UNIT"
    )).replace("COUNT", r"(?P<count>\d+)").replace(
        "NEEDED", r"(?P<needed>\d+)"
    ).replace("UNIT", r"\S+?")
) for text in (FEW_COUNTED_GROUPS, FEW_COUNTED)]
SHORT_PERIOD = (
    "測った期間が {count}分と短いので、90% 信頼区間は目安です。言い切るには "
    "{needed}分以上必要です。"
)
ONE_BLOCK = "測った期間が {count}分だけなので、信頼区間を出せません。"


def period_record(period: dict[str, Any]) -> dict[str, Any]:
    """
    1 つの推論パッケージのために選んだ期間を, 測った結果に残す形にする関数

    Parameters
    ----------
    period: dict[str, Any]
        ml_inference.recent_period の値 (推論パッケージは 1 つ)

    Returns
    ----------
    record: dict[str, Any]
        start, end, blocks, days, narrow, series, horizon, mode, freq,
        targets と, この推論パッケージが学習に使った最後の正解の時刻
        (learned_until)
    """
    record = {
        **{key: value for key, value in period.items()
           if key != "data_version"},
        "learned_until": period["learned_until"][0],
    }

    return record


def period_of(content: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    測った結果の期間を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        ml_quest.measured の値

    Returns
    ----------
    period: Optional[dict[str, Any]]
        period_record の値 (期間で測った結果でなければ None)
    """
    period: Optional[dict[str, Any]] = content["subject"].get("period")

    return period


def lacks_recut(content: dict[str, Any]) -> bool:
    """
    期間で測った結果なのに, 切りそろえるための記録が無いかを返す関数

    Parameters
    ----------
    content: dict[str, Any]
        残してある測った結果

    Returns
    ----------
    lacks: bool
        記録を残していなかった頃の結果か
    """
    subject = content.get("subject")
    moving = isinstance(subject, dict) and subject.get("period") is not None
    lacks = moving and RECUT not in content

    return lacks


def shared_window(
    one: dict[str, Any], other: dict[str, Any]
) -> tuple[pd.Timestamp, int]:
    """
    どちらのモデルも学習に使っていない期間を, まとまりの長さで区切る関数

    2 つの推論パッケージを一緒に渡した ml_inference.recent_period と同じ期間に
    なる

    Parameters
    ----------
    one: dict[str, Any]
        period_record の値
    other: dict[str, Any]
        まとまりの日数が同じ, もう 1 つの period_record の値

    Returns
    ----------
    window: tuple[pd.Timestamp, int]
        期間の最後の時刻と, まとまりの数 (1 つに足りなければ 0)
    """
    end = min(pd.Timestamp(period["end"]) for period in (one, other))
    spare = end - max(pd.Timestamp(period["learned_until"])
                      for period in (one, other))
    blocks = max(int(spare // pd.Timedelta(days=one["days"])), 0)

    return end, blocks


def period_mismatch(
    first: dict[str, Any], second: dict[str, Any]
) -> Optional[str]:
    """
    期間で測った 2 つの結果を比べられない理由を返す関数

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果

    Returns
    ----------
    reason: Optional[str]
        理由の文. 比べられるか, 期間で測った結果でなければ None
    """
    one, other = period_of(first), period_of(second)
    if one is None or other is None:
        return None
    reason = None
    if any(one[key] != other[key] for key in (*FORM_KEYS, "days")):
        reason = OTHER_FORM
    elif not shared_window(one, other)[1]:
        reason = NO_SHARED.format(days=span_text(one["days"]))

    return reason


def is_same_period(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """
    2 つの結果の期間が, 同じ時刻から同じまとまりに区切ったものかを返す関数

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果

    Returns
    ----------
    same: bool
        どちらも期間で測った結果でなければ真
    """
    one, other = (None if period is None else (
        pd.Timestamp(period["end"]), period["blocks"], period["days"]
    ) for period in (period_of(first), period_of(second)))

    return one == other


def cut(
    content: dict[str, Any], end: pd.Timestamp, blocks: int
) -> dict[str, Any]:
    """
    測った結果を, 選んだ期間の件だけにして, まとまりを区切り直す関数

    Parameters
    ----------
    content: dict[str, Any]
        期間で測った結果 (残してある値のまま. 一度短くした結果には, 切りそろえる
        ための記録が無い)
    end: pd.Timestamp
        期間の最後の時刻
    blocks: int
        まとまりの数. モデルが学習に使った時期にかからない数にする

    Returns
    ----------
    made: dict[str, Any]
        期間の件と, 数えなかった件の数と, 系列の数を数え直した
        ml_quest.measured の値. 元と同じ期間なら, 渡されたまま
    """
    period = content["subject"]["period"]
    if (pd.Timestamp(period["end"]), period["blocks"]) == (end, blocks):
        return content
    recut, length = content[RECUT], pd.Timedelta(days=period["days"])

    def block_of(at: str) -> Optional[str]:
        order = (end - pd.Timestamp(at)) // length
        inside = 0 <= order < blocks

        return (end - length * order).isoformat() if inside else None

    items = [
        {**item, "groups": {PERIOD_GROUP: name}}
        for item in [*content["items"], *recut["items"]]
        if (name := block_of(item["at"])) is not None
    ]
    times = [one for one in recut["times"] if block_of(one["at"]) is not None]
    known = [one for one in times if one["series"]]
    series = {number for one in known for number in one["series"]}
    made: dict[str, Any] = ml_quest.measured(
        content["evaluation"], {**content["subject"], "period": {
            **period, "end": end.isoformat(), "blocks": blocks,
            "start": min((one["at"] for one in known), key=pd.Timestamp,
                         default=period["start"]),
            "series": {**period["series"], "count": len(series)},
        }}, items, content["unit"], content["measured_at"],
        content["data_version"],
        {reason: sum(one[reason] for one in times)
         for reason in ("failed", "unlabeled")}, content["learned_checked"]
    )

    return made


def cut_like(
    content: dict[str, Any], other: dict[str, Any]
) -> dict[str, Any]:
    """
    測った結果を, もう 1 つの結果と同じ期間の件だけにする関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果
    other: dict[str, Any]
        期間を先にそろえた, もう 1 つの結果. 期間は content の学習に使った時期
        にかからない

    Returns
    ----------
    made: dict[str, Any]
        cut の値 (期間で測った結果でなければ, 渡されたまま)
    """
    period = period_of(other)
    if period is None or period_of(content) is None:
        return content
    made = cut(content, pd.Timestamp(period["end"]), period["blocks"])

    return made


def same_period(
    first: dict[str, Any], second: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    2 つの結果を, どちらのモデルも学習に使っていない期間の件だけにする関数

    結果ごとの期間のまま比べると, 片方の期間にしか無い日の件を「片方でしか測れ
    なかった件」と数えてしまう

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果

    Returns
    ----------
    pair: tuple[dict[str, Any], dict[str, Any]]
        そろえた 2 つの結果. 期間で測った結果でないか, 比べられない結果
        (period_mismatch) なら, 渡されたまま
    """
    one, other = period_of(first), period_of(second)
    if one is None or other is None or period_mismatch(first, second):
        return first, second
    window = shared_window(one, other)
    pair = cut(first, *window), cut(second, *window)

    return pair


def shared_period(
    first: dict[str, Any], second: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    差を求めた期間と, それぞれがいつまでのデータで学習したかを返す関数

    Parameters
    ----------
    first: dict[str, Any]
        測った結果 (same_period でそろえたもの)
    second: dict[str, Any]
        比べる測った結果 (same_period でそろえたもの)

    Returns
    ----------
    shared: Optional[dict[str, Any]]
        start, end, blocks, days, narrow, series と, learned_until
        (measurement が first, other が second の, 学習に使った最後の正解の
        時刻. 学習しない今のやり方と簡単なやり方は None). 期間で測った結果で
        なければ None
    """
    one, other = period_of(first), period_of(second)
    if one is None or other is None:
        return None
    learned = [
        period["learned_until"] if content["subject"]["kind"] == "bundle"
        else None for content, period in ((first, one), (second, other))
    ]
    shared = {
        "start": min(one["start"], other["start"], key=pd.Timestamp),
        **{key: one[key]
           for key in ("end", "blocks", "days", "narrow", "series")},
        "learned_until": {"measurement": learned[0], "other": learned[1]},
    }

    return shared


def narrow_notes(content: dict[str, Any]) -> list[str]:
    """
    信頼区間が狭めに出ることを知らせる文を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果

    Returns
    ----------
    notes: list[str]
        文 (期間で測った結果でないか, 1 日以上先を予測するなら空)
    """
    period = period_of(content)
    notes = [NARROW] if period is not None and period["narrow"] else []

    return notes


def backs_text(shifts: Sequence[int], backs: list[int]) -> str:
    """
    当てる期から数えて何期前の値かを, 先の期をまとめて書いた文にする関数

    Parameters
    ----------
    shifts: Sequence[int]
        何期先か
    backs: list[int]
        先の期ごとの, 何期前の値か

    Returns
    ----------
    text: str
        「数えて」と「の値と」の間に入る言葉
    """
    if len(shifts) == 1:
        return f" {backs[0]} 期前"
    parts = []
    for back in sorted(set(backs)):
        same = [shift for shift, one in zip(shifts, backs, strict=True)
                if one == back]
        span = f"{same[0]}〜{same[-1]}" if same[1:] else f"{same[0]}"
        parts.append(f"{span} 期先の分は {back} 期前")
    # (遠くまで当てて周期が短いと, 長く並ぶ)
    if len(parts) > 3:
        parts = [*parts[:2], "…", parts[-1]]

    return "、" + "、".join(parts)


def past_notes(content: dict[str, Any]) -> list[str]:
    """
    期間で測った比べる相手の値を, どこから取ったかを知らせる文を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果

    Returns
    ----------
    notes: list[str]
        文 (期間で測った比べる相手でないか, 決まりのとおりの値と比べていれば空)
    """
    subject, period = content["subject"], period_of(content)
    if period is None or "rule" not in subject:
        return []
    rule, lag = subject["rule"], subject["available_lag"]
    last = period["horizon"]
    shifts = range(1 if period["mode"] == "range" else last, last + 1)
    if rule["type"] == "column":
        span = f"1〜{last}" if shifts[1:] else f"{last}"
        return [AHEAD_COLUMN.format(span=span, column=rule["column"])]
    if rule["type"] == "mean":
        return [
            PAST_MEAN.format(periods=rule["periods"], lag=lag), UNLIKE_LEARNED
        ] if lag > 1 else []

    notes, backs = [], subject["backs"]
    season = subject["periods"]
    periods = rule.get("periods") if season is None else season
    if season is not None:
        notes.append(SEASON_NONE if season == 1
                     else SEASON_FOUND.format(periods=season))
    if any(back != periods for back in backs):
        way = (f"「{periods} 期前と同じ」" if season is None or season > 1
               else "「直前と同じ」")
        way = f"今のやり方の{way}" if season is None else way
        notes.append(
            PAST_LATEST.format(way=way, lag=lag) if periods == 1
            else PAST_KNOWN.format(way=way, periods=periods,
                                   backs=backs_text(shifts, backs))
        )
        if season is None:
            notes.append(UNLIKE_LEARNED)

    return notes


def span_text(days: float) -> str:
    """
    期間の長さを, 画面の言葉にする関数

    Parameters
    ----------
    days: float
        日数

    Returns
    ----------
    text: str
        週で割り切れれば「16 週間」, ほかは「3 日」の形
    """
    weeks, rest = divmod(days, WEEK_DAYS)
    text = f"{days:g} 日" if rest else f"{weeks:g} 週間"

    return text


def in_period_words(value: Any, days: float) -> Any:
    """
    件の数やまとまりの数で書いた ML-Quest の文を, 期間の長さで言い直す関数

    Parameters
    ----------
    value: Any
        返す値 (辞書と並びは, 中の文も全て言い直す)
    days: float
        1 つのまとまりの日数

    Returns
    ----------
    told: Any
        言い直した値
    """
    if isinstance(value, dict):
        return {key: in_period_words(one, days)
                for key, one in value.items()}
    if isinstance(value, list):
        return [in_period_words(one, days) for one in value]
    if not isinstance(value, str):
        return value
    told = value.replace(MORE_ITEMS, MORE_DAYS)
    for few in (FEW_GROUPS, FEW_ITEMS):
        told = told.replace(few, ONE_BLOCK.format(count=span_text(days)))

    def lengths(found: re.Match[str]) -> str:
        text = SHORT_PERIOD.format(
            count=span_text(int(found["count"]) * days),
            needed=span_text(int(found["needed"]) * days)
        )

        return text

    for pattern in FEW_BLOCKS:
        told = pattern.sub(lengths, told)

    return told
