"""
期間で測った結果どうしを, どちらのモデルも学習に使っていない期間にそろえる

「時間とともに進むデータ」の評価では, 推論パッケージごとに, 学習に使っていない
いちばん新しい期間を選んで測る (ml_inference.recent_period). いつまでのデータで
学習したかが違えば期間の長さも違うので, 比べるときに, 両方で測った期間の件だけ
にする.

1 週間などのまとまりは, 両方で測った期間の最後の時刻から区切り直す. 休業日の行を
前処理で除くかどうかが違うと, 測れる最後の時刻も違うことがあるため
"""

import re
from typing import Any, Optional

import ml_quest
import pandas as pd
from ml_inference.recent import FORM_KEYS, OTHER_FORM, PERIOD_GROUP
from ml_quest.conclusion import FEW_COUNTED_GROUPS
from ml_quest.measurement import FEW_GROUPS

# 期間で測る評価の測り方
PERIOD_METHOD = "moving"

# 1 週間の日数
WEEK_DAYS = 7

# 期間で測れない理由と, 比べられない理由 (画面の文)
WHOLE_PERIOD = (
    "「時間とともに進むデータ」で測る評価では、学習に使っていない期間をデータ"
    "から選んで測ります。行を外さずに、学習に使った行も入ったデータを渡して"
    "ください。"
)
PERIOD_SIMPLE = (
    "先の期を予測するモデルを期間で測るときは、いつも同じ答えを返すやり方とは"
    "まだ比べられません。"
)
NO_SHARED = (
    "どちらのモデルも学習に使っていない期間が、比べるのに要る {days}分に足りま"
    "せん。新しい日付のデータが増えてから測り直してください。"
)

# 予測する先が 1 日に満たないときに, 答えの限界と差に添える文
NARROW = (
    "予測する先が 1 日より短いので、1 日ごとのまとまりで数えました。外れ方が何日"
    "も続くと、信頼区間は実際より狭めに出ます。"
)

# 件の数やまとまりの数で書いた ML-Quest の文と, 期間の長さで言い直した文. 件は
# 自分では増やせず, 日が進んでデータが増えるのを待つことになるため
MORE_ITEMS = "測る件数を増やすと、はっきりします。"
MORE_DAYS = "新しい日付のデータが増えてから測り直すと、はっきりします。"
FEW_BLOCKS = re.compile(
    re.escape(FEW_COUNTED_GROUPS.format(
        place="", count="COUNT", needed="NEEDED"
    )).replace("COUNT", r"(?P<count>\d+)").replace(
        "NEEDED", r"(?P<needed>\d+)"
    )
)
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


def edge_of(period: dict[str, Any]) -> pd.Timestamp:
    """
    期間の直前の時刻を返す関数

    Parameters
    ----------
    period: dict[str, Any]
        period_record の値

    Returns
    ----------
    edge: pd.Timestamp
        この時刻より後に出した予測が期間に入る
    """
    edge = pd.Timestamp(period["end"]) - pd.Timedelta(
        days=period["days"] * period["blocks"]
    )

    return edge


def shared_window(
    one: dict[str, Any], other: dict[str, Any]
) -> tuple[pd.Timestamp, int]:
    """
    2 つの期間の重なる所を, まとまりの長さで区切る関数

    Parameters
    ----------
    one: dict[str, Any]
        period_record の値
    other: dict[str, Any]
        まとまりの日数が同じ, もう 1 つの period_record の値

    Returns
    ----------
    window: tuple[pd.Timestamp, int]
        重なる所の最後の時刻と, まとまりの数 (1 つに足りなければ 0)
    """
    end = min(pd.Timestamp(period["end"]) for period in (one, other))
    spare = end - max(edge_of(one), edge_of(other))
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


def recounted(
    content: dict[str, Any], items: list[dict[str, Any]],
    left_out: dict[str, int], period: dict[str, Any]
) -> dict[str, Any]:
    """
    件と, 数えなかった件の数と, 期間を入れ替えて, 測った結果を作り直す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果
    items: list[dict[str, Any]]
        残す件
    left_out: dict[str, int]
        数えなかった件の, 理由から数
    period: dict[str, Any]
        期間

    Returns
    ----------
    made: dict[str, Any]
        ml_quest.measured の値
    """
    made: dict[str, Any] = ml_quest.measured(
        content["evaluation"], {**content["subject"], "period": period},
        items, content["unit"], content["measured_at"],
        content["data_version"], left_out, content["learned_checked"]
    )

    return made


def cut(
    content: dict[str, Any], end: pd.Timestamp, blocks: int
) -> dict[str, Any]:
    """
    測った結果を, 選んだ期間の件だけにして, まとまりを区切り直す関数

    Parameters
    ----------
    content: dict[str, Any]
        期間で測った結果
    end: pd.Timestamp
        期間の最後の時刻
    blocks: int
        まとまりの数

    Returns
    ----------
    kept: dict[str, Any]
        期間の件だけの ml_quest.measured の値. 数えなかった件は, どの日のもの
        かが残っていないので 0 にする (filled で入れ直す). 元と同じ期間なら,
        渡されたまま
    """
    period = content["subject"]["period"]
    if (pd.Timestamp(period["end"]), period["blocks"]) == (end, blocks):
        return content
    length = pd.Timedelta(days=period["days"])
    items = []
    for item in content["items"]:
        order = (end - pd.Timestamp(item["at"])) // length
        if 0 <= order < blocks:
            name = (end - length * order).isoformat()
            items.append({**item, "groups": {PERIOD_GROUP: name}})
    start = min((item["at"] for item in items), key=pd.Timestamp,
                default=period["start"])
    kept = recounted(content, items, {}, {
        **period, "start": start, "end": end.isoformat(), "blocks": blocks
    })

    return kept


def filled(
    kept: dict[str, Any], rival: dict[str, Any], whole: bool
) -> dict[str, Any]:
    """
    期間を短くした結果に, 数えなかった件の数を入れ直す関数

    Parameters
    ----------
    kept: dict[str, Any]
        期間を短くした結果 (cut の値)
    rival: dict[str, Any]
        同じ期間の, もう 1 つの結果
    whole: bool
        もう 1 つの結果は, 期間を短くしていないか (短くしていなければ, 数え
        なかった件も全てこの期間の中のもの)

    Returns
    ----------
    made: dict[str, Any]
        left_out を入れ直した ml_quest.measured の値. 正解の無い件の数は, もう
        1 つの結果と同じとみなす. もう 1 つの結果も短くしていれば, もう 1 つ
        だけが測れた件の数しか分からない
    """
    names = {item["id"] for item in kept["items"]}
    lost = rival["left_out"]
    absent = (
        max(len(rival["items"]) + sum(lost.values()) - len(names), 0)
        if whole else
        sum(item["id"] not in names for item in rival["items"])
    )
    unlabeled = min(absent, lost["unlabeled"])
    made = recounted(
        kept, kept["items"],
        {"failed": absent - unlabeled, "unlabeled": unlabeled},
        kept["subject"]["period"]
    )

    return made


def same_period(
    first: dict[str, Any], second: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    2 つの結果を, どちらのモデルも学習に使っていない期間の件だけにする関数

    長いほうの結果のまま比べると, 短いほうが測っていない日の件を「片方でしか
    測れなかった件」と数えてしまう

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
    mine, rival = cut(first, *window), cut(second, *window)
    pair = (
        mine if mine is first else filled(mine, rival, rival is second),
        rival if rival is second else filled(rival, mine, mine is first),
    )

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
        時刻). 期間で測った結果でなければ None
    """
    one, other = period_of(first), period_of(second)
    if one is None or other is None:
        return None
    shared = {
        "start": min(one["start"], other["start"], key=pd.Timestamp),
        **{key: one[key]
           for key in ("end", "blocks", "days", "narrow", "series")},
        "learned_until": {"measurement": one["learned_until"],
                          "other": other["learned_until"]},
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
    told = value.replace(MORE_ITEMS, MORE_DAYS).replace(
        FEW_GROUPS, ONE_BLOCK.format(count=span_text(days))
    )
    told = FEW_BLOCKS.sub(lambda found: SHORT_PERIOD.format(
        count=span_text(int(found["count"]) * days),
        needed=span_text(int(found["needed"]) * days)
    ), told)

    return told
