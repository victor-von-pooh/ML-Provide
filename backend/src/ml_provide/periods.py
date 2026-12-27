"""
期間で測った結果どうしを, どちらのモデルも学習に使っていない期間にそろえる

「時間とともに進むデータ」の評価では, 推論パッケージごとに, 学習に使っていない
いちばん新しい期間を選んで測る (ml_inference.recent_period). いつまでのデータで
学習したかが違えば期間の長さも違うので, 比べるときに, 両方で測った期間の件だけ
にする.

1 週間などのまとまりは, どの推論パッケージでも同じ最後の時刻から区切る. 両方で
測った期間は, 短いほうの期間と同じになる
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

# まとまりの区切りを決める項目 (違うと, 同じ件が別のまとまりに入る)
BLOCK_KEYS = ("end", "days")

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
OTHER_BLOCKS = (
    "推論パッケージによって、データから予測できる最後の時刻が違うので、同じ期間"
    "では比べられません。"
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
        start, end, blocks, days, series, horizon, mode, freq, targets と,
        この推論パッケージが学習に使った最後の正解の時刻 (learned_until)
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
    if any(one[key] != other[key] for key in FORM_KEYS):
        reason = OTHER_FORM
    elif any(one[key] != other[key] for key in BLOCK_KEYS):
        reason = OTHER_BLOCKS

    return reason


def shortened(
    content: dict[str, Any], short: dict[str, Any]
) -> dict[str, Any]:
    """
    測った結果を, もう 1 つの結果の期間の件だけにする関数

    数えなかった件は, どの日のものかが残っていない. 期間の中の行は, どの推論
    パッケージで測っても同じなので, その数から数えた件を引いて求める

    Parameters
    ----------
    content: dict[str, Any]
        測った結果
    short: dict[str, Any]
        それより短い期間で測った結果

    Returns
    ----------
    kept: dict[str, Any]
        短いほうの期間の件だけの ml_quest.measured の値
    """
    period, limit = content["subject"]["period"], short["subject"]["period"]
    start = pd.Timestamp(limit["start"])
    items = [item for item in content["items"]
             if pd.Timestamp(item["groups"][PERIOD_GROUP]) >= start]

    # 正解の無い行は, どちらの推論パッケージにも無い
    lost = short["left_out"]
    absent = len(short["items"]) + sum(lost.values()) - len(items)
    unlabeled = min(absent, lost["unlabeled"])
    kept: dict[str, Any] = ml_quest.measured(
        content["evaluation"], {**content["subject"], "period": {
            **period, **{key: limit[key]
                         for key in ("start", "blocks", "series")}
        }}, items, content["unit"], content["measured_at"],
        content["data_version"],
        {"failed": absent - unlabeled, "unlabeled": unlabeled},
        content["learned_checked"]
    )

    return kept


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
    if one["blocks"] > other["blocks"]:
        first = shortened(first, second)
    elif one["blocks"] < other["blocks"]:
        second = shortened(second, first)
    pair = (first, second)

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
        start, end, blocks, days, series と, learned_until (measurement が
        first, other が second の, 学習に使った最後の正解の時刻). 期間で
        測った結果でなければ None
    """
    one, other = period_of(first), period_of(second)
    if one is None or other is None:
        return None
    shared = {
        **{key: one[key]
           for key in ("start", "end", "blocks", "days", "series")},
        "learned_until": {"measurement": one["learned_until"],
                          "other": other["learned_until"]},
    }

    return shared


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
