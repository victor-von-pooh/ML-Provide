"""
今のやり方と簡単なやり方を, モデルと同じ期間で測る

「時間とともに進むデータ」の評価では, 予測を出した行と, そこから先の期の正解の組が
1 件になる. 比べる相手も, モデルと同じ期間に, 同じ正解を当てたものとして測る.
予測を出す時点でまだ分からない値は使わない (ml_inference.measure_period_answers).

今のやり方は, 学習・評価の段階と同じく, 問題に書いた決まりから作る. 簡単なやり方
は, 学習・評価の段階の相手 (全部の店をまとめた平均などをいつも答える) だけでは,
店や曜日で大きく違うデータで弱すぎる. そこで, 店ごとの平均と中央値と, 前の周期の
同じ所 (前の週の同じ曜日など) と同じ値を, 評価のデータの学習に使った時期から作る
"""

import functools
from typing import Any

import ml_inference
import ml_quest

from ml_provide.measure import (
    NO_CURRENT_ROWS,
    Basis,
    Found,
    content_of,
    current_plan,
    measured_once,
    rival_metrics,
)
from ml_provide.problem_files import linked_problem
from ml_provide.rivals import problem_value
from ml_provide.store import Store

# 予測を出す時点で, 目的の値が何期前の分まで分かっているかの問いの場所
LAG_KEY = f"{ml_quest.PART}.available_lag"

# 答えていない問題での, 何期前か. 予測を出す日の値を知っているとみなすと, 相手
# だけがまだ分からない値を使うことになる
DEFAULT_LAG = 1

# 簡単なやり方 (measure_period_answers の決まり) と, その名前. place は系列を
# 分ける列で, 系列が 1 つなら空
USUAL_NAMES = {
    "mean": "常に{place}平均値を返すモデル",
    "median": "常に{place}中央値を返すモデル",
}
USUAL_PLACE = "「{columns}」ごとの"
SEASON_NAME = "{periods} 期前と同じ値を返すモデル"
LATEST_NAME = "直前と同じ値を返すモデル"


def available_lag(entry: dict[str, Any]) -> int:
    """
    予測を出す時点で, 目的の値が何期前の分まで分かっているかを返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    lag: int
        つないだ問題の答え (問題が無いか, 答えていなければ DEFAULT_LAG)
    """
    # (つなげる問題の答えは, 1 以上の整数)
    problem = linked_problem(entry)
    value = None if problem is None else problem_value(problem, LAG_KEY)
    lag = value if isinstance(value, int) else DEFAULT_LAG

    return lag


def measure_rivals(
    store: Store, bundle: ml_inference.Bundle, basis: Basis,
    result: dict[str, Any], rivals: list[dict[str, Any]], lag: int
) -> list[Found]:
    """
    比べる相手を, モデルを測った期間で測る関数

    Parameters
    ----------
    store: Store
        保存場所
    bundle: ml_inference.Bundle
        推論パッケージ
    basis: Basis
        測り方の設定
    result: dict[str, Any]
        モデルを測った結果
    rivals: list[dict[str, Any]]
        相手を見分ける値. rule は measure_period_answers に渡す決まり
    lag: int
        予測を出す時点で, 目的の値が何期前の分まで分かっているか

    Returns
    ----------
    found: list[Found]
        相手ごとの, 番号と ml_quest.measured の値. subject に, モデルの
        期間 (period), 何期ごとの繰り返しと見たか (periods), 何期前の値と比べた
        か (backs) を足す

    Raises
    ----------
    ValueError
        測れない相手がある場合
    """
    names = rival_metrics(basis)
    period = result["subject"]["period"]
    # 期間と, どの行を正解にするかは, 推論パッケージで変わる
    marks = {"available_lag": lag,
             "bundle_mark": result["subject"]["bundle_mark"]}

    @functools.cache
    def counted() -> list[dict[str, Any]]:
        # データを読むのは 1 度だけにし, 前に測った結果があれば読まない
        made: list[dict[str, Any]] = ml_inference.measure_period_answers(
            bundle, basis.source, [rival["rule"] for rival in rivals], names,
            {**period, "data_version": result["data_version"]},
            options=basis.options, target=basis.targets[0],
            id_column=basis.id_column, available_lag=lag
        )
        return made

    def content_for(place: int) -> dict[str, Any]:
        one = counted()[place]
        if not one["items"]:
            raise ValueError(NO_CURRENT_ROWS)
        subject = {**rivals[place], **marks, "period": period,
                   "periods": one["periods"], "backs": one["backs"]}
        if one["periods"] is not None:
            name = LATEST_NAME if one["periods"] == 1 else SEASON_NAME
            subject["name"] = name.format(periods=one["periods"])

        return content_of(basis, subject, one, None)

    # (1 つでも測れなければ全てを断る. 手強い候補だけが抜けると, 残りより良い
    # だけで「使ってよい」と答えてしまう)
    found = [
        measured_once(store, basis, {**rival, **marks},
                      functools.partial(content_for, place))
        for place, rival in enumerate(rivals)
    ]

    return found


def measure_period_simple(
    store: Store, entry: dict[str, Any], bundle: ml_inference.Bundle,
    basis: Basis, result: dict[str, Any]
) -> list[Found]:
    """
    簡単なやり方を, 候補ごとにモデルと同じ期間で測る関数

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    basis: Basis
        測り方の設定
    result: dict[str, Any]
        モデルを測った結果

    Returns
    ----------
    found: list[Found]
        候補 (系列ごとの平均値と中央値, 前の周期の同じ所と同じ値) ごとの, 番号
        と ml_quest.measured の値

    Raises
    ----------
    ValueError
        測れない候補がある場合
    """
    columns = result["subject"]["period"]["series"]["columns"]
    place = USUAL_PLACE.format(columns="、".join(columns)) if columns else ""
    rivals: list[dict[str, Any]] = [
        {"kind": "simple", "name": name.format(place=place),
         "rule": {"type": "usual", "value": value}}
        for value, name in USUAL_NAMES.items()
    ]
    # (名前は, 周期が分かってから決まる)
    rivals.append({"kind": "simple", "rule": {"type": "season"}})
    found = measure_rivals(store, bundle, basis, result, rivals,
                           available_lag(entry))

    return found


def measure_period_current(
    store: Store, entry: dict[str, Any], bundle: ml_inference.Bundle,
    basis: Basis, result: dict[str, Any], spec: dict[str, Any],
    set_aside: bool
) -> Found:
    """
    今のやり方を, 予測を出す時点で分かっている値だけから作り, モデルと同じ期間
    で測る関数

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    basis: Basis
        測り方の設定
    result: dict[str, Any]
        モデルを測った結果
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の値)
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    found: Found
        番号と, ml_quest.measured の値

    Raises
    ----------
    ValueError
        今のやり方が分からないか, 評価のデータから作れないか, 測れない場合
    """
    rule = current_plan(entry, bundle, spec, set_aside, moving=True)
    found = measure_rivals(
        store, bundle, basis, result,
        [{"kind": "current", "name": spec["current_name"], "rule": rule}],
        available_lag(entry)
    )[0]

    return found


def merged(simple: list[Found], current: Found) -> list[Found]:
    """
    簡単なやり方の候補のうち, 今のやり方と同じものを, 今のやり方の結果に置き
    換える関数

    今のやり方が「前の週の同じ曜日と同じ」なら, 前の周期の同じ所と同じ値という
    候補と同じやり方になる. 別の名前と番号のままだと, 同じ比べが 2 つ並ぶ

    Parameters
    ----------
    simple: list[Found]
        簡単なやり方の候補ごとの結果
    current: Found
        今のやり方の結果

    Returns
    ----------
    found: list[Found]
        候補ごとの結果
    """
    found = [current if one[1]["items"] == current[1]["items"] else one
             for one in simple]

    return found
