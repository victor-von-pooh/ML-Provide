"""
今のやり方と簡単なやり方を, モデルと同じ期間で測る

「時間とともに進むデータ」の評価では, 予測を出した行と, そこから先の期の正解の組が
1 件になる. 比べる相手も, モデルと同じ期間に, 同じ正解を当てたものとして測る.
相手の決め方と名前は, 学習・評価の段階の判定と同じにする. ただし, 予測を出す時点で
まだ分からない値は使わない (ml_inference.measure_period_answers)
"""

import math
from typing import Any

import ml_inference
import ml_quest

from ml_provide.measure import (
    BROKEN,
    NO_CURRENT_ROWS,
    NO_SIMPLE,
    NO_UNIT,
    Basis,
    Found,
    content_of,
    current_plan,
    measured_once,
    rival_metrics,
)
from ml_provide.problem_files import linked_problem
from ml_provide.rivals import AMOUNT_NAME, problem_value
from ml_provide.store import Store

# 予測を出す時点で, 目的の値が何期前の分まで分かっているかの問いの場所
LAG_KEY = f"{ml_quest.PART}.available_lag"

# 答えていない問題での, 何期前か. 予測を出す日の値を知っているとみなすと, 相手
# だけがまだ分からない値を使うことになる
DEFAULT_LAG = 1

# 相手の名前 (学習・評価の段階と同じ形). 先の期ごとに違う値を答えるなら, 期が
# 多いと長くなるので, 値を範囲で書く. 最後は, 元の単位に戻せなかった相手の, 先の
# 期をまとめた名前
SAME_NAME = "常に{label} ({low}) を返すモデル"
SPREAD_NAME = "常に列ごとの{label} ({low}〜{high}) を返すモデル"
PLAIN_NAME = "常に{label}を返すモデル"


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
    problem = linked_problem(entry)
    value = None if problem is None else problem_value(problem, LAG_KEY)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or (
        not math.isfinite(value) or value < 0
    ):
        return DEFAULT_LAG

    return math.ceil(value)


def label_of(name: str) -> str:
    """
    いつも同じ答えを返す相手の名前から, 何の値かを取り出す関数

    Parameters
    ----------
    name: str
        名前 (rivals.rival_spec の answers の name)

    Returns
    ----------
    label: str
        平均値, 中央値, 最頻値のどれか (読めなければ名前のまま)
    """
    matched = AMOUNT_NAME.fullmatch(name)
    label = name if matched is None else matched["label"]

    return label


def simple_answers(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    いつも同じ答えを返す相手の候補を, 先の期ごとの答えにまとめる関数

    1 期先から N 期先の全てを当てるモデルでは, 学習・評価の段階が, 先の期ごと
    に平均値や中央値を求めている

    Parameters
    ----------
    specs: list[dict[str, Any]]
        先の期ごとの比べる相手 (rivals.rival_spec の値). N 期先だけを当てる
        モデルなら 1 つ

    Returns
    ----------
    candidates: list[dict[str, Any]]
        name と, 先の期ごとの答えの並び answer. 答えの分からない期があれば空
    """
    if len(specs) == 1:
        return [{"name": item["name"], "answer": [item["answer"]]}
                for item in specs[0]["answers"]]
    known = [{label_of(item["name"]): item["answer"]
              for item in spec["answers"]} for spec in specs]
    if not all(known):
        return []
    candidates = []
    for label in dict.fromkeys(label for one in known for label in one):
        # 学習・評価の段階は, 前の相手と同じ値の相手を書かない. その期は, 最後に
        # 書いた相手の値で埋める
        answer = [one.get(label, list(one.values())[-1]) for one in known]
        low, high = (f"{pick(answer):.4g}" for pick in (min, max))
        name = SAME_NAME if low == high else SPREAD_NAME
        candidates.append({
            "name": name.format(label=label, low=low, high=high),
            "answer": answer,
        })

    return candidates


def measure_against(
    store: Store, bundle: ml_inference.Bundle, basis: Basis,
    result: dict[str, Any], identity: dict[str, Any], answers: Any, lag: int
) -> Found:
    """
    比べる相手の答えを, モデルを測った期間で測る関数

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
    identity: dict[str, Any]
        相手を見分ける値
    answers: Any
        measure_period_answers に渡す答え
    lag: int
        予測を出す時点で, 目的の値が何期前の分まで分かっているか

    Returns
    ----------
    found: Found
        番号と, ml_quest.measured の値. subject に, モデルの期間 (period) と,
        もっと前の値に替えた先の期 (earlier) を足す

    Raises
    ----------
    ValueError
        測れない場合
    """
    names = rival_metrics(basis)
    period = result["subject"]["period"]
    # 期間と, どの行を正解にするかは, 推論パッケージで変わる
    identity = {**identity, "bundle_mark": result["subject"]["bundle_mark"]}

    def make() -> dict[str, Any]:
        counted = ml_inference.measure_period_answers(
            bundle, basis.source, answers, names,
            {**period, "data_version": result["data_version"]},
            options=basis.options, target=basis.targets[0],
            id_column=basis.id_column, available_lag=lag
        )
        if not counted["items"]:
            raise ValueError(NO_CURRENT_ROWS)
        content = content_of(basis, {
            **identity, "period": period, "earlier": counted["earlier"]
        }, counted, None)

        return content

    found = measured_once(store, basis, identity, make)

    return found


def measure_period_simple(
    store: Store, bundle: ml_inference.Bundle, basis: Basis,
    result: dict[str, Any], specs: list[dict[str, Any]]
) -> list[Found]:
    """
    簡単なやり方 (学習用のデータの平均などをいつも答える) を, 候補ごとに
    モデルと同じ期間で測る関数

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
    specs: list[dict[str, Any]]
        先の期ごとの比べる相手 (rivals.rival_spec の値)

    Returns
    ----------
    found: list[Found]
        候補 (平均と中央値など) ごとの, 番号と ml_quest.measured の値

    Raises
    ----------
    ValueError
        測れない場合
    """
    if any(spec["broken"] for spec in specs):
        raise ValueError(BROKEN)
    unrestored = [name for spec in specs for name in spec["unrestored"]]
    if len(specs) > 1:
        # (そのまま並べると, 値だけが違う名前が先の期の数だけ続く)
        unrestored = list(dict.fromkeys(
            PLAIN_NAME.format(label=label_of(name)) for name in unrestored
        ))
    candidates = simple_answers(specs)
    if not candidates:
        raise ValueError(NO_UNIT if unrestored else NO_SIMPLE)
    found = [
        measure_against(
            store, bundle, basis, result,
            {"kind": "simple", **item, "unrestored": unrestored},
            item["answer"], DEFAULT_LAG
        ) for item in candidates
    ]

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
    lag = available_lag(entry)
    found = measure_against(
        store, bundle, basis, result,
        {"kind": "current", "name": spec["current_name"], "rule": rule,
         "available_lag": lag}, rule, lag
    )

    return found
