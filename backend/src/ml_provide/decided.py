"""
問題の設定の損得で当たりと答える行を決めて, 分類のモデルを測る

モデルを使うときは, 確率の一番高い種類ではなく, 損得で行動するかを決めること
がある. 評価の行でも同じ決め方をしないと, 測った値は使うときの値にならない.
決める計算は推論の段階と同じ ML-Inference の decide で, 件数と費用の上限だけは
外す (測る行の数は, 実際に使うときの件数と違うため)
"""

from typing import Any, Optional

import ml_inference
import ml_quest
import pandas as pd
from ml_inference.decision import AMOUNTS
from ml_inference.measure import (
    bundle_counts,
    checked_metrics,
    evaluation_input,
    gathered,
    item_keys,
    measurable_metrics,
)

from ml_provide.class_words import label_text, positive_class, written_names
from ml_provide.rivals import problem_value

# 問題の設定の, 意思決定と損得の単位の問いの場所
DECISION_KEY = "action.decision"
TERMS_KEY = "action.terms"

# 当たりと答える行を決め方で変えると, 値が変わる指標
DECIDED_METRICS = ("accuracy", "precision", "recall")

# 当たりと答える行を決める意思決定の型と, 数え方に入れない上限の項目
DECIDED_TYPES = ("select", "triage")
LIMIT_KEYS = ("budget", "budget_cost", "capacity")

# 損得で書く項目のうち, 金額でないもの (単位を付けない)
SHARE_KEY = "effect"

# 画面の文
RULE_NOTE = (
    "「{positive}」と答える行は、問題の設定の損得（{amounts}）で決めて数えま"
    "した。"
)
ABOVE_NOTE = "「{positive}」の確率が {line} より大きい行です。"
FROM_NOTE = "「{positive}」の確率が {line} 以上の行です。"
NONE_NOTE = (
    "この損得ではどの行も得にならないので、「{positive}」と答える行はありません。"
)
LIMIT_NOTE = (
    "問題の設定の上限（{limits}）は、数え方に入れていません。測った行の数が、"
    "実際に使うときの件数と違うためです。上限までに絞って使うときの値は、"
    "確かめていません。"
)
OTHER_CLASSES = (
    "このモデルが答える種類は{classes}なので、「{positive}」と答える行を同じ損得"
    "で決められません。"
)
NO_AMOUNT = (
    "問題の設定の損得に使う列（{names}）が、評価のデータにありません。この列を"
    "入れたデータで測ってください。"
)


def decision_rule(
    bundle: ml_inference.Bundle, problem: Optional[dict[str, Any]],
    positive: Optional[str]
) -> Optional[dict[str, Any]]:
    """
    当たりと答える行を決める損得を, 問題の設定か推論パッケージから読む関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    problem: Optional[dict[str, Any]]
        つないだ問題 (無ければ None. 推論パッケージに書いてある決め方を使う)
    positive: Optional[str]
        当たりのクラス (データに書いてある名前. 無ければ None)

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        type, positive (データに書いてある名前), 型ごとの損得, 書いてあれば
        上限と損得の単位 (unit). 対象を選ぶ型と振り分ける型でないか, 効果を
        確率の差で書いたか, 損得に直すところが残っていれば None
    """
    found = (
        bundle.info.get("decision") if problem is None
        else problem_value(problem, DECISION_KEY)
    )
    if not isinstance(found, dict) or found.get("type") not in DECIDED_TYPES:
        return None
    # 効果が確率の差なら, 当たりの確率だけでは行動するかが決まらない
    label = class_of(bundle, positive)
    if label is None or found.get("effect_kind") == "uplift":
        return None
    keys = ("type", *AMOUNTS[found["type"]], *LIMIT_KEYS)
    rule = {key: found[key] for key in keys if found.get(key) is not None}
    if ml_inference.check_decision({**rule, "positive": label}, bundle):
        return None
    terms = None if problem is None else problem_value(problem, TERMS_KEY)
    unit = terms.get("loss_unit") if isinstance(terms, dict) else None
    rule["positive"] = positive
    if isinstance(unit, str) and unit.strip():
        rule["unit"] = unit.strip()

    return rule


def class_of(
    bundle: ml_inference.Bundle, positive: Optional[str]
) -> Optional[str]:
    """
    データに書いてある名前から, 推論パッケージのクラスを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    positive: Optional[str]
        データに書いてある名前

    Returns
    ----------
    name: Optional[str]
        推論パッケージの classes の 1 つ (分類でないか, 当たるクラスが無ければ
        None)
    """
    if bundle.form != "class":
        return None
    label = positive_class(bundle, positive)
    name = next((str(name) for name in bundle.classes
                 if label_text(name) == label), None)

    return name


def decided_table(
    bundle: ml_inference.Bundle, table: pd.DataFrame, rule: dict[str, Any]
) -> pd.DataFrame:
    """
    予測の表の答えを, 損得で決めた答えに置き換える関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    table: pd.DataFrame
        ml_inference.predict の表
    rule: dict[str, Any]
        decision_rule の値

    Returns
    ----------
    decided: pd.DataFrame
        prediction を置き換えた表. 損得の列の値が欠けていて決められない行は,
        予測できなかった行と同じ扱いにする

    Raises
    ----------
    ValueError
        2 つの種類を答えるモデルでないか, 当たりのクラスが無いか, 損得に使う列
        が無い場合
    """
    # 前のモデルにも同じ決め方を当てるので, 決められるかをここでも確かめる
    label = class_of(bundle, rule["positive"])
    if label is None or len(bundle.classes) != 2:
        raise ValueError(OTHER_CLASSES.format(
            classes="、".join(
                f"「{name}」" for name in written_names(bundle).values()
            ),
            positive=rule["positive"]
        ))
    amounts = {key: rule[key] for key in AMOUNTS[rule["type"]]}
    lost = [value for value in amounts.values()
            if isinstance(value, str) and value not in table.columns]
    if lost:
        raise ValueError(NO_AMOUNT.format(
            names="、".join(f"「{name}」" for name in dict.fromkeys(lost))
        ))
    acts = ml_inference.decide(bundle, table, {
        "type": rule["type"], "positive": label, **amounts
    })["frame"]["action"]
    rest = next(str(name) for name in bundle.classes if str(name) != label)
    decided = table.assign(
        prediction=[label if act else rest for act in acts],
        status=table["status"].where(acts.notna(), ml_inference.SKIPPED)
    )

    return decided


def measure_decided(
    bundle: ml_inference.Bundle, source: Any, metrics: list[str],
    rule: dict[str, Any], target: Optional[str] = None,
    options: Optional[dict[str, Any]] = None, positive: Optional[str] = None,
    id_column: Optional[str] = None, group_column: Optional[str] = None
) -> dict[str, Any]:
    """
    損得で決めた答えで, 分類の推論パッケージを評価のデータで測る関数

    答えの決め方の他は ml_inference.measure_bundle と同じ. loss は確率から
    求めるので, 決め方では変わらない

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Any
        評価のデータ
    metrics: list[str]
        指標の名前
    rule: dict[str, Any]
        decision_rule の値
    target: Optional[str] = None
        正解の列
    options: Optional[dict[str, Any]] = None
        評価のデータの読み込みの設定
    positive: Optional[str] = None
        precision と recall の陽性のクラス
    id_column: Optional[str] = None
        件を見分ける列
    group_column: Optional[str] = None
        まとまりの列

    Returns
    ----------
    counted: dict[str, Any]
        ml_inference.measure_bundle の値

    Raises
    ----------
    ValueError
        測れない指標か推論パッケージの場合と, 同じ損得で決められない場合
    """
    names = checked_metrics(metrics, measurable_metrics(bundle), positive)
    rows, data, places, same = evaluation_input(bundle, source, options)
    keys = item_keys(rows, id_column, group_column, None)
    table = decided_table(
        bundle, ml_inference.predict(bundle, data, batch_size=256), rule
    )
    counted: dict[str, Any] = gathered(rows, keys, bundle_counts(
        bundle, rows, data, places, table, names, target, positive, same
    ))

    return counted


def amount_texts(rule: dict[str, Any], keys: tuple[str, ...]) -> str:
    """
    決め方に書いてある項目の名前と値を, 文に入れる形にする関数

    Parameters
    ----------
    rule: dict[str, Any]
        decision_rule の値
    keys: tuple[str, ...]
        項目

    Returns
    ----------
    text: str
        「、」でつないだ項目 (書いていない項目は除く)
    """
    money = {*AMOUNTS[rule["type"]], "budget_cost"} - {SHARE_KEY}
    unit = f" {rule['unit']}" if "unit" in rule else ""
    texts = []
    for key in keys:
        value = rule.get(key)
        if value is None:
            continue
        name = (
            "防げる割合" if key == SHARE_KEY
            else ml_quest.DECISION_FIELD_NAMES[key]
        )
        if isinstance(value, str):
            texts.append(f"{name}は「{value}」の列の値")
            continue
        number = f"{value:,}" if isinstance(value, int) else f"{value:,.4g}"
        texts.append(f"{name} {number}{unit if key in money else ''}")
    text = "、".join(texts)

    return text


def rule_note(rule: dict[str, Any]) -> str:
    """
    どの決め方で数えたかを知らせる文を返す関数

    Parameters
    ----------
    rule: dict[str, Any]
        decision_rule の値

    Returns
    ----------
    note: str
        文 (損得が全て数なら, 境の確率も入れる)
    """
    positive = rule["positive"]
    note = RULE_NOTE.format(
        positive=positive, amounts=amount_texts(rule, AMOUNTS[rule["type"]])
    )
    line = ml_quest.decision_threshold(rule)
    if line is None:
        return note
    if line["value"] >= 1 and not line["inclusive"]:
        return note + NONE_NOTE.format(positive=positive)
    text = FROM_NOTE if line["inclusive"] else ABOVE_NOTE
    note += text.format(positive=positive, line=f"{line['value'] * 100:.3g}%")

    return note


def rule_limits(rule: dict[str, Any]) -> list[str]:
    """
    決め方のうち, 数え方に入れなかったものを知らせる文を返す関数

    Parameters
    ----------
    rule: dict[str, Any]
        decision_rule の値

    Returns
    ----------
    limits: list[str]
        上限の文 (上限が書いていなければ空)
    """
    found = amount_texts(rule, LIMIT_KEYS)
    limits = [LIMIT_NOTE.format(limits=found)] if found else []

    return limits
