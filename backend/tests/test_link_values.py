"""
段をつないだ推論で, 前の段の予測を, 次の段が学習した書き方と型で渡すことの
テスト
"""

from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from ml_eda import STEPS

from ml_provide.class_words import CODES, NAMES
from ml_provide.link_looks import Learned, learned_values, of_pair
from ml_provide.link_values import (
    Link,
    LinkError,
    Passed,
    linked_values,
    probe_texts,
    uses_past,
    usual_way,
)

LINK = Link("1 段目「天気」", "2 段目「傘」", "sky", "sky")

# つなぎの列の手順
HOT = {"op": "one_hot", "columns": ["sky"]}
CODE = {"op": "label_encode", "columns": ["sky"]}
SCALE = {"op": "standardize", "columns": ["sky"]}
TEXT = {"op": "cast", "columns": ["sky"], "to": "str"}
LOWER = {"op": "normalize_text", "columns": ["sky"], "lowercase": True}
DROP = {"op": "drop_columns", "columns": ["sky"]}
LAG = {"op": "lag", "columns": ["sky"], "lags": [1], "windows": [2]}
RANGE = {"op": "minmax", "columns": ["sky"]}
WHOLE = {**TEXT, "to": "int"}
FILL = {"op": "impute", "columns": ["sky"], "strategy": "most_frequent"}
# (前の行の値を, 種類ごとの列にする)
LAST = [{"op": "lag", "columns": ["sky"], "lags": [1]},
        {"op": "one_hot", "columns": ["sky", "sky_lag1"]}]

# 渡せない理由と, 渡せるようにする方法の文の一部
KIND = "この列を数か真偽の値として学習した"
SPLIT = "分ける前と後のどちらの値で学習したかを見分けられません"
FLAT = "前処理の後の値が同じになります"
SAME_RULE = "1 段目「天気」と同じ「条件で列を作る」 ("
RENAMED = "なら、列の名前を「sky」以外に変えて学習し直し"
ASIDE = "の答え (0、1) を「sky」以外の名前の列に書いた表で 2 段目「傘」を学習"
ONLY_KINDS = "この列の前処理を「ワンホットエンコード」だけにして学習し直すと"
ONE_WRITING = "にそろえて 2 段目「傘」を学習し直すと、つなげます。"


def rule(
    compare: str, value: Any = None, op: str = "condition", **more: Any
) -> dict[str, Any]:
    """
    つなぎの列を値と比べる手順を作る関数

    Parameters
    ----------
    compare: str
        比べ方
    value: Any = None
        比べる値
    op: str = "condition"
        手順 (condition か filter_rows)
    more: Any
        残りの引数

    Returns
    ----------
    step: dict[str, Any]
        手順
    """
    step = {"op": op, "column": "sky", "compare": compare, "value": value,
            **more}

    return step


def fitted(
    steps: list[dict[str, Any]], values: list[Any], target: str = "label"
) -> Any:
    """
    つなぎの列の値で前処理を当てはめた, 推論パッケージの代わりを作る関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        前処理の手順
    values: list[Any]
        学習に使う表の, つなぎの列の値
    target: str = "label"
        目的の列

    Returns
    ----------
    bundle: Any
        前処理の手順と, 使う列と, クラスを持つもの
    """
    frame = pd.DataFrame({"sky": values})
    recipe = []
    for step in steps:
        state: dict[str, Any] = {}
        used = STEPS[step["op"]]
        if used.fit is not None:
            state = used.fit(frame, step, {})
        if "columns" in step:
            state["columns"] = step["columns"]
        recipe.append({**step, "state": state})
        frame = used.apply(frame, step, state)
    classes = sorted({str(value) for value in frame.get("sky", [])})
    bundle = SimpleNamespace(
        form="class", from_ready=False, classes=classes,
        dataset=SimpleNamespace(
            recipe={"steps": recipe}, features=list(frame.columns),
            target=target,
            info={"target": target, "splits": {"train": {"rows": len(frame)}}}
        )
    )

    return bundle


def passed(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: Optional[list[Any]] = None,
    given: Optional[list[Any]] = None
) -> tuple[list[Any], list[Optional[str]]]:
    """
    前の段の答えを, 次の段に渡す値にする関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の, 目的の列の前処理
    second: list[dict[str, Any]]
        次の段の, つなぎの列の前処理
    values: list[Any]
        前の段が学習した値
    learned: Optional[list[Any]] = None
        次の段が学習した値 (None なら前の段と同じ)
    given: Optional[list[Any]] = None
        前の段の予測 (None なら前の段の全てのクラス)

    Returns
    ----------
    found: tuple[list[Any], list[Optional[str]]]
        渡す値と, 行ごとの予測しない理由
    """
    before = fitted(first, values, "sky")
    after = fitted(second, values if learned is None else learned)
    rows = pd.Series(before.classes if given is None else given, dtype=object)
    found = linked_values(before, after, rows, LINK)

    return found.values.tolist(), found.reasons


@pytest.mark.parametrize(("values", "second", "expected"), [
    ([1, 2], [rule("==", 2)], [1, 2]),
    ([1, 2, 3], [rule(">=", 3)], [1, 2, 3]),
    ([1.5, 2.5], [rule("in", [2.5])], [1.5, 2.5]),
    ([-1, 0, 1], [rule("<", 0)], [-1, 0, 1]),
    ([1, 2, 3], [rule("!=", 1, "filter_rows"), HOT], [1, 2, 3]),
    ([False, True], [rule("==", True)], [False, True]),
    ([False, True], [SCALE], [False, True]),
    ([False, True], [], [False, True]),
    ([1, 2], [LAG], [1, 2]),
    # 数の文字は, 次の段が文字として学習していれば文字のまま
    (["1", "2"], [rule("==", "2")], ["1", "2"]),
    (["1", "2", "3"], [rule("!=", "1", "filter_rows"),
                       {**TEXT, "to": "int"}], ["1", "2", "3"]),
    (["01", "02"], [HOT], ["01", "02"]),
    (["１", "２"], [LOWER, HOT], ["１", "２"]),
    # 数で同じになるクラスを, 1 つの値にまとめない
    (["1", "01"], [CODE], ["01", "1"]),
    # 小数の列を文字に変えた種類は 1.0
    ([1.0, 2.0], [TEXT, HOT], ["1.0", "2.0"]),
    (["晴", "雨"], [rule("==", "雨", name="flag"), HOT], ["晴", "雨"]),
], ids=["equal", "least", "in", "less", "filter", "bool", "bool-scale",
        "bool-plain", "window", "text", "text-filter", "zeros", "wide", "twins",
        "float-text", "flag"])
def test_values_keep_the_learned_type(
    values: list[Any], second: list[dict[str, Any]], expected: list[Any]
) -> None:
    """
    文字で受け取った前の段の答えを, 次の段が学習した型で渡すことを確かめる
    関数

    Parameters
    ----------
    values: list[Any]
        2 つの段が学習した, つなぎの列の値
    second: list[dict[str, Any]]
        次の段の前処理
    expected: list[Any]
        渡すはずの値 (前の段のクラスの順)

    Returns
    ----------
    None
    """
    found, reasons = passed([], second, values)
    assert found == expected
    assert [type(one) for one in found] == [type(one) for one in expected]
    assert reasons == [None] * len(expected)


@pytest.mark.parametrize(("first", "second", "learned", "expected"), [
    ([LOWER], [HOT], None, ["Ame", "Hare"]),
    ([LOWER], [rule("==", "Hare")], None, ["ame", "Hare"]),
    ([LOWER], [rule("!=", "Hare", "filter_rows"), HOT], None,
     ["Ame", "Hare"]),
    ([LOWER], [rule("==", "Hare", name="flag"), LOWER, HOT], None,
     ["ame", "Hare"]),
    # 条件だけに残る「HARE」より, 学習した種類にある「Hare」
    ([LOWER], [rule("==", "HARE", name="flag"), HOT], ["Hare", "Ame"],
     ["Ame", "Hare"]),
    ([LOWER, CODE], [HOT], None, ["Ame", "Hare"]),
    ([LOWER, CODE], [HOT], [0, 1], [0, 1]),
    ([LOWER], [LOWER, HOT], None, ["ame", "hare"]),
    # そろえた書き方も学習していれば, そのまま渡す
    ([LOWER], [HOT], ["Hare", "hare", "ame"], ["ame", "hare"]),
    ([LOWER], [HOT], ["Hare", "hare", "Ame"], ["Ame", "hare"]),
    # 一覧がいっぱいでも, 一覧にある種類に戻せるならそうする
    ([LOWER], [{**HOT, "max_categories": 2}], None, ["Ame", "Hare"]),
    ([LOWER], [{**HOT, "max_categories": 2}], ["Hare", "ame"],
     ["ame", "Hare"]),
    # どちらの書き方も同じように読むなら, どちらでもよい
    ([LOWER], [rule("in", ["Hare", "HARE"])], ["Hare", "HARE", "Ame"],
     ["ame", "Hare"]),
    # 条件で分けた答えも, 当てはまる値が 1 つずつなら元の値に戻せる
    ([rule("==", "Hare", positive="b", negative="a")], [HOT], None,
     ["Ame", "Hare"]),
    ([rule("==", "Hare", positive="b", negative="a")], [HOT], ["a", "b"],
     ["a", "b"]),
    ([rule("==", "Hare", positive="b", negative="a"), CODE], [HOT], None,
     ["Ame", "Hare"]),
    ([rule("==", "Hare", positive="b", negative="a"), CODE], [HOT], [0, 1],
     ["0", "1"]),
    # 文字を分けた答えの 0 と 1 を, 数のまま使う段
    ([rule("==", "Hare")], [], [0, 1], ["0", "1"]),
    ([rule("==", "Hare", positive="b", negative="a")], [rule("==", "b")],
     ["a", "b"], ["a", "b"]),
], ids=["kinds", "condition", "filter", "flag", "flag-kinds", "codes", "code-table", "both",
        "learned", "learned-one", "full", "full-one", "same", "split",
        "split-table", "split-codes", "split-code-table",
        "split-plain-table", "split-name-table"])
def test_values_go_back_to_the_learned_writing(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    learned: Optional[list[Any]], expected: list[Any]
) -> None:
    """
    前の段だけが目的の列を書き換えていても, 次の段が学習した書き方で渡すこと
    を確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    learned: Optional[list[Any]]
        次の段が学習した値 (None なら前の段と同じ)
    expected: list[Any]
        渡すはずの値 (前の段のクラスの順)

    Returns
    ----------
    None
    """
    found, reasons = passed(first, second, ["Hare", "Ame"], learned)
    assert found == expected
    assert reasons == [None, None]


@pytest.mark.parametrize(("first", "values", "learned", "expected"), [
    # 数を 2 つに分けた答えの 1 と 0 は, 元の値の 1 と 2 ではない
    ([rule("==", 2)], [1, 2], None, ["1", "2"]),
    ([rule("!=", 1)], [1, 2], None, ["1", "2"]),
    ([rule("==", 1)], [0, 1], None, ["0", "1"]),
    ([rule("==", "02")], ["01", "02"], None, ["01", "02"]),
    ([LOWER], ["１", "２"], None, ["１", "２"]),
    # 数の書き方だけが違う
    ([], [1, 2], ["1.0", "2.0"], ["1.0", "2.0"]),
    ([], [1, 2], ["01", "02"], ["01", "02"]),
    ([WHOLE], [1.0, 2.0], None, ["1", "2"]),
    ([WHOLE], [1.5, 2.5], None, ["1.5", "2.5"]),
    ([WHOLE], [False, True], None, ["False", "True"]),
], ids=["equal", "not", "same", "zeros", "wide", "text-table", "zeros-table", "whole",
        "cut", "bool"])
def test_numbers_go_back_to_the_learned_values(
    first: list[dict[str, Any]], values: list[Any],
    learned: Optional[list[Any]], expected: list[Any]
) -> None:
    """
    前の段の答えの数が, 次の段が学習した元の値とたまたま同じ文字でも, 元の値
    に戻して渡すことを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    values: list[Any]
        前の段が学習した値
    learned: Optional[list[Any]]
        次の段が学習した値 (None なら前の段と同じ)
    expected: list[Any]
        渡すはずの値 (前の段のクラスの順)

    Returns
    ----------
    None
    """
    assert passed(first, [HOT], values, learned) == (expected, [None, None])


@pytest.mark.parametrize(
    ("first", "second", "values", "learned", "reason", "way"), [
        # 文字の答えを, 数として学習した列に渡せない
        ([], [rule(">=", 500)], ["低", "高"], [100, 900], KIND, ONLY_KINDS),
        ([], [rule("==", 2)], ["低", "高"], [1, 2], KIND, ONLY_KINDS),
        ([], [SCALE], ["低", "高"], [100, 900], KIND, ONLY_KINDS),
        # 前の段が値を 2 つに分けていて, 次の段に手がかりが残らない
        ([rule(">=", 500)], [SCALE], [100, 500, 900], None, SPLIT, SAME_RULE),
        ([rule(">=", 500)], [], [100, 500, 900], None, SPLIT, SAME_RULE),
        ([rule(">=", 500)], [HOT], [100, 500, 900], None,
         "「1」が、2 段目「傘」が別々の種類として学習した値 (500、900) の",
         SAME_RULE),
        ([rule("==", 3)], [HOT], [1, 2, 3], None,
         "「0」が、2 段目「傘」が別々の種類として学習した値 (1、2) の",
         SAME_RULE),
        # 分ける前の値にも 0 と 1 がある
        ([rule("==", 1)], [HOT], [0, 1, 2], None,
         "「0」が、2 段目「傘」が別々の種類として学習した値 (0、2) の",
         SAME_RULE),
        # 0 と 1 が, 元の値と分けた後の答えのどちらとも読めて, 意味が逆になる
        ([rule("==", 0)], [HOT], [0, 1], None, SPLIT, SAME_RULE),
        ([rule("==", 0)], [SCALE], [0, 1, 1], None, SPLIT, SAME_RULE),
        ([rule("!=", "1")], [SCALE], ["0", "1"], [0, 1, 1], SPLIT, SAME_RULE),
        ([rule("==", 0)], [rule("!=", 0)], [0, 1, 2], None, SPLIT, SAME_RULE),
        ([rule("!=", 1, positive="b", negative="a"), CODE], [HOT], [1, 2],
         [0, 1], SPLIT, SAME_RULE),
        ([rule("==", False)], [WHOLE, HOT], [False, True], None, SPLIT,
         SAME_RULE),
        # 分けた後の 1 が, 次の段の条件の 1 と同じとは限らない
        ([rule("==", 3)], [rule("==", 1)], [1, 2, 3], None, SPLIT, SAME_RULE),
        # 書き換えた後の列の平均は, 渡す値の手がかりにならない
        ([rule("==", 2)], [rule("==", 1), SCALE], [1, 2, 2], None, SPLIT,
         SAME_RULE),
        # 次の段が除いた種類と, 一覧からあふれた種類は, 一覧に残らない
        ([rule("==", 2)], [rule("!=", 2, "filter_rows"), HOT], [0, 1, 2],
         None, SPLIT, SAME_RULE),
        ([rule("==", 1)], [{**HOT, "max_categories": 2}], [1, 1, 2, 2, 3],
         None, SPLIT, SAME_RULE),
        # 0 から 1 の割合を 0.5 で分けると, 最小と最大は 0 と 1 のまま
        ([rule(">=", 0.5)], [RANGE], [0.0, 0.3, 0.7, 1.0], None, SPLIT,
         SAME_RULE),
        ([rule("==", "２")], [LOWER, HOT], ["１", "２"], None,
         "「0」が、2 段目「傘」が別々の種類として学習した値 (1、2) の",
         SAME_RULE),
        # 前の段の条件の値を, 数に変えられる. 除く値だけの条件でも同じ
        ([rule("==", "1")], [rule("!=", "不明", "filter_rows"), WHOLE],
         ["1", "2", "不明"], None, SPLIT, SAME_RULE),
        ([rule("==", "不明")], [rule("!=", "不明", "filter_rows"), WHOLE],
         ["1", "2", "不明"], None, SPLIT, SAME_RULE),
        # 空かどうかで分けた答えは, 次の段の条件では作り直せない
        ([rule("notna")], [HOT], ["晴", None], None, SPLIT, ASIDE),
        # 次の段が 2 通りの書き方を別の種類として学習している
        ([LOWER], [HOT], ["Hare", "HARE", "Ame"], None,
         "「hare」が、2 段目「傘」が別々の種類として学習した値 (Hare、HARE) "
         "の", ONE_WRITING),
        ([LOWER], [{**HOT, "max_categories": 3}], ["Hare", "HARE", "Ame"],
         ["Hare", "HARE", "ame"],
         "「hare」が、2 段目「傘」が別々の種類として学習した値 (Hare、HARE) "
         "の", ONE_WRITING),
        # 前処理では説明できない書き方の違い
        ([], [HOT], ["hare", "ame"], ["Hare", "Ame"],
         "(ame、hare) が、2 段目「傘」が学習した値 (Hare、Ame) のどれとも",
         ONE_WRITING),
        ([], [{**HOT, "max_categories": 2}], ["hare", "ame"], ["Hare", "Ame"],
         "(ame、hare) が、2 段目「傘」が学習した値 (Hare、Ame) のどれとも",
         ONE_WRITING),
        # 1 と 01 は別のクラス
        ([], [HOT], ["1", "01"], ["1.0"],
         "(01、1) が、2 段目「傘」が学習した値", ONE_WRITING),
        # 文字の条件に, どの答えも合わない
        ([], [rule("==", "Hare")], ["hare", "ame"], ["Hare", "Ame"], FLAT,
         ONLY_KINDS),
        ([], [rule("==", "Hare", "filter_rows"), DROP], ["hare", "ame"],
         ["Hare", "Ame"], FLAT, ONLY_KINDS),
        # 文字の答えの番号は, 数の条件の値と関係が無い
        ([CODE], [rule(">=", 500)], ["低", "高"], [100, 900], FLAT,
         ONLY_KINDS),
    ], ids=["compare", "equal", "scale", "split", "split-plain",
            "split-kinds", "split-number", "split-zero", "split-swapped",
            "split-swapped-scale", "split-swapped-text", "split-swapped-rule",
            "split-swapped-codes", "split-bool",
            "split-condition", "split-changed-scale",
            "split-filter", "split-full", "split-rate", "split-changed",
            "split-whole", "split-unknown", "split-blank", "either", "either-full", "case", "case-full",
            "twins", "never", "none-left", "code-least"]
)
def test_values_that_cannot_be_passed(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: Optional[list[Any]], reason: str, way: str
) -> None:
    """
    次の段が学習した書き方と型にできなければ, 渡さずに, どの段のどの列が
    合わないかを伝えることを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    values: list[Any]
        前の段が学習した値
    learned: Optional[list[Any]]
        次の段が学習した値 (None なら前の段と同じ)
    reason: str
        文に入るはずの理由
    way: str
        文に入るはずの, 渡せるようにする方法

    Returns
    ----------
    None
    """
    with pytest.raises(LinkError) as caught:
        passed(first, second, values, learned)
    text = str(caught.value)
    assert text.startswith(
        "1 段目「天気」の予測を、2 段目「傘」の入力の列「sky」に渡せません。"
    )
    assert reason in text
    assert way in text
    # 分けた後の答えで学習しているかもしれないときは, その直し方も伝える
    assert (RENAMED in text) == (way == SAME_RULE)


@pytest.mark.parametrize(("second", "learned"), [
    # 値を比べる条件が無い前処理と, つなぎの列を使わない前処理
    ([HOT], ["晴", "雨"]), ([DROP], ["晴", "雨"]),
    # 次の段だけが知っている種類の印や, 除く行の条件
    ([rule("==", "不明", name="flag"), HOT], ["晴", "雨", "不明"]),
    ([rule("!=", "不明", "filter_rows"), HOT], ["晴", "雨", "不明"]),
    ([rule("!=", "不明", "filter_rows"), DROP], ["晴", "雨", "不明"]),
    ([{"op": "impute", "columns": ["sky"], "strategy": "constant",
       "value": "不明"}, HOT], ["晴", "雨", None]),
    ([rule("notna", None, "filter_rows"), HOT], ["晴", "雨"]),
    # 次の段が落とす行は, 学習していなくても次の段に任せる
    ([rule("==", "晴", "filter_rows"), HOT], ["晴", "雨"]),
    # 数が多くて一覧に残らなかった種類は, 学習のときも当てはめていない
    ([{**HOT, "max_categories": 1}], ["晴", "晴", "雨"]),
], ids=["kinds", "unused", "flag", "filter", "filter-only", "fill", "notna",
        "filtered", "rest"])
def test_known_differences_are_not_refused(
    second: list[dict[str, Any]], learned: list[Any]
) -> None:
    """
    学習のときと同じように読める答えは, 断らないことを確かめる関数

    Parameters
    ----------
    second: list[dict[str, Any]]
        次の段の前処理
    learned: list[Any]
        次の段が学習した値

    Returns
    ----------
    None
    """
    assert passed([], second, ["晴", "雨"], learned) == (
        ["晴", "雨"], [None, None]
    )


@pytest.mark.parametrize("given", [
    ["1", "3", "2", "3"], ["1", None, "3", "2"]
], ids=["full", "blank"])
def test_unlearned_kinds_are_not_predicted(given: list[Any]) -> None:
    """
    次の段が学習していない種類の行だけ, 値は渡したまま, 予測しない理由を付け
    ることを確かめる関数

    Parameters
    ----------
    given: list[Any]
        前の段の予測 (3 は次の段が学習していない)

    Returns
    ----------
    None
    """
    # 空の行があっても, 整数の種類 (「1.0」でなく「1」) として読める型で渡す
    steps = [rule("==", 2, name="flag"), TEXT, HOT]
    found, reasons = passed([], steps, [1, 2, 3], [1, 2], given)
    assert [None if pd.isna(one) else one for one in found] == [
        None if one is None else int(one) for one in given
    ]
    assert {type(one) for one in found if not pd.isna(one)} == {int}
    text = ("1 段目「天気」の予測「3」は 2 段目「傘」が学習した「sky」の値 "
            "(1、2) に無いので、予測していません。")
    assert reasons == [text if one == "3" else None for one in given]


@pytest.mark.parametrize(("first", "second", "values", "learned", "lost"), [
    ([], [CODE], ["晴", "雨"], ["晴", "雨天"], "雨"),
    ([], [FILL, HOT], [1, 2], [0, 1], "2"),
    # 1 と 01 は別のクラス
    ([], [HOT], ["1", "01"], ["1"], "01"),
    # 次の段が除く「不明」の行は, 学習していない種類とは別
    ([], [rule("!=", "不明", "filter_rows"), HOT], ["不明", "晴", "雨"],
     ["雨", "不明"], "晴"),
    # 番号の 0 は除かれて, 1 と 2 は種類に当たるが, 元の値も 2 つ当たる
    ([CODE], [rule("!=", 0, "filter_rows"), HOT], [1, 2, 3], [1, 2], "3"),
], ids=["partly", "frequent", "twins", "filtered", "codes"])
def test_one_unlearned_kind_does_not_stop_the_others(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: list[Any], lost: str
) -> None:
    """
    答えの一部だけが次の段の種類に無ければ, 断らずに, その答えの行だけ予測
    しないことを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    values: list[Any]
        前の段が学習した値
    learned: list[Any]
        次の段が学習した値
    lost: str
        次の段が学習していない答え

    Returns
    ----------
    None
    """
    found, reasons = passed(first, second, values, learned)
    classes = fitted([], values, "sky").classes
    assert list(map(str, found)) == classes
    assert [reason is not None for reason in reasons] == [
        name == lost for name in classes
    ]


def test_doubtful_values_in_the_past_are_told_apart() -> None:
    """
    次の段が過去の値も使うときは, 頼れない値 (学習していない種類と, 前の段が
    予測しなかった行の答え) だけを別の種類に替えた並びと, その値を過去に使う
    行の理由を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    before = fitted([], ["晴", "雨", "雪"], "sky")
    after = fitted(LAST, ["晴", "雨", "晴"])
    given = pd.Series(["晴", "雪", "雨", None], dtype=object)
    unseen = ("この行が使う過去の「sky」に、2 段目「傘」が学習していない値 (雪) "
              "が入るので、予測していません。")
    skipped = ("この行が使う過去の「sky」に、1 段目「天気」が予測しなかった行の"
               "答えが入るので、予測していません。")
    found = linked_values(before, after, given, LINK)
    assert found.values.tolist()[:3] == ["晴", "雪", "雨"]
    (known, reason), = found.pasts
    assert (known.tolist()[:3], reason) == (["晴", "晴", "雨"], unseen)
    assert pd.isna(known.iloc[3])
    doubted = pd.Series([True, False, True, False])
    found = linked_values(before, after, given, LINK, doubted)
    assert [(known.tolist()[:3], reason) for known, reason in found.pasts] == [
        (["晴", "晴", "雨"], unseen), (["雨", "雪", "晴"], skipped)
    ]
    # 過去の値を使わない段と, 全ての種類を学習した段には要らない
    after = fitted([HOT], ["晴", "雨"])
    assert not linked_values(before, after, given, LINK, doubted).pasts
    after = fitted(LAST, ["晴", "雨", "雪", "晴"])
    assert not linked_values(before, after, given, LINK).pasts
    # 数の予測も同じ
    before.form = "column"
    values = pd.Series([0.5, 1.5, 2.5, None])
    after = fitted([LAG], [0.5, 1.5, 2.5])
    (known, reason), = linked_values(
        before, after, values, LINK, doubted
    ).pasts
    assert (known.tolist()[:3], reason) == ([1.5, 1.5, 3.5], skipped)
    assert not linked_values(before, after, values, LINK).pasts
    after = fitted([SCALE], [0.5, 1.5, 2.5])
    assert not linked_values(before, after, values, LINK, doubted).pasts


def test_rows_that_use_the_past() -> None:
    """
    頼れない値を過去の値に使う行だけを選び, 前処理で行の数が変わる段では選ば
    ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table = pd.DataFrame({"sky": [1.0, 2.0, 3.0, 4.0], "x": [1, 2, 3, np.nan]})
    known = table["sky"].mask(table["sky"] == 2, 9)
    found = Passed(table["sky"], table["sky"], [None] * 4, ((known, "理由"), ))

    def shifted(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.assign(sky=frame["sky"].shift(1))

        return result

    after: Any = SimpleNamespace(dataset=SimpleNamespace(transform=shifted))
    assert uses_past(after, table, "sky", found) == [None, None, "理由", None]
    after.dataset.transform = lambda frame: frame.iloc[:2]
    assert uses_past(after, table, "sky", found) == [None] * 4


@pytest.mark.parametrize(("first", "second", "values", "learned"), [
    # 番号の 0 が条件の 0 と同じでも, 番号で学習したとは限らない
    ([CODE], [rule("!=", 0, "filter_rows")], [1, 2, 3], None),
    ([CODE], [rule("!=", 0, "filter_rows"), HOT], [1, 2, 3], None),
    ([CODE], [HOT], [0, 1, 2], None),
    ([CODE], [rule(">=", 2)], [1, 2], None),
    # 初めの条件の 0 だけでなく, 後の条件の値も見る
    ([CODE], [rule("==", 0, name="flag"), rule("in", [10, 20], name="more")],
     [10, 20], None),
    # 文字と比べる条件は, 番号の列にはかけられない
    ([CODE], [rule("==", "1")], ["1", "2", "不明"], None),
    # 数にできない種類を除いてから, 数に変える
    ([], [rule("!=", "不明", "filter_rows"), WHOLE], ["1", "2", "不明"], None),
    ([CODE], [rule("!=", "不明", "filter_rows"), WHOLE],
     ["1", "2", "不明"], None),
    # 前の段が答えない値を, 次の段の条件だけが知っている
    ([], [rule("==", 3)], [1, 2], [1, 2, 3]),
    ([], [rule(">=", 5)], [1, 2], [1, 2, 9]),
    # 次の段が書き方をそろえると, 2 つの答えが同じ種類になる
    ([CODE], [LOWER, HOT], ["HARE", "Hare"], ["Hare", "0"]),
], ids=["not-zero", "not-zero-kinds", "grades", "least", "later-rule",
        "text-rule", "unknown", "unknown-codes", "missing", "larger",
        "merged"])
def test_answers_that_can_be_read_are_passed(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: Optional[list[Any]]
) -> None:
    """
    前の段の答えのままで次の段が読めるなら, ほかの書き方と比べずに, いつも
    その答えを渡すことを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    values: list[Any]
        前の段が学習した値 (名前の順)
    learned: Optional[list[Any]]
        次の段が学習した値 (None なら前の段と同じ)

    Returns
    ----------
    None
    """
    found, reasons = passed(first, second, values, learned)
    assert list(map(str, found)) == list(map(str, values))
    assert reasons == [None] * len(values)


@pytest.mark.parametrize("bound", [0.5, 1, 5])
@pytest.mark.parametrize(("more", "after"), [
    ({}, []), ({"name": "flag"}, [DROP]), ({}, [HOT]), ({}, [SCALE]),
    ({}, [CODE])
], ids=["same", "flag", "kinds", "scale", "codes"])
def test_the_same_rule_is_met(
    bound: float, more: dict[str, Any], after: list[dict[str, Any]]
) -> None:
    """
    2 つの段が同じ条件で値を分けていれば, 1 の答えが条件に合い, 0 の答えが
    合わない値で渡すことを確かめる関数

    Parameters
    ----------
    bound: float
        条件の境目
    more: dict[str, Any]
        次の段の条件の, 残りの引数
    after: list[dict[str, Any]]
        次の段の, 条件の後の手順

    Returns
    ----------
    None
    """
    rain = [0.0, 0.4, 0.7, 2.0, 7.5, 12.0]
    step = rule(">=", bound)
    found, reasons = passed([step], [{**step, **more}, *after], rain)
    assert [value >= bound for value in found] == [False, True]
    assert reasons == [None, None]
    # 番号に変えて学習した段も同じ
    named = rule(">=", bound, positive="雨", negative="晴")
    found, _ = passed([named, CODE], [{**step, **more}, *after], rain)
    assert [value >= bound for value in found] == [False, True]


def test_the_same_side_is_passed() -> None:
    """
    次の段の条件が, 前の段の 0 と 1 を元の値と同じように分けるなら, 向きに
    合わせて渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 と同じかで分けた答えは, 元の値として読んでも, 答えのまま読んでも同じ
    found, _ = passed([rule("==", 1)], [rule("in", [1])], [0, 1, 2])
    assert found == [0, 1]
    # 0 と 1 がどちらも 5 より小さいので, 5 の両側の値を渡す
    found, _ = passed([rule(">=", 5)], [rule("<", 5)], [1, 5, 9])
    assert found[0] < 5 <= found[1]
    # 0 と同じかで分けた答えの 1 は, 元の値の 0
    found, _ = passed([rule("==", 0)], [rule("==", 0)], [0, 1, 2])
    assert found[0] != 0 and found[1] == 0


@pytest.mark.parametrize("steps", [
    [SCALE], [RANGE], [HOT], [CODE], [{"op": "clip", "columns": ["sky"]},
                                     SCALE]
], ids=["scale", "range", "kinds", "codes", "clip"])
@pytest.mark.parametrize("bound", [1, 5])
def test_split_answers_in_the_table_are_passed(
    steps: list[dict[str, Any]], bound: float
) -> None:
    """
    次の段が, 分けた後の 0 と 1 に書き換えた表で学習していて, その手がかりが
    残っていれば, 0 と 1 をそのまま渡すことを確かめる関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        次の段の前処理
    bound: float
        前の段の条件の境目

    Returns
    ----------
    None
    """
    found, reasons = passed(
        [rule(">=", bound)], steps, [0.0, 0.4, 2.0, 7.5], [0, 1, 0, 1, 1]
    )
    assert (found, reasons) == (["0", "1"], [None, None])


@pytest.mark.parametrize(("first", "steps", "values", "learned"), [
    # 標準偏差から 0 と 1 だけの列だと分かるので, 割合を分けた段でも渡せる
    ([rule(">=", 0.5)], [SCALE], [0.0, 0.3, 0.7, 1.0], [0, 1, 1]),
    # 真偽を分けた答えの 0 と 1 は, 真偽の値の書き方と違う
    ([rule("==", False)], [HOT], [False, True], [0, 1]),
    # 文字で付けた名前が条件にあれば, 分けた後の答えで学習している
    ([rule("==", 2, positive="b", negative="a")], [rule("==", "b")],
     [1, 2, 3], ["a", "b"]),
], ids=["rate", "bool", "name"])
def test_split_answers_with_a_clue_are_passed(
    first: list[dict[str, Any]], steps: list[dict[str, Any]],
    values: list[Any], learned: list[Any]
) -> None:
    """
    分けた後の答えで学習したことが分かる段には, 答えのまま渡すことを確かめる
    関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    steps: list[dict[str, Any]]
        次の段の前処理
    values: list[Any]
        前の段が学習した値
    learned: list[Any]
        次の段が学習した値

    Returns
    ----------
    None
    """
    found, reasons = passed(first, steps, values, learned)
    assert found == fitted(first, values, "sky").classes
    assert reasons == [None, None]


@pytest.mark.parametrize(("step", "learned", "expected"), [
    (SCALE, [0, 1, 1], True), (SCALE, [0, 1] * 50, True),
    (SCALE, [0, 0.5, 1], False), (SCALE, [1, 2, 2], False),
    (SCALE, [0, 0.4, 2, 7.5], False), (SCALE, [1, 1], False),
    (SCALE, [0, 0, 0, 2], False),
    # 平均と標準偏差が, 6 行のうち 3 行が 1 の列と同じになる 3 行の列
    (SCALE, [0.5 - 0.3 ** 0.5, 0.5, 0.5 + 0.3 ** 0.5], False),
    (RANGE, [0, 1, 1], True), (RANGE, [0, 2], False), (RANGE, [1, 2], False),
], ids=["two", "many", "three", "others", "amounts", "one", "wide", "rows",
        "range",
        "range-wide", "range-others"])
def test_of_pair(
    step: dict[str, Any], learned: list[Any], expected: bool
) -> None:
    """
    覚えた平均や最小値が, 0 と 1 だけの列のものかを見分けることを確かめる関数

    Parameters
    ----------
    step: dict[str, Any]
        手順
    learned: list[Any]
        学習に使った列の値
    expected: bool
        0 と 1 だけの列のものか

    Returns
    ----------
    None
    """
    bundle = fitted([step], learned)
    state = bundle.dataset.recipe["steps"][0]["state"]["values"]["sky"]
    pair = pd.Series([0, 1])
    assert of_pair(pair, step, state, len(learned)) is expected
    assert not of_pair(pd.Series([1, 1]), step, state, None)


@pytest.mark.parametrize(("first", "second", "texts"), [
    ([rule(">=", 1)], [], ["1", "0", "2", "0.5", "1.5", "-1999", "2001"]),
    # 次の段の条件の値と, 2 つの値の間も調べる
    ([rule(">=", 1)], [rule("<", 3)],
     ["1", "3", "0", "4", "2", "0.5", "3.5", "-3999", "4003"]),
    ([rule("==", True)], [], ["False", "True"]),
    ([rule("==", "Hare")], [],
     ["Hare", "hare", "HARE", " Hare ", "ほかの値"]),
    # 前の段の条件と型の違う値は, 分ける前の値ではない
    ([rule("==", 1)], [rule("==", "雨")],
     ["1", "0", "2", "0.5", "1.5", "-1999", "2001"]),
    ([rule("notna")], [], []),
], ids=["number", "two", "bool", "text", "types", "blank"])
def test_probe_texts(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    texts: list[str]
) -> None:
    """
    分ける前の値の見本が, 条件で比べる値の両側にあることを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    texts: list[str]
        見本の値

    Returns
    ----------
    None
    """
    assert probe_texts(first, fitted(second, [1, 2]), "sky") == texts


@pytest.mark.parametrize(("names", "steps", "learned", "way"), [
    (["Ame", "Hare"], [HOT], ["Ame", "Hare"], NAMES),
    (["Ame", "Hare"], [HOT], [0, 1], CODES),
    (["Ame", "Hare"], [rule("==", 1)], [0, 1], CODES),
    (["1", "2"], [rule("==", 1)], [1, 2], NAMES),
    # 手がかりが無ければ, 表にふつう入っている元の値とみなす. 元の値が文字で,
    # 次の段が数として使うなら番号
    (["1", "2"], [SCALE], [1, 2], NAMES),
    (["Ame", "Hare"], [SCALE], [0, 1], CODES),
], ids=["kinds", "code-kinds", "code-rule", "rule", "none", "words"])
def test_usual_way(
    names: list[str], steps: list[dict[str, Any]], learned: list[Any],
    way: str
) -> None:
    """
    番号に変えて学習した段の答えを, 元の値と番号のどちらで渡すかを, 次の段に
    残った値で決めることを確かめる関数

    Parameters
    ----------
    names: list[str]
        前の段の答え
    steps: list[dict[str, Any]]
        次の段の前処理
    learned: list[Any]
        次の段が学習した値
    way: str
        渡し方

    Returns
    ----------
    None
    """
    after = fitted(steps, learned)
    assert usual_way(after, "sky", names, ["0", "1"]) == way
    # 番号に変えていない段には, 元の値しか無い
    assert usual_way(after, "sky", names, []) == NAMES


@pytest.mark.parametrize(("values", "second"), [
    # 元の値ではどの答えも同じになる条件
    ([1, 2], [rule(">=", 1)]),
    ([1, 2], [rule(">=", 0.5)]),
    # 番号の列にしか無い値と比べる条件. 元の値の 1 も条件に合うが, 番号で読める
    ([1, 2], [rule("in", [0, 1], name="flag")]),
    # 番号の列に, 文字と比べる条件をかけている
    (["Ame", "Hare"], [rule("!=", "Hare", "filter_rows")]),
], ids=["least", "between", "in", "words"])
def test_codes_are_passed_to_a_table_of_codes(
    values: list[Any], second: list[dict[str, Any]]
) -> None:
    """
    次の段が番号の表で学習したと分かれば, 学習のときの番号で渡すことを確かめ
    る関数

    Parameters
    ----------
    values: list[Any]
        前の段が学習した値
    second: list[dict[str, Any]]
        次の段の前処理

    Returns
    ----------
    None
    """
    found, reasons = passed([CODE], second, values, [0, 1])
    assert (list(map(int, found)), reasons) == ([0, 1], [None, None])


def test_split_answers_go_to_a_column_of_their_own() -> None:
    """
    前の段が条件で 2 つに分けていても, 次の段の列の名前が前の段の目的の列と
    違えば, 分けた後の答えを渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    before = fitted([rule(">=", 500)], [100, 500, 900], "temperature")
    before.dataset.recipe["steps"][0]["column"] = "temperature"
    link = LINK._replace(output="temperature")
    values = pd.Series(["1", "0"])
    for steps in ([], [SCALE], [HOT], [rule("==", 1)]):
        after = fitted(steps, [0, 1, 1])
        found = linked_values(before, after, values, link)
        assert list(map(str, found.values)) == ["1", "0"]
    with pytest.raises(LinkError):
        linked_values(before, after, values, LINK)


@pytest.mark.parametrize(("first", "second", "values", "learned", "shown"), [
    ([], [SCALE], [1, 2], None, ["1", "2"]),
    ([CODE], [HOT], ["Ame", "Hare"], None, ["Ame", "Hare"]),
    ([CODE], [HOT], ["Ame", "Hare"], [0, 1], ["0", "1"]),
    ([LOWER], [HOT], ["Ame", "Hare"], None, ["ame", "hare"]),
    ([rule(">=", 1)], [rule(">=", 1)], [0.4, 7.5], None, ["0", "1"]),
], ids=["numbers", "names", "codes", "writing", "rule"])
def test_answers_for_the_table(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: Optional[list[Any]], shown: list[str]
) -> None:
    """
    結果の表には, 渡す値の型や見本ではなく, 次の段が学習した元の値か番号で,
    前の段の答えが出ることを確かめる関数

    Parameters
    ----------
    first: list[dict[str, Any]]
        前の段の前処理
    second: list[dict[str, Any]]
        次の段の前処理
    values: list[Any]
        前の段が学習した値
    learned: Optional[list[Any]]
        次の段が学習した値 (None なら前の段と同じ)
    shown: list[str]
        表に出る答え

    Returns
    ----------
    None
    """
    before = fitted(first, values, "sky")
    after = fitted(second, values if learned is None else learned)
    rows = pd.Series([*before.classes, None], dtype=object)
    found = linked_values(before, after, rows, LINK)
    assert found.answers.tolist()[:2] == shown
    assert found.answers.isna().tolist() == [False, False, True]


def test_other_predictions_are_passed_as_they_are() -> None:
    """
    数の予測, 全ての行で予測できなかった段の答え, 次の段が使わない列は, その
    まま渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    before, after = fitted([], [1, 2], "sky"), fitted([HOT], ["晴", "雨"])
    blank = pd.Series([None, None], dtype=object)
    assert linked_values(before, after, blank, LINK).values is blank
    split = fitted([rule("==", 2)], [1, 2], "sky")
    unused = fitted([DROP], [1, 2])
    given = pd.Series(["0", "1"])
    found = linked_values(split, unused, given, LINK)
    assert found.values is given and found.reasons == [None, None]
    before.form = "column"
    values = pd.Series([0.5, 1.5])
    for steps in ([], [SCALE], [rule(">=", 2)]):
        after = fitted(steps, [1, 2])
        assert linked_values(before, after, values, LINK).values is values


@pytest.mark.parametrize(("steps", "learned", "shown"), [
    ([HOT], [1, 1, 2], "(1、2)"),
    ([rule("==", "高")], ["低", "高"], "(高)"),
], ids=["kinds", "words"])
def test_numbers_are_not_passed_as_kinds(
    steps: list[dict[str, Any]], learned: list[Any], shown: str
) -> None:
    """
    前の段が予測した数が, 種類として学習した次の段の値のどれとも合わなければ,
    渡さないことを確かめる関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        次の段の前処理
    learned: list[Any]
        次の段が学習した値
    shown: str
        文に出るはずの種類

    Returns
    ----------
    None
    """
    before, after = fitted([], [1, 2], "sky"), fitted(steps, learned)
    before.form = "column"
    with pytest.raises(LinkError) as caught:
        linked_values(before, after, pd.Series([1.3, 1.7]), LINK)
    text = str(caught.value)
    assert f"2 段目「傘」が学習した種類 {shown} のどれとも合いません。" in text
    assert text.endswith("数のまま使う前処理で学習し直すと、つなげます。")


def test_numbers_out_of_the_learned_kinds_are_not_predicted() -> None:
    """
    前の段が予測した数の一部だけが次の段の種類に無ければ, その行だけ予測しない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    before = fitted([], [1, 2], "sky")
    before.form = "column"
    after = fitted([WHOLE, HOT], [1.0, 2.0, 3.0])
    values = pd.Series([1.2, 4.61234, 2.9, None, 4.61234])
    found = linked_values(before, after, values, LINK)
    pd.testing.assert_series_equal(found.values, values)
    text = ("1 段目「天気」の予測「4.612」は 2 段目「傘」が学習した「sky」の値 "
            "(1、2、3) に無いので、予測していません。")
    assert found.reasons == [None, text, None, None, text]


@pytest.mark.parametrize(("steps", "expected"), [
    ([], Learned([], [], [], False, False)),
    ([SCALE], Learned([], [], [], False, False)),
    ([HOT], Learned(["2", "1"], [], [], False, False)),
    # 過去の値の列に残る種類も, 元の列の値
    ([{**LAG, "windows": []}, {"op": "one_hot", "columns": ["sky_lag1"]}],
     Learned(["2", "1"], [], [], True, False)),
    # 大小を比べる値は, 列の値とは限らない
    ([rule(">=", 2, name="flag"), rule("in", [2, 5], name="other")],
     Learned([], [2, 5], [], False, False)),
    # 番号に変えた後と, 条件の結果で書き換えた後の種類は, 元の列の値ではない
    ([CODE, HOT], Learned(["1", "2"], [], [], False, False)),
    ([rule("==", 2, positive="y", negative="n"), HOT],
     Learned([], [2], [], False, False)),
    # 空の値を埋めると決めた値だけは, 学習した種類と分ける
    ([{"op": "impute", "columns": ["sky"], "strategy": "constant",
       "value": 0}, HOT], Learned(["2", "1"], [], ["0"], False, False)),
    ([{"op": "impute", "columns": ["sky"], "strategy": "most_frequent"}, HOT],
     Learned(["2", "1"], [], [], False, False)),
    ([{**TEXT, "to": "int"}, HOT], Learned(["2", "1"], [], [], False, True)),
    ([TEXT, LOWER, HOT], Learned(["2", "1"], [], [], False, True)),
], ids=["none", "scale", "kinds", "lag", "compare", "codes", "split", "fill",
        "frequent", "whole", "writing"])
def test_learned_values(
    steps: list[dict[str, Any]], expected: Learned
) -> None:
    """
    前処理に残っている, つなぎの列の値だけを読むことを確かめる関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        前処理の手順
    expected: Learned
        読むはずの値

    Returns
    ----------
    None
    """
    assert learned_values(fitted(steps, [2, 1, 2]), "sky") == expected
