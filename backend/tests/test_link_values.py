"""
段をつないだ推論で, 前の段の予測を, 次の段が学習した書き方と型で渡すことの
テスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_eda import STEPS
from test_api import client  # noqa: F401
from test_chains import PROBLEM_ID
from test_class_words import save_chain, write_stage

from ml_provide.link_values import (
    Learned,
    Link,
    LinkError,
    learned_values,
    linked_values,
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
            target=target, info={"target": target}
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
    found, reasons = linked_values(before, after, rows, LINK)

    return found.tolist(), reasons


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
    ([1.0, 2.0], [TEXT, HOT], [1.0, 2.0]),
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
    ([LOWER], [rule("==", "Hare", name="flag"), LOWER, HOT], None,
     ["ame", "Hare"]),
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
     [0, 1]),
], ids=["kinds", "condition", "flag", "codes", "code-table", "both",
        "learned", "learned-one", "full", "full-one", "same", "split",
        "split-table", "split-codes", "split-code-table"])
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
    ([rule("==", 2)], [1, 2], None, [1, 2]),
    ([rule("!=", 1)], [1, 2], None, [1, 2]),
    ([rule("==", 1)], [0, 1], None, [0, 1]),
    ([rule("==", "02")], ["01", "02"], None, ["01", "02"]),
    # 数の書き方だけが違う
    ([], [1, 2], ["1.0", "2.0"], ["1.0", "2.0"]),
    ([], [1, 2], ["01", "02"], ["01", "02"]),
    ([{**TEXT, "to": "int"}], [1.0, 2.0], None, [1, 2]),
    ([{**TEXT, "to": "int"}], [1.5, 2.5], None, [1.5, 2.5]),
    ([{**TEXT, "to": "int"}], [False, True], None, [False, True]),
], ids=["equal", "not", "same", "zeros", "text-table", "zeros-table", "whole",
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


@pytest.mark.parametrize(("first", "second", "values", "learned", "reason"), [
    # 文字の答えを, 数として学習した列に渡せない
    ([], [rule(">=", 500)], ["低", "高"], [100, 900],
     "この列を数か真偽の値として学習した"),
    ([], [rule("==", 2)], ["低", "高"], [1, 2],
     "この列を数か真偽の値として学習した"),
    ([], [SCALE], ["低", "高"], [100, 900],
     "この列を数か真偽の値として学習した"),
    # 前の段が値を 2 つに分けていると, 元の値に戻せない
    ([rule(">=", 500)], [SCALE], [100, 500, 900], None,
     "「sky」の値を前処理の条件で 2 つに分けて"),
    ([rule(">=", 500)], [], [100, 500, 900], None,
     "「sky」の値を前処理の条件で 2 つに分けて"),
    ([rule(">=", 500)], [HOT], [100, 500, 900], None,
     "「1」が、2 段目「傘」が別々の種類として学習した値 (500、900) の"),
    ([rule("==", 3)], [HOT], [1, 2, 3], None,
     "「0」が、2 段目「傘」が別々の種類として学習した値 (1、2) の"),
    # 0 と 1 が, 元の値と分けた後の答えのどちらとも読めて, 意味が逆になる
    ([rule("==", 0)], [HOT], [0, 1], None,
     "「sky」の値を前処理の条件で 2 つに分けて"),
    # 分けた後の 1 が, 次の段の条件の 1 と同じとは限らない
    ([rule("==", 3)], [rule("==", 1)], [1, 2, 3], None,
     "「sky」の値を前処理の条件で 2 つに分けて"),
    # 型か表記を変えた後の種類からは, 分ける前の値が分からない
    ([rule("==", "２")], [LOWER, HOT], ["１", "２"], None,
     "「sky」の値を前処理の条件で 2 つに分けて"),
    # 次の段が 2 通りの書き方を別の種類として学習している
    ([LOWER], [HOT], ["Hare", "HARE", "Ame"], None,
     "「hare」が、2 段目「傘」が別々の種類として学習した値 (Hare、HARE) の"),
    ([LOWER], [{**HOT, "max_categories": 3}], ["Hare", "HARE", "Ame"],
     ["Hare", "HARE", "ame"],
     "「hare」が、2 段目「傘」が別々の種類として学習した値 (Hare、HARE) の"),
    # 前処理では説明できない書き方の違い
    ([], [HOT], ["hare", "ame"], ["Hare", "Ame"],
     "(ame、hare) が、2 段目「傘」が学習した値 (Hare、Ame) のどれとも"),
    ([], [{**HOT, "max_categories": 2}], ["hare", "ame"], ["Hare", "Ame"],
     "(ame、hare) が、2 段目「傘」が学習した値 (Hare、Ame) のどれとも"),
    ([], [CODE], ["晴", "雨"], ["晴", "雨天"],
     "(雨) が、2 段目「傘」が学習した値 (晴、雨天) のどれとも"),
    ([], [{"op": "impute", "columns": ["sky"], "strategy": "most_frequent"},
          HOT], [1, 2], [0, 1], "(2) が、2 段目「傘」が学習した値 (0、1) の"),
    # 1 と 01 は別のクラス
    ([], [HOT], ["1", "01"], ["1.0"], "(01、1) が、2 段目「傘」が学習した値"),
    # 学習していない種類が, ほかの行の過去の値にも入る
    ([], [LAG, HOT], [1, 2, 3], [1, 2], "(3) が、2 段目「傘」が学習した値"),
    # 条件がどの答えでも同じになる
    ([], [rule("==", "Hare")], ["hare", "ame"], ["Hare", "Ame"],
     "前処理の後の値が同じになります"),
    ([], [rule("==", 3)], [1, 2], [1, 2, 3], "前処理の後の値が同じになります"),
    ([], [rule("==", "Hare", "filter_rows"), DROP], ["hare", "ame"],
     ["Hare", "Ame"], "前処理の後の値が同じになります"),
    # 種類の一覧に番号と同じ 0 があっても, 2 つとも読める元の値で確かめる
    ([CODE], [LOWER, HOT], ["Hare", "HARE"], ["Hare", "0"],
     "前処理の後の値が同じになります"),
], ids=["compare", "equal", "scale", "split", "split-plain", "split-kinds",
        "split-number", "split-swapped", "split-condition", "split-changed",
        "either", "either-full", "case", "case-full", "partly", "frequent",
        "twins", "lagged", "never", "missing", "none-left", "merged"])
def test_values_that_cannot_be_passed(
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    values: list[Any], learned: Optional[list[Any]], reason: str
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
    assert text.endswith(
        "にそろえて 2 段目「傘」を学習し直すと、つなげます。"
    )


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
    次の段が学習していない種類の行だけ, 空にして予測しないことを確かめる関数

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
        {"1": 1, "2": 2}.get(one) for one in given
    ]
    assert {type(one) for one in found} == {int, float}
    text = ("1 段目「天気」の予測「3」は、2 段目「傘」が学習した「sky」の値 "
            "(1、2) に無いので、予測していません。")
    assert reasons == [text if one == "3" else None for one in given]


def test_codes_are_passed_when_names_make_no_difference() -> None:
    """
    元の値ではどの答えも同じになる条件なら, 学習のときの番号で渡すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found, _ = passed([CODE], [rule(">=", 1)], [1, 2], [0, 1])
    assert found == [0, 1]
    found, _ = passed([CODE], [rule(">=", 2)], [1, 2])
    assert found == [1, 2]


def test_zero_led_kind_is_not_merged() -> None:
    """
    1 と 01 を別のクラスとして答える段から, 1 だけを学習した段に, 01 を 1 と
    して渡さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found, reasons = passed([], [HOT], ["1", "01"], ["1"])
    assert pd.isna(found[0]) and found[1] == "1"
    assert reasons[0] is not None and "予測「01」は" in reasons[0]
    assert reasons[1] is None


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
        assert linked_values(before, after, values, link)[0].tolist() == [1, 0]
    with pytest.raises(LinkError):
        linked_values(before, after, values, LINK)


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
    assert linked_values(before, after, blank, LINK)[0] is blank
    split = fitted([rule("==", 2)], [1, 2], "sky")
    unused = fitted([DROP], [1, 2])
    given = pd.Series(["0", "1"])
    assert linked_values(split, unused, given, LINK) == (given, [None, None])
    before.form = "column"
    values = pd.Series([0.5, 1.5])
    for steps in ([], [SCALE], [rule(">=", 2)]):
        after = fitted(steps, [1, 2])
        assert linked_values(before, after, values, LINK)[0] is values


@pytest.mark.parametrize(("steps", "learned", "shown"), [
    ([HOT], [1, 1, 2], "(1、2)"),
    ([rule("==", "高")], ["低", "高"], "(高)"),
], ids=["kinds", "words"])
def test_numbers_are_not_passed_as_kinds(
    steps: list[dict[str, Any]], learned: list[Any], shown: str
) -> None:
    """
    前の段が予測した数を, 種類として学習した次の段に渡さないことを確かめる
    関数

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
        linked_values(before, after, pd.Series([1.0, 1.7]), LINK)
    text = str(caught.value)
    assert f"決まった種類の値 {shown} として学習しています。" in text
    assert text.endswith("数のまま使う前処理で学習し直すと、つなげます。")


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


def chained(
    api: TestClient, root: Path, home: Path, frame: pd.DataFrame,
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    weight: list[list[float]], bias: list[float]
) -> Any:
    """
    x から sky を当てる段と, sky から傘が要るかを当てる段をつないで推論する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    home: Path
        ML-Pathfinder の保存場所
    frame: pd.DataFrame
        x, sky, label の表 (sky の答えは x の 1.5 と 2.5 で変わる)
    first: list[dict[str, Any]]
        1 段目の sky の前処理
    second: list[dict[str, Any]]
        2 段目の sky の前処理
    weight: list[list[float]]
        2 段目の重み
    bias: list[float]
        2 段目の切片

    Returns
    ----------
    response: Any
        段をつないだ推論の返事
    """
    kinds = frame["sky"].nunique()
    weather = write_stage(api, root / "weather", frame, {
        "target": "sky",
        "steps": [{"op": "drop_columns", "columns": ["label"]}, *first],
    }, [[0.0], [8.0], [16.0]][:kinds], [0.0, -12.0, -32.0][:kinds])
    umbrella = write_stage(api, root / "umbrella", frame, {
        "target": "label",
        "steps": [{"op": "drop_columns", "columns": ["x"]}, *second],
    }, weight, bias)
    save_chain(home, {"sky": str(frame["sky"].iloc[-1]), "label": "要る"})
    source = root / "given.csv"
    frame.to_csv(source, index=False)
    response = api.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })

    return response


@pytest.mark.parametrize(("names", "first", "step"), [
    ((1, 2), [], rule("==", 2)),
    ((1, 2), [], rule(">=", 2)),
    ((False, True), [], rule("==", True)),
    # (クラスは名前の順に並ぶ)
    (("HARE", "Snow"), [LOWER], rule("==", "Snow")),
], ids=["equal", "least", "bool", "writing"])
def test_chain_meets_the_condition(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    names: tuple[Any, Any], first: list[dict[str, Any]], step: dict[str, Any]
) -> None:
    """
    次の段がつなぎの列に条件をかけていても, 本当の値を渡したときと同じ答えに
    なることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    names: tuple[Any, Any]
        つなぎの列の値
    first: list[dict[str, Any]]
        1 段目の sky の前処理
    step: dict[str, Any]
        2 段目の条件

    Returns
    ----------
    None
    """
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame({
        "x": x, "sky": [names[int(item)] for item in x > 1.5],
        "label": np.where(x > 1.5, "要る", "要らない"),
    })
    response = chained(client, tmp_path, pathfinder_home, frame, first,
                       [step], [[-5.0], [5.0]], [2.5, -2.5])
    assert response.status_code == 201, response.text
    rows = client.get(
        f"/api/results/{response.json()['id']}/rows?limit=100"
    ).json()["rows"]
    assert [row["prediction"] for row in rows] == list(frame["label"])


def test_chain_skips_only_the_unlearned_kind(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    2 段目が学習していない種類を 1 段目が答えた行だけ, 予測せずに理由を書く
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    # 2 段目の学習では, 正解が空の雪の行を使わない
    x = np.linspace(0, 3, 40)
    sky = np.where(x > 2.5, "3雪", np.where(x > 1.5, "2雨", "1晴"))
    label = np.where(x > 1.5, "要る", "要らない").astype(object)
    label[x > 2.5] = None
    frame = pd.DataFrame({"x": x, "sky": sky, "label": label})
    response = chained(client, tmp_path, pathfinder_home, frame, [], [HOT],
                       [[-5.0, 5.0], [5.0, -5.0]], [0.0, 0.0])
    assert response.status_code == 201, response.text
    place = f"/api/results/{response.json()['id']}"
    rows = client.get(f"{place}/rows?limit=100").json()["rows"]
    unseen = [row for row in rows if row["status"] == "skipped"]
    assert len(unseen) == int((x > 2.5).sum())
    assert {row["reason"] for row in unseen} == {
        "1 段目「天気」の予測「3雪」は、2 段目「傘」が学習した「sky」の値 "
        "(1晴、2雨) に無いので、予測していません。"
    }
    assert all(row["prediction"] is None for row in unseen)
    assert {row["prediction"] for row in rows if row["status"] == "ok"} == {
        "要る", "要らない"
    }


def test_chain_refuses_values_of_another_kind(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    1 段目の答えを 2 段目が学習した値にできなければ, 結果を作らずに, 段と列の
    名前を伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame({
        "x": x, "sky": np.where(x > 1.5, 900, 100),
        "label": np.where(x > 1.5, "要る", "要らない"),
    })
    response = chained(client, tmp_path, pathfinder_home, frame,
                       [rule(">=", 500)], [SCALE], [[-5.0], [5.0]],
                       [0.0, 0.0])
    assert response.status_code == 400
    assert response.json()["detail"] == (
        "1 段目「天気」の予測を、2 段目「傘」の入力の列「sky」に渡せません。"
        "1 段目「天気」は、「sky」の値を前処理の条件で 2 つに分けてから学習"
        "しているので、答えを元の値に戻せません。「sky」の値の書き方を 1 段目"
        "「天気」の答え (0、1) にそろえて 2 段目「傘」を学習し直すと、つなげます。"
    )
    assert client.get("/api/results").json() == []
