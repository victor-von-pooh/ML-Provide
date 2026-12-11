from typing import Optional

import pytest
from ml_quest import answer, example_problem

from ml_provide.chains import action_text
from ml_provide.terms import negate, terms_of, verb_of


@pytest.mark.parametrize("action, negative", [
    # サ変 (前が漢字かカタカナ)
    ("連絡する", "連絡しない"),
    ("発注する", "発注しない"),
    ("チェックする", "チェックしない"),
    ("メールする", "メールしない"),
    # 来る, てくる, でくる
    ("来る", "来ない"),
    ("持ってくる", "持ってこない"),
    ("読んでくる", "読んでこない"),
    # 五段 (う く ぐ す つ ぬ ぶ む)
    ("書く", "書かない"),
    ("持っていく", "持っていかない"),
    ("買う", "買わない"),
    ("泳ぐ", "泳がない"),
    ("渡す", "渡さない"),
    ("待つ", "待たない"),
    ("死ぬ", "死なない"),
    ("遊ぶ", "遊ばない"),
    ("読む", "読まない"),
    # 作れないもの (る で終わる, 丁寧の形, 前が仮名のする, 平仮名のくる)
    ("送る", None),
    ("入れる", None),
    ("見る", None),
    ("食べる", None),
    ("かえる", None),
    ("はいる", None),
    ("つくる", None),
    ("おくる", None),
    ("くる", None),
    ("します", None),
    ("連絡します", None),
    ("です", None),
    ("こする", None),
    ("さする", None),
    ("する", None),
    ("", None),
])
def test_negate(action: str, negative: Optional[str]) -> None:
    """
    行動の言い方を, 行動しない言い方にする規則を確かめる関数

    Parameters
    ----------
    action: str
        行動の言い方
    negative: Optional[str]
        行動しない言い方 (確実に作れなければ None)

    Returns
    ----------
    None
    """
    assert negate(action) == negative


@pytest.mark.parametrize("action, verb", [
    ("に連絡する", "連絡する"),
    ("を発注する", "発注する"),
    ("へ送る", "送る"),
    ("に傘を持っていく", "傘を持っていく"),
    ("連絡する", "連絡する"),
    ("とる", "とる"),
    ("と話す", "話す"),
    ("で売る", "売る"),
    ("を見る", "見る"),
    (" に連絡する ", "連絡する"),
])
def test_verb_of(action: str, verb: str) -> None:
    """
    行動の言い方から, 頭の助詞を除いた動詞の部分を取り出す規則を確かめる
    関数

    Parameters
    ----------
    action: str
        行動の言い方
    verb: str
        助詞を除いた部分

    Returns
    ----------
    None
    """
    assert verb_of(action) == verb


def test_terms_of() -> None:
    """
    問題の設定から言葉を作り, 意思決定の無い問題では作らないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 答えていなければ無い. 片方だけでも作る (否定は行動の言い方から)
    problem = example_problem("総菜を作る量")
    assert terms_of(problem) is None
    problem = answer(problem, "action.terms.action", " を発注する ")
    assert terms_of(problem) == {"action": "を発注する", "unit": None,
                                 "loss_unit": None, "verb": "発注する",
                                 "negative": "発注しない"}
    # 否定を作れない言い方は negative が None
    unsure = answer(problem, "action.terms.action", "に送る")
    assert terms_of(unsure) == {"action": "に送る", "unit": None,
                                "loss_unit": None, "verb": "送る",
                                "negative": None}
    problem = answer(problem, "action.terms.unit", "品")
    assert terms_of(problem) == {"action": "を発注する", "unit": "品",
                                 "loss_unit": None, "verb": "発注する",
                                 "negative": "発注しない"}
    # 損の単位も読む (損の単位だけの答えでも作る)
    problem = answer(problem, "action.terms.loss_unit", " 円 ")
    found = terms_of(problem)
    assert found is not None and found["loss_unit"] == "円"
    alone = answer(example_problem("総菜を作る量"), "action.terms.loss_unit",
                   "円")
    assert terms_of(alone) == {"action": None, "unit": None,
                               "loss_unit": "円", "verb": None,
                               "negative": None}

    # 意思決定しないと答えた問題は使わない
    quiet = answer(problem, "action.decision", {"type": "none"})
    assert terms_of(quiet) is None


def test_action_text_with_terms() -> None:
    """
    行動の言い方があれば, 選ぶか回すかの答えをその言い方にし, 量を足す型は
    変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    terms = {"action": "に連絡する", "unit": "人", "verb": "連絡する",
             "negative": "連絡しない"}
    for kind in ("select", "triage"):
        assert action_text("True", kind, terms) == "連絡する"
        assert action_text("False", kind, terms) == "連絡しない"
        assert action_text("", kind, terms) is None
    assert action_text("3", "quantity", terms) == "3 足す"

    # 否定を作れなければ, 肯定も含めて全て今の言葉のまま (表の中でそろえる)
    unsure = {"action": "に送る", "unit": "人", "verb": "送る",
              "negative": None}
    assert action_text("True", "select", unsure) == "選ぶ"
    assert action_text("False", "select", unsure) == "選ばない"
    assert action_text("True", "triage", unsure) == "回す"
    assert action_text("True", "select", None) == "選ぶ"
    assert action_text("False", "triage", {"unit": "人"}) == "回さない"


def test_terms_of_particles() -> None:
    """
    助詞だけの答えは答えが無いのと同じに扱い, 助詞から始まる答えは動詞の
    部分を取り出し, 助詞なしで助詞の文字から始まる語は助詞と読むことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 助詞だけ (後ろが空) は答えが無い. 数え方があれば数え方だけ
    problem = example_problem("総菜を作る量")
    for text in ("に", " を ", "で", "へ", "と", "の"):
        only = answer(problem, "action.terms.action", text)
        assert terms_of(only) is None
        assert terms_of(answer(only, "action.terms.unit", "品")) == {
            "action": None, "unit": "品", "loss_unit": None, "verb": None,
            "negative": None}

    # 助詞つきの答えは, 助詞を除いた動詞の部分と否定
    sell = answer(problem, "action.terms.action", "で売る")
    assert terms_of(sell) == {"action": "で売る", "unit": None,
                              "loss_unit": None, "verb": "売る",
                              "negative": None}
    # 「の」は数の後ろに目的語を続ける言い方 (30 本の要旨を読む)
    gist = terms_of(answer(problem, "action.terms.action", "の要旨を読む"))
    assert gist is not None and gist["verb"] == "要旨を読む"
    look = terms_of(answer(problem, "action.terms.action", "を見る"))
    assert look is not None and look["verb"] == "見る"
    assert look["negative"] is None
    talk = terms_of(answer(problem, "action.terms.action", "と話す"))
    assert talk is not None
    assert talk["verb"] == "話す" and talk["negative"] == "話さない"

    # 助詞なしで助詞の文字から始まる語は, 助詞と読む (にんじんを買う)
    carrot = terms_of(answer(problem, "action.terms.action", "にんじんを買う"))
    assert carrot is not None and carrot["verb"] == "んじんを買う"
