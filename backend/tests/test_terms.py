import pytest
from ml_quest import answer, example_problem

from ml_provide.chains import action_text
from ml_provide.terms import negate, terms_of


@pytest.mark.parametrize("action, negative", [
    ("連絡する", "連絡しない"),
    ("チェックする", "チェックしない"),
    ("持っていく", "持っていかない"),
    ("買う", "買わない"),
    ("渡す", "渡さない"),
    ("遊ぶ", "遊ばない"),
    ("食べる", "食べない"),
    ("あげる", "あげない"),
    ("来る", "しない"),
    ("見る", "しない"),
    ("とる", "とらない"),
    ("来る人", "しない"),
])
def test_negate(action: str, negative: str) -> None:
    """
    行動の言い方を, 行動しない言い方にする規則を確かめる関数

    Parameters
    ----------
    action: str
        行動の言い方
    negative: str
        行動しない言い方 (決められない言い方は「しない」)

    Returns
    ----------
    None
    """
    assert negate(action) == negative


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
    problem = answer(problem, "action.terms.action", " 発注する ")
    assert terms_of(problem) == {"action": "発注する", "unit": None,
                                 "negative": "発注しない"}
    problem = answer(problem, "action.terms.unit", "品")
    assert terms_of(problem) == {"action": "発注する", "unit": "品",
                                 "negative": "発注しない"}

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
    terms = {"action": "連絡する", "unit": "人", "negative": "連絡しない"}
    for kind in ("select", "triage"):
        assert action_text("True", kind, terms) == "連絡する"
        assert action_text("False", kind, terms) == "連絡しない"
        assert action_text("", kind, terms) is None
    assert action_text("3", "quantity", terms) == "3 足す"

    # 否定を決められなければ「しない」. 言葉が無ければ今のまま
    assert action_text("False", "select", {"action": "見る"}) == "しない"
    assert action_text("True", "select", None) == "選ぶ"
    assert action_text("False", "triage", {"unit": "人"}) == "回さない"
