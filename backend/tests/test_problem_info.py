import ml_quest
import pytest
from ml_quest import example_problem
from samples import CLASSIFICATION_SAMPLE

from ml_provide.problem_files import problem_info


@pytest.mark.parametrize("kind", ["build", "learn"])
def test_what_follows_kind(kind: str) -> None:
    """
    何かを決める課題から種類を変えると, 結果の画面とシートに出す課題の
    情報に, 前に答えた「決めること」と行動の損得を含めないことを確かめる
    関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 何かを決める課題には決めることがある
    problem = example_problem(CLASSIFICATION_SAMPLE)
    info = problem_info(problem, None)
    assert info is not None
    assert info["kind"] == "decide"
    assert info["what"] == ml_quest.get_value(problem, "action.what")
    assert info["decision"] not in (None, "none")

    # 種類を変えると, 答えがファイルに残っていても出さない
    changed = ml_quest.answer(problem, "issue.kind", kind)
    assert ml_quest.get_value(changed, "action.what")
    assert ml_quest.get_value(changed, "action.decision")
    found = problem_info(changed, None)
    assert found == {
        **info, "kind": kind, "what": None, "decision": "none"
    }

    # 種類の問いを足す前に作った問題は, 今までどおり
    old = ml_quest.answer(problem, "issue.kind", None)
    assert problem_info(old, None) == {**info, "kind": None}


def test_broken_issue_is_ignored() -> None:
    """
    課題の形が崩れた問題でも, 結果の画面に出す値を作れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 手で書いて崩した課題 (辞書でない, 種類が文字でない)
    problem = example_problem(CLASSIFICATION_SAMPLE)
    for issue in ("解約", {"kind": ["build"], "pain": 3}):
        info = problem_info({**problem, "issue": issue}, None)
        assert info is not None
        assert info["kind"] is None and info["pain"] is None
