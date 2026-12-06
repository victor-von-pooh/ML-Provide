from ml_provide.sentences import inner


def test_inner() -> None:
    # 句点で閉じた文は句点を外し, 閉じていない文はそのまま返す
    assert inner("読めません。") == "読めません"
    assert inner("読めません") == "読めません"
    assert inner(ValueError("壊れています。")) == "壊れています"
    # 空の文は理由が不明と書く
    assert inner("") == "理由は不明"
    assert inner(ValueError()) == "理由は不明"
