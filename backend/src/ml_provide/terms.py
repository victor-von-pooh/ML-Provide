"""
問題の設定の言葉 (行動の言い方と数え方) を結果の画面で使う形にする

ML-Quest の受け渡しの `terms` (action, unit) から, 行動しない行の言い方
(行動の言い方を否定にしたもの) を足した形を作る. 動詞の部分と否定の決まり
は ML-Quest の `verb_of` と `negate` を呼ぶ (学習・評価の段階と同じ言い方に
するため)
"""

from typing import Any, Optional

import ml_quest

# 行動の言い方の頭に書く助詞 (結論の文の「n 人に連絡する」の「に」. ML-Quest
# が問いの説明と確認に使う組を読む)
PARTICLES = ml_quest.TERMS_PARTICLES


def terms_of(problem: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    問題の設定から, 結果の画面で使う問題の言葉を作る関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (段に分けた問題は最終の答えを決める段を取り出したもの)

    Returns
    ----------
    terms: Optional[dict[str, Any]]
        action (行動の言い方. 助詞から書いたまま), unit (数え方), loss_unit
        (損得の値の単位), verb (助詞を除いた動詞の部分. 表の行動の列に
        使う), negative (verb を否定にしたもの. 確実に作れるときだけ. 作れ
        なければ None). どれも答えていなければ None
    """
    # 意思決定の無い問題の古い答えは, ML-Quest が使わない
    found = {
        key: ml_quest.active_value(problem, f"action.terms.{key}")
        for key in ("action", "unit", "loss_unit")
    }
    terms: dict[str, Any] = {
        key: text.strip() if isinstance(text, str) and text.strip()
        else None
        for key, text in found.items()
    }
    # 助詞だけの答えは, 答えが無いのと同じ
    if terms["action"] and (
        len(terms["action"]) == 1 and terms["action"] in PARTICLES
    ):
        terms["action"] = None
    if not any(terms.values()):
        return None
    verb = ml_quest.verb_of(terms["action"]) if terms["action"] else None
    terms["verb"] = verb
    terms["negative"] = ml_quest.negate(verb) if verb else None

    return terms
