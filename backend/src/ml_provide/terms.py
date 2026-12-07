"""
問題の設定の言葉 (行動の言い方と数え方) を結果の画面で使う形にする

ML-Quest の受け渡しの `terms` (action, unit) から, 行動しない行の言い方
(行動の言い方を否定にしたもの) を足した形を作る
"""

from typing import Any, Optional

import ml_quest

# 否定にするときの, 動詞の終わりの仮名から「ない」の前の仮名への替え方
# (五段活用)
GODAN = {
    "う": "わ", "く": "か", "ぐ": "が", "す": "さ", "つ": "た",
    "ぬ": "な", "ぶ": "ば", "む": "ま", "る": "ら",
}

# 「る」の前がこの仮名なら一段活用 (食べる, 見る の「べ」「み」)
ICHIDAN_BEFORE = frozenset(
    "いきぎしじちぢにひびぴみりえけげせぜてでねへべぺめれ"
)

# 否定にできないときの言い方
FALLBACK_NEGATIVE = "しない"


def negate(action: str) -> str:
    """
    行動の言い方 (動詞の終止形) を, 行動しない言い方にする関数

    Parameters
    ----------
    action: str
        行動の言い方 (例: 連絡する, 持っていく)

    Returns
    ----------
    negative: str
        行動しない言い方 (例: 連絡しない, 持っていかない). 仮名で終わらない
        など, 活用を決められない言い方は「しない」
    """
    # 「する」と「くる」は決まった形
    text = action.strip()
    if text.endswith("する"):
        negative = text[:-2] + "しない"
    elif text.endswith("くる"):
        negative = text[:-2] + "こない"
    elif text.endswith("る") and len(text) > 1 and (
        text[-2] in ICHIDAN_BEFORE
    ):
        # 一段活用 (食べる → 食べない)
        negative = text[:-1] + "ない"
    elif text and text[-1] in GODAN and (
        text[-1] != "る" or "぀" <= text[-2:-1] <= "ゟ"
    ):
        # 五段活用. 「る」の前が仮名でないもの (出る, 見る) は一段か五段か
        # 決められない
        negative = text[:-1] + GODAN[text[-1]] + "ない"
    else:
        negative = FALLBACK_NEGATIVE

    return negative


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
        action (行動の言い方), unit (数え方), negative (行動しない言い方.
        action があるときだけ). どれも答えていなければ None
    """
    # 意思決定の無い問題の古い答えは, ML-Quest が使わない
    found = {
        key: ml_quest.active_value(problem, f"action.terms.{key}")
        for key in ("action", "unit")
    }
    terms: dict[str, Any] = {
        key: text.strip() if isinstance(text, str) and text.strip()
        else None
        for key, text in found.items()
    }
    if not terms["action"] and not terms["unit"]:
        return None
    terms["negative"] = negate(terms["action"]) if terms["action"] else None

    return terms
