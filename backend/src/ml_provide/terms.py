"""
問題の設定の言葉 (行動の言い方と数え方) を結果の画面で使う形にする

ML-Quest の受け渡しの `terms` (action, unit) から, 行動しない行の言い方
(行動の言い方を否定にしたもの) を足した形を作る
"""

from typing import Any, Optional

import ml_quest

# 五段活用の語尾から「ない」の前の仮名 (「る」は一段か五段か決められない
# ので含めない)
GODAN = {
    "う": "わ", "く": "か", "ぐ": "が", "す": "さ", "つ": "た",
    "ぬ": "な", "ぶ": "ば", "む": "ま",
}

# 行動の言い方の頭に書く助詞 (結論の文の「n 人に連絡する」の「に」. ML-Quest
# が問いの説明と確認に使う組を読む)
PARTICLES = ml_quest.TERMS_PARTICLES

# 丁寧の形 (ます, です) は否定にしない
POLITE = ("ます", "です")


def verb_of(action: str) -> str:
    """
    行動の言い方から, 頭の助詞を除いた動詞の部分を返す関数

    Parameters
    ----------
    action: str
        行動の言い方 (助詞から書く. 例: に連絡する, を発注する)

    Returns
    ----------
    verb: str
        助詞を除いた部分 (例: 連絡する, 発注する). 助詞が無いか, 除くと 1 文字
        しか残らない言い方 (とる) はそのまま
    """
    text = action.strip()
    verb = text[1:] if text[:1] in PARTICLES and len(text) > 2 else text

    return verb


def is_sahen_base(char: str) -> bool:
    """
    「する」の前の 1 文字が, 漢字かカタカナ (サ変) かを返す関数

    Parameters
    ----------
    char: str
        1 文字

    Returns
    ----------
    found: bool
        漢字かカタカナ (長音の「ー」を含む) なら True
    """
    code = ord(char)
    kanji = 0x4E00 <= code <= 0x9FFF or char == "々"
    katakana = 0x30A0 <= code <= 0x30FF
    found = kanji or katakana

    return found


def negate(action: str) -> Optional[str]:
    """
    行動の言い方 (動詞の終止形) を, 行動しない言い方にする関数

    確実に作れるときだけ返す. 「る」で終わる動詞 (送る, 入れる, 見る) は
    一段か五段か決められないので None

    Parameters
    ----------
    action: str
        行動の言い方 (例: 連絡する, 持っていく)

    Returns
    ----------
    negative: Optional[str]
        行動しない言い方 (例: 連絡しない, 持っていかない). 作れなければ None
    """
    text = action.strip()
    negative: Optional[str] = None
    if text.endswith(POLITE) or len(text) < 2:
        negative = None
    elif text.endswith("する"):
        # サ変は前が漢字かカタカナのときだけ (こする, さする は五段)
        if len(text) > 2 and is_sahen_base(text[-3]):
            negative = text[:-2] + "しない"
    elif text.endswith("来る"):
        negative = text[:-2] + "来ない"
    elif text.endswith(("てくる", "でくる")):
        negative = text[:-2] + "こない"
    elif text[-1] in GODAN:
        negative = text[:-1] + GODAN[text[-1]] + "ない"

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
    verb = verb_of(terms["action"]) if terms["action"] else None
    terms["verb"] = verb
    terms["negative"] = negate(verb) if verb else None

    return terms
