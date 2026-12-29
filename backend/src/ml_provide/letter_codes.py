"""
推論に渡された表の文字コードを決める処理

Windows の Excel は, CSV を cp932 (Shift_JIS) で保存することがある. UTF-8 と決めて
読むと, 学習には使えた表でも推論で止まる
"""
from pathlib import Path

from ml_eda.loaders import guess_encoding

# 文字コードの推定に使うバイト数
GUESSED = 64 * 1024

# どの文字コードでも読めないときに guess_encoding が返すもの. 必ず読めるが, 日本語は
# 化ける
UNKNOWN = "latin-1"

# 断る理由 (画面の文)
UNREADABLE = (
    "読めない文字があります。UTF-8 か Shift_JIS で保存し直してください。"
)


def encoding_of(path: Path) -> str:
    """
    表のファイルの文字コードを決める関数

    英数字だけの所はどの文字コードでも同じなので, 英数字でない字が初めて出る所から
    推定する

    Parameters
    ----------
    path: Path
        CSV か TSV のファイル

    Returns
    ----------
    encoding: str
        ファイルの全体を読める文字コード (UTF-8 は, 先頭の印を除いて読むもの)

    Raises
    ----------
    ValueError
        読めない文字がある場合 (化けた値で推論しないように断る)
    """
    raw, start = path.read_bytes(), 0
    if can_read(raw, "utf-8"):
        return "utf-8-sig"
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as error:
        start = error.start
    head = raw[start:start + GUESSED]

    # UTF-8 で 3 バイト以上の字 (日本語など) は, ほかの文字コードの文を UTF-8 で読ん
    # でもほとんど出ない. 読めない字より多ければ, 壊れた字の混ざった UTF-8
    text = head.decode("utf-8", errors="replace")
    broken = text.count("\ufffd")
    kept = sum(letter >= "\u0800" for letter in text) - broken
    if kept > broken:
        raise ValueError(UNREADABLE)

    # guess_encoding は, 途中で切れた字に備えて末尾の 3 バイトまでを除いて試す. ファイ
    # ルの終わりにだけある字も見せるように, 終わりまで入っていれば改行を足す
    ended = start + GUESSED >= len(raw)
    encoding: str = guess_encoding(head + b"\n" * 3 if ended else head)
    if encoding == UNKNOWN or not can_read(raw, encoding):
        raise ValueError(UNREADABLE)

    return encoding


def can_read(raw: bytes, encoding: str) -> bool:
    """
    ファイルの全体を, その文字コードで読めるかを返す関数

    Parameters
    ----------
    raw: bytes
        ファイルの中身
    encoding: str
        文字コード

    Returns
    ----------
    fits: bool
        読めない文字が無ければ True
    """
    try:
        raw.decode(encoding)
    except UnicodeDecodeError:
        return False

    return True
