from pathlib import Path

import pytest

from ml_provide.letter_codes import GUESSED, encoding_of

# 「表」と「ソ」は, cp932 の 2 バイト目が \\ と同じ
WORDS = "表面①ソケット傷"

# 日本語が初めて出る位置 (先頭, 1 文字が 64 KB の境目にかかる所, 64 KB より後ろ)
LEADS = (0, GUESSED - 1, GUESSED + 5000)


@pytest.mark.parametrize("lead", LEADS)
@pytest.mark.parametrize("after", (1, 9000))
def test_letters_are_read(tmp_path: Path, lead: int, after: int) -> None:
    """
    日本語がどこから始まっても, 保存したときの文字に戻る文字コードになることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    lead: int
        日本語が初めて出る位置
    after: int
        日本語の行の数

    Returns
    ----------
    None
    """
    path = tmp_path / "table.csv"
    text = "x" * lead + f"{WORDS}\n" * after
    for code in ("utf-8", "utf-8-sig", "cp932"):
        path.write_bytes(text.encode(code))
        assert path.read_text(encoding=encoding_of(path)) == text


@pytest.mark.parametrize("text", ("", "a,b\n1,2\n", "傷", "a,傷\n", "ﾐｶﾝ\n"))
def test_short_tables_are_read(tmp_path: Path, text: str) -> None:
    """
    空の表, 英数字だけの表, 日本語が 1 文字だけの表, 半角カナだけの表も, 保存したとき
    の文字に戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    text: str
        表の中身

    Returns
    ----------
    None
    """
    path = tmp_path / "table.csv"
    for code in ("utf-8", "cp932"):
        path.write_bytes(text.encode(code))
        assert path.read_text(encoding=encoding_of(path)) == text


@pytest.mark.parametrize("lead", LEADS)
@pytest.mark.parametrize("code", ("utf-8", "cp932"))
def test_broken_letter_is_refused(
    tmp_path: Path, code: str, lead: int
) -> None:
    """
    壊れた字が 1 つでもある表は, 化けたまま読まずに直し方を伝えて断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    code: str
        壊れた字のほかの文字コード
    lead: int
        日本語が初めて出る位置

    Returns
    ----------
    None
    """
    path = tmp_path / "table.csv"
    lines = f"{WORDS}\n".encode(code)
    # 1 文字の途中で行が終わる
    for after in (1, 9000):
        path.write_bytes(b"x" * lead + lines * after + lines[:1] + b"\n" + lines)
        with pytest.raises(ValueError, match="Shift_JIS"):
            encoding_of(path)
