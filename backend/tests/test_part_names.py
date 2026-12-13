"""
段の呼び方 (part_names) のテスト
"""
from ml_provide.part_names import part_title


def test_part_title() -> None:
    """
    段を「2 段目「傘」」の形で呼び, 名前が既定の「N 段目」なら番号だけに
    することを確かめる関数 (frontend の partTitle と同じ形)

    Returns
    ----------
    None
    """
    assert part_title(1, "傘") == "2 段目「傘」"
    assert part_title(0, "1 段目") == "1 段目"
    # 既定の名前でも段の順と違えば名前を付ける
    assert part_title(1, "1 段目") == "2 段目「1 段目」"
