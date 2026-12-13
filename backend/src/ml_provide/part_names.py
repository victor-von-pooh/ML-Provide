"""
段に分けた問題の段の呼び方 (frontend の lib/chain.ts の partTitle と同じ形)
"""


def part_title(index: int, name: str) -> str:
    """
    段の呼び方を返す関数 (「2 段目「傘」」. 名前が既定の「<段の順> 段目」なら
    「1 段目」のように名前を付けない. 「1 段目「1 段目」」と番号が 2 つ並ぶ
    のを避けるため)

    Parameters
    ----------
    index: int
        段の順 (0 から)
    name: str
        段の名前

    Returns
    ----------
    title: str
        段の呼び方
    """
    order = f"{index + 1} 段目"
    title = order if name == order else f"{order}「{name}」"

    return title
