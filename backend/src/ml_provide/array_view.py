"""
数値の配列の 1 つの切り口を, 画面で描く辞書にする. 形は ML-Studio の
共通の部品 (配列の表示) が描くもので, 推論の段階のバックエンドも同じ形で
返す

- form: 常に array
- shape: 元の配列の形 (チャンネル, 空間の軸...). 間引く前の形
- channels: チャンネルの名前
- view: 空間が 1 次元なら line, 2 次元以上なら grid
- slice: 空間が 3 次元以上のとき, 見せる 2 軸より前の軸の位置. それ未満は
  None
- values: line は値の並び, grid は行の並び. 長い辺は SIDE_LIMIT までに
  間引いた値 (有限でない値は None). 音の波形では, とびとびの値の代わりに,
  区間ごとの最小と最大
- min, max: 見せているチャンネルの全体 (全ての切り口, 間引く前) の最小と
  最大. 切り口を動かしても色の範囲が変わらないようにするため. 有限の値が
  無ければ None
- reduced: 間引いたか
- part: 複素数の配列だけにあり, 見せているのが大きさ (magnitude) か位相
  (phase) か. 複素数には大小が無く 1 つの色では表せないので, 元の
  チャンネルごとに大きさ, 位相の順の 2 つのチャンネルに分けて見せる
  (channels は分けた後の名前で, shape は元の配列の形). 位相は値が -π から π の
  ラジアンで, 並べた図を同じ色で比べられるように min と max は常に -π と π.
  大きさの min は常に 0 (大きさが一定の波で, 丸めの誤差が模様に見えないように)
"""
import math
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from ml_eda import polar_channels

# 複素数の配列の 1 つのチャンネルを分けた, 見せるチャンネルの並び
PARTS = ("magnitude", "phase")

# 画面へ送る値の, 1 辺の長さの上限 (これを超える辺は間引く)
SIDE_LIMIT = 256

# 値を送るときの有効数字 (float32 で意味のある桁)
DIGITS = 7


def parse_slice(text: Optional[str]) -> list[int]:
    """
    切り口の指定の文字 (「3,0」) を整数の並びにする関数

    Parameters
    ----------
    text: Optional[str]
        カンマで区切った軸の位置. 無ければ空

    Returns
    ----------
    picked: list[int]
        軸の位置の並び

    Raises
    ----------
    ValueError
        整数でない値がある場合
    """
    # 空の指定は軸が無いのと同じ
    picked: list[int] = []
    if text is None or text.strip() == "":
        return picked
    for part in text.split(","):
        try:
            picked.append(int(part.strip()))
        except ValueError as error:
            raise ValueError(
                f"切り口の指定 {text} は、軸の位置を整数で並べてください "
                "(例: 3,0)。"
            ) from error

    return picked


def finite_range(
    values: np.ndarray
) -> tuple[Optional[float], Optional[float]]:
    """
    有限の値の最小と最大を返す関数

    Parameters
    ----------
    values: np.ndarray
        値

    Returns
    ----------
    low_high: tuple[Optional[float], Optional[float]]
        最小と最大. 有限の値が無ければ (None, None)
    """
    # 有限でない値は範囲に数えない
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    low_high = (float(finite.min()), float(finite.max()))

    return low_high


def to_cells(values: np.ndarray) -> Any:
    """
    値を, 画面へ送る数 (有効数字 DIGITS 桁. 有限でない値は None) の
    入れ子の並びにする関数

    Parameters
    ----------
    values: np.ndarray
        1 次元か 2 次元の値

    Returns
    ----------
    cells: Any
        values と同じ形の入れ子の並び
    """
    # 1 つずつ文字を経由して桁を落とす (JSON の大きさを抑えるため)
    flat = [
        float(f"{value:.{DIGITS}g}") if math.isfinite(value) else None
        for value in values.astype(np.float64).ravel().tolist()
    ]
    if values.ndim == 1:
        return flat
    width = values.shape[1]
    cells = [flat[at:at + width] for at in range(0, len(flat), width)]

    return cells


def thin_stride(sizes: Sequence[int]) -> int:
    """
    長い辺が SIDE_LIMIT に収まる間引きの幅を返す関数

    Parameters
    ----------
    sizes: Sequence[int]
        見せる軸の長さ

    Returns
    ----------
    stride: int
        全ての軸に使う間引きの幅 (間引かなければ 1)
    """
    # 縦横の比を変えないよう, 全ての軸に同じ幅を使う
    stride = max(1, math.ceil(max(sizes) / SIDE_LIMIT))

    return stride


def wave_outline(values: np.ndarray, stride: int) -> np.ndarray:
    """
    長い波形を, 区間ごとの最小と最大の並びに縮める関数

    とびとびの値だけを結ぶと, 高い音が低い音に見え, 短く大きい音が消える. 最小と
    最大を結べば, 波の大きさがそのまま残る

    Parameters
    ----------
    values: np.ndarray
        1 次元の波形
    stride: int
        間引きの幅 (2 以上. 値の数が, とびとびに取ったときと同じくらいになるよう
        に, この 2 倍の長さの区間から 2 つずつ取る)

    Returns
    ----------
    outline: np.ndarray
        区間ごとの最小と最大 (波形の中で先に出てくる方が先. 有限の値の無い区間は
        nan)
    """
    outline: list[float] = []
    for start in range(0, len(values), 2 * stride):
        part = values[start:start + 2 * stride]
        found = np.flatnonzero(np.isfinite(part))
        if found.size == 0:
            outline += [math.nan, math.nan]
            continue
        kept = part[found]
        low, high = int(np.argmin(kept)), int(np.argmax(kept))
        outline += [float(kept[min(low, high)]), float(kept[max(low, high)])]
    result = np.asarray(outline)

    return result


def array_view(
    item: np.ndarray, channels: Sequence[str], channel: int = 0,
    picked: Optional[Sequence[int]] = None, wave: bool = False
) -> dict[str, Any]:
    """
    配列の 1 件の, 1 つのチャンネルと切り口を画面で描く辞書にする関数

    Parameters
    ----------
    item: np.ndarray
        1 件の配列 (チャンネル, 空間の軸...). 1 次元なら長さ 1 の空間を
        持つとみなす. 複素数なら大きさと位相に分けて見せる
    channels: Sequence[str]
        チャンネルの名前 (数が合わなければ番号を名前にする)
    channel: int = 0
        見せるチャンネルの番号 (複素数の配列では, 大きさと位相に分けた後の
        番号)
    picked: Optional[Sequence[int]] = None
        空間が 3 次元以上のとき, 見せる 2 軸より前の軸の位置 (省略は全て 0)
    wave: bool = False
        音の波形か (長い線を, とびとびの値でなく区間ごとの最小と最大にする)

    Returns
    ----------
    view: dict[str, Any]
        モジュールの説明の形の辞書

    Raises
    ----------
    ValueError
        チャンネルや軸の位置が範囲の外の場合と, 切り口の指定の数が軸の数と
        合わない場合, 空間の軸が無い場合
    """
    # 形の確認 (1 次元の配列は件ごとの値の並びなので, 長さ 1 の空間とみなす)
    array = np.asarray(item)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim < 2:
        raise ValueError("空間の軸が無い配列は見せられません。")
    # 1 つでも長さ 0 の軸があると, 間引く幅が 0 になって描けない
    if min(array.shape) == 0:
        raise ValueError("中身の無い配列は見せられません。")
    shape = array.shape
    names = [str(name) for name in channels]
    if len(names) != shape[0]:
        names = [str(at) for at in range(shape[0])]
    part = None
    if np.iscomplexobj(array):
        array, names = polar_channels(array, names)
        part = PARTS[channel % len(PARTS)]
    if not 0 <= channel < len(names):
        raise ValueError(
            f"チャンネル {channel} がありません "
            f"(0 から {len(names) - 1} まで)。"
        )
    space = shape[1:]
    lead = max(len(space) - 2, 0)
    positions = list(picked) if picked else [0] * lead
    if len(positions) != lead:
        raise ValueError(
            f"空間の軸が {len(space)} 本の配列では、切り口の指定は "
            f"{lead} 個です ({len(positions)} 個ありました)。"
        )
    for axis, (position, size) in enumerate(
        zip(positions, space, strict=False)
    ):
        if not 0 <= position < size:
            raise ValueError(
                f"軸 {axis + 1} の位置 {position} がありません "
                f"(0 から {size - 1} まで)。"
            )

    # 色の範囲は切り口を動かしても変わらないよう, チャンネルの全体から
    whole = array[channel]
    low, high = finite_range(whole)
    if part is not None and low is not None:
        low, high = (-math.pi, math.pi) if part == "phase" else (0.0, high)
    cut = whole[tuple(positions)] if lead else whole
    stride = thin_stride(cut.shape)
    if wave and cut.ndim == 1 and stride > 1:
        shown = wave_outline(cut, stride)
    else:
        shown = cut[::stride] if cut.ndim == 1 else cut[::stride, ::stride]
    view = {
        "form": "array",
        "shape": [int(size) for size in shape],
        "channels": names,
        "view": "line" if cut.ndim == 1 else "grid",
        "slice": positions if lead else None,
        "values": to_cells(shown),
        "min": low,
        "max": high,
        "reduced": stride > 1,
    }
    if part is not None:
        view["part"] = part

    return view
