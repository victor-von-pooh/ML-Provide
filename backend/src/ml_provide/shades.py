"""
結果の画像を, 画面と .png で同じ明るさに描くための, 黒と白にする値を決める仕組み

黒と白にする値は, 結果の全ての画像で同じにする. 1 枚ごとに引き伸ばすと, 暗い画像も明
るく見えて, 画像どうしの明るさを見比べられない. 値が画像の範囲 (学習した画像の黒から
白まで) に収まるなら, その範囲をそのまま使う. 収まらない値 (画像どうしの差など) は, 0
より小さい値が真っ黒にならないように, 値の広がりに合わせる

深度のような, 画像の形をした数の並びは, 結果の全ての値の, 一番小さい値を黒, 一番大きい
値を白にする. 濃さから値を読めて, 件どうしでも比べられるようにするため

値の広がりに合わせるときに, 件ごとの値の大きさが何倍も違うと, 小さい件は一様な灰色に
なる. そういう件が多ければ, 1 件ごとに, その件の一番小さい値を黒, 一番大きい値を白にする
"""
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_provide.briefs import count_text, value_text
from ml_provide.cache import file_stamp
from ml_provide.image_ranges import (
    UNIT_RANGE,
    ValueRange,
    is_unit,
    model_range,
    unchanged_dataset,
)
from ml_provide.previews import (
    channel_count,
    drawn_channels,
    dtype_problem,
    image_axes,
    painted,
    plain,
    thin_grid,
)
from ml_provide.result_verdicts import traced_places
from ml_provide.splits import find_run, read_yaml
from ml_provide.store import Store

# .png にできる色の数 (白黒と 3 色. 透明度のある 4 色は, 色の並びとは限らない)
PICTURE_CHANNELS = (1, 3)

# 画像の範囲に収まるとみなす境目. 範囲の幅を 1 としたときに, FAR より大きくはみ出す値
# が FAR_SHARE までなら, 画像の値とみなす. 作った画像は少しだけはみ出すのが普通なので,
# 1 つでも外ならとはしない. 手元の本物で測ると, 作った画像と潜在表現から戻した画像では
# 0% で, 画像どうしの差では 1.9% から 30% だった
FAR = 0.1
FAR_SHARE = 0.01

# 小さな差の画像は, はみ出しも小さい. 0 のまわりに集まるので, 範囲の外の値が OUT_SHARE
# より多く, 値の幅 (1% 点から 99% 点まで) が NARROW より狭いことで見分ける
OUT_SHARE = 0.05
NARROW = 0.25

# 同じ黒と白では模様が見えないとみなす件 (値の幅が, 全体の幅を 1 として FAINT より狭い
# ので, 絵が 26 段階より少なくなる) と, そういう件が多いとみなす割合. 手元で測ると, 写
# 真から求めた深度と, 画像どうしの差では 0% だった. 条件ごとに計算した場では, 圧力で
# 84%, 値の大きさが件によって 12 倍違う温度で 34%, 6 倍違う温度で 2% だった
FAINT = 0.1
FAINT_SHARE = 0.2

# 描いた色が変わらない, わずかなはみ出し (256 段階の半分)
SAME_COLOR = 0.5 / 255

# 値の広がりを見る画像の数 (間を空けて選ぶ) と, 1 枚を間引いた後の 1 辺
SAMPLE_FILES = 64
SAMPLE_SIDE = 64

# 決めた値をキャッシュする結果の数と, 結果の場所ごとの (目印, 値)
SHADES_LIMIT = 64
SHADES: OrderedDict[str, tuple[Any, Optional["Shade"]]] = OrderedDict()
SHADES_LOCK = threading.Lock()


@dataclass(frozen=True)
class Shade:
    """
    結果の画像で使う, 黒と白にする値

    low が黒, high が白 (チャンネルごと. 1 つなら全てのチャンネルに使う). reason は,
    画像の範囲に収まらないとみなした理由の文 (収まるなら空). each は, 1 件ごとに決め直
    すか (決め直した後の値は item_shade で求める)
    """

    low: list[float]
    high: list[float]
    reason: str = ""
    each: bool = False


def picture_channels(shape: tuple[int, ...]) -> Optional[int]:
    """
    .png にできる配列の, 色の数を返す関数

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の配列の形

    Returns
    ----------
    count: Optional[int]
        1 (白黒) か 3 (.png にできない形は None)
    """
    if image_axes(shape) is None:
        return None
    count = channel_count(shape)

    return count if count in PICTURE_CHANNELS else None


def trained_channels(place: Path) -> Optional[int]:
    """
    学習に使った画像の, 色の数を返す関数

    Parameters
    ----------
    place: Path
        推論パッケージの場所

    Returns
    ----------
    count: Optional[int]
        色の数 (画像で学習していないか, 記録から読めなければ None)
    """
    written = read_yaml(place / "inference.yaml")
    name = written.get("dataset") if isinstance(written, dict) else None
    roots = [place / name] if isinstance(name, str) else []
    try:
        run = find_run(place)
        found = None if run is None else unchanged_dataset(run)
    except (OSError, RuntimeError):
        found = None
    for root in [*roots, *([found] if found else [])]:
        info = read_yaml(root / "dataset.yaml")
        if not isinstance(info, dict) or info.get("kind") != "image":
            continue
        for split in (info.get("splits") or {}).values():
            shape = split.get("shape") if isinstance(split, dict) else None
            if isinstance(shape, list) and len(shape) == 4:
                return int(shape[1])

    return None


def is_picture(meta: dict[str, Any], source: Path, channels: int) -> bool:
    """
    結果の配列が, 色の並びとして見る画像かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    source: Path
        推論パッケージの場所
    channels: int
        1 か 3

    Returns
    ----------
    picture: bool
        3 色なら True. 1 色の配列は, 白黒の画像で学習したときだけ True (カラー写真か
        ら求めた 1 色の配列は, 深度のような数の並びでもある). 学習した画像が分からない
        ときは, 書いた式で求めた値でなければ True
    """
    if channels != 1:
        return True
    trained = trained_channels(source)
    picture = trained == 1 if trained is not None else not meta.get("formula")

    return picture


def sampled_arrays(files: list[Path], channels: int) -> list[np.ndarray]:
    """
    結果の画像を, 間を空けて選んで開く関数

    Parameters
    ----------
    files: list[Path]
        配列のファイル
    channels: int
        色の数

    Returns
    ----------
    arrays: list[np.ndarray]
        1 件の画像 (中身は使うときに読む). 色の数の違うファイルと, 読めないファイルは
        除く (その件を開いたときに理由を伝える)
    """
    count = min(len(files), SAMPLE_FILES)
    chosen = [files[index * len(files) // count] for index in range(count)]
    arrays: list[np.ndarray] = []
    for path in chosen:
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            continue
        if not dtype_problem(array) and (
            picture_channels(array.shape) == channels
        ):
            arrays.append(array)

    return arrays


def sampled_values(files: list[Path], channels: int) -> np.ndarray:
    """
    結果の画像から, 間を空けて選んだ値を集める関数

    Parameters
    ----------
    files: list[Path]
        配列のファイル
    channels: int
        色の数

    Returns
    ----------
    values: np.ndarray
        (画素の数, 色の数) の値
    """
    parts = [np.zeros((0, channels))]
    for array in sampled_arrays(files, channels):
        axes = image_axes(array.shape)
        assert axes is not None
        drawn = drawn_channels(thin_grid(array, axes, SAMPLE_SIDE), axes)
        parts.append(plain(drawn).reshape(-1, channels))
    values = np.concatenate(parts)

    return values


def numbers_shade(files: list[Path], channels: int) -> Shade:
    """
    深度のような数の並びの, 黒と白にする値を決める関数

    Parameters
    ----------
    files: list[Path]
        配列のファイル
    channels: int
        色の数

    Returns
    ----------
    shade: Shade
        一番小さい値と一番大きい値. 端の値を黒か白に切らないように, 画素は間引かな
        い (件数が多ければ, 間を空けて選んだ件で決める)
    """
    ends = [found for array in sampled_arrays(files, channels)
            if (found := value_ends(array)) is not None]
    low, high = (
        (min(low for low, _ in ends), max(high for _, high in ends))
        if ends else UNIT_RANGE
    )
    shade = Shade([low], [high if high > low else low + 1.0])

    return shade


def value_ends(array: np.ndarray) -> Optional[tuple[float, float]]:
    """
    1 件の画像の, 一番小さい値と一番大きい値を返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の画像

    Returns
    ----------
    ends: Optional[tuple[float, float]]
        小さい値と大きい値 (数でない値は見ない. 全て数でなければ None)
    """
    held = array[np.isfinite(array)]
    ends = (float(held.min()), float(held.max())) if held.size else None

    return ends


def hides_many(files: list[Path], channels: int) -> bool:
    """
    全ての件を同じ黒と白で描くと, 多くの件の模様が見えなくなるかを返す関数

    Parameters
    ----------
    files: list[Path]
        配列のファイル
    channels: int
        色の数

    Returns
    ----------
    hidden: bool
        値の幅が全体の幅よりずっと狭い件が多ければ True (どこも同じ値の件は, 見える模
        様が元から無いので数えない)
    """
    ends = np.array([found for array in sampled_arrays(files, channels)
                     if (found := value_ends(array)) is not None])
    if not len(ends):
        return False
    widths = ends[:, 1] - ends[:, 0]
    whole, drawn = ends[:, 1].max() - ends[:, 0].min(), widths[widths > 0]
    hidden = bool(len(drawn)) and bool(
        np.mean(drawn < FAINT * whole) > FAINT_SHARE
    )

    return hidden


def item_shade(array: np.ndarray, shade: Shade) -> Shade:
    """
    1 件の画像を描くときの, 黒と白にする値を返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の画像 (.png にできる形)
    shade: Shade
        結果の黒と白にする値

    Returns
    ----------
    used: Shade
        全ての件で同じにするなら, そのまま. 1 件ごとに決めるなら, この件の一番小さい値
        と一番大きい値
    """
    ends = value_ends(array) if shade.each else None
    if ends is None:
        return shade
    low, high = ends
    used = replace(shade, low=[low], high=[high if high > low else low + 1.0])

    return used


def range_reason(values: np.ndarray, limits: ValueRange) -> str:
    """
    値が画像の範囲に収まらないとみなす理由の文を返す関数

    Parameters
    ----------
    values: np.ndarray
        sampled_values の値
    limits: ValueRange
        画像の範囲

    Returns
    ----------
    reason: str
        文 (収まるなら空)
    """
    low, high = np.asarray(limits.low), np.asarray(limits.high)
    scaled = (values - low) / (high - low)
    past = np.maximum(-scaled, scaled - 1)
    far = float(np.mean(past > FAR))
    ends = (
        "学習した画像の黒から白までと比べると" if len(limits.low) > 1 else
        f"{value_text(limits.low[0])} を黒、{value_text(limits.high[0])} を"
        "白とすると"
    )
    if far > FAR_SHARE:
        return (
            f"{ends}、その幅の {FAR * 100:.0f}% より大きく外れる値が "
            f"{far * 100:.1f}% ある ({FAR_SHARE * 100:.0f}% までなら、画像の範"
            "囲に収まるとみなす)"
        )
    outside = float(np.mean(past > SAME_COLOR))
    width = float(np.subtract(*np.quantile(scaled, [0.99, 0.01])))
    if outside > OUT_SHARE and width < NARROW:
        return (
            f"{ends}、外れる値が {outside * 100:.1f}% あり、値の広がりもその幅の "
            f"{width * 100:.0f}% しかない (外れる値が {OUT_SHARE * 100:.0f}% ま"
            f"でか、広がりが {NARROW * 100:.0f}% 以上なら、画像の範囲に収まると"
            "みなす)"
        )

    return ""


def decide_shade(place: Path, values: np.ndarray, channels: int) -> Shade:
    """
    結果の画像の, 黒と白にする値を決める関数

    Parameters
    ----------
    place: Path
        推論に使った推論パッケージの場所
    values: np.ndarray
        sampled_values の値 (1 つ以上)
    channels: int
        色の数

    Returns
    ----------
    shade: Shade
        黒と白にする値
    """
    limits = model_range(place, channels, values)
    unit = ValueRange([UNIT_RANGE[0]], [UNIT_RANGE[1]], False)
    if not is_unit(limits) and (
        values.min() >= UNIT_RANGE[0] and values.max() <= UNIT_RANGE[1]
    ):
        # 標準化した画像で学んでも, 書いた式で 0 から 1 に戻していることがある
        # (標準化した値のままなら, 暗い所が負になる)
        limits = unit
    reason = range_reason(values, limits)
    if not reason:
        return Shade(limits.low, limits.high)
    low, high = float(values.min()), float(values.max())
    shade = Shade([low], [high if high > low else low + 1.0], reason)

    return shade


def result_shade(
    place: Path, meta: dict[str, Any], store: Optional[Store]
) -> Optional[Shade]:
    """
    結果の画像の, 黒と白にする値を返す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所

    Returns
    ----------
    shade: Optional[Shade]
        黒と白にする値 (.png にする画像の結果でなければ None)
    """
    artifacts = meta.get("artifacts") or {}
    if artifacts.get("form") != "image" or artifacts.get("format") == "wav":
        return None
    key, stamp = str(place), file_stamp(place / "result.yaml")
    with SHADES_LOCK:
        kept = SHADES.get(key)
        if kept is not None and kept[0] == stamp:
            SHADES.move_to_end(key)
            return kept[1]
    files = sorted((place / str(artifacts.get("directory"))).glob("*.npy"))
    entry = None if store is None else store.find(str(meta.get("bundle_id")))
    source = next((found for found in traced_places(entry, meta)
                   if found.is_dir()), place)
    shade, channels = None, first_channels(files)
    spread = channels is not None and not is_picture(meta, source, channels)
    if channels is not None and spread:
        shade = numbers_shade(files, channels)
    elif channels is not None:
        values = sampled_values(files, channels)
        if len(values):
            shade = decide_shade(source, values, channels)
    if shade is not None and channels is not None and (
        spread or shade.reason
    ) and hides_many(files, channels):
        shade = replace(shade, each=True)
    with SHADES_LOCK:
        SHADES[key] = (stamp, shade)
        while len(SHADES) > SHADES_LIMIT:
            SHADES.popitem(last=False)

    return shade


def first_channels(files: list[Path]) -> Optional[int]:
    """
    読める 1 つ目のファイルの, 色の数を返す関数

    Parameters
    ----------
    files: list[Path]
        配列のファイル

    Returns
    ----------
    channels: Optional[int]
        1 か 3 (.png にできない形か, 読めるファイルが無ければ None)
    """
    for file in files:
        try:
            array = np.load(file, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            continue
        return None if dtype_problem(array) else picture_channels(array.shape)

    return None


def cut_values(array: np.ndarray, shade: Shade) -> int:
    """
    黒か白に切る値の数を返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の画像 (.png にできる形)
    shade: Shade
        黒と白にする値

    Returns
    ----------
    count: int
        範囲の外の値の数 (描いた色が変わらない, わずかなはみ出しは数えない)
    """
    axes = image_axes(array.shape)
    assert axes is not None
    low, high = np.asarray(shade.low), np.asarray(shade.high)
    scaled = (plain(drawn_channels(array, axes)) - low) / (high - low)
    count = int(np.sum((scaled < -SAME_COLOR) | (scaled > 1 + SAME_COLOR)))

    return count


def shade_text(shade: Shade) -> str:
    """
    どの値を黒と白にして描いたかの文を返す関数

    Parameters
    ----------
    shade: Shade
        黒と白にする値 (1 件ごとに決めるなら, item_shade で求めたもの)

    Returns
    ----------
    text: str
        文
    """
    same = "この結果の全ての画像で同じにしている。"
    if len(shade.low) > 1:
        return f"学習した画像の黒から白までの値で、色ごとに描いている。{same}"
    shown = (f"{value_text(shade.low[0])} を黒、{value_text(shade.high[0])} を"
             "白にして描いている。")
    if shade.each:
        return (f"{shown}件ごとに値の大きさが違うので、この件だけの範囲にしてい"
                "る。")
    text = f"{shown}{same}" if not shade.reason else (
        f"{shade.reason}。そのため、値の広がりに合わせて、{shown}{same}"
    )

    return text


def share_text(count: int, total: int) -> str:
    """
    全体のうちの割合を書く関数

    Parameters
    ----------
    count: int
        数 (1 つ以上)
    total: int
        全ての数

    Returns
    ----------
    text: str
        割合の文字 (0 と見間違えないように, 小さい割合は 0.1% 未満とする)
    """
    share = count / total * 100
    text = f"{share:.1f}%" if share >= 0.1 else "0.1% 未満"

    return text


def cut_text(count: int, total: int) -> Optional[str]:
    """
    黒か白に切った値があることを伝える文を返す関数

    Parameters
    ----------
    count: int
        切った値の数
    total: int
        全ての値の数

    Returns
    ----------
    text: Optional[str]
        文 (切った値が無ければ None)
    """
    if count == 0:
        return None
    text = (f"この範囲の外の値が {count_text(count)} 個 (全体の "
            f"{share_text(count, total)}) あり、黒か白に切った。元の値は .npy で"
            "受け取れる。")

    return text


def picture_view(array: np.ndarray, shade: Shade) -> dict[str, Any]:
    """
    画面に描く画像と, 描き方の文を返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の画像 (.png にできる形)
    shade: Shade
        黒と白にする値

    Returns
    ----------
    view: dict[str, Any]
        image (間引いた 0 から 255 の格子), shade (黒と白にした値の文), cut (切った
        値の文. 無ければ None)
    """
    axes, used = image_axes(array.shape), item_shade(array, shade)
    assert axes is not None
    thinned = drawn_channels(thin_grid(array, axes), axes)
    view = {
        "image": painted(thinned, used.low, used.high).tolist(),
        "shade": shade_text(used),
        "cut": cut_text(cut_values(array, used), int(array.size)),
    }

    return view
