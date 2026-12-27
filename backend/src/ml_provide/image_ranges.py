"""
画像を作るモデルの, 黒と白にする値を決める処理

画像の値の尺度は学習のしかたで違う (0 から 1, 標準化した値など). 学習に使った
データセットの記録から読み, 「学習した画像の黒から白まで」をそのまま黒から白に
写す. 作った画像から決めると, 崩れた画像の外れた値に引きずられて, 良い画像まで
見えなくなる. 記録から読めないときだけ, 作った画像から見込む
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_provide.splits import dataset_root, find_run, read_yaml

# ML-EDA の 1 件ごとの前処理のうち, 画像の値の尺度を変えるもの. 1 つ目は平均と
# 標準偏差を記録に残す. 2 つ目は既製のモデルの決まりで変え, 記録からは読めない
NORMALIZE = "normalize"
PROCESSOR = "pretrained_image_processor"

# 見込みに使う範囲の候補 (0 から 1, -1 から 1, 0 から 255) と, 見分ける境目
UNIT_RANGE = (0.0, 1.0)
SIGNED_RANGE = (-1.0, 1.0)
BYTE_RANGE = (0.0, 255.0)
SIGNED_BELOW = -0.5
BYTE_ABOVE = 10.0

# 記録では 0 から 1 でも, 作った画像の値がほぼ -1 から 1 に収まり, 4 分の 1 より
# 多くがこの値を下回れば, 学習のスクリプトが -1 から 1 に直して学んだとみなす
SIGNED_LIMIT = 1.25
SIGNED_QUARTER = -0.25

GUESSED = (
    "2 つのモデルの画像は、値の範囲が違います。学習のときの範囲が記録からは"
    "分からないので、明るさは作った画像から見込みました。明るさの違いは、モデルの"
    "差とは限りません。"
)


@dataclass(frozen=True)
class ValueRange:
    """
    画像の黒と白にする値

    low が黒, high が白 (チャンネルごと. 1 つなら全てのチャンネルに使う).
    recorded は, 学習に使ったデータセットの記録から読んだか
    """

    low: list[float]
    high: list[float]
    recorded: bool


def unchanged_dataset(run: Path) -> Optional[Path]:
    """
    実験の学習に使った, 学習のときのままのデータセットの場所を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    root: Optional[Path]
        データセットのディレクトリ (たどれないか, 学習の後に書き出し直したか,
        学習のときのままと確かめられなければ None)
    """
    root = dataset_root(run)[0]
    source = read_yaml(run / "source.yaml")
    record = source.get("dataset") if isinstance(source, dict) else None
    if root is None or not isinstance(record, dict) or (
        read_yaml(root / "dataset.yaml") is None
    ):
        return None
    # (ML-Found は, 学習を始めたときの dataset.yaml の sha256 を残す. 中に書き
    # 出した時刻があるので, 書き出し直すと変わる)
    content = (root / "dataset.yaml").read_bytes()
    same = hashlib.sha256(content).hexdigest() == record.get("sha256")

    return root if same else None


def recorded_range(place: Path, channels: int) -> Optional[ValueRange]:
    """
    学習に使った画像の黒と白が, 学習に渡した値でいくつかを記録から読む関数

    Parameters
    ----------
    place: Path
        推論パッケージの場所 (コピーした推論パッケージなら, コピー元)
    channels: int
        作る画像のチャンネルの数

    Returns
    ----------
    limits: Optional[ValueRange]
        範囲 (記録から読めなければ None)

    Raises
    ----------
    OSError, RuntimeError
        場所をたどれない場合 (循環したリンクなど)
    """
    run = find_run(place)
    root = None if run is None else unchanged_dataset(run)
    if root is None:
        return None
    info = read_yaml(root / "dataset.yaml")
    recipe = read_yaml(root / "recipe.yaml")
    if not isinstance(info, dict) or info.get("kind") != "image" or (
        not isinstance(recipe, dict)
    ):
        return None
    steps = recipe.get("item_steps") or []
    if not isinstance(steps, list) or not all(
        isinstance(step, dict) for step in steps
    ):
        return None
    if any(step.get("op") == PROCESSOR for step in steps):
        return None

    # ML-EDA は画像を 0 から 1 にし, normalize があれば平均を引いて標準偏差で割る
    states = [step.get("state") for step in steps
              if step.get("op") == NORMALIZE]
    if not states:
        return ValueRange([UNIT_RANGE[0]], [UNIT_RANGE[1]], True)
    try:
        mean, std = (np.asarray(states[0][key], dtype=np.float64)
                     for key in ("mean", "std"))
    except (KeyError, TypeError, ValueError):
        return None
    if mean.shape != (channels,) or std.shape != (channels,) or not (
        np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    ):
        return None
    limits = ValueRange(((UNIT_RANGE[0] - mean) / std).tolist(),
                        ((UNIT_RANGE[1] - mean) / std).tolist(), True)

    return limits


def guessed_range(values: np.ndarray) -> ValueRange:
    """
    1 つのモデルが作った画像から, 黒と白にする値を見込む関数

    Parameters
    ----------
    values: np.ndarray
        作った全ての画像の値

    Returns
    ----------
    limits: ValueRange
        よくある 3 つの範囲のどれか
    """
    # わずかな画素だけが大きく外れることがあるので, 最小と最大では決めない.
    # ただし 0 から 255 のモデルは負の値を作らないので, 1 つでもあれば選ばない
    low, high = np.quantile(values, [0.05, 0.99])
    chosen = UNIT_RANGE
    if high > BYTE_ABOVE and values.min() >= 0:
        chosen = BYTE_RANGE
    elif low < SIGNED_BELOW:
        chosen = SIGNED_RANGE
    limits = ValueRange([chosen[0]], [chosen[1]], False)

    return limits


def turned_signed(values: np.ndarray) -> bool:
    """
    0 から 1 の画像を, -1 から 1 に直して学んだモデルの画像かを返す関数

    Parameters
    ----------
    values: np.ndarray
        作った全ての画像の値

    Returns
    ----------
    turned: bool
        -1 から 1 に収まり, 暗い所が負の値か. 学習が足りずに崩れた画像も負の値を
        多く持つが, -1 から 1 に収まらない
    """
    low, quarter, high = np.quantile(values, [0.01, 0.25, 0.99])
    turned = bool(low > -SIGNED_LIMIT and high < SIGNED_LIMIT
                  and quarter < SIGNED_QUARTER)

    return turned


def model_range(
    place: Path, channels: int, images: Sequence[np.ndarray]
) -> ValueRange:
    """
    1 つのモデルの, 黒と白にする値を決める関数

    Parameters
    ----------
    place: Path
        推論パッケージの場所 (コピーした推論パッケージなら, コピー元)
    channels: int
        作る画像のチャンネルの数
    images: Sequence[np.ndarray]
        そのモデルが作った画像

    Returns
    ----------
    limits: ValueRange
        記録の範囲 (記録から読めないか, 学習のスクリプトが -1 から 1 に直した
        とみなせば, 見込んだ範囲)
    """
    values = np.concatenate([image.ravel() for image in images])
    try:
        limits = recorded_range(place, channels)
    except (OSError, RuntimeError):
        limits = None
    if limits is None:
        return guessed_range(values)
    unit = (limits.low, limits.high) == ([UNIT_RANGE[0]], [UNIT_RANGE[1]])
    if unit and turned_signed(values):
        return ValueRange([SIGNED_RANGE[0]], [SIGNED_RANGE[1]], False)

    return limits


def range_notes(ranges: Sequence[dict[str, Any]]) -> list[str]:
    """
    明るさの決め方の, 答えに添える限界の文を返す関数

    Parameters
    ----------
    ranges: Sequence[dict[str, Any]]
        モデルごとの ValueRange の辞書

    Returns
    ----------
    notes: list[str]
        見込んだ範囲を使い, 2 つのモデルで範囲が違うときだけ 1 文
    """
    limits = [(item["low"], item["high"]) for item in ranges]
    sure = all(item["recorded"] for item in ranges)
    notes = [] if sure or limits[0] == limits[1] else [GUESSED]

    return notes
