"""
見比べる 2 つのモデルの画像を作る処理と, 出力の種類に共通の形

ノイズから画像を作るモデルを扱う. 組ごとに同じ乱数の種を両方のモデルに渡し, 同じ
ノイズから作った 2 枚を 1 組にする. 文を作るモデルは side_by_side_texts が扱う
"""

import math
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np

from ml_provide.api import MAX_SAMPLE_VALUES, PREDICT_LOCK
from ml_provide.image_ranges import range_notes, shown_ranges
from ml_provide.previews import channel_count, image_axes, image_png
from ml_provide.side_by_side import Data

# 出力の種類と, 1 つの出力のファイルの名前 (組の番号とモデルの位置) と形式
KIND = "image"
FILE_NAME = "{number:03d}-{model}.png"
MEDIA_TYPE = "image/png"

# 乱数の種の上限 (組の番号を足しても, 推論が受け付ける範囲に収まる数)
SEED_LIMIT = 2 ** 31

# 組と組の間に, ほかの推論に順番を譲る秒数
YIELD_SECONDS = 0.01

# 見比べられない理由 (画面の文)
OTHER_SHAPE = (
    "2 つのモデルが作る画像の形が違うので、見比べられません (「{names[0]}」は "
    "{shapes[0]}、「{names[1]}」は {shapes[1]})。形が違うと同じノイズから作れず、"
    "見た目でどちらのモデルかも分かるためです。"
)
TOO_LARGE = (
    "2 つのモデルが作る画像は大きすぎるので、{count} 組を一度に作れません。"
)
NOT_FINITE = (
    "「{name}」が作った画像に、数でない値があります。学習の途中で値が壊れて"
    "いないかを確認してください。"
)


@dataclass(frozen=True)
class Opened:
    """
    見比べるモデルの, 開いた推論パッケージ

    name はモデルの名前 (理由の文に使う), place は登録の場所 (コピーした推論
    パッケージなら, コピー元). 学習の記録をたどるのに使う
    """

    name: str
    bundle: ml_inference.Bundle
    place: Path


@dataclass(frozen=True)
class Made:
    """
    作った出力

    files は組ごと, モデルごとのファイルの中身, settings は次に組を足すときに渡す
    設定, notes は答えに添える, 作り方の限界の文, inputs は組ごとの入力のファイルの
    中身 (入力の要らないモデルでは空), data は使った件を数えた入力のデータ, reason
    は組を 1 つも足せなかった理由
    """

    files: list[list[bytes]]
    settings: dict[str, Any]
    notes: list[str]
    inputs: list[bytes] = field(default_factory=list)
    data: Optional[Data] = None
    reason: Optional[str] = None


def is_drawn(bundle: ml_inference.Bundle) -> bool:
    """
    ノイズから画像を作る推論パッケージかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    drawn: bool
        ノイズから画像を作るなら True
    """
    drawn = (
        bundle.from_noise and bundle.form == KIND
        and image_axes(output_shape(bundle)) is not None
    )

    return drawn


def output_shape(bundle: ml_inference.Bundle) -> list[int]:
    """
    推論パッケージが作る 1 件の形を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    shape: list[int]
        1 件の形 (書いていなければ空)
    """
    shape = [int(side) for side in bundle.output_info.get("shape") or []]

    return shape


def check_models(models: Sequence[Opened], count: int) -> None:
    """
    2 つのモデルの画像を見比べられるかを, 作る前に確かめる関数

    Parameters
    ----------
    models: Sequence[Opened]
        2 つのモデル (is_drawn が True のもの)
    count: int
        一度に作る組の数

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        画像の形 (大きさと色の数) が違うか, 画像が大きすぎる場合
    """
    shapes = [output_shape(model.bundle) for model in models]
    if shapes[0] != shapes[1]:
        raise ValueError(OTHER_SHAPE.format(
            names=[model.name for model in models],
            shapes=[" × ".join(map(str, shape)) for shape in shapes]
        ))
    # (範囲を見込むときに全ての画像を見るので, 作り終えてから PNG にする)
    if 2 * math.prod(shapes[0]) * count > MAX_SAMPLE_VALUES:
        raise ValueError(TOO_LARGE.format(count=count))


def new_settings() -> dict[str, Any]:
    """
    出力を作る設定を決める関数

    Parameters
    ----------
    None

    Returns
    ----------
    settings: dict[str, Any]
        seed (最初の組の乱数の種. 良い例だけを選べないように, アプリが決める)
    """
    settings = {"seed": secrets.randbelow(SEED_LIMIT)}

    return settings


def one_image(model: Opened, seed: int) -> np.ndarray:
    """
    乱数の種から, 画像を 1 枚作る関数

    Parameters
    ----------
    model: Opened
        モデル
    seed: int
        乱数の種

    Returns
    ----------
    image: np.ndarray
        画像の配列

    Raises
    ----------
    ValueError
        画像に数でない値がある場合
    """
    with PREDICT_LOCK:
        row = ml_inference.predict(
            model.bundle, {"count": 1, "seed": seed}
        ).iloc[0]
    if row["status"] != "ok":
        raise ValueError(NOT_FINITE.format(name=model.name))
    image = np.asarray(row["output"], dtype=np.float32)

    return image


def make_outputs(
    models: Sequence[Opened], numbers: Sequence[int],
    settings: dict[str, Any], report: Callable[[int], None]
) -> Made:
    """
    組ごとに, 2 つのモデルの画像を作る関数

    Parameters
    ----------
    models: Sequence[Opened]
        2 つのモデル
    numbers: Sequence[int]
        作る組の番号
    settings: dict[str, Any]
        作る設定 (new_settings の値か, 前の回に返した値)
    report: Callable[[int], None]
        作り終えた組の番号の次の数を受け取る関数 (止めるなら例外を投げる)

    Returns
    ----------
    made: Made
        numbers の順の, モデルごとの PNG の中身と, 次に組を足すときの設定

    Raises
    ----------
    ValueError
        画像に数でない値がある場合
    """
    pairs = []
    for number in numbers:
        pairs.append([one_image(model, settings["seed"] + number)
                      for model in models])
        report(number + 1)
        # (すぐに次を始めると, 待っているほかの推論に順番が回らない)
        time.sleep(YIELD_SECONDS)

    # 黒と白にする値はモデルごとに決める. まとめて決めると, 片方の値が大きく
    # 外れたときに, もう片方の良い画像まで真っ黒になる. 足した組も, 前の組と同じ
    # 決まりで見せる
    ranges = settings.get("ranges") or [asdict(limits) for limits in (
        shown_ranges([model.place for model in models],
                     channel_count(pairs[0][0].shape),
                     list(zip(*pairs, strict=True)))
    )]
    files = [
        [image_png(image, limits["low"], limits["high"])
         for image, limits in zip(pair, ranges, strict=True)]
        for pair in pairs
    ]
    made = Made(files, {**settings, "ranges": ranges}, range_notes(ranges))

    return made
