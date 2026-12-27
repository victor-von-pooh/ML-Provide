"""
見比べる 2 つのモデルの出力を作る処理

今は, ノイズから画像を作るモデルだけを扱う. 組ごとに同じ乱数の種を両方の
モデルに渡し, 同じノイズから作った 2 枚を 1 組にする
"""

import secrets
import time
from collections.abc import Callable, Sequence
from typing import Any

import ml_inference
import numpy as np

from ml_provide.api import MAX_SAMPLE_VALUES, PREDICT_LOCK
from ml_provide.previews import image_axes, image_png

# 出力の種類と, 1 つの出力のファイルの名前 (組の番号とモデルの位置) と形式
KIND = "image"
FILE_NAME = "{number:03d}-{model}.png"
MEDIA_TYPE = "image/png"

# 乱数の種の上限 (組の番号を足しても, 推論が受け付ける範囲に収まる数)
SEED_LIMIT = 2 ** 31

# 組と組の間に, ほかの推論に順番を譲る秒数
YIELD_SECONDS = 0.01

# 画像の値の範囲の候補 (0 から 1, -1 から 1, 0 から 255) と, 見分ける境目
UNIT_RANGE = (0.0, 1.0)
SIGNED_RANGE = (-1.0, 1.0)
BYTE_RANGE = (0.0, 255.0)
SIGNED_BELOW = -0.5
BYTE_ABOVE = 10.0

# 見比べられない理由 (画面の文)
NOT_IMAGE = (
    "見比べられるのは、ノイズから画像を作る推論パッケージどうしです。「{name}」"
    "は違います。"
)
TOO_LARGE = (
    "「{name}」が作る画像は大きすぎるので、{count} 組を一度に作れません。"
)
NOT_FINITE = (
    "「{name}」が作った画像に、数でない値があります。学習の途中で値が壊れて"
    "いないかを確認してください。"
)

# 名前と, 開いた推論パッケージ
Named = tuple[str, ml_inference.Bundle]


def check_models(models: Sequence[Named], count: int) -> None:
    """
    2 つのモデルの出力を見比べられるかを, 作る前に確かめる関数

    Parameters
    ----------
    models: Sequence[Named]
        名前と, 開いた推論パッケージ
    count: int
        一度に作る組の数

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        ノイズから画像を作るものでないか, 画像が大きすぎる場合
    """
    sizes = []
    for name, bundle in models:
        shape = [int(side) for side in bundle.output_info.get("shape") or []]
        if not (bundle.from_noise and bundle.form == KIND
                and image_axes(shape)):
            raise ValueError(NOT_IMAGE.format(name=name))
        sizes.append(int(np.prod(shape, dtype=np.int64)))
    # (明るさの決まりを 1 つにするため, 全ての画像を作ってから PNG にする)
    if sum(sizes) * count > MAX_SAMPLE_VALUES:
        name = models[int(np.argmax(sizes))][0]
        raise ValueError(TOO_LARGE.format(name=name, count=count))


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


def one_image(name: str, bundle: ml_inference.Bundle, seed: int) -> np.ndarray:
    """
    乱数の種から, 画像を 1 枚作る関数

    Parameters
    ----------
    name: str
        モデルの名前 (理由の文に使う)
    bundle: ml_inference.Bundle
        推論パッケージ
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
        row = ml_inference.predict(bundle, {"count": 1, "seed": seed}).iloc[0]
    if row["status"] != "ok":
        raise ValueError(NOT_FINITE.format(name=name))
    image = np.asarray(row["output"], dtype=np.float32)

    return image


def value_range(images: Sequence[np.ndarray]) -> tuple[float, float]:
    """
    画像の黒と白にする値を, 全ての画像から 1 つに決める関数

    1 枚ごとに引き伸ばすと, 明るさの違いが消える. モデルごとに決めると, 同じ値が
    違う明るさに見える. 推論パッケージは値の範囲を持たないので, よくある 3 つから
    選ぶ

    Parameters
    ----------
    images: Sequence[np.ndarray]
        2 つのモデルが作った全ての画像

    Returns
    ----------
    limits: tuple[float, float]
        黒にする値と白にする値
    """
    # (わずかな画素だけが大きく外れることがあるので, 最小と最大では決めない)
    values = np.concatenate([image.ravel() for image in images])
    low, high = np.quantile(values, [0.05, 0.99])
    limits = UNIT_RANGE
    if high > BYTE_ABOVE:
        limits = BYTE_RANGE
    elif low < SIGNED_BELOW:
        limits = SIGNED_RANGE

    return limits


def make_outputs(
    models: Sequence[Named], numbers: Sequence[int],
    settings: dict[str, Any], report: Callable[[int], None]
) -> tuple[list[list[bytes]], dict[str, Any]]:
    """
    組ごとに, 2 つのモデルの画像を作る関数

    Parameters
    ----------
    models: Sequence[Named]
        名前と, 開いた推論パッケージ
    numbers: Sequence[int]
        作る組の番号
    settings: dict[str, Any]
        作る設定 (new_settings の値か, 前の回に返した値)
    report: Callable[[int], None]
        作り終えた組の番号の次の数を受け取る関数 (止めるなら例外を投げる)

    Returns
    ----------
    made: tuple[list[list[bytes]], dict[str, Any]]
        numbers の順の, モデルごとの PNG の中身と, 次に組を足すときに渡す設定

    Raises
    ----------
    ValueError
        画像に数でない値がある場合
    """
    pairs = []
    for number in numbers:
        pairs.append([one_image(name, bundle, settings["seed"] + number)
                      for name, bundle in models])
        report(number + 1)
        # (すぐに次を始めると, 待っているほかの推論に順番が回らない)
        time.sleep(YIELD_SECONDS)

    # 足した組も, 前の組と同じ明るさの決まりで見せる
    low, high = settings.get("range") or value_range(
        [image for pair in pairs for image in pair]
    )
    files = [[image_png(image, low, high) for image in pair]
             for pair in pairs]
    settings = {**settings, "range": [low, high]}

    return files, settings
