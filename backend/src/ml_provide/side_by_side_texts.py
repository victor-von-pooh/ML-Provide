"""
見比べる 2 つのモデルの文を作る処理

文を渡すと文を作るモデル (要約のように新しい文を作るものと, 続きを書くもの) を
扱う. 入力は, どちらのモデルも学習に使っていない件からランダムに選び, 同じ文を両方
のモデルに渡す. 2 つの文が同じ件は, 見ても選べないので組にしない
"""

import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd
from ml_inference.evaluation import path_version
from ml_inference.measure import evaluation_input
from ml_inference.predict import read_inputs

from ml_provide.api import PREDICT_LOCK
from ml_provide.cache import bundle_stamp, file_stamp
from ml_provide.devices import on_best_device
from ml_provide.side_by_side import (
    CHANGED,
    MISSING,
    ROUND_PAIRS,
    SAME,
    Data,
    least_pairs,
)
from ml_provide.side_by_side_outputs import (
    SEED_LIMIT,
    YIELD_SECONDS,
    Made,
    Opened,
)

# 出力の種類と, 文と入力の文のファイルの名前 (組の番号とモデルの位置) と形式
KIND = "text"
FILE_NAME = "{number:03d}-{model}.txt"
INPUT_NAME = "{number:03d}-input.txt"
MEDIA_TYPE = "text/plain; charset=utf-8"

# 1 回に文を作ってみる件の数の上限. 2 つのモデルがほとんど同じ文を作るときに,
# データの全ての件の文を作り続けないため
MOST_TRIES = 4 * ROUND_PAIRS

# 見比べられない理由 (画面の文)
NO_DATA = (
    "文を作るモデルを見比べるには、2 つのモデルに渡す文のデータが要ります。"
    "データの場所を選んでください。"
)
NO_PLACE = "文のデータ {name} が見つかりません。"
DATA_CHANGED = (
    "見比べを始めた後に、文のデータの中身が変わっています。推論パッケージの画面"
    "から、もう一度見比べを始めてください。"
)
OTHER_COLUMN = (
    "2 つのモデルが読む文が違うので、見比べられません。どちらのモデルも同じ文の"
    "列を読むデータを選んでください。"
)
FEW_ROWS = (
    "このデータのうち、どちらのモデルも学習に使っていない件は {count} 件です。"
    "全ての件で片方の文が選ばれても、どちらが良いかを言えない少なさなので、あと "
    "{more} 件以上足してください。"
)
FEW_DIFFERENT = (
    "使える {tried} 件の全てで文を作りましたが、2 つのモデルの文が違ったのは "
    "{count} 件だけです。全ての件で片方の文が選ばれても、どちらが良いかを言え"
    "ません。文の違う件があと {more} 件要るので、データに件を足してください。"
)
MOSTLY_SAME = (
    "{tried} 件の文を作りましたが、2 つのモデルの文が違ったのは {count} 件だけ"
    "です。ほとんど同じ文を作るので、見比べても、どちらが良いかは分かりません。"
)
NO_MORE = (
    "足すために {tried} 件の文を作りましたが、2 つのモデルの文は全て同じでした。"
)

# 答えの限界の文
UNCHECKED = (
    "見比べた文に、モデルが学習に使ったものが混ざっていないかは、確かめられま"
    "せんでした。"
)
FAILED = (
    "{count} 件は、文を作れなかったモデルがあるので、見比べる組から外しました。"
)

# データの場所ごとの, 前に読んだときの (目印, 中身の印)
MARKS: dict[str, tuple[Any, str]] = {}


@dataclass(frozen=True)
class Inputs:
    """
    2 つのモデルに渡せる入力の文

    texts は, どちらのモデルも学習に使っていない文 (データの順. 同じ文は 1 つ),
    checked は学習に使った件を両方のモデルで見分けられたか
    """

    texts: list[str]
    checked: bool


def is_written(bundle: ml_inference.Bundle) -> bool:
    """
    文だけを渡すと文を作る推論パッケージかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    written: bool
        文だけを読み, 文を出すなら True (画像や音声から文を作るものと, 文の
        ほかの材料も読むものは, 入力を見せられないので False)
    """
    written = (
        bundle.form == KIND and not bundle.from_noise
        and bundle.kind == KIND and not bundle.added_materials
        and bool(bundle.dataset.info.get("text_column"))
    )

    return written


def current_mark(source: str) -> str:
    """
    データの今の中身の印を, 要るときだけ中身を読んで返す関数

    見比べの進みを聞かれるたびに, 大きなファイルを読み直さないため

    Parameters
    ----------
    source: str
        データの場所

    Returns
    ----------
    mark: str
        中身の印

    Raises
    ----------
    ValueError
        データが無い場合
    OSError
        データを読めない場合
    """
    place = Path(source).expanduser()
    if not place.exists():
        raise ValueError(NO_PLACE.format(name=place.name))
    stamp = (
        bundle_stamp(str(place), None) if place.is_dir()
        else file_stamp(place)
    )
    known = MARKS.get(source)
    if known is not None and known[0] == stamp:
        return known[1]
    mark: str = path_version(place)
    MARKS[source] = (stamp, mark)

    return mark


def opened_data(source: Optional[str], options: Any) -> Data:
    """
    渡されたデータの場所を, 見比べの記録に残す形にする関数

    Parameters
    ----------
    source: Optional[str]
        データの場所 (渡されていなければ None)
    options: Any
        読み込みの設定 (無ければ None)

    Returns
    ----------
    data: Data
        入力のデータ (使える件の数は, 文を作るときに数える)

    Raises
    ----------
    ValueError
        場所を渡していないか, 場所に無い場合
    OSError
        データを読めない場合
    """
    if source is None or not source.strip():
        raise ValueError(NO_DATA)
    data = Data(source, options or None, current_mark(source))

    return data


def data_now(data: Data) -> str:
    """
    データの中身が, 見比べを始めたときと比べて今どうかを返す関数

    Parameters
    ----------
    data: Data
        入力のデータ

    Returns
    ----------
    now: str
        SAME, CHANGED, MISSING のどれか
    """
    try:
        mark = current_mark(data.source)
    except (OSError, ValueError):
        return MISSING

    return SAME if mark == data.mark else CHANGED


def new_settings() -> dict[str, Any]:
    """
    文を作る設定を決める関数

    Parameters
    ----------
    None

    Returns
    ----------
    settings: dict[str, Any]
        seed (入力の文を選ぶ順と, 文を作るときの乱数の種. 良い例だけを選べない
        ように, アプリが決める. 記録に残すので, 作り直しても同じ文になる)
    """
    settings = {"seed": secrets.randbelow(SEED_LIMIT)}

    return settings


def unlearned_texts(
    bundle: ml_inference.Bundle, data: Data
) -> tuple[dict[int, str], set[str], bool]:
    """
    データの文を, モデルが学習に使ったかで分ける関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    data: Data
        入力のデータ

    Returns
    ----------
    found: tuple[dict[int, str], set[str], bool]
        データの行の位置から文 (読めない行は入れない), 学習に使った文, 学習に
        使った件を見分けられたか

    Raises
    ----------
    ValueError
        データを読めない場合
    """
    _, table, places, _ = evaluation_input(
        bundle, Path(data.source).expanduser(), data.options
    )
    _, reasons, learned = read_inputs(bundle, table)
    texts, used = {}, set()
    for index, reason in enumerate(reasons):
        if reason:
            continue
        text = str(table.load_item(index))
        texts[int(places[index])] = text
        if learned is not None and learned[index]:
            used.add(text)

    return texts, used, learned is not None


def read_texts(models: Sequence[Opened], data: Data) -> Inputs:
    """
    どちらのモデルも学習に使っていない文を集める関数

    Parameters
    ----------
    models: Sequence[Opened]
        2 つのモデル
    data: Data
        入力のデータ

    Returns
    ----------
    inputs: Inputs
        使える文

    Raises
    ----------
    ValueError
        データを読めないか, 始めた後に中身が変わったか, 2 つのモデルが違う列の
        文を読む場合
    """
    first, second = [
        unlearned_texts(model.bundle, data) for model in models
    ]
    # (読んだ中身が, 始めたときのものかを確かめる)
    if data_now(data) != SAME:
        raise ValueError(DATA_CHANGED)
    both = [place for place in sorted(first[0]) if place in second[0]]
    if any(first[0][place] != second[0][place] for place in both):
        raise ValueError(OTHER_COLUMN)
    used = first[1] | second[1]
    texts = [text for text in dict.fromkeys(first[0][place] for place in both)
             if text not in used]
    inputs = Inputs(texts, first[2] and second[2])

    return inputs


def one_text(model: Opened, text: str, seed: int) -> Optional[str]:
    """
    1 つの入力の文から, 文を作る関数

    Parameters
    ----------
    model: Opened
        モデル
    text: str
        入力の文
    seed: int
        乱数の種 (言葉をランダムに選ぶモデルで使う)

    Returns
    ----------
    made: Optional[str]
        作った文 (作れなければ None)
    """
    bundle = model.bundle
    # 推論パッケージに書いてある種のままだと, どの件でも同じ乱数の並びになり,
    # たまたま良い並びかどうかが全ての組に響く
    if bundle.procedure is not None:
        bundle = replace(bundle, info={
            **bundle.info, "procedure": {**bundle.procedure, "seed": seed}
        })
    frame = pd.DataFrame({bundle.dataset.info["text_column"]: [text]})
    with PREDICT_LOCK:
        table, _, _ = on_best_device(bundle, lambda device: (
            ml_inference.predict(bundle, frame, device=device)
        ))
    row = table.iloc[0]
    made = str(row["prediction"]) if row["status"] == "ok" else None

    return made


def without_input(
    models: Sequence[Opened], text: str, pair: list[str]
) -> list[str]:
    """
    続きを書くモデルの文から, 渡した文を除く関数

    渡した文は組の上に見せるので, 左右でもう一度読ませない

    Parameters
    ----------
    models: Sequence[Opened]
        2 つのモデル
    text: str
        渡した文
    pair: list[str]
        2 つのモデルの文

    Returns
    ----------
    shown: list[str]
        2 つの文. 片方だけ除くと, どちらのモデルかが分かるので, 両方が渡した文で
        始まるときだけ除く
    """
    continued = all(
        model.bundle.state_start == "items" and made.startswith(text)
        for model, made in zip(models, pair, strict=True)
    )
    shown = [made[len(text):] for made in pair] if continued else pair

    return shown


def is_alike(pair: Sequence[str]) -> bool:
    """
    2 つの文が, 読む人には同じに見えるかを返す関数

    Parameters
    ----------
    pair: Sequence[str]
        2 つの文

    Returns
    ----------
    alike: bool
        空白と改行の違いを除いて同じなら True
    """
    first, second = [" ".join(text.split()) for text in pair]

    return first == second


def few_reason(data: Data, count: int) -> Optional[str]:
    """
    集まった組が少なすぎるときの, 見比べられない理由を返す関数

    Parameters
    ----------
    data: Data
        文を作り終えた入力のデータ
    count: int
        2 つの文が違った件の数

    Returns
    ----------
    reason: Optional[str]
        理由 (足りていれば None)
    """
    more = least_pairs() - count
    if more <= 0:
        return None
    # (試していない件が残っていれば, 足りないのは件の数ではない)
    reason = FEW_DIFFERENT if data.tried == data.usable else MOSTLY_SAME
    text = reason.format(tried=data.tried, count=count, more=more)

    return text


def make_texts(
    models: Sequence[Opened], data: Data, settings: dict[str, Any],
    start: int, report: Callable[[int, Optional[int]], None]
) -> Made:
    """
    入力の文を選び, 2 つのモデルの文が違う組を集める関数

    Parameters
    ----------
    models: Sequence[Opened]
        2 つのモデル
    data: Data
        入力のデータ (組を足すときは, 前の回に返した値)
    settings: dict[str, Any]
        作る設定 (new_settings の値)
    start: int
        前の回までに作った組の数 (初めは 0)
    report: Callable[[int, Optional[int]], None]
        集まった組の数と, 組の数の見込みを受け取る関数 (止めるなら例外を投げる)

    Returns
    ----------
    made: Made
        組ごとの 2 つの文と入力の文. 足すときに違う文が無ければ, 組は空で reason
        に理由

    Raises
    ----------
    ValueError
        データを読めないか, 初めの回で組が少なすぎる場合
    """
    with PREDICT_LOCK:
        inputs = read_texts(models, data)
    usable = len(inputs.texts)
    if start == 0 and usable < least_pairs():
        raise ValueError(FEW_ROWS.format(
            count=usable, more=least_pairs() - usable
        ))
    order = np.random.default_rng(settings["seed"]).permutation(usable)
    data = replace(data, usable=usable)
    most = start + min(ROUND_PAIRS, usable - data.tried)
    files, given, tried = [], [], 0
    report(start, most)
    for place in order[data.tried:data.tried + MOST_TRIES]:
        text = inputs.texts[place]
        pair = [one_text(model, text, settings["seed"] + int(place))
                for model in models]
        made = [one for one in pair if one is not None]
        tried += 1
        if len(made) < len(pair):
            data = replace(data, failed=data.failed + 1)
        elif is_alike(made):
            data = replace(data, same=data.same + 1)
        else:
            files.append([one.encode("utf-8")
                          for one in without_input(models, text, made)])
            given.append(text.encode("utf-8"))
        report(start + len(files), most)
        if len(files) == ROUND_PAIRS:
            break
        # (すぐに次を始めると, 待っているほかの推論に順番が回らない)
        time.sleep(YIELD_SECONDS)

    data = replace(data, tried=data.tried + tried)
    reason = few_reason(data, len(files)) if start == 0 else (
        None if files else NO_MORE.format(tried=tried)
    )
    if reason is not None and start == 0:
        raise ValueError(reason)
    notes = [] if inputs.checked else [UNCHECKED]
    if data.failed:
        notes.append(FAILED.format(count=data.failed))
    result = Made(files, settings, notes, given, data, reason)

    return result
