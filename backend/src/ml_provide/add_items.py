"""
取り分けた評価に, 後から集めたデータを足す API

評価の行が少ないと, 2 つのモデルのどちらが良いかを言い切れない. 後から集めた
データのうち, 比べるどのモデルも学習に使っていないものだけを今の評価に足して,
新しい評価として書き出す. 書き出す場所の決まりと守り方は, 行の取り分け
(set_aside) と同じ
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_provide.api import find_bundle
from ml_provide.measure import missing_columns
from ml_provide.set_aside import (
    EXISTS,
    SET_ASIDE_LOCK,
    Watched,
    absolute_path,
    opened_bundle,
    source_places,
    watched_place,
    writable_directory,
    write_error,
    written_sides,
)

router = APIRouter()

# 断る理由 (画面の文)
NO_EVALUATION = "今の評価のファイルかフォルダを指定してください。"
NO_SOURCE = "評価に足すデータのファイルかフォルダを指定してください。"
NO_TRAINED = (
    "モデル「{model}」の学習に渡したデータのファイルかフォルダを指定して"
    "ください。"
)
NO_COLUMNS = (
    "モデル「{model}」の学習に渡したデータ ({file}) に、このモデルが予測に使う"
    "列 ({names}) が無いので、評価にデータを足せません。学習のときのままの"
    "データを選んでください。"
)
MODEL_REASON = "モデル「{model}」を確かめる所で止まりました。{reason}"
NO_DIRECTORY = "新しい評価を書き出すフォルダを指定してください。"
BROKEN_KEY = (
    "同じ人や物を表す列の名前に、文字として読めないものがあります。列の名前を"
    "書き直してください。"
)
CHANGED = (
    "評価にデータを足している間に、{what} ({file}) が書き換わったか、消され"
    "ました。もう一度試してください。"
)
REBUILT = (
    "評価にデータを足している間に、推論パッケージ「{model}」が作り直されたか、"
    "消されました。もう一度試してください。"
)

# 途中で変わったことを知らせる文での, データの呼び方
EVALUATION = "今の評価"
SOURCE = "足すデータ"
TRAINED = "モデル「{model}」の学習に渡したデータ"

# 名前が同じモデルを見分ける呼び方 (番号は渡した順)
SAME_NAME = "{name} ({number} つ目)"


class ModelToCompare(BaseModel):
    # 登録した推論パッケージの id
    bundle: str
    # 学習に渡したデータの場所 (評価を取り分けたモデルでは, 残りの側) と,
    # 読み込みの設定
    source: str
    options: Optional[dict[str, Any]] = None


class AddItemsRequest(BaseModel):
    # 今の評価 (取り分けや列足しの evaluation の path と options)
    evaluation: str
    evaluation_options: Optional[dict[str, Any]] = None
    # 足すデータの場所と, 読み込みの設定
    source: str
    options: Optional[dict[str, Any]] = None
    # 比べる全てのモデル. 渡さなかったモデルが学習に使った行は見分けられない
    models: list[ModelToCompare]
    # 会員番号のように, 同じ人や物を表す列の名前
    key_columns: list[str] = Field(default_factory=list)
    # 新しい評価を書き出すフォルダ (まだ無い場所)
    directory: str


@dataclass(frozen=True)
class Compared:
    # 画面の文での名前
    name: str
    bundle: ml_inference.Bundle
    # 学習に渡したデータと, その読み込みの設定
    source: Path
    options: Optional[dict[str, Any]]


def is_readable(name: str) -> bool:
    """
    列の名前を, 応答の文に入れて返せるかを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    readable: bool
        UTF-8 で書けるか (対の無いサロゲートがあれば False)
    """
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False

    return True


def model_error(name: str, reason: str) -> HTTPException:
    """
    1 つのモデルのことで止まったと分かる, 400 の例外を返す関数

    Parameters
    ----------
    name: str
        モデルの, 画面の文での名前
    reason: str
        止まった理由

    Returns
    ----------
    exception: HTTPException
        400 の例外
    """
    exception = HTTPException(
        400, MODEL_REASON.format(model=name, reason=reason)
    )

    return exception


def opened_models(
    entries: dict[str, dict[str, Any]], models: list[ModelToCompare],
    names: list[str]
) -> dict[str, tuple[ml_inference.Bundle, Watched]]:
    """
    比べる推論パッケージを, 読む前の中身の印と一緒に開く関数

    Parameters
    ----------
    entries: dict[str, dict[str, Any]]
        id から推論パッケージの登録
    models: list[ModelToCompare]
        比べるモデル (渡した順)
    names: list[str]
        モデルごとの, 画面の文での名前

    Returns
    ----------
    opened: dict[str, tuple[ml_inference.Bundle, Watched]]
        id から, 推論パッケージと, その場所と印

    Raises
    ----------
    HTTPException
        読めない推論パッケージがある場合は 400
    """
    opened: dict[str, tuple[ml_inference.Bundle, Watched]] = {}
    for model, name in zip(models, names, strict=True):
        if model.bundle in opened:
            continue
        try:
            opened[model.bundle] = opened_bundle(
                entries[model.bundle], REBUILT.format(model=name)
            )
        except HTTPException as error:
            raise model_error(name, str(error.detail)) from error

    return opened


def watched_data(
    body: AddItemsRequest, evaluation: Path, source: Path,
    models: list[Compared]
) -> list[Watched]:
    """
    読む全てのデータを, 読む前に取った印と一緒に返す関数

    2 つのモデルを同じデータで学習していることが多い. 同じ場所は, 何度出てきて
    も中身を 1 度だけ読む

    Parameters
    ----------
    body: AddItemsRequest
        リクエスト (読み込みの設定を使う)
    evaluation: Path
        今の評価
    source: Path
        足すデータ
    models: list[Compared]
        比べるモデル

    Returns
    ----------
    watched: list[Watched]
        重ならないデータの場所と印

    Raises
    ----------
    ValueError
        今の評価か足すデータに, 読めないファイルがある場合
    HTTPException
        学習に渡したデータに読めないファイルがある場合は 400
    """
    found: dict[Path, tuple[ml_inference.Bundle, str, Optional[str]]] = {}
    for model in models:
        for what, path, options, name in (
            (EVALUATION, evaluation, body.evaluation_options, None),
            (SOURCE, source, body.options, None),
            (TRAINED.format(model=model.name), model.source, model.options,
             model.name),
        ):
            for place in source_places(model.bundle, path, options):
                found.setdefault(place, (
                    model.bundle, CHANGED.format(what=what, file=place.name),
                    name
                ))
    watched = []
    for place, (bundle, changed, name) in found.items():
        try:
            watched.append(watched_place(bundle, place, changed))
        except ValueError as error:
            if name is None:
                raise
            raise model_error(name, str(error)) from error

    return watched


def shown_names(names: list[str]) -> list[str]:
    """
    比べるモデルの, 画面の文での名前を返す関数

    Parameters
    ----------
    names: list[str]
        渡した順の, 登録した名前

    Returns
    ----------
    shown: list[str]
        同じ名前がほかにもあれば, 何番目かを付けた名前
    """
    shown = [
        name if names.count(name) == 1
        else SAME_NAME.format(name=name, number=number)
        for number, name in enumerate(names, 1)
    ]

    return shown


def add_error(
    error: Exception, directory: Path, files: list[Path],
    models: list[Compared]
) -> HTTPException:
    """
    足せなかった失敗を, どのモデルのデータのことかが分かる 400 の例外にする関数

    Parameters
    ----------
    error: Exception
        起きた失敗
    directory: Path
        書き出すフォルダ
    files: list[Path]
        今の評価と足すデータ
    models: list[Compared]
        比べるモデル (渡した順)

    Returns
    ----------
    exception: HTTPException
        400 の例外
    """
    if isinstance(error, HTTPException):
        return error
    if not isinstance(error, ml_inference.ModelDataError):
        return write_error(error, directory, files, None)

    # 1 つのモデルの学習に渡したデータが原因の失敗. 元の例外から, 理由を読む
    model = models[error.position]
    cause = error.__cause__ if isinstance(error.__cause__, Exception) else (
        error
    )
    names = missing_columns(model.bundle, cause)
    if names is not None:
        failed = HTTPException(400, NO_COLUMNS.format(
            model=model.name, file=model.source.name, names=names
        ))
    else:
        reason = write_error(cause, directory, [model.source], None).detail
        # 書き換えない文なら, 何のデータかを ML-Inference が直した方を使う
        failed = model_error(
            model.name, str(error) if reason == str(cause) else reason
        )

    return failed


@router.post("/evaluations/add-items")
def add_evaluation_items(
    request: Request, body: AddItemsRequest
) -> dict[str, Any]:
    """
    今の評価に, 比べるどのモデルも学習に使っていないデータを足して, 新しい評価
    として書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: AddItemsRequest
        今の評価, 足すデータ, 比べる全てのモデル, 書き出す場所

    Returns
    ----------
    result: dict[str, Any]
        ml_inference.add_evaluation_items の値. 新しい評価 evaluation (path,
        rows, options, loader), 今の評価の数 before, 渡したデータの数 given,
        足した数 added, 足さなかった理由ごとの数 left_out, 使わなかった列の
        名前 unused_columns, 数の単位 unit (行か件), 知らせる文の並び notes
        (書き方が前からある行と違う列など. 無ければ空), 足せない理由の reason
        と, それが 1 つのモデルのことなら models の何番目か (0 から) の
        reason_model. 足せないのは普通に起きるので, エラーにはしない

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. モデルが 1 つも無い場合, データが無い
        か読めない場合, 列の名前を読めない場合, 書き出せない場合, 途中で推論
        パッケージかデータが変わった場合は 400
    """
    # 対の無い文字があると, 理由の文に入れて返せない
    if any(not is_readable(name) for name in body.key_columns):
        raise HTTPException(400, BROKEN_KEY)
    entries = {model.bundle: find_bundle(request, model.bundle)
               for model in body.models}
    evaluation = absolute_path(body.evaluation, NO_EVALUATION)
    source = absolute_path(body.source, NO_SOURCE)
    names = shown_names([entries[model.bundle]["name"]
                         for model in body.models])
    trained = [
        absolute_path(model.source, NO_TRAINED.format(model=name))
        for model, name in zip(body.models, names, strict=True)
    ]
    directory = writable_directory(request, body.directory, NO_DIRECTORY)
    with SET_ASIDE_LOCK:
        opened = opened_models(entries, body.models, names)
        models = [
            Compared(name, opened[model.bundle][0], path, model.options)
            for model, name, path in zip(body.models, names, trained,
                                         strict=True)
        ]
        # 順番を待つ間に, 前の書き出しが同じ場所に書いていることがある
        if directory.exists():
            raise HTTPException(400, EXISTS.format(directory=directory))
        try:
            result = written_sides(
                lambda: ml_inference.add_evaluation_items(
                    evaluation, source, directory, [
                        {"bundle": model.bundle, "path": model.source,
                         "options": model.options} for model in models
                    ], body.evaluation_options, body.options, body.key_columns
                ), directory, [
                    *(one for _, one in opened.values()),
                    *watched_data(body, evaluation, source, models)
                ]
            )
        except Exception as error:
            raise add_error(
                error, directory, [evaluation, source], models
            ) from error
    if result["reason_model"] is not None:
        result["reason"] = MODEL_REASON.format(
            model=names[result["reason_model"]], reason=result["reason"]
        )

    return result
