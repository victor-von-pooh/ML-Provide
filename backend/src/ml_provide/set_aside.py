"""
問題のデータを, 評価に使う行と次の問題に渡す残りの行に分けて書き出す API

書き出す場所は, 呼ぶ側 (ML-Studio) が決める. 取り分けた行は後の問いでも使う
ので, 推論パッケージを消しても残るように, このアプリの保存場所には置かない.
読めるファイルと同じく場所は限らず, 起動ごとのトークンで守る
"""

import contextlib
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from ml_inference.evaluation import path_version
from pydantic import BaseModel

from ml_provide.api import (
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
)
from ml_provide.cache import read_bundle
from ml_provide.measure import data_mark, missing_columns
from ml_provide.reasons import read_reason, user_reason

router = APIRouter()

# 取り分けを 1 つずつにする鍵 (大きな表でメモリを使い切らないように. 同じ場所
# に 2 つが同時に書かないためにも要る). モデルは動かさないので, 推論の鍵は
# 取らずに, 推論を待たせない
SET_ASIDE_LOCK = threading.Lock()

# 断る理由 (画面の文)
NO_SOURCE = "取り分けるデータのファイルを指定してください。"
NO_DIRECTORY = "取り分けた行を書き出すフォルダを指定してください。"
EXISTS = "{directory} は既にあります。まだ無いフォルダを指定してください。"
INSIDE = (
    "推論パッケージのフォルダの中には書き出せません。別の場所を指定してくだ"
    "さい。"
)
UNWRITABLE = (
    "{directory} に書き出せません。書き込める場所か、名前が長すぎないか、"
    "ディスクに空きがあるかを確認してください。"
)
NO_COLUMNS = (
    "モデルが予測に使う列 ({names}) がデータに無いので、評価に使う行を取り分けら"
    "れません。学習に使ったデータと同じ列があるデータを選んでください。"
)
CHANGED = (
    "取り分けている間にデータが書き換わりました。もう一度取り分けてください。"
)
REBUILT = (
    "取り分けている間に推論パッケージが作り直されたか、消されました。もう一度"
    "取り分けてください。"
)


class SetAsideRequest(BaseModel):
    # 問題のデータの場所と, 読み込みの設定 (推論パッケージの設定に上書きする)
    source: str
    options: Optional[dict[str, Any]] = None
    # 2 つの CSV を書き出すフォルダ (まだ無い場所)
    directory: str


def places_of(
    request: Request, body: SetAsideRequest
) -> tuple[Path, Path]:
    """
    データの場所と書き出す場所を確かめる関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: SetAsideRequest
        データの場所と, 書き出す場所

    Returns
    ----------
    places: tuple[Path, Path]
        データの場所と, 書き出す場所 (どちらも絶対パス)

    Raises
    ----------
    HTTPException
        どちらかが空か, 推論パッケージの中に書き出す場合は 400
    """
    if not body.source.strip():
        raise HTTPException(400, NO_SOURCE)
    if not body.directory.strip():
        raise HTTPException(400, NO_DIRECTORY)
    source, directory = (
        Path(text).expanduser().resolve()
        for text in (body.source, body.directory)
    )
    # 中に書くと, 推論パッケージが作り直されたことになり, 消すと一緒に消える
    if any(directory.is_relative_to(entry["path"])
           for entry in get_store(request).read()):
        raise HTTPException(400, INSIDE)

    return source, directory


def is_same(path: Path, mark: str) -> bool:
    """
    前に印を取ったファイルかフォルダの中身が, 変わっていないかを返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    mark: str
        前に取った中身の印

    Returns
    ----------
    same: bool
        同じ中身か (消えたか, 読めなくなっていれば偽)
    """
    try:
        same = bool(path_version(path) == mark)
    except OSError:
        same = False

    return same


@contextlib.contextmanager
def tidy_parents(directory: Path) -> Iterator[None]:
    """
    書き出すために新しく作った上のフォルダを, 何も書き出さなかったときに
    消す関数

    Parameters
    ----------
    directory: Path
        書き出すフォルダ

    Returns
    ----------
    iterator: Iterator[None]
        書き出している間
    """
    # まだ無い上のフォルダ (深い順. 中に何かあれば, 消さずに残る)
    parents = [place for place in directory.parents if not place.exists()]
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            for place in parents:
                place.rmdir()


def written_sides(
    bundle: ml_inference.Bundle, made: str, source: Path, directory: Path,
    options: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    行を取り分けて書き出し, 途中で元が変わっていれば断る関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    made: str
        読む前に取った, 推論パッケージの中身の印
    source: Path
        問題のデータ
    directory: Path
        書き出すフォルダ
    options: Optional[dict[str, Any]]
        読み込みの設定

    Returns
    ----------
    result: dict[str, Any]
        ml_inference.set_aside_rows の値

    Raises
    ----------
    ValueError
        書き出す場所がもうあるか, データが無いか読めないか, 途中で推論
        パッケージかデータが変わった場合
    OSError
        書き出せない場合
    """
    # 順番を待つ間に, 前の取り分けが同じ場所に書いていることがある
    if directory.exists():
        raise ValueError(EXISTS.format(directory=directory))
    # フォルダは必ず理由が返る. 印を取るために, 中の画像などを全て読まない
    mark = None if source.is_dir() else data_mark(bundle, source)
    result: dict[str, Any] = {}
    failure: Optional[Exception] = None
    with tidy_parents(directory):
        try:
            result = ml_inference.set_aside_rows(
                bundle, source, directory, options
            )
        except Exception as error:
            failure = error

        # 途中で変わったために起きた失敗と理由は, 元の文では直し方が分から
        # ないので, 変わったことを先に知らせる
        changed = None
        if not is_same(bundle.path, made):
            changed = REBUILT
        elif mark is not None and not is_same(source, mark):
            changed = CHANGED
        if changed is not None:
            if result.get("evaluation") is not None:
                shutil.rmtree(directory)
            raise ValueError(changed) from failure
        if failure is not None:
            raise failure

    return result


@router.post("/bundles/{bundle_id}/set-aside")
def set_aside(
    request: Request, bundle_id: str, body: SetAsideRequest
) -> dict[str, Any]:
    """
    問題のデータを, 推論パッケージが学習に使っていない評価の行と, 次の問題に
    渡す残りの行に分けて, 2 つの CSV に書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: SetAsideRequest
        データの場所, 読み込みの設定, 書き出す場所

    Returns
    ----------
    result: dict[str, Any]
        ml_inference.set_aside_rows の値. evaluation と rest (path, rows,
        options), どちらにも入れなかった行の数 excluded, 取り分けられない
        理由の reason. 取り分けられないのは普通に起きるので, エラーには
        しない. options の None は, 学習のときの設定を打ち消す値なので,
        除かずに返す

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. データが無いか読めない場合, 書き出せ
        ない場合, 途中で推論パッケージかデータが変わった場合は 400
    """
    path = str(find_bundle(request, bundle_id)["path"])
    source, directory = places_of(request, body)
    with SET_ASIDE_LOCK:
        # 印は読む前に取る. 後に取ると, 間に作り直されたことに気付けない
        try:
            made = path_version(Path(path))
            bundle = read_bundle(path)
        except (OSError, *USER_ERRORS) as error:
            raise bundle_error(path, error) from error
        try:
            result = written_sides(bundle, made, source, directory,
                                   body.options)
        except OSError as error:
            raise HTTPException(
                400, UNWRITABLE.format(directory=directory)
            ) from error
        except Exception as error:
            failed = user_code_error(error)
            names = missing_columns(bundle, error)
            if names is not None:
                failed.detail = NO_COLUMNS.format(names=names)
            elif isinstance(error, ValueError) and (
                reason := read_reason(error, source)
            ):
                # read_reason は, 読み方の欄がこのアプリの画面にあるものと
                # して案内を書き換えるので, 書き換える前の文があれば使う
                failed.detail = user_reason(error.__cause__) or reason
            raise failed from error

    return result
