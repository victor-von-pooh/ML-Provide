"""
問題のデータを, 評価に使う分と次の問題に渡す残りに分けて書き出す API

表のファイルは行ごとに分けて 2 つの CSV に, 画像や音声のフォルダは件ごとに
分けて 2 つのフォルダに書き出す.

書き出す場所は, 呼ぶ側 (ML-Studio) が決める. 取り分けたデータは後の問いでも
使うので, 推論パッケージを消しても残るように, このアプリの保存場所には置か
ない. 読めるファイルと同じく場所は限らず, 起動ごとのトークンで守る
"""

import contextlib
import hashlib
import json
import os
import shutil
import threading
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from ml_inference.evaluation import path_version
from ml_inference.predict import TABLE_KINDS
from pydantic import BaseModel

from ml_provide.api import (
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
)
from ml_provide.cache import read_bundle
from ml_provide.mask_results import folders_beside
from ml_provide.measure import data_mark, missing_columns
from ml_provide.reasons import read_reason, user_reason

router = APIRouter()

# 取り分けと, 取り分けた評価に列やデータを足すことを, 1 つずつにする鍵 (大きな
# データでメモリを使い切らないように. 同じ場所に 2 つが同時に書かないためにも
# 要る). モデルは動かさないので, 推論の鍵は取らずに, 推論を待たせない
SET_ASIDE_LOCK = threading.Lock()

# 断る理由 (画面の文)
NO_SOURCE = "取り分けるデータのファイルかフォルダを指定してください。"
NO_DIRECTORY = "取り分けたデータを書き出すフォルダを指定してください。"
EXISTS = "{directory} は既にあります。まだ無いフォルダを指定してください。"
INSIDE = (
    "推論パッケージのフォルダの中には書き出せません。別の場所を指定してくだ"
    "さい。"
)
UNOPENED = (
    "{path} を開けません。場所の書き方と、開く権限があるかを確認してください。"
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
    # 2 つの CSV か, 2 つのフォルダを書き出すフォルダ (まだ無い場所)
    directory: str


def folder_stamp(path: Path) -> str:
    """
    フォルダの中のファイルが変わったかを見分ける印を, 中身を読まずに返す関数

    画像や音声の中身を全て読むと, 取り分けるのと同じくらい時間がかかるため

    Parameters
    ----------
    path: Path
        フォルダ

    Returns
    ----------
    stamp: str
        全てのファイルの場所, 大きさ, 更新時刻から作った印. 名前が「.」で
        始まるファイルとフォルダは除く (OS がフォルダを開いただけで作るため)

    Raises
    ----------
    OSError
        フォルダが無い場合
    """
    path.stat()
    found: list[list[Any]] = []
    for folder, below, names in os.walk(path):
        below[:] = [name for name in below if not name.startswith(".")]
        for name in names:
            if name.startswith("."):
                continue
            file = Path(folder, name)
            # (リンクの先が無いファイルは, 場所だけを残す)
            size = time = None
            with contextlib.suppress(OSError):
                status = file.stat()
                size, time = status.st_size, status.st_mtime_ns
            found.append([file.relative_to(path).as_posix(), size, time])
    stamp = hashlib.sha256(json.dumps(sorted(found)).encode()).hexdigest()

    return stamp


@dataclass(frozen=True)
class Watched:
    # 読むファイルかフォルダと, 読む前に取った中身の印
    path: Path
    mark: str
    # 書き出している間に変わったときの, 画面の文
    changed: str
    # 印を取る関数
    read: Callable[[Path], str] = path_version

    def is_same(self) -> bool:
        """
        中身が, 印を取ったときから変わっていないかを返すメソッド

        Returns
        ----------
        same: bool
            同じ中身か (消えたか, 読めなくなっていれば偽)
        """
        try:
            same = self.read(self.path) == self.mark
        except OSError:
            same = False

        return same


def absolute_path(text: str, empty: str) -> Path:
    """
    リクエストの場所を絶対パスにする関数

    Parameters
    ----------
    text: str
        場所
    empty: str
        空のときの画面の文

    Returns
    ----------
    path: Path
        絶対パス (無い場所は, 読むときか書くときの文で断るので, ここでは
        断らない)

    Raises
    ----------
    HTTPException
        空の場合と, 開けない場合 (使えない文字がある, 長すぎる, 上のフォルダ
        を開く権限が無いなど) は 400
    """
    if not text.strip():
        raise HTTPException(400, empty)
    try:
        path = Path(text).expanduser().resolve()
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            path.stat()
    # (無いユーザーの ~ は RuntimeError, 使えない文字は ValueError)
    except (OSError, RuntimeError, ValueError) as error:
        # (JSON で送った文字には, 画面に返せないものも入る)
        shown = text.encode("utf-8", "replace").decode("utf-8")
        raise HTTPException(400, UNOPENED.format(path=shown)) from error

    return path


def place_mark(path: Path) -> Optional[tuple[int, int]]:
    """
    名前の書き方が違っても同じ場所と分かる印を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ

    Returns
    ----------
    mark: Optional[tuple[int, int]]
        ディスクとその中の番号 (場所が無ければ None)
    """
    try:
        status = path.stat()
    except OSError:
        return None

    return status.st_dev, status.st_ino


def same_name(path: Path) -> Path:
    """
    同じ場所を指しうる名前を, 1 つの書き方にそろえる関数

    大文字と小文字や, 濁点の付け方の違う名前を区別しない OS がある. 区別する OS
    でも, 名前がそこまで似た場所には書かせなくて困らない

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    path: Path
        書き方をそろえた場所 (比べるためだけに使う)
    """
    path = Path(unicodedata.normalize("NFC", str(path)).casefold())

    return path


def writable_directory(
    request: Request, text: str, empty: str = NO_DIRECTORY
) -> Path:
    """
    取り分けたデータを書き出す場所を確かめる関数

    Parameters
    ----------
    request: Request
        リクエスト
    text: str
        書き出すフォルダ
    empty: str = NO_DIRECTORY
        空のときの画面の文

    Returns
    ----------
    directory: Path
        絶対パス

    Raises
    ----------
    HTTPException
        空か, 開けないか, 推論パッケージの中に書き出す場合は 400
    """
    directory = absolute_path(text, empty)
    # 中に書くと, 推論パッケージが作り直されたことになり, 消すと一緒に消える.
    # 置き場所が今だけ無い推論パッケージには印が無く, リンクの先に置いたものは
    # 名前が違うので, 名前と印の両方で比べる
    above = {place_mark(place)
             for place in (directory, *directory.parents)} - {None}
    places = [Path(entry["path"]) for entry in get_store(request).read()]
    if any(same_name(directory).is_relative_to(same_name(place))
           or place_mark(place) in above for place in places):
        raise HTTPException(400, INSIDE)

    return directory


def opened_bundle(
    entry: dict[str, Any], changed: str
) -> tuple[ml_inference.Bundle, Watched]:
    """
    推論パッケージを, 読む前の中身の印と一緒に開く関数

    印を後に取ると, 間に作り直されたことに気付けない

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    changed: str
        書き出している間に変わったときの, 画面の文

    Returns
    ----------
    opened: tuple[ml_inference.Bundle, Watched]
        推論パッケージと, その場所と印

    Raises
    ----------
    HTTPException
        読めない場合は 400
    """
    path = str(entry["path"])
    try:
        mark = path_version(Path(path))
        bundle = read_bundle(path)
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(path, error) from error

    return bundle, Watched(bundle.path, mark, changed)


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
    write: Callable[[], dict[str, Any]], directory: Path,
    watched: list[Watched]
) -> dict[str, Any]:
    """
    取り分けたデータを書き出し, 途中で元が変わっていれば断る関数

    Parameters
    ----------
    write: Callable[[], dict[str, Any]]
        書き出す関数 (evaluation と reason を持つ値を返す)
    directory: Path
        書き出すフォルダ
    watched: list[Watched]
        読むデータと推論パッケージ (先のものから, 変わったかを確かめる)

    Returns
    ----------
    result: dict[str, Any]
        write の値

    Raises
    ----------
    ValueError
        データが無いか読めないか, 途中で推論パッケージかデータが変わった場合
    OSError
        書き出せない場合
    """
    result: dict[str, Any] = {}
    failure: Optional[Exception] = None
    with tidy_parents(directory):
        try:
            result = write()
        except Exception as error:
            failure = error

        # 途中で変わったために起きた失敗と理由は, 元の文では直し方が分から
        # ないので, 変わったことを先に知らせる
        changed = next(
            (one.changed for one in watched if not one.is_same()), None
        )
        if changed is not None:
            if result.get("evaluation") is not None:
                shutil.rmtree(directory)
            raise ValueError(changed) from failure
        if failure is not None:
            raise failure

    return result


def lacking_reason(
    error: Exception, bundle: ml_inference.Bundle, no_columns: str
) -> Optional[str]:
    """
    モデルが使う列がデータに無い失敗なら, 画面に出す文を返す関数

    Parameters
    ----------
    error: Exception
        起きた失敗
    bundle: ml_inference.Bundle
        列の要るモデルの推論パッケージ
    no_columns: str
        文 (names に列の名前を入れる)

    Returns
    ----------
    reason: Optional[str]
        画面に出す文 (ほかの失敗なら None)
    """
    names = missing_columns(bundle, error)
    reason = None if names is None else no_columns.format(names=names)

    return reason


def write_error(
    error: Exception, directory: Path, files: list[Path],
    lacking: Optional[str]
) -> HTTPException:
    """
    書き出せなかった失敗を, 画面に出す 400 の例外にする関数

    Parameters
    ----------
    error: Exception
        起きた失敗
    directory: Path
        書き出すフォルダ
    files: list[Path]
        読んだファイルかフォルダ
    lacking: Optional[str]
        モデルが使う列がデータに無い失敗なら, その文 (ほかの失敗なら None)

    Returns
    ----------
    exception: HTTPException
        400 の例外
    """
    if isinstance(error, OSError):
        return HTTPException(400, UNWRITABLE.format(directory=directory))
    failed = user_code_error(error)
    if lacking is not None:
        failed.detail = lacking
    elif isinstance(error, ValueError):
        reason = next(filter(None, (
            read_reason(error, path) for path in files
        )), None)
        # read_reason は, 読み方の欄がこのアプリの画面にあるものとして案内
        # を書き換えるので, 書き換える前の文があれば使う
        if reason is not None:
            failed.detail = user_reason(error.__cause__) or reason

    return failed


def source_places(
    bundle: ml_inference.Bundle, source: Path,
    options: Optional[dict[str, Any]]
) -> tuple[Path, ...]:
    """
    書き出している間に変わったかを見る, データの場所を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Path
        データのファイルかフォルダ
    options: Optional[dict[str, Any]]
        読み込みの設定 (画像を塗り分けるモデルの, 領域のフォルダの場所を読む)

    Returns
    ----------
    places: tuple[Path, ...]
        ファイルかフォルダ. 表のモデルにフォルダを渡されたか, 画像と領域の
        フォルダが決まらなければ空. 必ず書き出せない理由が返るので, 中の
        ファイルを数え上げない
    """
    if not source.is_dir():
        return (source,)
    places: tuple[Path, ...] = ()
    if bundle.kind not in TABLE_KINDS:
        with contextlib.suppress(ValueError):
            places = (source, *folders_beside(bundle, source, options))

    return places


def watched_place(
    bundle: ml_inference.Bundle, place: Path, changed: str
) -> Watched:
    """
    データの場所を, 読む前に取った印と一緒に返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    place: Path
        source_places の返したファイルかフォルダ
    changed: str
        書き出している間に変わったときの, 画面の文

    Returns
    ----------
    watched: Watched
        データの場所と印

    Raises
    ----------
    ValueError
        読めないファイルの場合
    """
    if place.is_dir():
        watched = Watched(place, folder_stamp(place), changed, folder_stamp)
    else:
        watched = Watched(place, data_mark(bundle, place), changed)

    return watched


@router.post("/bundles/{bundle_id}/set-aside")
def set_aside(
    request: Request, bundle_id: str, body: SetAsideRequest
) -> dict[str, Any]:
    """
    問題のデータを, 推論パッケージが学習に使っていない評価の分と, 次の問題に
    渡す残りに分けて書き出す関数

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
        options, loader), 数の単位 unit (行か件), どちらにも入れなかった数
        excluded, 取り分けられない理由の reason. 取り分けられないのは普通に
        起きるので, エラーにはしない. options の None は, 学習のときの設定
        を打ち消す値なので, 除かずに返す

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. データが無いか読めない場合, 書き出せ
        ない場合, 途中で推論パッケージかデータが変わった場合は 400
    """
    entry = find_bundle(request, bundle_id)
    source = absolute_path(body.source, NO_SOURCE)
    directory = writable_directory(request, body.directory)
    with SET_ASIDE_LOCK:
        bundle, watched = opened_bundle(entry, REBUILT)
        # 順番を待つ間に, 前の取り分けが同じ場所に書いていることがある
        if directory.exists():
            raise HTTPException(400, EXISTS.format(directory=directory))
        try:
            result = written_sides(
                lambda: ml_inference.set_aside_rows(
                    bundle, source, directory, body.options
                ), directory,
                [watched, *(
                    watched_place(bundle, place, CHANGED)
                    for place in source_places(bundle, source, body.options)
                )]
            )
        except Exception as error:
            raise write_error(
                error, directory, [source],
                lacking_reason(error, bundle, NO_COLUMNS)
            ) from error

    return result
