"""
学習しない既製のモデルの推論パッケージ (ML-Inference のパッケージのバージョン 6) の下見と作り方

出どころ (ライブラリ), モデルの名前, 重みの名前から, 種類の名前の表,
前処理, 重みのファイルの名前とライセンスの情報を読み, 推論パッケージを作る. 重みは
推論パッケージにコピーせず, 使うときに出どころから読む (ML-Inference の決まり)
"""

import hashlib
import os
import re
import threading
import time
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any, Optional
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import ml_inference
import torch
from ml_modelcontrol import pretrained_info

from ml_provide.sentences import inner

# 名前の長さの上限 (モデルと重みの名前)
MAX_READY_NAME = 120

# 重みのハッシュ値の形 (sha256 の 16 進の 64 文字)
SHA256 = re.compile(r"^[0-9a-f]{64}$")

# 既製のモデルの推論パッケージを作る処理を 1 つずつにする鍵 (初回は重みを取りに
# 行くので, 同じファイルを同時に取りに行かないように)
READY_LOCK = threading.Lock()

# 重みの取得の時間の上限 (秒. 全体と, 1 回の読み込みで待つ長さ). 超えたら
# 止めて鍵を手放す (ぶら下がった取得で他の作成を待たせないため)
FETCH_SECONDS = 600.0
READ_SECONDS = 30.0

# このアプリが時間の上限を付けて重みを取る出どころ (重みを URL から
# PyTorch の保存場所の checkpoints にファイルの名前で置き, そこから読むもの.
# 他の出どころはライブラリの読み方に任せる)
FETCHED_LIBRARIES = ("torchvision",)

# 重みを読む 1 回の大きさの上限 (バイト. 届いた分だけ読む)
CHUNK = 1 << 16

# torch.hub と同じ, ファイルの名前に入ったハッシュ値の頭の形
HASH_PREFIX = re.compile(r"-([a-f0-9]*)\.")


class FetchError(Exception):
    """
    出どころから重みを取れないエラー (ネットワークのエラーと時間の上限)
    """

# 画面に返すライセンスの項目 (ML-Inference が ready.license にコピーするもの)
LICENSE_KEYS = (
    "license", "status", "unknown_reason", "basis", "redistributable",
    "gated", "alert", "message", "source", "url", "attribution", "credit"
)


def ready_names(library: str, model: str, weights: str) -> tuple[str, ...]:
    """
    出どころ, モデル, 重みの名前を確かめて前後の空白を除く関数

    Parameters
    ----------
    library: str
        出どころ (READY_LIBRARIES の名前)
    model: str
        モデルの名前
    weights: str
        重みの名前

    Returns
    ----------
    names: tuple[str, ...]
        前後の空白を除いた出どころ, モデル, 重みの名前

    Raises
    ----------
    ValueError
        出どころが無い場合と, 名前が空か長すぎる場合
    """
    # 出どころは登録簿の名前だけ
    names = (library.strip(), model.strip(), weights.strip())
    if names[0] not in ml_inference.READY_LIBRARIES:
        raise ValueError(
            f"既製のモデルの出どころ {names[0] or '(空)'} はありません "
            f"(出どころ: {'、'.join(ml_inference.READY_LIBRARIES)})。"
        )
    for label, name in (("モデル", names[1]), ("重み", names[2])):
        if not name:
            raise ValueError(f"{label}の名前を書いてください。")
        if len(name) > MAX_READY_NAME:
            raise ValueError(
                f"{label}の名前は {MAX_READY_NAME} 文字までです。"
            )

    return names


def ready_license(found: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    出どころの重みのライセンスの情報を読む関数

    ML-ModelControl の pretrained_info で読む (torchvision は機械で読める
    情報が無いので unknown). 読めなければ None (ML-Inference が読めな
    かったと記録する)

    Parameters
    ----------
    found: dict[str, Any]
        READY_LIBRARIES の関数の結果 (unit, params)

    Returns
    ----------
    info: Optional[dict[str, Any]]
        pretrained_info の結果 (読めなければ None)
    """
    # 読めない出どころは警告として画面に出す (作るのは止めない)
    try:
        info: Optional[dict[str, Any]] = pretrained_info(
            str(found["unit"]), dict(found["params"])
        )
    except Exception:
        return None

    return info


def license_view(info: Optional[dict[str, Any]]) -> dict[str, Any]:
    """
    ライセンスの情報を画面に返す形にする関数

    Parameters
    ----------
    info: Optional[dict[str, Any]]
        pretrained_info の結果

    Returns
    ----------
    view: dict[str, Any]
        LICENSE_KEYS の項目 (読めなければ警告の文)
    """
    # 読めないものは分からないものとして警告
    if info is None:
        view: dict[str, Any] = {
            "license": None, "status": "unknown", "redistributable": False,
            "gated": False, "alert": True,
            "message": "ライセンスの情報を読めませんでした。使う前に配布元で"
            "確認してください。",
            "source": "読み取り不可",
            "url": None,
            "unknown_reason": "not_read",
            "basis": "source",
            "attribution": None,
            "credit": None,
        }
        return view
    view = {key: info.get(key) for key in LICENSE_KEYS}

    return view


def preview_ready(library: str, model: str, weights: str) -> dict[str, Any]:
    """
    既製のモデルの推論パッケージを作る前に, 種類の名前の表, 前処理, 重みのファイル,
    ライセンスを読む関数 (重みは取りに行かない)

    Parameters
    ----------
    library: str
        出どころ
    model: str
        モデルの名前
    weights: str
        重みの名前 (DEFAULT はバージョンの決まった名前に直る)

    Returns
    ----------
    preview: dict[str, Any]
        library, model, weights (直した名前), classes, input, preprocess,
        url, file, license
    """
    # 出どころの読み方は ML-Inference の READY_LIBRARIES
    library, model, weights = ready_names(library, model, weights)
    found = ml_inference.READY_LIBRARIES[library](model, weights)
    preview = {
        "library": library,
        "model": model,
        "weights": str(found["params"].get("weights") or weights),
        "classes": [str(name) for name in found["classes"]],
        "input": found.get("input"),
        "preprocess": dict(found["preprocess"]),
        "url": found.get("url"),
        "file": found.get("file"),
        "license": license_view(ready_license(found)),
    }

    return preview


def make_ready(
    place: Path, library: str, model: str, weights: str,
    name: str, sha256: Optional[str] = None
) -> dict[str, Any]:
    """
    既製のモデルの推論パッケージを作る関数

    Parameters
    ----------
    place: Path
        作るディレクトリ (まだ無い場所)
    library: str
        出どころ
    model: str
        モデルの名前
    weights: str
        重みの名前
    name: str
        推論パッケージの名前
    sha256: Optional[str] = None
        決めておいた重みのハッシュ値 (渡すと, 読んだ重みと違えば作らない)

    Returns
    ----------
    info: dict[str, Any]
        書き出した inference.yaml の中身

    Raises
    ----------
    ValueError
        名前かハッシュ値の形が違う場合と, ML-Inference が作れない場合
    FetchError
        重みを出どころから取れない場合と, 取得が時間の上限を超えた場合
    """
    # ハッシュ値は小文字の 16 進の 64 文字にそろえる
    library, model, weights = ready_names(library, model, weights)
    pinned = (sha256 or "").strip().lower() or None
    if pinned is not None and not SHA256.match(pinned):
        raise ValueError("重みのハッシュ値は sha256 の 16 進の 64 文字で書いてください。")

    # 下見と同じライセンスの情報を渡し, 重みを読んでハッシュ値を固定 (読めない
    # ライセンスも警告の付いた情報にして, 推論パッケージの画面で警告する)
    found = ml_inference.READY_LIBRARIES[library](model, weights)
    license = ready_license(found) or {
        "unit": found["unit"], **license_view(None)
    }
    with READY_LOCK:
        if library in FETCHED_LIBRARIES:
            fetch_weights(found)
        info: dict[str, Any] = ml_inference.make_ready_bundle(
            place, model, weights, library=library, sha256=pinned,
            name=name, license=license
        )

    return info


def fetch_weights(found: dict[str, Any]) -> None:
    """
    出どころの重みのファイルが PyTorch の保存場所に無ければ, 時間の上限を
    付けて取りに行く関数

    保存場所にあれば何もしない (ML-Inference はここから読む). 取ったファイル
    は, 名前にハッシュ値の頭があれば torch.hub と同じく比べ, 確かめてから置く

    Parameters
    ----------
    found: dict[str, Any]
        READY_LIBRARIES の関数の結果 (url, file)

    Returns
    ----------
    None

    Raises
    ----------
    FetchError
        取れない場合, 時間の上限を超えた場合, ハッシュ値の頭が違う場合, https
        でない URL への転送
    """
    # URL もファイルの名前も無い出どころは, ライブラリの読み方に任せる
    url = str(found.get("url") or "")
    name = Path(str(found.get("file") or "")).name
    if not url or not name:
        return
    target = Path(torch.hub.get_dir()) / "checkpoints" / name
    if target.is_file():
        return
    if urlparse(url).scheme != "https":
        raise FetchError(f"重みの URL {url} は https ではないので取りに行きません。"
            "信頼できる重みのファイルを PyTorch の保存場所 (torch.hub.get_dir() の checkpoints) に置いてください。")

    # 隣の一時ファイルに書き, 確かめてから入れ替える (途中のファイルを
    # 重みとして読ませない. エラーでも上限でも一時ファイルは消す)
    target.parent.mkdir(parents=True, exist_ok=True)
    writing = target.with_name(f".{name}.fetching")
    try:
        digest = download(url, name, writing)
        match = HASH_PREFIX.search(name)
        if match and not digest.startswith(match.group(1)):
            raise FetchError(
                f"取った重み {name} のハッシュ値が名前のハッシュ値の頭 "
                f"{match.group(1)} と違います (取得の途中で壊れたか、"
                "出どころが変わったかもしれません)。作り直してください。続くなら、"
                "信頼できる重みのファイルを PyTorch の保存場所 (torch.hub.get_dir() の checkpoints) に置いてください。"
            )
        os.replace(writing, target)
    finally:
        writing.unlink(missing_ok=True)


def download(url: str, name: str, writing: Path) -> str:
    """
    URL の中身を時間の上限を付けて一時ファイルに書く関数

    Parameters
    ----------
    url: str
        重みの URL (https)
    name: str
        重みのファイルの名前 (エラーメッセージに使う)
    writing: Path
        書く一時ファイル

    Returns
    ----------
    digest: str
        書いた中身の sha256 (16 進)

    Raises
    ----------
    FetchError
        取れない場合 (https でない URL への転送も), 時間の上限を超えた場合
    """
    # 届いた分だけ返す read1 で小さく読み, 塊ごとに全体の上限を見る
    # (read は塊がたまるまで返らず, 細い流れで上限を超えても止まらない)
    hint = (
        f"ネットワークを確認するか、{name} を PyTorch の保存場所 "
        "(torch.hub.get_dir() の checkpoints) に置いてください。"
    )
    sha = hashlib.sha256()
    deadline = time.monotonic() + FETCH_SECONDS
    try:
        with open_url(url, READ_SECONDS) as response, writing.open(
            "wb"
        ) as file:
            final = str(response.geturl() or url)
            if urlparse(final).scheme != "https":
                raise FetchError(
                    f"重み {name} の URL が https でない {final} に転送された"
                    "ので取りに行きません。信頼できる重みのファイルを PyTorch の保存場所 (torch.hub.get_dir() の checkpoints) に置いてください。"
                )
            read = getattr(response, "read1", None) or response.read
            while chunk := read(CHUNK):
                if time.monotonic() > deadline:
                    raise TimeoutError
                sha.update(chunk)
                file.write(chunk)
    except FetchError:
        raise
    except TimeoutError as error:
        raise FetchError(
            f"重み {name} の取得が時間の上限 (全体で {FETCH_SECONDS:g} 秒、"
            f"途切れて {READ_SECONDS:g} 秒) を超えました。{hint}。"
        ) from error
    except Exception as error:
        raise FetchError(
            f"重み {name} を {url} から取れません ({type(error).__name__}: "
            f"{inner(error)})。{hint}"
        ) from error

    return sha.hexdigest()


class HttpsOnlyRedirect(HTTPRedirectHandler):
    """
    https でない URL への転送を断る転送の扱い
    """

    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str,
        headers: HTTPMessage, newurl: str
    ) -> Optional[Request]:
        """
        転送先が https なら転送の要求を作り, でなければ断る関数

        Parameters
        ----------
        req: Request
            元の要求
        fp: IO[bytes]
            応答
        code: int
            状態の番号
        msg: str
            状態の文
        headers: HTTPMessage
            応答のヘッダー
        newurl: str
            転送先

        Returns
        ----------
        request: Optional[Request]
            転送の要求

        Raises
        ----------
        FetchError
            転送先が https でない場合
        """
        # 転送の度に転送先の scheme を確かめる
        if urlparse(newurl).scheme != "https":
            raise FetchError(
                f"重みの URL が https でない {newurl} に転送されたので取りに"
                "行きません。信頼できる重みのファイルを PyTorch の保存場所 (torch.hub.get_dir() の checkpoints) に置いてください。"
            )
        request = super().redirect_request(
            req, fp, code, msg, headers, newurl
        )

        return request


# https でない転送を断る opener
OPENER = build_opener(HttpsOnlyRedirect)


def open_url(url: str, timeout: float) -> Any:
    """
    https でない転送を断る opener で URL を開く関数

    Parameters
    ----------
    url: str
        URL
    timeout: float
        1 回の読み込みで待つ秒

    Returns
    ----------
    response: Any
        応答
    """
    # 転送の扱いは HttpsOnlyRedirect
    response = OPENER.open(url, timeout=timeout)

    return response
