"""
言語モデルに, ファイルの全ての件を裏で書かせる API

始める API は待たせずに返る. 進みを読み, 途中で止めても, 書けた分を結果に残す
"""
import threading
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ml_provide.api import (
    USER_ERRORS,
    PredictRequest,
    bundle_error,
    find_bundle,
    get_store,
    run_predict,
    user_code_error,
)
from ml_provide.cache import open_bundle
from ml_provide.devices import writes_language
from ml_provide.store import Store
from ml_provide.writings import (
    WRITINGS,
    NothingWritten,
    Writing,
    stop_writing,
)

router = APIRouter()

# 処理の一覧を書き換える間の鍵
WRITINGS_LOCK = threading.Lock()

# 断る理由 (画面の文)
NOT_LANGUAGE = (
    "裏で書かせられるのは、言語モデルの推論パッケージにファイルを渡すときだけ"
    "です。"
)
ALREADY = (
    "「{name}」に書かせている途中です。書き終わるのを待つか、「{name}」の画面で"
    "止めてから、始めてください。"
)
STILL = "書かせている途中です。先に止めてください。"


def write_all(
    request: Request, bundle_id: str, body: PredictRequest, job: Writing
) -> None:
    """
    全ての件を書かせて, 結果を残す関数 (裏で動かす)

    Parameters
    ----------
    request: Request
        始めたときのリクエスト (保存場所を読む)
    bundle_id: str
        推論パッケージの id
    body: PredictRequest
        渡すファイルと, 読み込みの設定
    job: Writing
        進みを書く所

    Returns
    ----------
    None
    """
    try:
        job.result = str(run_predict(request, bundle_id, body, job)["id"])
    except NothingWritten:
        with WRITINGS_LOCK:
            WRITINGS.pop((get_store(request).home, bundle_id), None)
    except HTTPException as error:
        job.error = str(error.detail)
    except Exception as error:
        job.error = str(user_code_error(error).detail)
    finally:
        job.running = False


def running_name(store: Store) -> Optional[str]:
    """
    裏で書かせている推論パッケージの名前を返す関数

    Parameters
    ----------
    store: Store
        保存場所

    Returns
    ----------
    name: Optional[str]
        名前 (書かせていなければ None)
    """
    for (home, bundle_id), job in WRITINGS.items():
        if home == store.home and job.running:
            entry = store.find(bundle_id) or {}
            return str(entry.get("name") or bundle_id)

    return None


@router.post("/bundles/{bundle_id}/writing", status_code=202)
def start_writing(
    request: Request, bundle_id: str, body: PredictRequest
) -> dict[str, Any]:
    """
    ファイルの全ての件を, 裏で書かせ始める関数

    モデルを 2 つ同時に GPU に置かないように, 裏で書かせるのは 1 つずつにする

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        言語モデルの推論パッケージの id
    body: PredictRequest
        渡すファイル (source) と, 文として読む列 (options の text_column)

    Returns
    ----------
    view: dict[str, Any]
        Writing の view の値

    Raises
    ----------
    HTTPException
        言語モデルでないか, ファイルが無い場合は 400, ほかに書かせている途中なら
        409
    """
    entry = find_bundle(request, bundle_id)
    try:
        bundle = open_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    if not writes_language(bundle) or not body.source:
        raise HTTPException(400, NOT_LANGUAGE)

    store = get_store(request)
    with WRITINGS_LOCK:
        name = running_name(store)
        if name is not None:
            raise HTTPException(409, ALREADY.format(name=name))
        job = Writing(body.source)
        WRITINGS[store.home, bundle_id] = job
    # (画面を閉じても書き続ける. サーバーを止めると, 書いた分も残らない)
    threading.Thread(
        target=write_all, args=(request, bundle_id, body, job),
        name="writing", daemon=True
    ).start()

    return job.view()


@router.get("/bundles/{bundle_id}/writing")
def get_writing(request: Request, bundle_id: str) -> Optional[dict[str, Any]]:
    """
    裏で書かせている処理の進みを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    view: Optional[dict[str, Any]]
        Writing の view の値 (書かせていないか, 残した結果が消されていれば None)
    """
    store = get_store(request)
    job = WRITINGS.get((store.home, bundle_id))
    if job is None or (
        job.result is not None and store.result_dir(job.result) is None
    ):
        return None

    return job.view()


@router.post("/bundles/{bundle_id}/writing/stop")
def stop_early(request: Request, bundle_id: str) -> Optional[dict[str, Any]]:
    """
    書いている 1 件が終わったら, 残りを書かずに止める関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    view: Optional[dict[str, Any]]
        Writing の view の値 (書かせていなければ None)
    """
    stop_writing(get_store(request).home, bundle_id)
    view = get_writing(request, bundle_id)

    return view


@router.delete("/bundles/{bundle_id}/writing", status_code=204)
def close_writing(request: Request, bundle_id: str) -> Response:
    """
    終わった処理の知らせを, 画面から消す関数 (結果は消さない)

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    response: Response
        204

    Raises
    ----------
    HTTPException
        書かせている途中なら 409
    """
    key = (get_store(request).home, bundle_id)
    with WRITINGS_LOCK:
        job = WRITINGS.get(key)
        if job is not None and job.running:
            raise HTTPException(409, STILL)
        WRITINGS.pop(key, None)
    response = Response(status_code=204)

    return response
