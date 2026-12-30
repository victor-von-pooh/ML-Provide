"""
知りたい情報がモデルのどの層に残っているかを, 裏で測る API

件が多いと数分から数十分かかるので, 始める API は待たせずに返る. 画面を離れても
測り続け, 進みを読み, 途中で止められる. 測るのは 1 つずつで, 後から頼まれたもの
は前のものが終わるのを待つ
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from ml_inference.evaluation import GROUP_ROLE, MissingColumnError
from ml_inference.layer_measure import LIMIT
from ml_inference.measure import POSITIVE_METRICS
from ml_inference.own_layers import check_kind
from ml_inference.probes import FOLDS
from pydantic import BaseModel, Field

from ml_provide.api import (
    PREDICT_LOCK,
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
    user_error,
)
from ml_provide.cache import weights_of
from ml_provide.layer_measures import (
    LayerBasis,
    kept_view,
    layers_file,
    layers_record,
    plain_mark,
    public_mark,
)
from ml_provide.measure import (
    CHANGED,
    REBUILT,
    bundle_mark,
    checked_evaluation,
    current_mark,
    data_mark,
    group_of,
    metrics_of,
    naming_columns,
    steady_bundle,
    write_kept,
)
from ml_provide.periods import PERIOD_METHOD
from ml_provide.problem_files import linked_problem
from ml_provide.store import Store
from ml_provide.unexpected import message_of

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 断る理由 (画面の文)
ONE_MODEL = (
    "公開のモデルの名前か、登録した推論パッケージの、どちらか 1 つを選んでくだ"
    "さい。"
)
NO_TARGET = "モデルから読み取る答えの列を選んでください。"
NO_DATA = "評価のデータ {source} がありません。"
NO_PERIOD = (
    "「時間とともに進むデータ」の評価では、層ごとに測れません。決めたデータで測る"
    "評価を使ってください。"
)
REPLACED = (
    "公開のモデルのフォルダ {name} の中身が、測り終える前に変わりました。もう一"
    "度測ってください。"
)
REMOVED = (
    "推論パッケージ「{name}」が、測り終える前に消されました。推論パッケージを作"
    "り直してから、もう一度測ってください。"
)
NOT_READ = (
    "公開のモデルか評価のデータのファイルを読めませんでした。ディスクの空きと、"
    "ファイルを開けるかを確かめてから、もう一度測ってください。"
)
NOT_SAVED = (
    "層ごとに測った結果を保存できませんでした。ディスクの空きと、保存場所"
    " {place} に書き込めるかを確かめてください。"
)
NOT_MEASURED = "層ごとに測れませんでした"
MISSING = "層ごとに測った結果 {name} が見つかりません。"
STILL = "測っている途中です。先に止めてください。"

# 測っている様子. 順に, 前の測定を待っている, 層ごとの特徴を計算している, 特徴から
# 答えを読み取っている, 止めるように頼まれた, 測り終えた, 止めた, 測れなかった
WAITING = "waiting"
GATHERING = "gathering"
READING = "reading"
STOPPING = "stopping"
DONE = "done"
STOPPED = "stopped"
FAILED = "failed"
OVER = (DONE, STOPPED, FAILED)


class LayerModel(BaseModel):
    # 公開のモデル (Hugging Face の名前か保存した場所と, 版) か, 登録した推論パッ
    # ケージの id
    name: Optional[str] = None
    revision: str = "main"
    bundle: Optional[str] = None


class LayerRequest(BaseModel):
    model: LayerModel
    # 評価 (ML-Quest の theme_of の evaluation の形)
    evaluation: dict[str, Any]
    # 読み取る答えの列 (推論パッケージの目的変数でなくてよい)
    target: str
    positive: Optional[str] = None
    id_column: Optional[str] = None
    group_column: Optional[str] = None
    # 重みが乱数の, 同じ形のモデルも測るか (時間は 2 倍になる)
    untrained: bool = True
    # 測る件数の上限 (下限は, 組に分けて読み取るのに要る数)
    limit: int = Field(default=LIMIT, ge=2 * FOLDS)


class Stopped(Exception):
    """途中で止められたので, 結果を残さない合図"""


class PredictTurn:
    """
    推論の鍵を持っている間

    長く持つので, 区切りごとに一度放して, 待っているほかの推論を先に通す. 特徴を計
    算し終えたら, モデルはもう使わないので, 終わりを待たずに放す

    waits は, 初めから鍵を持つか. 公開のモデルは, ファイルを配布元から読むのに何分
    もかかり, その間は区切りが無いので, 読み終えて組み立て始めるときから持つ. 組み
    立てる間は, 計算に使う数の型と乱数の種がプログラム全体で変わる
    """

    def __init__(self, waits: bool) -> None:
        self.waits = waits
        self.held = False

    def __enter__(self) -> "PredictTurn":
        if self.waits:
            self.give_way()

        return self

    def __exit__(self, *_: object) -> None:
        self.leave()

    def give_way(self) -> None:
        """
        待っているほかの推論を先に通してから, 鍵を持つ関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        self.leave()
        PREDICT_LOCK.acquire()
        self.held = True

    def leave(self) -> None:
        """
        鍵を放す関数 (放した後に呼んでもよい)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if self.held:
            PREDICT_LOCK.release()
            self.held = False


class LayerJob:
    """
    裏で測っている処理 1 つ

    key は結果の番号, state は測っている様子, share は今の段の進み (0 から 1),
    error は測れなかった理由
    """

    def __init__(self, key: str):
        self.key = key
        self.state = WAITING
        self.share = 0.0
        self.error: Optional[str] = None
        self.asked = False
        self.start = 0.0
        self.began: Optional[float] = None
        self.waited = 0.0

    def enter(self, state: str) -> None:
        """
        次の段に進める関数

        Parameters
        ----------
        state: str
            GATHERING か READING

        Returns
        ----------
        None
        """
        self.state, self.share = state, 0.0
        self.began, self.waited = None, 0.0

    def advance(self, share: float) -> None:
        """
        今の段の進みを書く関数

        Parameters
        ----------
        share: float
            今の段の進み (0 から 1)

        Returns
        ----------
        None
        """
        # モデルとデータを読んで組み立てる時間を, 1 件あたりの時間に入れないように,
        # 進まない間の最後の知らせから数える
        if self.began is None or share <= self.start:
            self.start, self.waited = share, 0.0
            self.began = time.perf_counter()
        self.share = share

    def told(self, done: int, total: int, turn: PredictTurn) -> None:
        """
        measure_layers の進みを受け取る関数

        Parameters
        ----------
        done: int
            終わった手間の数 (前の半分が特徴の計算, 後の半分が答えの読み取り)
        total: int
            全ての手間の数
        turn: PredictTurn
            推論の鍵

        Returns
        ----------
        None

        Raises
        ----------
        Stopped
            止めるように頼まれた場合
        """
        if self.asked:
            raise Stopped
        half = total / 2
        if done >= half:
            if self.state != READING:
                self.enter(READING)
                turn.leave()
            self.advance((done - half) / half)
            return
        self.advance(done / half)
        paused = time.perf_counter()
        turn.give_way()
        self.waited += time.perf_counter() - paused

    def left(self) -> Optional[float]:
        """
        今の段の残りの秒の見込みを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        seconds: Optional[float]
            秒 (まだ進んでいないか, 計算していなければ None)
        """
        # (測る側が次の段に進むと began が消えるので, 1 度だけ読む)
        began, share = self.began, self.share
        gained = share - self.start
        if self.state not in (GATHERING, READING) or began is None or (
            gained <= 0
        ):
            return None
        spent = time.perf_counter() - began - self.waited
        seconds = round(spent / gained * (1 - share), 1)

        return seconds

    def view(self) -> dict[str, Any]:
        """
        進みを, 画面に返す形にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        view: dict[str, Any]
            id, state, share, left, error, result (いつも None)
        """
        state = self.state
        if self.asked and state not in OVER:
            state = STOPPING
        view = {
            "id": self.key, "state": state, "share": round(self.share, 4),
            "left": self.left(), "error": self.error, "result": None,
        }

        return view


# 裏で測っている処理と, 止めたか測れなかった処理. 保存場所と結果の番号から引く
JOBS: dict[tuple[Path, str], LayerJob] = {}

# 測る順の並び (先頭が, 測っている処理) と, 上の 2 つを書き換える間の鍵
QUEUE: list[LayerJob] = []
TURNS = threading.Condition()


def layer_basis(request: Request, body: LayerRequest) -> LayerBasis:
    """
    リクエストを確かめ, 測るモデルと測り方にする関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: LayerRequest
        モデル, 評価, 測り方の設定

    Returns
    ----------
    basis: LayerBasis
        測るモデルと測り方

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. 形が違うか, 測れない評価か推論パッケージ
        か, データが無い場合は 400
    """
    name = os.path.expanduser((body.model.name or "").strip())
    if os.path.isdir(name):
        name = os.path.realpath(name)
    if bool(name) == bool(body.model.bundle):
        raise HTTPException(400, ONE_MODEL)
    if not body.target.strip():
        raise HTTPException(400, NO_TARGET)
    try:
        evaluation = checked_evaluation(body.evaluation)
    except ValueError as error:
        raise user_error(error) from error
    if evaluation["method"] == PERIOD_METHOD:
        raise HTTPException(400, NO_PERIOD)
    source = Path(evaluation["data"]["source"]).expanduser().resolve()
    if not os.path.exists(source):
        raise HTTPException(400, NO_DATA.format(source=source))
    # (同じデータを別の書き方で渡されても, 同じ番号になるように)
    evaluation["data"] = {**evaluation["data"], "source": str(source)}

    # モデルとデータの中身の印
    model: dict[str, Any]
    group, guessed = body.group_column or None, False
    if body.model.bundle:
        entry = find_bundle(request, body.model.bundle)
        path = str(entry["path"])
        try:
            bundle, made = steady_bundle(path)
            check_kind(bundle)
        except (OSError, *USER_ERRORS) as error:
            raise bundle_error(path, error) from error
        model = {"bundle": path}
        subject = {"kind": "bundle", "bundle_id": entry["id"],
                   "bundle_mark": made, "title": entry.get("name")}
        if group is None:
            group = group_of(bundle, linked_problem(entry))
            guessed = group is not None
    else:
        bundle = None
        model = {"name": name, "revision": body.model.revision or "main"}
    try:
        if bundle is None:
            subject = {"kind": "public", **model, "mark": public_mark(name),
                       "title": name}
            mark = plain_mark(source)
        else:
            mark = data_mark(
                bundle, source, evaluation["data"].get("options")
            )
    except (OSError, ValueError) as error:
        raise user_error(error) from error
    used = set(metrics_of(evaluation)) & set(POSITIVE_METRICS)
    basis = LayerBasis(model, subject, evaluation, source, mark, {
        "target": body.target, "positive": body.positive if used else None,
        "id_column": body.id_column or None, "group_column": group,
        "untrained": body.untrained, "limit": body.limit,
    }, guessed)

    return basis


def check_public(subject: dict[str, Any]) -> None:
    """
    保存した場所で渡された公開のモデルが, 頼まれたときのままかを確かめる関数

    Parameters
    ----------
    subject: dict[str, Any]
        LayerBasis の subject

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        中身が変わったか, 消された場合
    """
    if public_mark(subject["name"]) != subject["mark"]:
        raise ValueError(REPLACED.format(name=subject["name"]))


def failed_reason(basis: LayerBasis, error: Exception) -> str:
    """
    測れなかった理由の文を返す関数

    Parameters
    ----------
    basis: LayerBasis
        測るモデルと測り方
    error: Exception
        起きた例外

    Returns
    ----------
    reason: str
        理由. 推論パッケージには使う人の書いた部品が入るので, 自分で直せるよう
        に, 想定外の例外でも種類と文を出す
    """
    if "bundle" in basis.model and not Path(basis.model["bundle"]).is_dir():
        # (消された所によって違う例外になる)
        reason = REMOVED.format(name=basis.subject["title"])
    elif "bundle" in basis.model:
        reason = str(user_code_error(error).detail)
    elif isinstance(error, OSError) and "。" not in str(error):
        reason = NOT_READ
    else:
        reason = message_of(error, NOT_MEASURED)

    return reason


def measured_record(
    basis: LayerBasis, tell: Callable[[int, int], None]
) -> dict[str, Any]:
    """
    層ごとに測り, 残す中身にする関数

    Parameters
    ----------
    basis: LayerBasis
        測るモデルと測り方
    tell: Callable[[int, int], None]
        measure_layers の進みを受け取る関数

    Returns
    ----------
    record: dict[str, Any]
        layers_record の値

    Raises
    ----------
    ValueError
        測れない場合と, 頼まれた後に評価のデータかモデルが変わった場合
    """
    subject, options = basis.subject, basis.evaluation["data"].get("options")
    bundle, model = None, basis.model
    if "bundle" in model:
        bundle, made = steady_bundle(model["bundle"])
        if made != subject["bundle_mark"]:
            raise ValueError(REBUILT)
        model = {"bundle": bundle}
    else:
        check_public(subject)

    def measured(reading: dict[str, Any]) -> dict[str, Any]:
        with nullcontext() if bundle is None else naming_columns(bundle):
            result: dict[str, Any] = ml_inference.measure_layers(
                model, basis.source, metrics=metrics_of(basis.evaluation),
                options=options, progress=tell, **reading
            )
        return result

    lost_group = None
    try:
        result = measured(basis.reading)
    except MissingColumnError as error:
        if not basis.guessed or error.what != GROUP_ROLE:
            raise
        lost_group = error.name
        result = measured({**basis.reading, "group_column": None})

    # 前のデータか前のモデルの番号に, 新しいものの結果を残さないため
    if bundle is None:
        check_public(subject)
        mark = plain_mark(basis.source)
    else:
        path = Path(basis.model["bundle"])
        if bundle_mark(path, weights_of(bundle)) != made:
            raise ValueError(REBUILT)
        mark = data_mark(bundle, basis.source, options)
    if mark != basis.mark:
        raise ValueError(CHANGED)
    record = layers_record(
        basis, result, datetime.now().astimezone().isoformat(), lost_group
    )

    return record


def run_job(store: Store, basis: LayerBasis, job: LayerJob) -> None:
    """
    順番を待って層ごとに測り, 結果を残す関数 (裏で動かす)

    Parameters
    ----------
    store: Store
        保存場所
    basis: LayerBasis
        測るモデルと測り方
    job: LayerJob
        進みを書く所

    Returns
    ----------
    None
    """
    state = FAILED
    try:
        with TURNS:
            TURNS.wait_for(lambda: job.asked or QUEUE[0] is job)
        if job.asked:
            raise Stopped
        with PredictTurn("bundle" in basis.model) as turn:
            job.enter(GATHERING)
            record = measured_record(
                basis, lambda done, total: job.told(done, total, turn)
            )
        # (読み終えた直後に止められたときも, 残さない)
        if job.asked:
            raise Stopped
        try:
            write_kept(layers_file(store, job.key), record)
        except OSError as error:
            raise ValueError(NOT_SAVED.format(place=store.home)) from error
        # 比べ方を求めるのにも数秒かかるので, 読まれる前に済ませる
        kept_view(store, job.key)
        state = DONE
    except Stopped:
        state = STOPPED
    except Exception as error:
        # (止めると頼まれた後の失敗は, 使う人には止まったのと同じ)
        if job.asked:
            state = STOPPED
            LOGGER.warning("層の測定 %s を止める間に失敗しました: %r",
                           job.key, error)
        else:
            job.error = failed_reason(basis, error)
    finally:
        with TURNS:
            job.state = state
            QUEUE.remove(job)
            # (止めた後にもう一度頼まれていれば, 新しい処理のほうは残す)
            if state == DONE and JOBS.get((store.home, job.key)) is job:
                JOBS.pop((store.home, job.key))
            TURNS.notify_all()


def rebuilt(store: Store, subject: dict[str, Any]) -> Optional[bool]:
    """
    測った後に, 推論パッケージが作り直されたかを返す関数

    Parameters
    ----------
    store: Store
        保存場所
    subject: dict[str, Any]
        測ったモデル (LayerBasis の subject)

    Returns
    ----------
    changed: Optional[bool]
        作り直されていれば True (公開のモデルと, 消されたか読めない推論パッケージ
        なら None)
    """
    entry = store.find(subject.get("bundle_id", ""))
    if entry is None:
        return None
    try:
        mark = current_mark(str(entry["path"]))
    except (OSError, *USER_ERRORS):
        return None
    changed: bool = mark != subject["bundle_mark"]

    return changed


def done_view(store: Store, key: str) -> Optional[dict[str, Any]]:
    """
    残した結果を, 進みと同じ形で返す関数

    Parameters
    ----------
    store: Store
        保存場所
    key: str
        結果の番号

    Returns
    ----------
    view: Optional[dict[str, Any]]
        LayerJob の view と同じ形で, result に layers_view の値と rebuilt (測っ
        た後に推論パッケージが作り直されたか. 消されたか公開のモデルなら None).
        残した結果が無ければ None

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合
    """
    result = kept_view(store, key)
    view = None if result is None else {
        "id": key, "state": DONE, "share": 1.0, "left": None, "error": None,
        "result": {**result, "rebuilt": rebuilt(store, result["subject"])},
    }

    return view


@router.post("/layer-measurements", status_code=202)
def start_layers(request: Request, body: LayerRequest) -> dict[str, Any]:
    """
    層ごとに, 裏で測り始める関数

    同じモデルを同じ評価と同じデータで前に測っていれば, その結果を返す. 測ってい
    る途中なら, その進みを返す

    Parameters
    ----------
    request: Request
        リクエスト
    body: LayerRequest
        モデル, 評価, 測り方の設定

    Returns
    ----------
    view: dict[str, Any]
        LayerJob の view の値か, 前に測った結果 (done_view の値)

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404, 測り始められない場合は 400
    """
    store = get_store(request)
    basis = layer_basis(request, body)
    key = basis.key
    try:
        found = done_view(store, key)
    except ValueError:
        # 壊れたファイルは, 測り直して書き直す
        found = None
    with TURNS:
        job = JOBS.get((store.home, key))
        if found is not None:
            # 前に止めた記録が残っていると, 次に読むときに結果が隠れる
            if job is not None and job.state in OVER:
                JOBS.pop((store.home, key))
            return found
        if job is not None and job.state not in OVER and not job.asked:
            return job.view()
        # (画面を閉じても測り続ける. サーバーを止めると, 結果は残らない. 動かせ
        # なければ, 後の頼みを待たせないように, 並びに足さない)
        job = LayerJob(key)
        threading.Thread(
            target=run_job, args=(store, basis, job), name="layers",
            daemon=True
        ).start()
        JOBS[store.home, key] = job
        QUEUE.append(job)
        view = job.view()

    return view


def find_layers(request: Request, key: str) -> dict[str, Any]:
    """
    層ごとの測定を番号で探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    key: str
        結果の番号

    Returns
    ----------
    view: dict[str, Any]
        LayerJob の view の値か, 測り終えた結果 (done_view の値)

    Raises
    ----------
    HTTPException
        無い場合は 404, ファイルを読めない場合は 400
    """
    store = get_store(request)
    # (測り終えた処理は, 鍵を持って JOBS から外される. 鍵を持たずに読むと, 測り
    # 終えたのに結果の無い返事になることがある)
    with TURNS:
        job = JOBS.get((store.home, key))
        if job is not None and job.state not in OVER:
            return job.view()
    # 結果を書いている間に止めて頼み直すと, 止めた記録と結果の両方が残る
    try:
        found = done_view(store, key)
    except ValueError as error:
        if job is None:
            raise user_error(error) from error
        found = None
    if found is None and job is not None:
        return job.view()
    if found is None:
        raise HTTPException(404, MISSING.format(name=key))

    return found


@router.get("/layer-measurements/{key}")
def get_layers(request: Request, key: str) -> dict[str, Any]:
    """
    層ごとの測定の進みか, 測り終えた結果を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    key: str
        結果の番号

    Returns
    ----------
    view: dict[str, Any]
        id, state, share (今の段の進み), left (今の段の残りの秒の見込み), error,
        result (測り終えたら layers_view の値)

    Raises
    ----------
    HTTPException
        無い場合は 404, ファイルを読めない場合は 400
    """
    view = find_layers(request, key)

    return view


@router.post("/layer-measurements/{key}/stop")
def stop_layers(request: Request, key: str) -> dict[str, Any]:
    """
    測るのを途中で止める関数 (計算している 1 回分が終わってから止まる)

    Parameters
    ----------
    request: Request
        リクエスト
    key: str
        結果の番号

    Returns
    ----------
    view: dict[str, Any]
        get_layers の値 (測り終えていれば, その結果)

    Raises
    ----------
    HTTPException
        無い場合は 404, ファイルを読めない場合は 400
    """
    with TURNS:
        job = JOBS.get((get_store(request).home, key))
        if job is not None and job.state not in OVER:
            job.asked = True
            TURNS.notify_all()
    view = find_layers(request, key)

    return view


@router.delete("/layer-measurements/{key}", status_code=204)
def delete_layers(request: Request, key: str) -> Response:
    """
    測った結果か, 止めたか測れなかった記録を消す関数

    推論パッケージや問題を消しても, 結果は残る. 要らなくなったら呼ぶ側が消す

    Parameters
    ----------
    request: Request
        リクエスト
    key: str
        結果の番号

    Returns
    ----------
    response: Response
        204

    Raises
    ----------
    HTTPException
        無い場合は 404, 測っている途中なら 409
    """
    store = get_store(request)
    with TURNS:
        job = JOBS.get((store.home, key))
        if job is not None and job.state not in OVER:
            raise HTTPException(409, STILL)
        JOBS.pop((store.home, key), None)
    if job is None:
        try:
            find_layers(request, key)
        except HTTPException as error:
            # 壊れたファイルも消せるように, 無い場合だけ断る
            if error.status_code == 404:
                raise
    layers_file(store, key).unlink(missing_ok=True)
    response = Response(status_code=204)

    return response
