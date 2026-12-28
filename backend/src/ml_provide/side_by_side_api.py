"""
2 つのモデルが作ったものを人が見比べて, どちらが良いかに答える API

始める, 組を見て答える, 数える, の順に呼ぶ. 出力は裏で作るので, 始める API は
待たせずに返る. 数えると, 測った結果をモデルごとに残す. 「どれにするか」への答え
は, ほかの測り方と同じ /measurements/answer が, その番号から求める
"""

import threading
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi import Path as FastPath
from fastapi.responses import Response
from pydantic import BaseModel

from ml_provide import side_by_side_outputs as outputs
from ml_provide import side_by_side_texts as texts
from ml_provide.api import (
    PREDICT_LOCK,
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
    user_error,
)
from ml_provide.measure import (
    current_mark,
    steady_bundle,
    write_measurement,
)
from ml_provide.side_by_side import (
    CHANGED,
    MISSING,
    ROUND_PAIRS,
    SAME,
    SIDES,
    Comparison,
    Count,
    Data,
    Model,
    all_comparisons,
    comparison_id,
    comparison_place,
    comparison_view,
    counted_results,
    new_comparison,
    read_comparison,
    remove_comparison,
    result_of,
    shuffled_pairs,
    write_comparison,
)
from ml_provide.splits import bundle_source
from ml_provide.store import Store

router = APIRouter()

# 見比べの記録を読んで書き換える間と, 出力を作る処理の一覧を書き換える間の鍵
RECORD_LOCK = threading.RLock()

# 出力の種類ごとの, ファイルの名前と形式
FILE_NAMES = {outputs.KIND: outputs.FILE_NAME, texts.KIND: texts.FILE_NAME}
MEDIA_TYPES = {
    outputs.KIND: outputs.MEDIA_TYPE, texts.KIND: texts.MEDIA_TYPE
}

# 断る理由 (画面の文)
NO_RECORD = "見比べの記録 {name} が見つかりません。"
SAME_BUNDLE = (
    "見比べる 2 つに、同じ推論パッケージを選んでいます。違う 2 つを選んで"
    "ください。"
)
SAME_MODEL = (
    "2 つの推論パッケージの中身が同じなので、見比べても差は出ません。違うモデル"
    "を選んでください。"
)
NOT_SIDED = (
    "見比べられるのは、ノイズから画像を作る推論パッケージか、文だけを渡して文を"
    "作る推論パッケージです。「{name}」は違います。"
)
OTHER_KIND = (
    "画像を作るモデルと文を作るモデルは見比べられません。同じ種類の 2 つを選んで"
    "ください。"
)
UNUSED_DATA = "画像を作るモデルの見比べでは、入力のデータを使いません。"
LOST_BUNDLE = (
    "「{name}」の推論パッケージが消されているので、新しい組を作れません。"
)
REBUILT = (
    "「{name}」の推論パッケージが、見比べを始めた後に作り直されています。新しい"
    "モデルと比べるなら、推論パッケージの画面から見比べを始めてください。"
)
NOT_SAVED = (
    "見比べるものを保存できませんでした。ディスクの空きを確かめてください。"
)
NOT_READY = "見比べるものをまだ作り終えていません。"
COUNTED = "数え終えた見比べの答えは変えられません。"
LEFT_PAIRS = "まだ答えていない組が {count} 組あります。"
NOT_ADDED = (
    "組を足せるのは、数えてもどちらが良いか分からなかったときに、1 度だけです。"
)
NO_REST = "見比べに使える件が残っていないので、組を足せません。"
NO_INPUT = "この見比べには、入力の文がありません。"


class DataRequest(BaseModel):
    # 入力のデータの場所と読み込みの設定 (ML-Quest の評価の data と同じ名前)
    source: str
    options: Optional[dict[str, Any]] = None


class StartRequest(BaseModel):
    # 見比べる 2 つの推論パッケージの id
    bundles: tuple[str, str]
    # 2 つのモデルに渡す文のデータ (文を作るモデルだけ)
    data: Optional[DataRequest] = None


class ChoiceRequest(BaseModel):
    choice: Literal["left", "right", "same"]


class Stopped(Exception):
    """見比べが消されたので, 出力を作るのをやめる合図"""


class Making:
    """
    出力を作っている途中の処理

    comparison は作り終えたら書き込む記録, done は作り終えた組の数, stopped は
    消されたので止めるか
    """

    def __init__(self, comparison: Comparison):
        self.comparison = comparison
        self.done = comparison.made
        self.stopped = False

    def report(self, done: int, most: Optional[int] = None) -> None:
        """
        作り終えた組の数を受け取り, 消されていれば止める関数

        Parameters
        ----------
        done: int
            作り終えた組の数
        most: Optional[int] = None
            組の数の見込み (使える件が少なく, 始めたときの数に届かないときに,
            画面の進みに出す全体の数を減らす)

        Returns
        ----------
        None

        Raises
        ----------
        Stopped
            見比べが消された場合
        """
        if self.stopped:
            raise Stopped
        if most is not None:
            self.comparison = replace(
                self.comparison, pairs=self.comparison.pairs[:most]
            )
        self.done = done


# 出力を作っている途中の処理 (見比べのディレクトリから引く)
MAKING: dict[Path, Making] = {}


def bundle_now(store: Store, model: Model) -> str:
    """
    推論パッケージの中身が, 見比べを始めたときと比べて今どうかを返す関数

    Parameters
    ----------
    store: Store
        保存場所
    model: Model
        記録したモデル

    Returns
    ----------
    now: str
        SAME, CHANGED, MISSING のどれか. 読めない推論パッケージが 1 つあるだけで
        一覧を返せなくならないように, エラーにはしない
    """
    entry = store.find(model.bundle)
    if entry is None:
        return MISSING
    try:
        mark = current_mark(str(entry["path"]))
    except (OSError, *USER_ERRORS):
        return MISSING

    return SAME if mark == model.mark else CHANGED


def viewed(store: Store, comparison: Comparison) -> dict[str, Any]:
    """
    見比べの記録に, 出力を作っている途中かを足して返す形にする関数

    RECORD_LOCK を持って呼ぶ

    Parameters
    ----------
    store: Store
        保存場所
    comparison: Comparison
        書き込んである記録

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値
    """
    job = MAKING.get(comparison_place(store, comparison.id))
    # (組を足している途中なら, まだ書き込んでいない, 足した後の記録を見せる)
    shown, making = (comparison, None) if job is None else (
        job.comparison, job.done
    )
    view = comparison_view(
        shown, making, [bundle_now(store, model) for model in shown.models],
        None if shown.data is None else texts.data_now(shown.data)
    )

    return view


def find_comparison(store: Store, name: str) -> Comparison:
    """
    見比べの記録を番号で探す関数

    Parameters
    ----------
    store: Store
        保存場所
    name: str
        見比べの番号

    Returns
    ----------
    comparison: Comparison
        記録

    Raises
    ----------
    HTTPException
        無い場合は 404, 読めない場合は 400
    """
    try:
        comparison = read_comparison(store, name)
    except ValueError as error:
        raise user_error(error) from error
    if comparison is None:
        raise HTTPException(404, NO_RECORD.format(name=name))

    return comparison


def opened_models(
    store: Store, models: Sequence[Model]
) -> list[outputs.Opened]:
    """
    記録したモデルの推論パッケージを, 始めたときと同じ中身か確かめて開く関数

    Parameters
    ----------
    store: Store
        保存場所
    models: Sequence[Model]
        記録したモデル

    Returns
    ----------
    opened: list[outputs.Opened]
        開いたモデル

    Raises
    ----------
    ValueError
        推論パッケージが消されたか, 作り直された場合
    """
    opened = []
    for model in models:
        entry = store.find(model.bundle)
        if entry is None:
            raise ValueError(LOST_BUNDLE.format(name=model.name))
        bundle, mark = steady_bundle(str(entry["path"]))
        if mark != model.mark:
            raise ValueError(REBUILT.format(name=model.name))
        opened.append(outputs.Opened(model.name, bundle, bundle_source(entry)))

    return opened


def kind_of(models: Sequence[outputs.Opened]) -> str:
    """
    見比べる 2 つが作る, 出力の種類を返す関数

    Parameters
    ----------
    models: Sequence[outputs.Opened]
        2 つのモデル

    Returns
    ----------
    kind: str
        outputs.KIND (画像) か texts.KIND (文)

    Raises
    ----------
    ValueError
        見比べられる出力を作らないモデルがあるか, 2 つの種類が違う場合
    """
    kinds = []
    for model in models:
        if outputs.is_drawn(model.bundle):
            kinds.append(outputs.KIND)
        elif texts.is_written(model.bundle):
            kinds.append(texts.KIND)
        else:
            raise ValueError(NOT_SIDED.format(name=model.name))
    if len(set(kinds)) > 1:
        raise ValueError(OTHER_KIND)

    return kinds[0]


def made_outputs(
    models: Sequence[outputs.Opened], comparison: Comparison, job: Making
) -> outputs.Made:
    """
    まだ無い組の出力を, 種類に合わせて作る関数

    Parameters
    ----------
    models: Sequence[outputs.Opened]
        2 つのモデル
    comparison: Comparison
        作り終えたら書き込む記録
    job: Making
        途中の数を書く所

    Returns
    ----------
    made: outputs.Made
        作った出力
    """
    if comparison.data is not None:
        made = texts.make_texts(
            models, comparison.data, comparison.settings, comparison.made,
            job.report
        )
        return made
    numbers = range(comparison.made, len(comparison.pairs))
    made = outputs.make_outputs(
        models, numbers, comparison.settings, job.report
    )

    return made


def make_pairs(store: Store, job: Making) -> None:
    """
    まだ無い組の出力を作って, 記録に残す関数 (裏で動かす)

    Parameters
    ----------
    store: Store
        保存場所
    job: Making
        作る記録と, 途中の数を書く所

    Returns
    ----------
    None
    """
    comparison = job.comparison
    place = comparison_place(store, comparison.id)
    made, reason = None, ""
    try:
        with PREDICT_LOCK:
            models = opened_models(store, comparison.models)
        made = made_outputs(models, comparison, job)
    except Stopped:
        pass
    except Exception as error:
        reason = str(user_code_error(error).detail)

    # (作っている間に消されていたら, 何も書かない)
    with RECORD_LOCK:
        if MAKING.get(place) is job:
            del MAKING[place]
        if job.stopped:
            return
        if made is None:
            keep_reason(store, comparison.id, reason)
            return
        if made.reason is not None:
            keep_reason(store, comparison.id, made.reason, made.data)
            return
        files = output_files(place, comparison, made)
        pairs = comparison.pairs
        if comparison.made + len(made.files) < len(pairs):
            # (決めてあった左右を途中で切ると, 半分ずつにならない)
            pairs = pairs[:comparison.made] + shuffled_pairs(len(made.files))
        try:
            for path, content in files.items():
                path.write_bytes(content)
            write_comparison(store, replace(
                comparison, pairs=pairs, made=len(pairs), data=made.data,
                settings=made.settings, notes=made.notes, error=None
            ))
        except OSError:
            # 書きかけのファイルを消して, 理由を書き込む空きを作る
            for path in files:
                path.unlink(missing_ok=True)
            keep_reason(store, comparison.id, NOT_SAVED)


def output_files(
    place: Path, comparison: Comparison, made: outputs.Made
) -> dict[Path, bytes]:
    """
    作った出力を書き込む, ファイルの場所と中身を返す関数

    Parameters
    ----------
    place: Path
        見比べのディレクトリ
    comparison: Comparison
        作る前の記録
    made: outputs.Made
        作った出力

    Returns
    ----------
    files: dict[Path, bytes]
        ファイルの場所から中身 (左右の出力と, あれば入力)
    """
    name = FILE_NAMES[comparison.kind]
    files = {
        place / name.format(number=number, model=index): content
        for number, pair in enumerate(made.files, comparison.made)
        for index, content in enumerate(pair)
    }
    files.update({
        place / texts.INPUT_NAME.format(number=number): content
        for number, content in enumerate(made.inputs, comparison.made)
    })

    return files


def keep_reason(
    store: Store, name: str, reason: str, data: Optional[Data] = None
) -> None:
    """
    出力を作れなかった理由を, 記録に残す関数

    組を足せなかったときは, 前に数えた結果で答えられるように, 記録を数え終えた
    ままにする. 足せなかったことを答えの限界に出すため, 測った結果を残し直す.
    RECORD_LOCK を持って呼ぶ

    Parameters
    ----------
    store: Store
        保存場所
    name: str
        見比べの番号
    reason: str
        理由の文
    data: Optional[Data] = None
        足す組を探して使った件を数えた, 入力のデータ (同じ件をもう一度試さない
        ように残す. 変わっていなければ None)

    Returns
    ----------
    None
    """
    comparison = find_comparison(store, name)
    comparison.error = reason
    if data is not None:
        comparison.data = data
    if comparison.is_counted:
        keep_count(store, comparison, comparison.counts.pop().counted_at)
    write_comparison(store, comparison)


def keep_count(store: Store, comparison: Comparison, counted_at: str) -> None:
    """
    全ての組の答えを数えて測った結果を残し, 記録に数えたことを足す関数

    見比べの記録は書き込まない. RECORD_LOCK を持って呼ぶ

    Parameters
    ----------
    store: Store
        保存場所
    comparison: Comparison
        全ての組に答えた記録
    counted_at: str
        数えた時刻 (ISO 8601)

    Returns
    ----------
    None
    """
    results = counted_results(comparison, counted_at)
    for name, content in results:
        write_measurement(store, name, content)
    comparison.counts.append(Count(
        len(comparison.pairs), counted_at, [name for name, _ in results]
    ))


def start_making(store: Store, comparison: Comparison) -> None:
    """
    足りない組の出力を, 裏で作り始める関数

    作り終えているか, 作っている途中なら何もしない. RECORD_LOCK を持って呼ぶ

    Parameters
    ----------
    store: Store
        保存場所
    comparison: Comparison
        作り終えたら書き込む記録

    Returns
    ----------
    None
    """
    place = comparison_place(store, comparison.id)
    if comparison.made >= len(comparison.pairs) or place in MAKING:
        return
    job = Making(comparison)
    MAKING[place] = job
    # (画面を閉じても作り続ける. サーバーが止まったら, 始め直したときに作る)
    threading.Thread(
        target=make_pairs, args=(store, job), name="side-by-side", daemon=True
    ).start()


def started_kind(
    models: Sequence[outputs.Opened], given: Optional[DataRequest]
) -> tuple[str, Optional[Data]]:
    """
    見比べを始められるかを確かめて, 出力の種類と入力のデータを返す関数

    Parameters
    ----------
    models: Sequence[outputs.Opened]
        2 つのモデル
    given: Optional[DataRequest]
        渡されたデータ (無ければ None)

    Returns
    ----------
    found: tuple[str, Optional[Data]]
        出力の種類と, 文を作るモデルの入力のデータ (画像なら None)

    Raises
    ----------
    ValueError
        見比べられない組み合わせか, 文のデータが無いか, 要らないデータを渡した
        場合
    OSError
        データを読めない場合
    """
    kind = kind_of(models)
    if kind == texts.KIND:
        data = texts.opened_data(
            given.source if given else None, given.options if given else None
        )
        return kind, data
    if given is not None:
        raise ValueError(UNUSED_DATA)
    outputs.check_models(models, ROUND_PAIRS)

    return kind, None


@router.post("/side-by-side")
def start_side_by_side(request: Request, body: StartRequest) -> dict[str, Any]:
    """
    2 つの推論パッケージの見比べを始めるか, 前の続きを開く関数

    同じ 2 つを (文を作るモデルなら, 同じデータで) 前に見比べていれば, その記録を
    返す. 出力を作れずに止まっていれば, 作り直す

    Parameters
    ----------
    request: Request
        リクエスト
    body: StartRequest
        2 つの推論パッケージの id と, 文を作るモデルなら入力のデータ

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値 (出力は裏で作るので, まだ無いことがある)

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404, 見比べられない場合は 400
    """
    store = get_store(request)
    entries = [find_bundle(request, name) for name in body.bundles]
    if entries[0]["id"] == entries[1]["id"]:
        raise HTTPException(400, SAME_BUNDLE)
    opened, models = [], []
    for entry in entries:
        path = str(entry["path"])
        try:
            bundle, mark = steady_bundle(path)
        except (OSError, *USER_ERRORS) as error:
            raise bundle_error(path, error) from error
        name = str(entry.get("name") or "")
        opened.append(outputs.Opened(name, bundle, bundle_source(entry)))
        models.append(Model(entry["id"], name, entry.get("added_at"), mark))
    if models[0].mark == models[1].mark:
        raise HTTPException(400, SAME_MODEL)
    try:
        kind, data = started_kind(opened, body.data)
    except (OSError, ValueError) as error:
        raise user_error(error) from error
    with RECORD_LOCK:
        try:
            comparison = read_comparison(
                store, comparison_id(kind, models, data)
            )
        except ValueError as error:
            raise user_error(error) from error
        if comparison is None:
            settings = (outputs if data is None else texts).new_settings()
            comparison = new_comparison(kind, models, settings, data)
            write_comparison(store, comparison)
        start_making(store, comparison)
        view = viewed(store, comparison)

    return view


@router.get("/side-by-side")
def list_side_by_side(
    request: Request, bundle: Optional[str] = None
) -> list[dict[str, Any]]:
    """
    見比べの記録を, 新しい順に返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle: Optional[str] = None
        推論パッケージの id (渡せば, それを見比べたものだけ)

    Returns
    ----------
    views: list[dict[str, Any]]
        comparison_view の値
    """
    store = get_store(request)
    with RECORD_LOCK:
        views = [
            viewed(store, comparison) for comparison in all_comparisons(store)
            if bundle is None or bundle in [
                model.bundle for model in comparison.models
            ]
        ]

    return views


@router.get("/side-by-side/{comparison}")
def get_side_by_side(request: Request, comparison: str) -> dict[str, Any]:
    """
    見比べの進みと, 数え終えていれば結果を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値
    """
    store = get_store(request)
    with RECORD_LOCK:
        view = viewed(store, find_comparison(store, comparison))

    return view


def file_response(path: Path, media_type: str) -> Response:
    """
    見比べるファイルの中身を返す応答を作る関数

    Parameters
    ----------
    path: Path
        ファイル
    media_type: str
        ファイルの形式

    Returns
    ----------
    response: Response
        ファイルの中身

    Raises
    ----------
    HTTPException
        読めない場合は 400
    """
    try:
        content = path.read_bytes()
    except OSError as error:
        raise user_error(error) from error
    # ファイルとして返すと, 更新時刻のヘッダーから, どちらのモデルが先に作った
    # かが分かる. 消して始め直すと同じ場所の中身が変わるので, 毎回読み直させる
    response = Response(content, media_type=media_type,
                        headers={"Cache-Control": "no-cache"})

    return response


# (入力の場所を先に登録しないと, 左右の場所の決まりに当たって 422 になる)
@router.get("/side-by-side/{comparison}/pairs/{number}/input")
def get_input(
    request: Request, comparison: str, number: int = FastPath(ge=0)
) -> Response:
    """
    組の 2 つのモデルに渡した, 入力の文を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号
    number: int = FastPath(ge=0)
        組の番号 (0 から)

    Returns
    ----------
    response: Response
        入力の文

    Raises
    ----------
    HTTPException
        見比べか組が無い場合と, 入力の無い見比べの場合は 404
    """
    store = get_store(request)
    found = find_comparison(store, comparison)
    if found.data is None:
        raise HTTPException(404, NO_INPUT)
    if number >= found.made:
        raise HTTPException(404, NOT_READY)
    path = comparison_place(store, comparison) / texts.INPUT_NAME.format(
        number=number
    )
    response = file_response(path, texts.MEDIA_TYPE)

    return response


@router.get("/side-by-side/{comparison}/pairs/{number}/{side}")
def get_side(
    request: Request, comparison: str, side: Literal["left", "right"],
    number: int = FastPath(ge=0)
) -> Response:
    """
    組の左か右の出力のファイルを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号
    side: Literal["left", "right"]
        左か右
    number: int = FastPath(ge=0)
        組の番号 (0 から)

    Returns
    ----------
    response: Response
        出力のファイル

    Raises
    ----------
    HTTPException
        見比べか組が無い場合は 404
    """
    store = get_store(request)
    found = find_comparison(store, comparison)
    if number >= found.made:
        raise HTTPException(404, NOT_READY)
    left = found.pairs[number].left
    path = comparison_place(store, comparison) / FILE_NAMES[found.kind].format(
        number=number, model=(left, 1 - left)[SIDES.index(side)]
    )
    response = file_response(path, MEDIA_TYPES[found.kind])

    return response


@router.put("/side-by-side/{comparison}/pairs/{number}")
def answer_pair(
    request: Request, comparison: str, body: ChoiceRequest,
    number: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    組への答えを書く関数 (数えるまでは変えられる)

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号
    body: ChoiceRequest
        答え
    number: int = FastPath(ge=0)
        組の番号 (0 から)

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値

    Raises
    ----------
    HTTPException
        見比べか組が無い場合は 404, 出力を作り終えていないか, 数え終えた組の
        場合は 409
    """
    store = get_store(request)
    with RECORD_LOCK:
        found = find_comparison(store, comparison)
        if number >= len(found.pairs):
            raise HTTPException(404, f"{number + 1} 組目はありません。")
        if number >= found.made:
            raise HTTPException(409, NOT_READY)
        # (組を足した後も, 前に数えた組の答えは変えられない)
        if found.counts and number < found.counts[-1].pairs:
            raise HTTPException(409, COUNTED)
        found.pairs[number].choice = body.choice
        write_comparison(store, found)
        view = viewed(store, found)

    return view


@router.post("/side-by-side/{comparison}/count")
def count_side_by_side(request: Request, comparison: str) -> dict[str, Any]:
    """
    全ての組に答えた見比べを数え, 測った結果をモデルごとに残す関数

    もう数え終えていれば, 同じ結果を返す

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値. result の models の measurement が, 残した結果の
        番号

    Raises
    ----------
    HTTPException
        見比べが無い場合は 404, 答えていない組がある場合は 409
    """
    store = get_store(request)
    with RECORD_LOCK:
        found = find_comparison(store, comparison)
        rest = sum(pair.choice is None for pair in found.pairs)
        if rest:
            raise HTTPException(409, LEFT_PAIRS.format(count=rest))
        if not found.is_counted:
            keep_count(store, found, datetime.now().astimezone().isoformat())
            write_comparison(store, found)
        view = viewed(store, found)

    return view


@router.post("/side-by-side/{comparison}/more")
def add_pairs(request: Request, comparison: str) -> dict[str, Any]:
    """
    数えてもどちらが良いか分からなかった見比べに, 1 度だけ組を足す関数

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号

    Returns
    ----------
    view: dict[str, Any]
        comparison_view の値. 足した組の出力は裏で作り, 足した分を数えるまで,
        前の結果は返さない. 作れなければ, error に理由を入れて前の結果に戻す

    Raises
    ----------
    HTTPException
        見比べが無い場合は 404, もう足したか, 答えが出ている場合は 409
    """
    store = get_store(request)
    with RECORD_LOCK:
        found = find_comparison(store, comparison)
        if not found.is_counted or not result_of(found)["can_add"]:
            data = found.data
            spent = data is not None and data.tried >= data.usable
            raise HTTPException(409, NO_REST if spent else NOT_ADDED)
        # 足した組は, 出力を作り終えてから記録に書く. 先に書くと, 途中で止まって
        # 推論パッケージも消されたときに, 前の結果まで見られなくなる
        start_making(store, replace(
            found, pairs=found.pairs + shuffled_pairs(), error=None
        ))
        view = viewed(store, found)

    return view


@router.delete("/side-by-side/{comparison}", status_code=204)
def delete_side_by_side(request: Request, comparison: str) -> Response:
    """
    見比べの記録と出力を消す関数

    測った結果は消さない. 後の問いで比べるのに使うかは, 呼ぶ側だけが知っている
    ため

    Parameters
    ----------
    request: Request
        リクエスト
    comparison: str
        見比べの番号

    Returns
    ----------
    response: Response
        204

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    store = get_store(request)
    with RECORD_LOCK:
        try:
            find_comparison(store, comparison)
        except HTTPException as error:
            # 壊れた記録も消せるように, 無い場合だけ断る
            if error.status_code == 404:
                raise
        job = MAKING.pop(comparison_place(store, comparison), None)
        if job is not None:
            job.stopped = True
        remove_comparison(store, comparison)
    response = Response(status_code=204)

    return response
