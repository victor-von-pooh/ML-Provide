"""
推論パッケージを決めた評価で測り, 測った結果から問いに答える API

評価と問いは, 呼ぶ側 (ML-Studio) が ML-Quest の形のまま渡す. 測った結果は
番号を付けて残し, 答えは残さずに毎回求める. 答えの言葉の決まりが後で変わった
ときに, 前の言葉の答えを返さないため
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from ml_inference.evaluation import path_version
from ml_quest.theme import has_question_shape
from pydantic import BaseModel

from ml_provide.api import (
    PREDICT_LOCK,
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
    user_error,
)
from ml_provide.cache import open_bundle
from ml_provide.measure import (
    MANY_TARGETS,
    basis_of,
    checked_evaluation,
    gap_between,
    judge,
    measure_current,
    measure_model,
    measure_simple,
    measurement_file,
    notes_of,
    read_measurement,
)
from ml_provide.rivals import rival_spec
from ml_provide.unexpected import message_of

router = APIRouter()

# 問いの形が違うときと, 比べる相手の渡し方が違うときの文
BAD_QUESTION = (
    "問いの形が違います。文 (text) と問い方 (kind) を書いてください。線と気に"
    "しない差の範囲を書くときは、数にしてください。"
)
NO_OTHER = (
    "「どれにするか」に答えるには、比べる相手の推論パッケージか、前に測った"
    "結果の番号が必要です。"
)
TWO_OTHERS = (
    "比べる相手は、推論パッケージか前に測った結果の番号の、どちらか 1 つに"
    "してください。"
)

# 測った結果か, 測れなかった理由 (番号, ml_quest.measured の値, 理由)
Outcome = tuple[Optional[str], Optional[dict[str, Any]], Optional[str]]


class MeasureRequest(BaseModel):
    # 評価と問い (ML-Quest の theme_of の evaluation と question の形)
    evaluation: dict[str, Any]
    question: Optional[dict[str, Any]] = None
    # 比べる相手 (登録した推論パッケージの id か, 前に測った結果の番号)
    other_bundle: Optional[str] = None
    other_measurement: Optional[str] = None
    # 評価の形に無い測り方の設定 (省くと推論パッケージと問題から決める)
    target: Optional[str] = None
    positive: Optional[str] = None
    id_column: Optional[str] = None
    group_column: Optional[str] = None
    # 問題のデータから取り分けた評価の行か
    set_aside: bool = False


class AnswerRequest(BaseModel):
    # 問い (比べる相手との差だけを求めるなら省く)
    question: Optional[dict[str, Any]] = None
    # 測った結果の番号
    measurement: str
    current: Optional[str] = None
    simple: Optional[str] = None
    other: Optional[str] = None


def find_measurement(request: Request, measurement_id: str) -> dict[str, Any]:
    """
    測った結果を番号で探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    measurement_id: str
        測った結果の番号

    Returns
    ----------
    content: dict[str, Any]
        ml_quest.measured の値

    Raises
    ----------
    HTTPException
        無い場合は 404, ファイルを読めない場合は 400
    """
    try:
        content = read_measurement(get_store(request), measurement_id)
    except ValueError as error:
        raise user_error(error) from error
    if content is None:
        raise HTTPException(
            404, f"測った結果 {measurement_id} が見つかりません。"
        )

    return content


def check_question(question: Optional[dict[str, Any]], compared: bool) -> None:
    """
    問いに答えられる形かを, 測る前に確かめる関数

    Parameters
    ----------
    question: Optional[dict[str, Any]]
        問い (無ければ None)
    compared: bool
        比べる相手を渡されたか

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        問いの形が違うか, 「どれにするか」に比べる相手が無い場合は 400
    """
    if question is None:
        return
    if not has_question_shape(question):
        raise HTTPException(400, BAD_QUESTION)
    if question["kind"] == "choose" and not compared:
        raise HTTPException(400, NO_OTHER)


def attempt(
    make: Callable[[], tuple[str, dict[str, Any]]],
    explain: Callable[[Exception], str]
) -> Outcome:
    """
    比べる相手を測り, 測れなければ理由にする関数

    相手を測れなくても, 測れた推論パッケージの結果は返すため

    Parameters
    ----------
    make: Callable[[], tuple[str, dict[str, Any]]]
        測って番号と結果を返す関数
    explain: Callable[[Exception], str]
        例外を画面の文にする関数

    Returns
    ----------
    outcome: Outcome
        番号, 結果, 理由. 測れれば理由が, 測れなければ番号と結果が None
    """
    try:
        measurement_id, content = make()
    except Exception as error:
        return None, None, explain(error)

    return measurement_id, content, None


def content_view(
    measurement_id: str, content: dict[str, Any], set_aside: bool
) -> dict[str, Any]:
    """
    測った結果を, 1 件ごとの数を除いて返す形にする関数

    Parameters
    ----------
    measurement_id: str
        測った結果の番号
    content: dict[str, Any]
        ml_quest.measured の値
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    view: dict[str, Any]
        id, notes (知らせる文) と, items を除いた中身
    """
    # 1 件ごとの数は行の数だけあり, 答えには要らない. 番号で読む API が返す
    kept = {key: value for key, value in content.items() if key != "items"}
    view = {"id": measurement_id, "notes": notes_of(content, set_aside),
            **kept}

    return view


def outcome_view(outcome: Outcome, set_aside: bool) -> dict[str, Any]:
    """
    比べる相手の結果か, 測れなかった理由を返す形にする関数

    Parameters
    ----------
    outcome: Outcome
        attempt の値
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    view: dict[str, Any]
        measurement (content_view. 測れなければ None) と reason (測れなかった
        理由. 測れれば None)
    """
    measurement_id, content, reason = outcome
    view = {
        "measurement": None if measurement_id is None or content is None
        else content_view(measurement_id, content, set_aside),
        "reason": reason,
    }

    return view


def told(
    make: Callable[[], dict[str, Any]]
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    測った結果から求めた値か, 求められない理由を返す関数

    Parameters
    ----------
    make: Callable[[], dict[str, Any]]
        値を求める関数 (求められなければ理由の文の ValueError)

    Returns
    ----------
    found: tuple[Optional[dict[str, Any]], Optional[str]]
        値と理由 (どちらかが None)
    """
    try:
        value = make()
    except ValueError as error:
        return None, str(error)

    return value, None


def answer_view(
    question: Optional[dict[str, Any]], result: dict[str, Any],
    current: Optional[dict[str, Any]], simple: Optional[dict[str, Any]],
    other: Optional[dict[str, Any]], compared: bool
) -> dict[str, Any]:
    """
    問いの答えと, 比べる相手との差を, 出せない理由と一緒に返す関数

    Parameters
    ----------
    question: Optional[dict[str, Any]]
        問い (無ければ None)
    result: dict[str, Any]
        測った結果
    current: Optional[dict[str, Any]]
        今のやり方を測った結果
    simple: Optional[dict[str, Any]]
        簡単なやり方を測った結果
    other: Optional[dict[str, Any]]
        比べる相手を測った結果 (測れなかったなら None)
    compared: bool
        比べる相手を渡されたか

    Returns
    ----------
    view: dict[str, Any]
        answer (measure.judge の値) と answer_reason (答えられない理由).
        問いが無ければどちらも None. gap (measure.gap_between の値) と
        gap_reason (差を求められない理由). 相手を渡されなければどちらも None
    """
    answer, answer_reason = (None, None) if question is None else told(
        lambda: judge(question, result, current, simple, other)
    )
    gap, gap_reason = told(
        lambda: gap_between(result, other)
    ) if compared else (None, None)
    view = {
        "answer": answer, "answer_reason": answer_reason,
        "gap": gap, "gap_reason": gap_reason,
    }

    return view


@router.post("/bundles/{bundle_id}/measure", status_code=201)
def measure(
    request: Request, bundle_id: str, body: MeasureRequest
) -> dict[str, Any]:
    """
    推論パッケージと, 今のやり方と, 簡単なやり方を, 同じ評価で測って残す関数

    同じものを同じ評価と同じデータで前に測っていれば, その結果を返す

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: MeasureRequest
        評価, 問い, 比べる相手, 測り方の設定

    Returns
    ----------
    view: dict[str, Any]
        measurement (推論パッケージの結果), current (今のやり方), simple
        (簡単なやり方), other (比べる相手. 渡されなければ None), answer と
        answer_reason と gap と gap_reason (answer_view). current, simple,
        other は outcome_view

    Raises
    ----------
    HTTPException
        推論パッケージか前に測った結果が無い場合は 404. 評価か問いの形が
        違う場合と, 推論パッケージを測れない場合は 400
    """
    # 評価, 問い, 比べる相手の確認 (時間のかかる測る処理の前に断る)
    store = get_store(request)
    entry = find_bundle(request, bundle_id)
    if body.other_bundle and body.other_measurement:
        raise HTTPException(400, TWO_OTHERS)
    check_question(
        body.question, bool(body.other_bundle or body.other_measurement)
    )
    try:
        evaluation = checked_evaluation(body.evaluation)
    except ValueError as error:
        raise user_error(error) from error
    source = Path(evaluation["data"]["source"]).expanduser().resolve()
    other_entry = (
        find_bundle(request, body.other_bundle) if body.other_bundle else None
    )
    other: Optional[Outcome] = None
    if body.other_measurement:
        other = (body.other_measurement,
                 find_measurement(request, body.other_measurement), None)
    try:
        bundle = open_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error

    # 推論パッケージ (推論と同じく 1 つずつ)
    with PREDICT_LOCK:
        try:
            mark = path_version(source)
            basis = basis_of(
                evaluation, source, mark, entry, bundle, body.target,
                body.positive, body.id_column, body.group_column
            )
            measurement_id, content = measure_model(
                store, entry, bundle, basis
            )
        except Exception as error:
            raise user_code_error(error) from error
        rows = len(content["items"]) + sum(content["left_out"].values())

        # 今のやり方と簡単なやり方 (学習の直後の判定と同じ相手)
        if len(basis.targets) == 1:
            spec = rival_spec(
                store, bundle_id, bundle,
                {"bundle": {"path": str(entry["path"])}}, basis.targets[0]
            )
            current = attempt(
                lambda: measure_current(
                    store, entry, bundle, basis, spec, body.set_aside
                ),
                lambda error: message_of(error, "今のやり方を測れませんでした")
            )
            simple = attempt(
                lambda: measure_simple(store, bundle, basis, spec, rows),
                lambda error: message_of(
                    error, "簡単なやり方を測れませんでした"
                )
            )
        else:
            current = simple = (None, None, MANY_TARGETS)

        # 比べる推論パッケージ (陽性のクラスは, 同じものでないと比べられない)
        if other_entry is not None:
            path = str(other_entry["path"])

            def measure_other() -> tuple[str, dict[str, Any]]:
                rival = open_bundle(path)
                same = basis_of(
                    evaluation, source, mark, other_entry, rival,
                    body.target, basis.positive, body.id_column,
                    body.group_column
                )

                return measure_model(store, other_entry, rival, same)

            other = attempt(
                measure_other,
                lambda error: str(bundle_error(path, error).detail)
            )
    view = {
        "measurement": content_view(measurement_id, content, body.set_aside),
        "current": outcome_view(current, body.set_aside),
        "simple": outcome_view(simple, body.set_aside),
        "other": None if other is None
        else outcome_view(other, body.set_aside),
        **answer_view(
            body.question, content, current[1], simple[1],
            None if other is None else other[1], other is not None
        ),
    }

    return view


@router.post("/measurements/answer")
def answer_measurements(
    request: Request, body: AnswerRequest
) -> dict[str, Any]:
    """
    前に測った結果の番号から, 測り直さずに問いの答えと, 比べる相手との差を
    求める関数

    推論パッケージか評価のデータが消えていても答えられる

    Parameters
    ----------
    request: Request
        リクエスト
    body: AnswerRequest
        問いと, 測った結果の番号

    Returns
    ----------
    view: dict[str, Any]
        answer, answer_reason, gap, gap_reason (answer_view)

    Raises
    ----------
    HTTPException
        測った結果が無い場合は 404, 問いの形が違う場合は 400
    """
    check_question(body.question, bool(body.other))
    result = find_measurement(request, body.measurement)
    current, simple, other = (
        find_measurement(request, name) if name else None
        for name in (body.current, body.simple, body.other)
    )
    view = answer_view(body.question, result, current, simple, other,
                       other is not None)

    return view


@router.get("/measurements/{measurement_id}")
def get_measurement(request: Request, measurement_id: str) -> dict[str, Any]:
    """
    測った結果を, 1 件ごとの数も入れて返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    measurement_id: str
        測った結果の番号

    Returns
    ----------
    content: dict[str, Any]
        ml_quest.measured の値

    Raises
    ----------
    HTTPException
        無い場合は 404, ファイルを読めない場合は 400
    """
    content = find_measurement(request, measurement_id)

    return content


@router.delete("/measurements/{measurement_id}", status_code=204)
def delete_measurement(request: Request, measurement_id: str) -> Response:
    """
    測った結果を消す関数

    推論パッケージや問題を消しても, 測った結果は残る. 後の問いで比べるのに
    使うかは呼ぶ側だけが知っているので, 要らなくなったら呼ぶ側が消す

    Parameters
    ----------
    request: Request
        リクエスト
    measurement_id: str
        測った結果の番号

    Returns
    ----------
    response: Response
        204

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    try:
        find_measurement(request, measurement_id)
    except HTTPException as error:
        # 壊れたファイルも消せるように, 無い場合だけ断る
        if error.status_code == 404:
            raise
    measurement_file(get_store(request), measurement_id).unlink(
        missing_ok=True
    )
    response = Response(status_code=204)

    return response
