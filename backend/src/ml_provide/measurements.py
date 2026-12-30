"""
推論パッケージを決めた評価で測り, 測った結果から問いに答える API

評価と問いは, 呼ぶ側 (ML-Studio) が ML-Quest の形のまま渡す. 測った結果は
番号を付けて残し, 答えは残さずに毎回求める. 答えの言葉の決まりが後で変わった
ときに, 前の言葉の答えを返さないため
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from ml_quest.theme import has_question_shape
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
from ml_provide.mask_results import (
    NO_CURRENT,
    NO_SIMPLE,
    folders_beside,
    is_mask,
    rival_positive,
)
from ml_provide.measure import (
    FILE_LOCK,
    ID_PATTERN,
    MANY_TARGETS,
    Found,
    aligned,
    basis_of,
    checked_evaluation,
    data_mark,
    effect_use,
    gap_between,
    hardest,
    judge,
    left_out_effect,
    measure_current,
    measure_model,
    measure_simple,
    measurement_file,
    notes_of,
    read_measurement,
    steady_bundle,
    table_rows,
)
from ml_provide.period_rivals import (
    measure_period_current,
    measure_period_simple,
    merged,
)
from ml_provide.periods import (
    PERIOD_METHOD,
    RECUT,
    WHOLE_PERIOD,
    in_period_words,
    period_of,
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

MISSING = "測った結果 {name} が見つかりません。"

# 測った結果 (番号と ml_quest.measured の値) か, 測れなかった理由
Outcome = tuple[Optional[Found], Optional[str]]

# 測る関数の値の型 (簡単なやり方は, 候補ごとの結果の並び)
Measured = TypeVar("Measured")


class MeasureRequest(BaseModel):
    # 評価と問い (ML-Quest の theme_of の evaluation と question の形)
    evaluation: dict[str, Any]
    question: Optional[dict[str, Any]] = None
    # 比べる相手 (登録した推論パッケージの id か, 前に測った結果の番号)
    other_bundle: Optional[str] = None
    other_measurement: Optional[str] = None
    # 評価の形に無い測り方の設定 (省くと推論パッケージと問題から決める).
    # positive は, 画像を塗り分けるモデルでは IoU を測るクラスの名前か領域の値
    target: Optional[str] = None
    positive: Optional[str] = None
    id_column: Optional[str] = None
    group_column: Optional[str] = None
    # 問題のデータから取り分けた評価の行か
    set_aside: bool = False
    # 評価のデータを書くときに外した行の数と, 外す前の評価のデータ (evaluation
    # の data の形). 比べる相手と今のやり方を両方で測り, 残った行の偏りを調べる.
    # 外したのに比べる相手か外す前のデータが無ければ, 「条件付き」までにする.
    # 「時間とともに進むデータ」の評価では, 行を外したデータでは測らない
    left_out: int = Field(default=0, ge=0)
    whole_data: Optional[dict[str, Any]] = None


class AnswerRequest(BaseModel):
    # 問い (比べる相手との差だけを求めるなら省く)
    question: Optional[dict[str, Any]] = None
    # 測った結果の番号 (simple は, 簡単なやり方の候補の全て)
    measurement: str
    current: Optional[str] = None
    simple: Union[str, list[str], None] = None
    other: Optional[str] = None
    # 問題のデータから取り分けた評価の行か
    set_aside: bool = False
    # 評価のデータを書くときに外した行の数と, 比べる相手と今のやり方を外す前の
    # 行で測った結果の番号
    left_out: int = Field(default=0, ge=0)
    whole: Optional[str] = None
    whole_current: Optional[str] = None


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
        raise HTTPException(404, MISSING.format(name=measurement_id))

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
    make: Callable[[], Measured], explain: Callable[[Exception], str]
) -> tuple[Optional[Measured], Optional[str]]:
    """
    比べる相手を測り, 測れなければ理由にする関数

    相手を測れなくても, 測れた推論パッケージの結果は返すため

    Parameters
    ----------
    make: Callable[[], Measured]
        測って結果を返す関数
    explain: Callable[[Exception], str]
        例外を画面の文にする関数

    Returns
    ----------
    outcome: tuple[Optional[Measured], Optional[str]]
        結果と理由 (どちらかが None)
    """
    try:
        value = make()
    except Exception as error:
        return None, explain(error)

    return value, None


def content_view(found: Found, set_aside: bool) -> dict[str, Any]:
    """
    測った結果を, 1 件ごとの数を除いて返す形にする関数

    Parameters
    ----------
    found: Found
        測った結果の番号と, ml_quest.measured の値
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    view: dict[str, Any]
        id, notes (知らせる文) と, items と recut を除いた中身. 期間で測った
        結果なら, 件の数で書いた文を, その期間のまとまりの長さで言い直す
    """
    measurement_id, content = found
    # 1 件ごとの数は行の数だけあり, 答えには要らない. 番号で読む API が返す
    kept = {key: value for key, value in content.items()
            if key not in ("items", RECUT)}
    view = {"id": measurement_id, "notes": notes_of(content, set_aside),
            **kept}
    period = period_of(content)
    if period is not None:
        view = in_period_words(view, period["days"])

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
    found, reason = outcome
    view = {
        "measurement": None if found is None
        else content_view(found, set_aside),
        "reason": reason,
    }

    return view


def told(
    make: Callable[[], Measured]
) -> tuple[Optional[Measured], Optional[str]]:
    """
    測った結果から求めた値か, 求められない理由を返す関数

    Parameters
    ----------
    make: Callable[[], Measured]
        値を求める関数 (求められなければ理由の文の ValueError)

    Returns
    ----------
    found: tuple[Optional[Measured], Optional[str]]
        値と理由 (どちらかが None)
    """
    try:
        value = make()
    except ValueError as error:
        return None, str(error)

    return value, None


def comparison_view(
    question: Optional[dict[str, Any]], result: Found,
    current: Optional[Outcome],
    simple: Optional[tuple[Optional[list[Found]], Optional[str]]],
    other: Optional[Outcome], set_aside: bool,
    whole: Optional[Outcome] = None,
    whole_current: Optional[Outcome] = None, left_out: int = 0
) -> dict[str, Any]:
    """
    測った結果と比べる相手から, 返す値, 問いの答え, 差をまとめる関数

    測ったときも, 前の結果の番号を渡されたときも, この関数で同じ答えにする.
    今のやり方と簡単なやり方は, 先にモデルが測れた件だけにそろえる
    (measure.aligned)

    Parameters
    ----------
    question: Optional[dict[str, Any]]
        問い (無ければ None)
    result: Found
        モデルを測った結果
    current: Optional[Outcome]
        今のやり方を測った結果 (渡されなければ None)
    simple: Optional[tuple[Optional[list[Found]], Optional[str]]]
        簡単なやり方の候補ごとの結果か, 測れなかった理由 (渡されなければ
        None)
    other: Optional[Outcome]
        比べる相手を測った結果 (渡されなければ None)
    set_aside: bool
        問題のデータから取り分けた評価の行か
    whole: Optional[Outcome] = None
        比べる相手を, 行を外す前の評価のデータで測った結果 (渡されなければ
        None)
    whole_current: Optional[Outcome] = None
        今のやり方を, 行を外す前の評価のデータで測った結果 (渡されなければ
        None)
    left_out: int = 0
        評価のデータを書くときに外した行の数

    Returns
    ----------
    view: dict[str, Any]
        - measurement: モデルの結果 (content_view)
        - current, simple: モデルが測れた件だけの, 今のやり方の結果と, 簡単
          なやり方のうち一番手強いものの結果 (outcome_view). simple の
          candidates は, 候補の全ての番号. 渡されなければ None
        - other: 比べる相手の, 測れた全ての件の結果 (outcome_view). 渡され
          なければ None
        - answer, answer_reason: 答え (measure.judge の値) と, 答えられない
          理由. 問いが無ければどちらも None
        - gap, gap_reason: 比べる相手との差 (measure.gap_between の値) と,
          差を求められない理由. 相手を渡されなければどちらも None
        - whole, whole_current: 比べる相手と今のやり方を, 行を外す前の評価の
          データで測った結果 (outcome_view). 渡されなければ None
        - left_out_effect: 行を外したことで, 残った行がやさしい行に偏ったか
          (measure.left_out_effect の値) と, それを使って答えを決めたもの
          (used. measure.effect_use の値). 外したのに偏りを確かめられなけれ
          ば, metrics が None. 外した行が無いか, 評価のデータを書き直したこと
          も比べる相手も渡されなければ, 全体が None
    """
    # モデルが測れた件だけにそろえ, 簡単なやり方を選ぶ
    candidates = [] if simple is None else simple[0] or []
    chosen: Outcome = (None, None if simple is None else simple[1])
    # (そろえる前の値は, 残った行の偏りを調べるのに使う)
    raw_current = current
    current_found = None if current is None else current[0]
    mismatch = None
    try:
        if current_found is not None:
            current_found = (current_found[0],
                             aligned(current_found[1], result[1]))
            current = (current_found, None)
        fitted = [(name, aligned(content, result[1]))
                  for name, content in candidates]
    except ValueError as error:
        # (前の結果の番号を渡されて, 測り方が違うとき)
        mismatch = str(error)
        current = None if current is None else (None, mismatch)
        chosen, current_found = (None, mismatch), None
    else:
        if fitted:
            chosen = told(lambda: hardest(fitted))

    # 答えと差
    measured, wholes = (
        [None if one is None or one[0] is None else one[0][1] for one in pair]
        for pair in ((other, raw_current), (whole, whole_current))
    )
    rewritten = left_out > 0 or whole is not None or whole_current is not None
    effect = None if other is None and not rewritten else left_out_effect(
        result[1], measured, wholes, left_out
    )
    answer: Optional[dict[str, Any]] = None
    answer_reason: Optional[str] = None
    if question is not None and question["kind"] == "usable" and mismatch:
        answer_reason = mismatch
    elif question is not None:
        answer, answer_reason = told(lambda: judge(
            question, result[1],
            None if current_found is None else current_found[1],
            None if chosen[0] is None else chosen[0][1],
            None if other is None or other[0] is None else other[0][1],
            effect
        ))
        # 測り方そのものに限界があれば, 測った結果に書いてある (見比べた人の数など)
        if answer is not None:
            answer["limits"] += result[1]["subject"].get("limits") or []
    gap, gap_reason = (None, None) if other is None else told(
        lambda: gap_between(
            result[1], None if other[0] is None else other[0][1]
        )
    )
    view = {
        "measurement": content_view(result, set_aside),
        "current": None if current is None
        else outcome_view(current, set_aside),
        "simple": None if simple is None else {
            **outcome_view(chosen, set_aside),
            "candidates": [name for name, _ in candidates],
        },
        "other": None if other is None else outcome_view(other, set_aside),
        "answer": answer, "answer_reason": answer_reason,
        "gap": gap, "gap_reason": gap_reason,
        **{name: None if one is None else outcome_view(one, set_aside)
           for name, one in (("whole", whole),
                             ("whole_current", whole_current))},
        "left_out_effect": None if effect is None else {
            **effect, "used": effect_use(
                question, None if current_found is None else current_found[1]
            )
        },
    }
    # 期間で測ったときは, 何週間分で測り, 何週間分あれば言い切れるかを伝える
    # (結果ごとの文は content_view が, その結果のまとまりの長さで言い直す)
    period = period_of(result[1])
    if period is not None:
        view.update({
            name: in_period_words(view[name], period["days"])
            for name in ("answer", "answer_reason", "gap", "gap_reason")
        })

    return view


@router.post("/bundles/{bundle_id}/measure", status_code=201)
def measure(
    request: Request, bundle_id: str, body: MeasureRequest
) -> dict[str, Any]:
    """
    推論パッケージと, 今のやり方と, 簡単なやり方を, 同じ評価で測って残す関数

    同じものを同じ評価と同じデータで前に測っていれば, その結果を返す. 「時間と
    ともに進むデータ」の評価では, 今のやり方と簡単なやり方も, 推論パッケージと
    同じ期間に同じ先の期を当てたものとして測る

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
        comparison_view の値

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
        before = None if body.whole_data is None else checked_evaluation(
            {**body.evaluation, "data": body.whole_data}
        )
    except ValueError as error:
        raise user_error(error) from error
    if evaluation["method"] == PERIOD_METHOD and (
        body.left_out or before is not None
    ):
        raise HTTPException(400, WHOLE_PERIOD)
    source = Path(evaluation["data"]["source"]).expanduser().resolve()
    other_entry = (
        find_bundle(request, body.other_bundle) if body.other_bundle else None
    )
    other: Optional[Outcome] = None
    whole: Optional[Outcome] = None
    whole_current: Optional[Outcome] = None
    if body.other_measurement:
        other = ((body.other_measurement,
                  find_measurement(request, body.other_measurement)), None)

    # 推論パッケージ (推論と同じく 1 つずつ. 待っている間に作り直されること
    # があるので, 順番が来てから開く)
    path = str(entry["path"])
    with PREDICT_LOCK:
        try:
            bundle, made = steady_bundle(path)
        except (OSError, *USER_ERRORS) as error:
            raise bundle_error(path, error) from error
        try:
            mark = data_mark(bundle, source, evaluation["data"].get("options"))
            basis = basis_of(
                evaluation, source, mark, entry, bundle, body.target,
                body.positive, body.id_column, body.group_column
            )
            result = measure_model(store, entry, bundle, made, basis,
                                   body.set_aside)
        except Exception as error:
            raise user_code_error(error) from error
        rows = table_rows(result[1])

        # 今のやり方と簡単なやり方 (学習の直後の判定と同じ相手)
        current: Outcome = (None, MANY_TARGETS)
        simple: tuple[Optional[list[Found]], Optional[str]] = (
            None, MANY_TARGETS
        )
        if is_mask(bundle):
            current, simple = (None, NO_CURRENT), (None, NO_SIMPLE)
        elif len(basis.targets) == 1:
            spec = rival_spec(store, bundle_id, bundle,
                              {"bundle": {"path": path}}, basis.targets[0])

            def find_current(asked: dict[str, Any]) -> Found:
                if basis.moving:
                    return measure_period_current(
                        store, entry, bundle, basis, result[1], spec,
                        body.set_aside
                    )
                place = Path(asked["data"]["source"]).expanduser().resolve()
                same = replace(
                    basis, evaluation=asked, source=place,
                    mark=mark if place == source else data_mark(bundle, place)
                )

                return measure_current(store, entry, bundle, same, spec,
                                       body.set_aside)

            def explain_current(error: Exception) -> str:
                return message_of(error, "今のやり方を測れませんでした")

            current = attempt(lambda: find_current(evaluation),
                              explain_current)
            if before is not None:
                whole_current = attempt(lambda: find_current(before),
                                        explain_current)

            def find_simple() -> list[Found]:
                if not basis.moving:
                    return measure_simple(store, bundle, basis, spec, rows)
                found = measure_period_simple(store, entry, bundle, basis,
                                              result[1])

                return found if current[0] is None else merged(
                    found, current[0]
                )

            simple = attempt(
                find_simple,
                lambda error: message_of(
                    error, "簡単なやり方を測れませんでした"
                )
            )

        # 比べる推論パッケージ (陽性のクラスと, 当たりと答える行の決め方は,
        # 同じものでないと比べられない)
        if other_entry is not None:
            other_path = str(other_entry["path"])

            def measure_other(asked: dict[str, Any]) -> Found:
                rival, other_made = steady_bundle(other_path)
                place = Path(asked["data"]["source"]).expanduser().resolve()
                options = asked["data"].get("options")
                known = place == source and (
                    folders_beside(rival, place, options) == basis.beside
                )
                same = replace(basis_of(
                    asked, place,
                    mark if known else data_mark(rival, place, options),
                    other_entry, rival, body.target,
                    rival_positive(bundle, rival, basis.positive),
                    body.id_column, body.group_column
                ), decision=basis.decision)

                return measure_model(store, other_entry, rival, other_made,
                                     same, body.set_aside)

            def explain(error: Exception) -> str:
                return str(bundle_error(other_path, error).detail)

            other = attempt(lambda: measure_other(evaluation), explain)
            if before is not None:
                whole = attempt(lambda: measure_other(before), explain)
    view = comparison_view(body.question, result, current, simple, other,
                           body.set_aside, whole, whole_current,
                           body.left_out)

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
        comparison_view の値 (測ったときと同じ形)

    Raises
    ----------
    HTTPException
        測った結果が無い場合は 404, 問いの形が違う場合は 400
    """
    check_question(body.question, bool(body.other))
    result = (body.measurement, find_measurement(request, body.measurement))
    current, other, whole, whole_current = (
        (name, find_measurement(request, name)) if name else None
        for name in (body.current, body.other, body.whole,
                     body.whole_current)
    )
    names = [body.simple] if isinstance(body.simple, str) else (
        body.simple or []
    )
    simple = [(name, find_measurement(request, name)) for name in names]
    view = comparison_view(
        body.question, result, None if current is None else (current, None),
        (simple, None) if simple else None,
        None if other is None else (other, None), body.set_aside,
        None if whole is None else (whole, None),
        None if whole_current is None else (whole_current, None),
        body.left_out
    )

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
        ml_quest.measured の値 (期間で測った結果なら, 切りそろえるための記録
        recut も)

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
    # 壊れたファイルも消せるように, 中身は読まない. 番号の形は, 保存場所の外を
    # 指せないように確かめる
    file = measurement_file(get_store(request), measurement_id)
    if not ID_PATTERN.fullmatch(measurement_id) or not file.is_file():
        raise HTTPException(404, MISSING.format(name=measurement_id))
    with FILE_LOCK:
        file.unlink(missing_ok=True)
    response = Response(status_code=204)

    return response
