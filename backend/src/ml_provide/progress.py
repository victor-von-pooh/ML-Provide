"""
殻の段階の並びに出す, 推論の段階の進みの API

殻で選んだ問題について, 一式と一式を持つ実験と問題とのずれを 1 つの問題の
単位でまとめ, 状態 (skip, blocked, stale, done, none) に写す. 読むだけで
何も書かない. 推論の段階はジョブを持たないので running は返さない
"""

import logging
import re
from pathlib import Path
from typing import Any, Optional

import ml_quest
from fastapi import APIRouter, HTTPException, Request

from ml_provide.api import get_store
from ml_provide.experiments import (
    BUNDLE_DIR,
    BUNDLE_FILE,
    POLICY_DIR,
    POLICY_FILE,
    collect_rows,
    known_projects,
    origin_ids,
)
from ml_provide.policies import read_policies
from ml_provide.problem_files import read_problem, stored_id
from ml_provide.problems import problem_state

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 問題の識別子 (ML-Pathfinder と同じ 12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# 置き場の直下の問題の設定のファイル名
PROBLEM_FILE = "problem.yaml"


def progress_problem(request: Request, problem_id: str) -> dict[str, Any]:
    """
    問題の置き場の直下の識別子から, 問題の設定を読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        識別子 (ML-Pathfinder と同じ 12 桁の 16 進)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        無いか形の違う識別子, 置き場の外を指すものと普通のファイルでない
        problem.yaml は 404, 壊れたファイルと調べられない場所は固定の文の
        422
    """
    # 形の違う識別子と, ファイルでないか置き場の外を指すものは無い物と同じ
    missing = HTTPException(404, f"問題 {problem_id} が見つかりません")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    root: Path = request.app.state.problems_dir
    try:
        place = root / problem_id
        path = place / PROBLEM_FILE
        # 厳密に解くので, 循環したリンクは OSError (3.12 以前は
        # RuntimeError) になる
        resolved = place.resolve(strict=True)
        if resolved.parent != root.resolve() or path.is_symlink() or (
            not path.is_file()
        ):
            raise missing
    except (FileNotFoundError, NotADirectoryError) as error:
        raise missing from error
    except OSError as error:
        LOGGER.warning("問題の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "問題の場所を調べられません (権限を確かめてください)"
        ) from error
    except ValueError as error:
        raise missing from error

    # 例外の文はログだけ (画面には出さない)
    try:
        problem = read_problem(path)
    except HTTPException as error:
        LOGGER.warning("問題を読めません: %s", error.detail)
        raise HTTPException(
            422, "問題の設定を読めません (ファイルが壊れているか, 版が"
            "合いません)"
        ) from error

    return problem


def progress_state(
    state: str, summary: str, back: Optional[str] = None
) -> dict[str, Any]:
    """
    進みの応答の形を作る関数

    Parameters
    ----------
    state: str
        状態
    summary: str
        短い文
    back: Optional[str]
        戻る段階の鍵

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back
    """
    progress = {"state": state, "back": back, "summary": summary}

    return progress


def has_experiment(request: Request, problem_id: str) -> bool:
    """
    問題の学習のプロジェクトに, 一式を持つ実験があるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    found: bool
        推論の一式か方策の一式を持つ実験があれば True (記録が無い, 場所が
        無いプロジェクトは数えない)
    """
    # 実験の一覧の絞りと同じ規則 (登録の有無は問わない)
    problems_dir: Path = request.app.state.problems_dir
    found = False
    for folder, marker, key in (
        (BUNDLE_DIR, BUNDLE_FILE, "bundle_id"),
        (POLICY_DIR, POLICY_FILE, "policy_id"),
    ):
        listing = collect_rows(
            problems_dir, {}, folder, marker, key, problem_id
        )
        if listing["experiments"]:
            found = True
            break

    return found


def problem_bundles(
    request: Request, problem_id: str
) -> tuple[list[dict[str, Any]], int]:
    """
    その問題の一式を, 一式の一覧の絞りと同じ規則で引く関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    found: tuple[list[dict[str, Any]], int]
        つないだ一式 (problem_id が識別子と同じ登録) の並びと, その問題の
        一式の数 (つないだ一式と, 出どころが問題の学習のプロジェクトの
        出力先の下の一式と, 方策の一式. 重ねて数えない)
    """
    # 壊れた登録を退避せず空として読む読み方 (GET で何も書かないため)
    store = get_store(request)
    problems_dir: Path = request.app.state.problems_dir
    projects = known_projects(problems_dir)
    linked: list[dict[str, Any]] = []
    count = 0
    for entry in store.read(quarantine=False):
        is_linked = stored_id(entry.get("problem"), problems_dir) == problem_id
        if is_linked:
            linked.append(entry)
        if is_linked or problem_id in origin_ids(entry, projects):
            count += 1

    # 方策の一式は問題をつながないので, 出どころだけで引く
    count += sum(
        1 for entry in read_policies(store, quarantine=False)
        if problem_id in origin_ids(entry, projects)
    )

    return linked, count


def has_issue(request: Request, entry: dict[str, Any]) -> bool:
    """
    つないだ一式に, 今の問題とのずれがあるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    entry: dict[str, Any]
        つないだ一式の登録

    Returns
    ----------
    issue: bool
        食い違い (issues) か, 読めない理由 (つないだ後に別の問題で上書き
        されたなど. error) があれば True. 出どころだけで合う一式と問題を
        使わない種類の一式は比べる物が無いので False
    """
    state = problem_state(
        entry, get_store(request).home, request.app.state.problems_dir
    )
    linked = state["linked"]
    issue = bool(state["error"]) or bool(linked and linked["issues"])

    return issue


def progress_of(request: Request, problem_id: str) -> dict[str, Any]:
    """
    問題と一式と実験の様子から, 推論の段階の進みを決める関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back

    Raises
    ----------
    HTTPException
        版を読めない問題の設定と, 受け渡しの値を作れない問題の設定は 422
    """
    # 要らない問題の先取り (自分で受け持ちから組み立てない)
    problem = progress_problem(request, problem_id)
    try:
        needs = ml_quest.stage_needs(problem)
    except ValueError as error:
        LOGGER.warning("段階の要否を決められません", exc_info=error)
        raise HTTPException(
            422, "問題の設定の版を読めません"
        ) from error
    infer = needs["infer"]
    if infer["needed"] is False:
        progress = progress_state(
            "skip", "この問題では推論の一式は要りません"
        )
        return progress

    # 書きかけの問題 (機械学習を使うか答えていないか, 確かめに error が
    # 残る) の判定
    upgraded = ml_quest.upgrade_problem(problem)
    unfinished = ml_quest.get_value(upgraded, "ml.use") is not True or any(
        item["level"] == "error" for item in ml_quest.check(upgraded)
    )
    if unfinished:
        progress = progress_state(
            "blocked", "問題の設定が仕上がっていません (問題の設定の段階で"
            "仕上げてください)", "problem"
        )
        return progress

    # 受け渡しの値を作れない問題 (データの分け方の誤りなど) は 422.
    # TypeError と KeyError などは握らない (500)
    try:
        ml_quest.handoff(problem)
    except ValueError as error:
        LOGGER.warning("受け渡しの値を作れません", exc_info=error)
        raise HTTPException(
            422, "問題の設定から受け渡しの値を作れません"
        ) from error

    # その問題の一式が無いとき
    training = infer["training"]
    linked, count = problem_bundles(request, problem_id)
    if count == 0:
        if training and not has_experiment(request, problem_id):
            progress = progress_state(
                "blocked", "学習の結果 (一式を持つ実験) がありません (学習・"
                "評価の段階で学習してください)", "train"
            )
            return progress
        summary = "推論の一式をまだ作っていません"
        if training:
            summary += " (学習の結果から作るか, 一式を登録してください)"
        else:
            summary += " (既製のモデルなどから作れます)"
        progress = progress_state("none", summary)
        return progress

    # つないだ一式のずれ
    gaps = sum(1 for entry in linked if has_issue(request, entry))
    if gaps:
        progress = progress_state(
            "stale", f"問題とずれた一式が {gaps} 件あります (一式の画面で"
            "確かめてください)", "problem"
        )
        return progress
    progress = progress_state("done", f"推論の一式が {count} 件あります")

    return progress


@router.get("/progress")
def get_progress(request: Request, problem: str) -> dict[str, Any]:
    """
    殻の段階の並びに出す, 推論の段階の進みを問題の単位で返す関数

    読むだけでファイルは動かさない. 動いている処理は無いので running は
    返さない

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (置き場の直下のディレクトリの名前)

    Returns
    ----------
    progress: dict[str, Any]
        state (skip, blocked, stale, done, none), summary (短い文), back
        (blocked では train か problem, stale では problem. 他は None)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 壊れた問題のファイルと読めない
        場所は 422
    """
    # 読めない場所の 422 (例外の文は出さない) と, 形の誤りの 500
    try:
        progress = progress_of(request, problem)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("記録の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "記録の場所を調べられません (権限と, 循環したリンクが無い"
            "ことを確かめてください)"
        ) from error

    return progress
