"""
問題を消すときに, その問題につながる推論パッケージと結果を数えて消す API

ML-Studio が問題を消す前に数える API を呼んで確認のダイアログに数を出し,
消すと決めたら消す API を呼ぶ. 消すのはこのアプリの保存場所の中の物だけで,
学習の実験の中の推論パッケージなど, 保存場所の外のファイルには触らない
"""

import contextlib
import shutil
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ml_provide import policy_results
from ml_provide.api import (
    PREDICT_LOCK,
    RESULT_LOCK,
    WRITING,
    all_metas,
    get_store,
)
from ml_provide.cache import forget
from ml_provide.experiments import known_projects, origin_ids
from ml_provide.fair_lock import FairLock
from ml_provide.policies import (
    ACT_LOCK,
    POLICIES_LOCK,
    forget_policy,
    read_policies,
    write_policies,
)
from ml_provide.problem_files import OUTPUTS, stored_id
from ml_provide.progress import ID_PATTERN
from ml_provide.store import Store
from ml_provide.writings import is_writing

router = APIRouter()

# 推論か方策の結果づくりの途中で断るときの文
BUSY = "推論の途中です。推論が終わってから消してください。"

# ほかの問題でも使っている物を残すときの理由の文
SHARED = "ほかの問題でも使っているので残ります。"

# 結果の書き換えの鍵を待つ秒数 (書き換えは短いので, 少しだけ待つ)
RESULT_WAIT = 5.0


class OwnedRequest(BaseModel):
    problem_id: str
    problem_file: Optional[str] = None
    projects: list[str] = []


@dataclass
class Plan:
    """
    問題につながる物を, 消す物と残す物に分けたもの

    Attributes
    ----------
    stored: list[dict[str, Any]]
        消す推論パッケージのうち, 保存場所で作った物 (ファイルも消す)
    registered: list[dict[str, Any]]
        消す推論パッケージのうち, 場所で登録した物 (登録だけを外す)
    kept: list[dict[str, Any]]
        ほかの問題でも使っているので残す推論パッケージ
    unlink: list[str]
        残す推論パッケージのうち, この問題とのつなぎを外す物の id
    results: list[Path]
        消す推論の結果のディレクトリ
    kept_results: int
        残す推論の結果の数
    policies: list[dict[str, Any]]
        登録を外す方策パッケージ
    kept_policies: int
        残す方策パッケージの数
    policy_results: list[Path]
        消す方策の結果のディレクトリ
    kept_policy_results: int
        残す方策の結果の数
    """
    stored: list[dict[str, Any]] = field(default_factory=list)
    registered: list[dict[str, Any]] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    unlink: list[str] = field(default_factory=list)
    results: list[Path] = field(default_factory=list)
    kept_results: int = 0
    policies: list[dict[str, Any]] = field(default_factory=list)
    kept_policies: int = 0
    policy_results: list[Path] = field(default_factory=list)
    kept_policy_results: int = 0


def resolved(text: Any) -> Optional[Path]:
    """
    場所の文字列を実際のパスにする関数

    Parameters
    ----------
    text: Any
        場所 (文字列でなければ None)

    Returns
    ----------
    place: Optional[Path]
        実際のパス (読めなければ None)
    """
    place: Optional[Path] = None
    if not isinstance(text, str) or not text:
        return place
    try:
        place = Path(text).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        place = None

    return place


def under_projects(entry: dict[str, Any], roots: list[Path]) -> bool:
    """
    推論パッケージか方策パッケージの出どころ (登録の場所, コピー元, 作った
    重みの実験) が, 学習のプロジェクトの出力先の下にあるかを返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        登録
    roots: list[Path]
        学習のプロジェクトの出力先 (実際のパス)

    Returns
    ----------
    found: bool
        どれかの出力先の下にあるか
    """
    places = [
        place for key in ("path", "copied_from", "made_from")
        if (place := resolved(entry.get(key))) is not None
    ]
    found = any(
        place.is_relative_to(root) for place in places for root in roots
    )

    return found


def chain_users(
    metas: list[tuple[str, dict[str, Any]]], problem_id: str
) -> dict[str, set[str]]:
    """
    ほかの問題の段をつないだ結果が使う推論パッケージを集める関数

    Parameters
    ----------
    metas: list[tuple[str, dict[str, Any]]]
        結果の id と result.yaml の中身
    problem_id: str
        消す問題の識別子

    Returns
    ----------
    users: dict[str, set[str]]
        推論パッケージの id から, それを段に使った問題の識別子への対応
    """
    users: dict[str, set[str]] = {}
    for _, meta in metas:
        chain = meta.get("chain")
        if not isinstance(chain, dict):
            continue
        owner = chain.get("problem_id")
        if not isinstance(owner, str) or owner == problem_id:
            continue
        for part in chain.get("parts") or []:
            if isinstance(part, dict) and part.get("bundle_id") is not None:
                users.setdefault(str(part["bundle_id"]), set()).add(owner)

    return users


def in_store(store: Store, entry: dict[str, Any]) -> bool:
    """
    推論パッケージが保存場所で作った物 (消すとファイルも消す) かを返す関数

    Store.remove がファイルを消す条件と同じにする

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    found: bool
        保存場所で作り, 保存場所の bundles の下にあるか
    """
    place = Path(str(entry.get("path")))
    found = bool(entry.get("managed")) and (
        store.home / "bundles"
    ) in place.parents

    return found


def make_plan(request: Request, body: OwnedRequest) -> Plan:
    """
    問題につながる物を集め, 消す物と残す物に分ける関数 (何も変えない)

    推論パッケージは, この問題につないだ物と, 出どころがこの問題の学習の
    プロジェクトの出力先の下にある物. ほかの問題 (つないだ問題, 出どころの
    プロジェクトを記録した問題, 段をつないだ結果に使った問題) でも使っている
    推論パッケージは残す. 推論の結果は推論パッケージに従い, 段をつないだ
    結果は記録した問題で決める. 方策パッケージは出どころだけで決める

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedRequest
        問題の識別子, problem.yaml の場所, 学習のプロジェクトの場所

    Returns
    ----------
    plan: Plan
        消す物と残す物
    """
    store = get_store(request)
    problems_dir: Path = request.app.state.problems_dir
    problem_id = body.problem_id
    problem_file = resolved(body.problem_file)
    roots = [
        root / OUTPUTS for text in body.projects
        if (root := resolved(text)) is not None
    ]
    projects = known_projects(problems_dir)
    metas = all_metas(store)
    users = chain_users(metas, problem_id)
    plan = Plan()

    # 推論パッケージ (この問題につないだ物と, 出どころがこの問題の物)
    removed: set[str] = set()
    kept: set[str] = set()
    for entry in store.read(quarantine=False):
        linked_id = stored_id(entry.get("problem"), problems_dir)
        place = resolved(entry.get("problem"))
        linked = linked_id == problem_id or (
            problem_file is not None and place == problem_file
        )
        if not linked and not under_projects(entry, roots):
            continue
        others = {
            item for item in origin_ids(entry, projects) if item != problem_id
        }
        if linked_id is not None and linked_id != problem_id:
            others.add(linked_id)
        others |= users.get(str(entry.get("id")), set())
        if others:
            plan.kept.append(entry)
            kept.add(str(entry.get("id")))
            if linked:
                plan.unlink.append(str(entry.get("id")))
        elif in_store(store, entry):
            plan.stored.append(entry)
            removed.add(str(entry.get("id")))
        else:
            plan.registered.append(entry)
            removed.add(str(entry.get("id")))

    # 推論の結果 (段をつないだ結果は記録した問題で決める)
    for result_id, meta in metas:
        chain = meta.get("chain")
        if isinstance(chain, dict):
            if chain.get("problem_id") == problem_id:
                plan.results.append(store.results_dir / result_id)
            continue
        bundle_id = str(meta.get("bundle_id"))
        if bundle_id in removed:
            plan.results.append(store.results_dir / result_id)
        elif bundle_id in kept:
            plan.kept_results += 1

    # 方策パッケージ (問題をつながないので出どころだけ) と方策の結果
    gone: set[str] = set()
    stay: set[str] = set()
    for entry in read_policies(store, quarantine=False):
        if not under_projects(entry, roots):
            continue
        if any(item != problem_id for item in origin_ids(entry, projects)):
            plan.kept_policies += 1
            stay.add(str(entry.get("id")))
        else:
            plan.policies.append(entry)
            gone.add(str(entry.get("id")))
    root = policy_results.results_root(store)
    children = sorted(root.iterdir()) if root.is_dir() else []
    for place in children:
        if place.name.startswith(".") or not (
            place / policy_results.META_FILE
        ).is_file():
            continue
        try:
            meta = policy_results.read_meta(place)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        policy_id = str(meta.get("policy_id"))
        if policy_id in gone:
            plan.policy_results.append(place)
        elif policy_id in stay:
            plan.kept_policy_results += 1

    return plan


def summary(plan: Plan) -> dict[str, Any]:
    """
    消す物と残す物を, 画面に出す名前と数の並びにする関数

    Parameters
    ----------
    plan: Plan
        消す物と残す物

    Returns
    ----------
    view: dict[str, Any]
        remove (名前と数), keep (名前と数と理由), busy (null). 数が 0 の
        行は出さない
    """
    remove = [
        {"label": label, "count": count} for label, count in [
            ("推論パッケージ", len(plan.stored)),
            ("推論パッケージの登録", len(plan.registered)),
            ("推論の結果", len(plan.results)),
            ("方策パッケージの登録", len(plan.policies)),
            ("方策の結果", len(plan.policy_results)),
        ] if count
    ]
    keep = [
        {"label": label, "count": count, "reason": SHARED}
        for label, count in [
            ("推論パッケージ", len(plan.kept)),
            ("推論の結果", plan.kept_results),
            ("方策パッケージ", plan.kept_policies),
            ("方策の結果", plan.kept_policy_results),
        ] if count
    ]
    view = {"remove": remove, "keep": keep, "busy": None}

    return view


def check_id(body: OwnedRequest) -> None:
    """
    問題の識別子の形を確認する関数

    Parameters
    ----------
    body: OwnedRequest
        受け取った値

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        12 桁の 16 進でなければ 400
    """
    if not ID_PATTERN.fullmatch(body.problem_id):
        raise HTTPException(
            400, f"問題の識別子 {body.problem_id} の形が違います。"
        )


def is_busy() -> bool:
    """
    推論か方策の結果づくりの途中かを返す関数 (鍵は取らない)

    Parameters
    ----------
    None

    Returns
    ----------
    busy: bool
        推論, 方策の行動, 結果の書き出し, 裏で書かせる処理のどれかの途中か
    """
    busy = PREDICT_LOCK.locked() or ACT_LOCK.locked() or (
        bool(WRITING) or is_writing()
    )

    return busy


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """
    推論と方策の行動と結果の書き換えを止めた状態にする関数

    推論の鍵と方策の行動の鍵は待たずに取る. 結果の書き換えの鍵は短く
    待つ. 取れないか, 結果を書き出している途中なら 409 で断る

    Parameters
    ----------
    None

    Returns
    ----------
    iterator: Iterator[None]
        鍵を持っている間

    Raises
    ----------
    HTTPException
        推論の途中なら 409
    """
    locks: list[tuple[Union[FairLock, threading.Lock], Optional[float]]] = [
        (PREDICT_LOCK, None), (ACT_LOCK, None), (RESULT_LOCK, RESULT_WAIT)
    ]
    with contextlib.ExitStack() as stack:
        for lock, wait in locks:
            taken = lock.acquire(timeout=wait) if wait else lock.acquire(
                blocking=False
            )
            if not taken:
                raise HTTPException(409, BUSY)
            stack.callback(lock.release)
        # 書き出しの印は結果の書き換えの鍵の中で付けるので, ここで見れば
        # 鍵を持つ間に増えない
        # (裏で書かせる処理は, 1 件ごとに推論の鍵を一度放す)
        if WRITING or is_writing():
            raise HTTPException(409, BUSY)
        yield


def remove_tree(place: Path) -> None:
    """
    結果のディレクトリを消す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        消せなければ 500
    """
    try:
        shutil.rmtree(place)
    except FileNotFoundError:
        return
    except OSError as error:
        raise HTTPException(
            500, f"結果 {place.name} を消せませんでした: {error}。"
        ) from error


def carry_out(store: Store, plan: Plan) -> None:
    """
    消す物を消し, 残す推論パッケージからこの問題とのつなぎを外す関数

    結果を先に消す (推論パッケージの無い結果を残さないため). 推論パッケージ
    は Store.remove で消すので, ファイルを消すのは保存場所の中だけ

    Parameters
    ----------
    store: Store
        保存場所
    plan: Plan
        消す物と残す物

    Returns
    ----------
    None
    """
    for place in plan.results + plan.policy_results:
        remove_tree(place)
    for bundle_id in plan.unlink:
        try:
            store.link_problem(bundle_id, None)
        except KeyError:
            continue
    for entry in plan.stored + plan.registered:
        store.remove(str(entry.get("id")))
        forget(str(entry.get("path")))
    if plan.policies:
        gone = {str(entry.get("id")) for entry in plan.policies}
        with POLICIES_LOCK:
            write_policies(store, [
                item for item in read_policies(store)
                if str(item.get("id")) not in gone
            ])
        for entry in plan.policies:
            forget_policy(str(entry.get("path")))


@router.post("/problems/owned")
def count_owned(request: Request, body: OwnedRequest) -> dict[str, Any]:
    """
    問題につながる推論パッケージと結果を, 消す物と残す物に分けて数える関数
    (何も変えない)

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedRequest
        問題の識別子, problem.yaml の場所, 学習のプロジェクトの場所

    Returns
    ----------
    view: dict[str, Any]
        remove, keep, busy (推論の途中なら理由の文)

    Raises
    ----------
    HTTPException
        識別子の形が違えば 400
    """
    check_id(body)
    view = summary(make_plan(request, body))
    if is_busy():
        view["busy"] = BUSY

    return view


@router.post("/problems/owned/delete")
def delete_owned(request: Request, body: OwnedRequest) -> dict[str, Any]:
    """
    問題につながる推論パッケージと結果を消す関数

    ほかの問題でも使っている物は消さず, この問題とのつなぎだけを外す. 推論の
    途中なら何も消さずに 409 で断る

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedRequest
        問題の識別子, problem.yaml の場所, 学習のプロジェクトの場所

    Returns
    ----------
    view: dict[str, Any]
        消した物 (remove) と残した物 (keep) の数. busy は null

    Raises
    ----------
    HTTPException
        識別子の形が違えば 400. 推論の途中なら 409
    """
    check_id(body)
    store = get_store(request)
    with quiet():
        plan = make_plan(request, body)
        carry_out(store, plan)
    view = summary(plan)

    return view
