"""
推論の結果の元の実験の結果の良し悪しの判定

結果から推論の一式の登録をたどり, 一式を作った学習の結果 (実験) の判定を
返す. 判定が赤の結果は, 画面が結論を既定で出さない (docs/DESIGN.md の
「推論の結果の判定」)
"""

import logging
from pathlib import Path
from typing import Any, Optional

from ml_provide.splits import find_run
from ml_provide.store import Store
from ml_provide.verdicts import UNREADABLE, read_verdict, unknown

LOGGER = logging.getLogger(__name__)

# 実験の中の推論の一式のディレクトリとファイルの名前 (実験の一覧と同じ)
BUNDLE_DIR = "inference"
BUNDLE_FILE = "inference.yaml"

# 一式の元の実験をたどれないときの理由
NOT_TRACED = "推論パッケージの元の学習の結果 (実験) をたどれません"

# 一式の登録の中の, 元の実験をたどる場所の項目 (写した元, 作った重みの
# 実験, 登録の場所の順)
TRACE_KEYS = ("copied_from", "made_from", "path")


def experiment_of(place: Path) -> Optional[Path]:
    """
    一式の場所 (か作った重みの場所) から, 元の実験のディレクトリを返す関数

    Parameters
    ----------
    place: Path
        一式のディレクトリ, 作るときに選んだ実験のディレクトリか重みの
        ファイル

    Returns
    ----------
    run: Optional[Path]
        実験の一覧と同じ規則 (inference.yaml を持つ inference の親) の
        実験か, 上にたどって run.json を持つ最も近い実験 (無ければ None)
    """
    # 実験の一覧で選ぶ一式は実験の中の inference
    resolved = place.expanduser().resolve()
    if resolved.name == BUNDLE_DIR and (resolved / BUNDLE_FILE).is_file():
        return resolved.parent
    run = find_run(resolved)

    return run


def traced_places(
    entry: Optional[dict[str, Any]], meta: dict[str, Any]
) -> list[Path]:
    """
    結果の元の実験をたどる場所の並びを返す関数

    Parameters
    ----------
    entry: Optional[dict[str, Any]]
        結果の一式の登録 (一式を消していれば None)
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    places: list[Path]
        登録の写した元, 作った重みの実験, 登録の場所, 推論したときの一式の
        場所の順 (文字列でない項目は飛ばす)
    """
    # 一式を消していても, 推論したときの一式の場所でたどる
    texts = [(entry or {}).get(key) for key in TRACE_KEYS]
    bundle = meta.get("bundle")
    if isinstance(bundle, dict):
        texts.append(bundle.get("path"))
    places = [Path(text) for text in texts if isinstance(text, str) and text]

    return places


def result_verdict(
    meta: dict[str, Any], store: Optional[Store],
    cache: Optional[dict[str, dict[str, Any]]] = None
) -> dict[str, Any]:
    """
    結果の元の実験の結果の良し悪しの判定を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の置き場 (省くと推論したときの一式の場所だけでたどる)
    cache: Optional[dict[str, dict[str, Any]]] = None
        実験の場所ごとの判定 (一覧で同じ実験を何度も読まないため)

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (verdicts.Verdict の辞書). 元の実験をたどれない一式 (場所で
        登録した実験の外の一式, 既製のモデル, 見本など) は判定できない
        (灰). 判定は補助の情報なので, どんな誤りでも「評価を読めません
        でした」の灰にして警告のログだけに残す
    """
    try:
        bundle_id = meta.get("bundle_id")
        entry = (
            store.find(bundle_id)
            if store is not None and isinstance(bundle_id, str) else None
        )
        run: Optional[Path] = None
        for place in traced_places(entry, meta):
            try:
                run = experiment_of(place)
            except (OSError, RuntimeError, ValueError):
                continue
            if run is not None:
                break
        if run is None:
            return unknown(NOT_TRACED).to_dict()
        key = str(run)
        if cache is not None and key in cache:
            return cache[key]
        verdict = read_verdict(run).to_dict()
    except Exception as error:
        LOGGER.warning("判定を読めません", exc_info=error)
        return unknown(UNREADABLE).to_dict()
    if cache is not None:
        cache[key] = verdict

    return verdict


def place_verdict(place: str) -> dict[str, Any]:
    """
    画面で選んだ場所の元の実験の結果の良し悪しの判定を返す関数

    Parameters
    ----------
    place: str
        場所で登録する一式のディレクトリか, 学習の結果から作るときに選んだ
        実験のディレクトリか重みのファイル (~ から書ける)

    Returns
    ----------
    found: dict[str, Any]
        experiment (たどった実験の場所. たどれなければ None) と verdict
        (判定. たどれなければ「推論の一式の元の学習の結果 (実験) を
        たどれません」の灰). 判定は補助の情報なので, どんな誤りでも
        「評価を読めませんでした」の灰にして警告のログだけに残す
    """
    # 推論の結果と同じ規則で元の実験をたどる (たどれない場所は灰)
    run: Optional[Path] = None
    try:
        try:
            if place.strip():
                run = experiment_of(Path(place.strip()))
        except (OSError, RuntimeError, ValueError):
            run = None
        if run is None:
            return {
                "experiment": None, "verdict": unknown(NOT_TRACED).to_dict()
            }
        verdict = read_verdict(run).to_dict()
    except Exception as error:
        LOGGER.warning("判定を読めません", exc_info=error)
        verdict = unknown(UNREADABLE).to_dict()
    found = {
        "experiment": None if run is None else str(run), "verdict": verdict
    }

    return found
