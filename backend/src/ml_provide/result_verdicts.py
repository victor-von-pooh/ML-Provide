"""
推論の結果の元の実験の結果の良し悪しの判定

結果から推論パッケージの登録をたどり, パッケージを作った学習の結果 (実験) の判定を
返す. 判定が赤の結果は, 画面が結論を既定で出さない (docs/DESIGN.md の
「推論の結果の判定」)
"""

import logging
import re
from pathlib import Path
from typing import Any, Optional

import yaml
from ml_quest.verdict import UNREADABLE, unknown
from ml_quest.verdict_files import read_verdict

from ml_provide.splits import find_run
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 実験の中の推論パッケージのディレクトリとファイルの名前 (実験の一覧と同じ)
BUNDLE_DIR = "inference"
BUNDLE_FILE = "inference.yaml"

# 推論パッケージの元の実験をたどれないときの理由
NOT_TRACED = "推論パッケージの元の学習の結果 (実験) をたどれません。"

# 推論パッケージの登録の中の, 元の実験をたどる場所の項目 (写した元, 作った重みの
# 実験, 登録の場所の順)
TRACE_KEYS = ("copied_from", "made_from", "path")

# 実験の起動のしかたのファイル (ML-Found の source.yaml) と, 読み込む
# ファイルの大きさの上限 (大きなファイルを読み込まないため)
SOURCE_FILE = "source.yaml"
SOURCE_LIMIT = 64 * 1024

# 元の実験を作ったジョブの識別子の形 (学習・評価の段階がジョブに付ける
# 識別子と同じ, 12 桁の 16 進数)
JOB_PATTERN = re.compile(r"[0-9a-f]{12}")


def experiment_of(place: Path) -> Optional[Path]:
    """
    推論パッケージの場所 (か作った重みの場所) から, 元の実験のディレクトリを返す関数

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ, 作るときに選んだ実験のディレクトリか重みの
        ファイル

    Returns
    ----------
    run: Optional[Path]
        実験の一覧と同じ規則 (inference.yaml を持つ inference の親) の
        実験か, 上にたどって run.json を持つ最も近い実験 (無ければ None)
    """
    # 実験の一覧で選ぶ推論パッケージは実験の中の inference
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
        結果の推論パッケージの登録 (パッケージを消していれば None)
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    places: list[Path]
        登録の写した元, 作った重みの実験, 登録の場所, 推論したときの推論パッケージの
        場所の順 (文字列でない項目は飛ばす)
    """
    # 推論パッケージを消していても, 推論したときのパッケージの場所でたどる
    texts = [(entry or {}).get(key) for key in TRACE_KEYS]
    bundle = meta.get("bundle")
    if isinstance(bundle, dict):
        texts.append(bundle.get("path"))
    places = [Path(text) for text in texts if isinstance(text, str) and text]

    return places


def traced_run(
    meta: dict[str, Any], store: Optional[Store]
) -> Optional[Path]:
    """
    結果の元の実験のディレクトリを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)

    Returns
    ----------
    run: Optional[Path]
        traced_places の順に最初にたどれた実験 (たどれなければ None)
    """
    bundle_id = meta.get("bundle_id")
    entry = (
        store.find(bundle_id)
        if store is not None and isinstance(bundle_id, str) else None
    )
    for place in traced_places(entry, meta):
        try:
            run = experiment_of(place)
        except (OSError, RuntimeError, ValueError):
            continue
        if run is not None:
            return run

    return None


def read_job(run: Path) -> Optional[str]:
    """
    実験の source.yaml からジョブの識別子を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    job: Optional[str]
        元の実験を作ったジョブの識別子. 次の場合は None: ファイルが
        無い, 64 KiB を超える, 読めない, job の項目が無い, 識別子の形に
        合わない
    """
    path = run / SOURCE_FILE
    try:
        if not path.is_file() or path.stat().st_size > SOURCE_LIMIT:
            return None
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    job = data.get("job") if isinstance(data, dict) else None
    if not isinstance(job, str) or JOB_PATTERN.fullmatch(job) is None:
        return None

    return job


def result_origin(
    meta: dict[str, Any], store: Optional[Store],
    cache: Optional[dict[str, tuple[dict[str, Any], Optional[str]]]] = None
) -> tuple[dict[str, Any], Optional[str]]:
    """
    結果の元の実験の判定と, 元の実験を作ったジョブの識別子を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)
    cache: Optional[dict[str, tuple[dict[str, Any], Optional[str]]]] = None
        実験の場所ごとの判定と識別子 (一覧で同じ実験を何度も読まないため)

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (ml_quest.verdict.Verdict の辞書). 元の実験をたどれない推論パッケージ
        (場所で登録した実験の外のもの, 既製のモデル, 見本など)
        は判定できない (灰). 判定は補助の情報なので, どんなエラーでも
        「評価を読めませんでした」の灰にし, エラーは警告のログに残す
    job: Optional[str]
        元の実験を作ったジョブの識別子. 元の実験をたどれない結果と,
        識別子の無い実験 (学習・評価の段階を通さずに動かした学習, 古い
        実験) から作った結果は None. どんなエラーでも None にし, エラーは
        警告のログに残す
    """
    # 判定と識別子は, 1 回たどって見つけた同じ実験から読む
    try:
        run = traced_run(meta, store)
    except Exception as error:
        LOGGER.warning("元の実験をたどれません", exc_info=error)
        return unknown(UNREADABLE).to_dict(), None
    if run is None:
        return unknown(NOT_TRACED).to_dict(), None
    key = str(run)
    if cache is not None and key in cache:
        return cache[key]
    try:
        verdict = read_verdict(run).to_dict()
    except Exception as error:
        LOGGER.warning("判定を読めません", exc_info=error)
        verdict = unknown(UNREADABLE).to_dict()
    job: Optional[str]
    try:
        job = read_job(run)
    except Exception as error:
        LOGGER.warning("ジョブの識別子を読めません", exc_info=error)
        job = None
    if cache is not None:
        cache[key] = (verdict, job)

    return verdict, job


def result_verdict(
    meta: dict[str, Any], store: Optional[Store]
) -> dict[str, Any]:
    """
    結果の元の実験の結果の良し悪しの判定を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)

    Returns
    ----------
    verdict: dict[str, Any]
        result_origin が返す判定だけ
    """
    verdict, _ = result_origin(meta, store)

    return verdict


def place_verdict(place: str) -> dict[str, Any]:
    """
    画面で選んだ場所の元の実験の結果の良し悪しの判定を返す関数

    Parameters
    ----------
    place: str
        場所で登録する推論パッケージのディレクトリか, 学習の結果から作るときに選んだ
        実験のディレクトリか重みのファイル (~ から書ける)

    Returns
    ----------
    found: dict[str, Any]
        experiment (たどった実験の場所. たどれなければ None) と verdict
        (判定. たどれなければ「推論パッケージの元の学習の結果 (実験) を
        たどれません」の灰). 判定は補助の情報なので, どんなエラーでも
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
