"""
推論の結果の元の実験の結果の良し悪しの判定

結果から推論パッケージの登録をたどり, パッケージを作った学習の結果 (実験) の判定を
返す. 判定が赤の結果は, 画面が結論を既定で出さない
"""

import logging
import re
from pathlib import Path
from typing import Any, Optional

import yaml
from ml_quest.verdict import UNREADABLE, unknown
from ml_quest.verdict_files import EVALUATIONS_DIR, read_verdict

from ml_provide.class_words import CLASS_WORDS, worded_rivals
from ml_provide.splits import find_run, split_state
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 実験の中の推論パッケージのディレクトリとファイルの名前 (実験の一覧と同じ)
BUNDLE_DIR = "inference"
BUNDLE_FILE = "inference.yaml"

# 推論パッケージの元の実験をたどれないときの理由
NOT_TRACED = "推論パッケージの元の学習の結果 (実験) をたどれません。"

# 推論パッケージの登録の中の, 元の実験をたどる場所の項目 (コピー元, 作った重みの
# 実験, 登録の場所の順)
TRACE_KEYS = ("copied_from", "made_from", "path")

# 実験の起動のしかたのファイル (ML-Found の source.yaml) と, 読み込む
# ファイルの大きさの上限 (大きなファイルを読み込まないため)
SOURCE_FILE = "source.yaml"
SOURCE_LIMIT = 64 * 1024

# 推論パッケージの説明 (inference.yaml) を読む大きさの上限 (大きなファイル
# を読み込まないため)
INFO_LIMIT = 1024 * 1024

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
        登録のコピー元, 作った重みの実験, 登録の場所, 推論したときの推論パッケージの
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


def evaluation_time(
    meta: dict[str, Any], store: Optional[Store]
) -> Optional[float]:
    """
    結果の元の実験の評価のファイルのうち, 最も新しい更新時刻を返す関数

    学習・評価の段階が判定のコピーの書いた時刻 (written_at) と比べるファイル
    と同じものを見る

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)

    Returns
    ----------
    newest: Optional[float]
        元の実験の evaluations/ の直下の .json のファイル (名前が . で
        始まるもの, ディレクトリ, リンクを除く) の更新時刻の最大 (エポック
        からの秒). 元の実験をたどれないか, evaluations/ が無いかリンクか,
        ファイルが無ければ None
    """
    run = traced_run(meta, store)
    if run is None:
        return None
    folder = run / EVALUATIONS_DIR
    if folder.is_symlink() or not folder.is_dir():
        return None
    times = [
        path.lstat().st_mtime for path in folder.glob("*.json")
        if not path.name.startswith(".") and not path.is_symlink()
        and path.is_file()
    ]
    newest = max(times, default=None)

    return newest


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
        実験の場所ごとの判定と識別子 (一覧で同じ実験を何度も読まないため.
        元の値で答えた結果と番号で答えた結果で文が違うので, 名前を直す前の
        判定を入れる)

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (ml_quest.verdict.Verdict の辞書). 元の実験をたどれない推論パッケージ
        (場所で登録した実験の外のもの, 学習済みのモデル, 見本など)
        は判定できない (灰). 判定は補助の情報なので, どんなエラーでも
        「評価を読めませんでした」の灰にし, エラーは警告のログに残す. 元の
        値で答えた結果では, 比べる相手の名前の番号も元の値にする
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
    words = meta.get(CLASS_WORDS) or {}
    if cache is not None and key in cache:
        kept, name = cache[key]
        return worded_rivals(kept, words), name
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

    return worded_rivals(verdict, words), job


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


def read_decision(place: Path) -> Optional[dict[str, Any]]:
    """
    推論パッケージの inference.yaml から意思決定の決め方を返す関数

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        inference.yaml の decision. 次の場合は None: ファイルが無い,
        上限 (INFO_LIMIT) を超える, 読めない, decision が辞書でない
    """
    path = place.expanduser() / BUNDLE_FILE
    try:
        if not path.is_file() or path.stat().st_size > INFO_LIMIT:
            return None
        info = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    decision = info.get("decision") if isinstance(info, dict) else None
    if not isinstance(decision, dict):
        return None

    return dict(decision)


def bundle_decision(
    meta: dict[str, Any], store: Optional[Store]
) -> Optional[dict[str, Any]]:
    """
    結果を推論した推論パッケージの意思決定の決め方を返す関数

    推論パッケージの決め方は作った後に変わらず, 元の実験の推論パッケージ
    も同じ問題の設定から作るので, どこから読んでも同じ決め方になる

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所と元の
        実験だけで読む)

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        登録の場所, 推論したときの推論パッケージの場所, 元の実験の
        inference の順に, 最初に読めた決め方 (どこからも読めなければ None)
    """
    bundle_id = meta.get("bundle_id")
    entry = (
        store.find(bundle_id)
        if store is not None and isinstance(bundle_id, str) else None
    )
    bundle = meta.get("bundle")
    texts = [
        (entry or {}).get("path"),
        bundle.get("path") if isinstance(bundle, dict) else None,
    ]
    places = [Path(text) for text in texts if isinstance(text, str) and text]
    for place in places:
        found = read_decision(place)
        if found is not None:
            return found
    try:
        run = traced_run(meta, store)
    except (OSError, RuntimeError, ValueError):
        return None
    if run is None:
        return None

    return read_decision(run / BUNDLE_DIR)


def with_split_state(
    meta: dict[str, Any], store: Optional[Store]
) -> dict[str, Any]:
    """
    前の版が保存したテスト用の分割の結果に, データセットが今も学習のときの
    ままかを足す関数

    前の版は確かめずに保存した. 学習の後に書き出し直していれば, 同じ分割の
    推論をもう一度勧めないため. result.yaml には書き戻さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (推論パッケージを探す)

    Returns
    ----------
    meta: dict[str, Any]
        split_state を足した中身. 既に持つ結果, 分割の結果でないもの,
        推論パッケージの登録が無い結果は元のまま
    """
    split = meta.get("split")
    if store is None or not isinstance(split, dict) or "split_state" in meta:
        return meta
    entry = store.find(str(meta.get("bundle_id")))
    if entry is None:
        return meta
    state = split_state(
        Path(str(split.get("dataset"))), Path(str(entry["path"])) / "dataset"
    )

    return {**meta, "split_state": state}


def with_bundle_decision(
    meta: dict[str, Any], store: Optional[Store],
    cache: Optional[dict[str, Optional[dict[str, Any]]]] = None
) -> dict[str, Any]:
    """
    推論パッケージの決め方を持たない結果の中身に, 決め方を足す関数

    推論パッケージの決め方 (trained_decision) は, 推論したときにコピー
    する. コピーする前に推論した結果は, 決め直した損得が推論パッケージの
    決め方と違うかを, 推論パッケージを読んで見分ける. result.yaml には書き戻さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (bundle_decision)
    cache: Optional[dict[str, Optional[dict[str, Any]]]] = None
        推論パッケージの識別子と場所ごとの決め方 (一覧で同じ推論パッケージ
        を何度も読まないため)

    Returns
    ----------
    meta: dict[str, Any]
        trained_decision を足した中身. 既に持つ結果, 意思決定の無い結果,
        推論パッケージの決め方を読めない結果は元のまま. どんなエラーでも
        元のままにし, エラーは警告のログに残す
    """
    if isinstance(meta.get("trained_decision"), dict):
        return meta
    decided = meta.get("decision")
    if not isinstance(decided, dict) or not isinstance(
        decided.get("decision"), dict
    ):
        return meta
    bundle = meta.get("bundle")
    key = "\n".join((
        str(meta.get("bundle_id")),
        str(bundle.get("path") if isinstance(bundle, dict) else None),
    ))
    if cache is not None and key in cache:
        trained = cache[key]
    else:
        try:
            trained = bundle_decision(meta, store)
        except Exception as error:
            LOGGER.warning("推論パッケージの決め方を読めません", exc_info=error)
            trained = None
        if cache is not None:
            cache[key] = trained
    if trained is None:
        return meta

    return {**meta, "trained_decision": dict(trained)}
