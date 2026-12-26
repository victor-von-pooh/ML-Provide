"""
段に分けた問題の, 段ごとの学習が済んだかを決める仕組み

推論は全ての段をつなぐので, 学習が済んでいない段か, 学習の結果が古い段が
あるうちは推論へ案内しない. 判定の言い方と結論は, 学習・評価の段階の段
ごとの進捗 (ML-Dashboard の GET /progress/parts) にそろえる
"""

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

import yaml

LOGGER = logging.getLogger(__name__)

# ML-Found が実験ごとに書く, データセットとモデルの定義の sha256 を残した
# ファイル
SOURCE_FILE = "source.yaml"

# ML-Found が実験ごとに書く, 実験の状態 (status) を残したファイル
RUN_FILE = "run.json"

# 学習のプロジェクトの出力先 (実験は名前, 日付, 時刻の 3 階層の下)
OUTPUTS = "outputs"

# 実験の中の推論パッケージを見分けるファイル
BUNDLE_MARK = Path("inference") / "inference.yaml"

# 方策を学ぶ段の実験が書き出す方策パッケージの目印 (実験のディレクトリから)
POLICY_MARK = Path("policy") / "policy.json"

# データセットがディレクトリのとき, sha256 を求める中のファイル (ML-Found
# と同じ)
DATASET_FILE = "dataset.yaml"

# ファイルの sha256 を求めるときに読む大きさ
CHUNK = 1 << 20

# 場所ごとの (更新の時刻, 大きさ, sha256). 進捗は ML-Studio が何度も
# 読み直すので, 変わらない間は大きいデータセットを読み直さない
DIGESTS: dict[str, tuple[int, int, str]] = {}
DIGEST_LOCK = threading.Lock()


def file_digest(path: Path) -> Optional[str]:
    """
    普通のファイルの sha256 を, 変わらない間はキャッシュから返す関数

    Parameters
    ----------
    path: Path
        ファイルの場所

    Returns
    ----------
    sha256: Optional[str]
        16 進の sha256. 普通のファイルでないか読めなければ None
    """
    # 更新の時刻と大きさが同じ間は, キャッシュの値
    try:
        if not path.is_file():
            return None
        stat = path.stat()
        key = str(path.resolve())
        with DIGEST_LOCK:
            cached = DIGESTS.get(key)
        if cached is not None and cached[:2] == (
            stat.st_mtime_ns, stat.st_size
        ):
            return cached[2]
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK), b""):
                digest.update(chunk)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("sha256 を求めるファイルを読めません", exc_info=error)
        return None
    sha256 = digest.hexdigest()
    with DIGEST_LOCK:
        DIGESTS[key] = (stat.st_mtime_ns, stat.st_size, sha256)

    return sha256


def recorded_place(value: Any, project: Path) -> Optional[Path]:
    """
    実験の目印に残した場所を, 学習のプロジェクトからの場所に直す関数

    Parameters
    ----------
    value: Any
        目印の path (プロジェクトからの相対か絶対)
    project: Path
        学習のプロジェクトの場所

    Returns
    ----------
    place: Optional[Path]
        場所. 文字でないか空なら None
    """
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return None
    # 読めないユーザーの ~ も例外にしない (os.path.expanduser)
    place = Path(os.path.expanduser(value))
    if not place.is_absolute():
        place = project / place

    return place


def changed_mark(
    mark: Any, project: Path, folder: bool
) -> Optional[bool]:
    """
    実験の目印 1 つが, 今のファイルと違うかを返す関数

    Parameters
    ----------
    mark: Any
        source.yaml の dataset か model_spec (path, status, sha256)
    project: Path
        学習のプロジェクトの場所
    folder: bool
        データセットの目印なら True (ディレクトリのときは中の dataset.yaml
        で比べる)

    Returns
    ----------
    changed: Optional[bool]
        違えば True, 同じなら False, 比べられなければ None (目印が無い,
        今のファイルを読めない)
    """
    # 目印の無い実験の扱い (新しさが分からないので古いとしない)
    if not isinstance(mark, dict):
        return None
    stamp = mark.get("sha256")
    if not isinstance(stamp, str) or not stamp:
        return None
    if folder and mark.get("status") != "hashed":
        return None
    place = recorded_place(mark.get("path"), project)
    if place is None:
        return None
    if folder and place.is_dir():
        place = place / DATASET_FILE
    current = file_digest(place)
    changed = None if current is None else current != stamp

    return changed


def run_dirs(project: Path) -> list[Path]:
    """
    学習のプロジェクトの出力先の実験のディレクトリを, 新しい順に返す関数

    Parameters
    ----------
    project: Path
        学習のプロジェクトの場所

    Returns
    ----------
    runs: list[Path]
        出力先の下の 3 階層 (名前, 日付, 時刻) のディレクトリ. 並びは
        ML-Dashboard と同じく日付と時刻の名前の新しい順. 出力先の外を指す
        リンクと読めない場所は除く
    """
    root = project / OUTPUTS
    try:
        if not root.is_dir():
            return []
        base = root.resolve()
        found = list(root.glob("*/*/*"))
    except (OSError, RuntimeError) as error:
        LOGGER.warning("学習のプロジェクトの出力先を読めません",
                       exc_info=error)
        return []
    runs = [path for path in found if inside(path, base)]
    runs.sort(key=lambda path: (path.parent.name, path.name), reverse=True)

    return runs


def inside(path: Path, base: Path) -> bool:
    """
    出力先の下の実験のディレクトリかを返す関数

    Parameters
    ----------
    path: Path
        調べる場所
    base: Path
        出力先 (リンクを辿った場所)

    Returns
    ----------
    found: bool
        出力先の中のディレクトリなら True. 壊れたリンクと循環したリンクは
        その場所だけ False (ほかの実験は数える)
    """
    try:
        found = path.is_dir() and path.resolve().is_relative_to(base)
    except (OSError, RuntimeError):
        return False

    return found


def completed(run_dir: Path) -> bool:
    """
    実験が完了したか (run.json の status が completed か) を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    done: bool
        完了していれば True. 記録が無いか読めなければ False
    """
    try:
        record = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    done = isinstance(record, dict) and record.get("status") == "completed"

    return done


def part_training(
    project: Optional[str], needs: dict[str, Any]
) -> tuple[bool, bool]:
    """
    段の学習が済んだかと, 学習の結果が古いかを返す関数

    判定は ML-Dashboard の学習・評価の段階の進捗にそろえる. 完了した実験
    (run.json の status が completed) か, 推論パッケージか方策パッケージを持つ
    実験があれば
    学習が済んでいる. 完了した最も新しい実験の目印が今のファイルと違えば
    古い

    Parameters
    ----------
    project: Optional[str]
        段の学習のプロジェクトの場所 (記録が無ければ None)
    needs: dict[str, Any]
        段の要否 (ML-Quest の stage_needs)

    Returns
    ----------
    found: tuple[bool, bool]
        学習が済んだか, 学習の結果が古いか
    """
    if not project:
        return False, False
    place = Path(project)
    runs = run_dirs(place)
    latest = next((run for run in runs if completed(run)), None)
    if latest is not None:
        return True, outdated(latest, place, needs)
    # 途中で止めた学習も, 使えるパッケージを残していれば学習済みとする
    trained = any(
        (run / mark).is_file() for run in runs
        for mark in (BUNDLE_MARK, POLICY_MARK)
    )

    return trained, False


def outdated(
    run_dir: Path, project: Path, needs: dict[str, Any]
) -> bool:
    """
    段の最も新しい実験より後に, データセットかモデルの定義が変わったかを
    返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ (推論パッケージを持つ最も新しい実験)
    project: Path
        段の学習のプロジェクトの場所
    needs: dict[str, Any]
        段の要否 (ML-Quest の stage_needs. data と model の needed を見る)

    Returns
    ----------
    stale: bool
        要るもの (データセット, モデルの定義) のどれかが実験の目印と違えば
        True. 目印が無いか読めないものは比べない
    """
    # 読めない実験の記録の扱い (比べられないので古いとしない)
    try:
        source = yaml.safe_load(
            (run_dir / SOURCE_FILE).read_text(encoding="utf-8")
        )
    except (OSError, ValueError, yaml.YAMLError):
        return False
    if not isinstance(source, dict):
        return False
    checks = []
    if needs.get("data", {}).get("needed") is not False:
        checks.append(changed_mark(source.get("dataset"), project, True))
    if needs.get("model", {}).get("needed") is not False:
        checks.append(
            changed_mark(source.get("model_spec"), project, False)
        )
    stale = any(check is True for check in checks)

    return stale


def remaining_summary(
    untrained: list[str], stale: list[str], first: str,
    joined: bool = True
) -> str:
    """
    学習が済んでいない段と, 学習の結果が古い段を伝える文を作る関数

    文は ML-Dashboard の完了したジョブの画面の, 段が残るときの次に
    することにそろえる. ただし ML-Studio の外 (スマホ) でも読むので,
    上部のバーなど段を切り替える場所は書かない

    Parameters
    ----------
    untrained: list[str]
        学習がまだ済んでいない段の呼び方 (part_title. 段の順)
    stale: list[str]
        学習の結果が古くなった段の呼び方 (part_title. 段の順)
    first: str
        次に選ぶ段の呼び方 (残る段のうち段の順で最初)
    joined: bool = True
        段をつなぐ画面を使う問題か (使わない問題では, 段をつないで推論
        できるとは伝えない)

    Returns
    ----------
    summary: str
        句読点が「、」「。」の画面の文
    """
    sentences: list[str] = []
    if untrained:
        sentences.append(f"{'、'.join(untrained)}の学習がまだ済んで"
                         "いません。")
    if stale:
        sentences.append(f"{'、'.join(stale)}の学習の結果が古くなって"
                         "います。")
    action = "学習し直してください" if first in stale else "学習してください"
    # ML-Studio の外 (スマホ) でも読むので, 切り替える場所は書かない
    sentences.append(f"{first}に切り替えて、{action}。")
    if joined:
        sentences.append("全ての段の学習が済むと、段をつないで推論できます。")
    summary = "".join(sentences)

    return summary
