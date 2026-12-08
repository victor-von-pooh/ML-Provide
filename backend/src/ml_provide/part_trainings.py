"""
段に分けた問題の, 段ごとの学習が済んだかを決める仕組み

推論は全ての段をつなぐので, 学習が済んでいない段か, 学習の結果が古い段が
あるうちは推論へ案内しない. 判定の言い方と結論は, 学習・評価の段階の段
ごとの進捗 (ML-Dashboard の GET /progress/parts) にそろえる. 設計は
docs/DESIGN.md の「15. 段に分けた問題の推論」
"""

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Optional

import yaml

LOGGER = logging.getLogger(__name__)

# 実験の起動のしかた (データセットとモデルの定義の目印) を ML-Found が書く
# ファイル
SOURCE_FILE = "source.yaml"

# ディレクトリのデータセットで, 目印を求めるファイル (ML-Found と同じ)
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
        LOGGER.warning("目印を求めるファイルを読めません", exc_info=error)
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
    place = Path(value).expanduser()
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
        ディレクトリなら中の dataset.yaml で比べるか (データセットの目印)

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


def quote_parts(names: list[str]) -> str:
    """
    段の名前の並びを「A」、「B」の形にする関数

    Parameters
    ----------
    names: list[str]
        段の名前 (段の順)

    Returns
    ----------
    text: str
        かぎ括弧で囲み「、」でつないだ文字
    """
    text = "、".join(f"「{name}」" for name in names)

    return text


def remaining_summary(
    untrained: list[str], stale: list[str], first: str
) -> str:
    """
    学習が済んでいない段と, 学習の結果が古い段を伝える文を作る関数

    文は ML-Dashboard の完了したジョブの画面の, 段が残るときの次に
    することにそろえる

    Parameters
    ----------
    untrained: list[str]
        学習がまだ済んでいない段 (段の順)
    stale: list[str]
        学習の結果が古くなった段 (段の順)
    first: str
        次に選ぶ段 (残る段のうち段の順で最初)

    Returns
    ----------
    summary: str
        画面の句読点 (「、」「。」) の文
    """
    sentences: list[str] = []
    if untrained:
        sentences.append(f"{quote_parts(untrained)}の段の学習がまだ済んで"
                         "いません。")
    if stale:
        sentences.append(f"{quote_parts(stale)}の段の学習の結果が古くなって"
                         "います。")
    action = "学習し直してください" if first in stale else "学習してください"
    sentences.append(
        f"まず上部のバーにある「段」の欄で「{first}」を選び、{action}。"
    )
    sentences.append("全ての段の学習が済むと、段をつないで推論できます。")
    summary = "".join(sentences)

    return summary
