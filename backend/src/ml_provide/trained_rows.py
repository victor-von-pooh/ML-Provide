"""
今のやり方の値を後から入れた行も, 学習に使った行と見分ける

ML-Inference は, 学習に使った行を, 目的変数を除く全ての列の値のハッシュで
見分ける. 学習のときに空だった今のやり方の列を埋めた表を渡すと, 同じ行でも
ハッシュが変わり, 学習に使っていない行と数えてしまう. 元のデータから学習に
使った行を探し, 今のやり方の列を除いた残りの列と正解で見分け直す. 正解も
見るのは, 同じ客の次の月の行のように, 残りの列が同じでも正解が新しい行は,
学習に使っていないため
"""

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
import pandas as pd
from ml_eda import distinguishable, load_data, row_digests
from ml_inference.learned import (
    LEARNED_FILE,
    LEARNED_SPLITS,
    learned_rows,
    read_learned,
    read_learned_columns,
)
from ml_inference.truth import INPUT_MARK
from ml_quest.verdict_files import run_problem

from ml_provide.checks import learned_rows as marked_rows
from ml_provide.problem_files import linked_problem
from ml_provide.result_verdicts import traced_run
from ml_provide.rivals import current_answer
from ml_provide.splits import SPLIT_SAME, find_test_split
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 学習に使った行が混ざっていないと言い切れない理由. 元のデータから学習に
# 使った行を探せないとき, 残りの列では行を見分けられないとき (テスト用の分割
# なら学習に使っていない行だけだと確かめられるかで分ける), 学習の後に
# データセットを書き出し直したテスト用の分割のとき
DOUBT_SOURCE = "source"
DOUBT_ROWS = "rows"
DOUBT_NO_SPLIT = "no_split"
DOUBT_SPLIT = "split"

# 元のデータごとに求めた行をキャッシュする数の上限
CACHE_LIMIT = 16


@dataclass(frozen=True)
class TrainedRows:
    """
    学習に使った行の, 今のやり方の列を除いた残りの列と正解での見分け方

    Attributes
    ----------
    splits: dict[bytes, str]
        残りの列と正解の値のハッシュから, 分割の名前 (学習用が先)
    rest: frozenset[bytes]
        残りの列だけの値のハッシュ (渡した表の列を同じ値で読めているかを
        確かめる)
    truth: list[str]
        正解の列 (元のデータに無い, 先の期を当てる正解なら空. 元の列は残り
        の列に入っている)
    telling: bool
        残りの列と正解で行を見分けられるか (同じ値の行が多ければ偽)
    """

    splits: dict[bytes, str]
    rest: frozenset[bytes]
    truth: list[str]
    telling: bool


# 求めた行 (鍵は元のデータと記録のファイルのバージョンと, 除いた列)
CACHE: "OrderedDict[tuple[Any, ...], Optional[TrainedRows]]" = OrderedDict()


def compute_rows(
    bundle: ml_inference.Bundle, source: Path, column: str
) -> Optional[TrainedRows]:
    """
    元のデータから, 学習に使った行を探す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Path
        元のデータ
    column: str
        今のやり方の列

    Returns
    ----------
    found: Optional[TrainedRows]
        学習に使った行. 記録のハッシュが元のデータで全て見つからなければ
        (書き出した後に元のデータが変わったなど) None
    """
    place = bundle.dataset.path
    columns, known = read_learned_columns(place), read_learned(place)
    recorded = bundle.dataset.info.get("source") or {}
    raw = load_data(
        source, loader=recorded.get("loader"),
        **(recorded.get("options") or {})
    ).frame
    if not columns or not known or any(
        name not in raw.columns for name in columns
    ):
        return None
    if not set().union(*known.values()) <= set(row_digests(raw, columns)):
        return None

    # 全ての列で記録と合う行だけを, 残りの列と正解で見分ける
    names = pd.Series(learned_rows(known, raw, columns), index=raw.index)
    used = names != ""
    rest = [name for name in columns if name != column]
    target = str(bundle.dataset.info.get("target"))
    truth = [target] if target in raw.columns else []
    digests = row_digests(raw[used], [*rest, *truth])
    splits: dict[bytes, str] = {}
    for split in LEARNED_SPLITS:
        for digest, name in zip(digests, names[used], strict=True):
            if name == split:
                splits.setdefault(digest, split)
    found = TrainedRows(
        splits, frozenset(row_digests(raw[used], rest)), truth,
        bool(rest) and distinguishable(len(digests), len(splits))
    )

    return found


def trained_rows(
    bundle: ml_inference.Bundle, source: Path, column: str
) -> Optional[TrainedRows]:
    """
    compute_rows の値を, 同じ元のデータと記録ならキャッシュから返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Path
        元のデータ
    column: str
        今のやり方の列

    Returns
    ----------
    found: Optional[TrainedRows]
        compute_rows の値 (元のデータが無いか読めなければ None)
    """
    try:
        file = bundle.dataset.path / LEARNED_FILE
        stamps = [path.stat() for path in (source, file)]
        key = (str(source), str(file), column, *(
            (stamp.st_size, stamp.st_mtime_ns) for stamp in stamps
        ))
        if key not in CACHE:
            CACHE[key] = compute_rows(bundle, source, column)
        CACHE.move_to_end(key)
        while len(CACHE) > CACHE_LIMIT:
            CACHE.popitem(last=False)
        found = CACHE[key]
    except Exception as error:
        # 型だけをログに (中身はユーザーのデータの値を含みうる)
        LOGGER.info("学習に使った行を探せません: %s", type(error).__name__)
        return None

    return found


def source_files(
    problem: dict[str, Any], run: Optional[Path]
) -> list[Path]:
    """
    学習に使った行を探す元のデータの候補を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        つないだ問題の設定
    run: Optional[Path]
        元の実験 (たどれなければ None)

    Returns
    ----------
    files: list[Path]
        つないだ問題と, 実験にコピーした問題 (学習の後に, つないだ問題の
        元のデータを新しくしていても探せるように) の元のデータの場所
    """
    problems = [problem, run_problem(run) if run is not None else None]
    texts = [
        (item.get("data") or {}).get("source") for item in problems
        if isinstance(item, dict)
    ]
    files = [
        Path(text).expanduser() for text in dict.fromkeys(texts)
        if isinstance(text, str) and text
    ]

    return files


def mark_trained_rows(
    store: Store, bundle_id: str, bundle: ml_inference.Bundle,
    meta: dict[str, Any], frame: pd.DataFrame
) -> Optional[str]:
    """
    今のやり方の値を後から入れた行にも, 学習に使った行の目印を付ける関数

    正解は学習で見ているので, 今のやり方の列をモデルの入力に使っていて,
    モデルにとっては別の行になっていても, 学習に使った行とする. 残りの列が
    同じでも正解の違う行は, 学習に使っていない行のまま

    Parameters
    ----------
    store: Store
        登録の保存場所
    bundle_id: str
        推論パッケージの id
    bundle: ml_inference.Bundle
        推論パッケージ
    meta: dict[str, Any]
        結果の中身 (bundle の path で元の実験をたどる)
    frame: pd.DataFrame
        渡した表の予測の表 (learned の列に分割の名前を書き足す)

    Returns
    ----------
    doubt: Optional[str]
        学習に使った行が混ざっていないと言い切れない理由 (DOUBT_SOURCE,
        DOUBT_ROWS, DOUBT_NO_SPLIT のどれか. 言い切れるか, 今のやり方の列を
        見分けに使っていなければ None. learned の列が無い表は, もともと
        見分けられないので None)
    """
    entry = store.find(bundle_id)
    problem = linked_problem(entry) if entry is not None else None
    current = current_answer(problem) if problem is not None else None
    if entry is None or problem is None or current is None or (
        "learned" not in frame.columns
    ):
        return None
    column = current.get("column")
    columns = read_learned_columns(bundle.dataset.path) or []
    if current.get("type") != "column" or column not in columns:
        return None

    run = traced_run({**meta, "bundle_id": bundle_id}, store)
    found = next(filter(None, (
        trained_rows(bundle, source, str(column))
        for source in source_files(problem, run)
    )), None)
    if found is None:
        return DOUBT_SOURCE
    unsure = DOUBT_ROWS if (
        find_test_split(entry)["state"] == SPLIT_SAME
    ) else DOUBT_NO_SPLIT
    if not found.telling:
        return unsure

    # (予測の列と名前が重なった元の列は, 目印を付けた名前で残っている)
    places = {name: f"{name}{INPUT_MARK}" for name in columns
              if name != column}
    rest = [marked if marked in frame.columns else name
            for name, marked in places.items()]
    if any(name not in frame.columns for name in rest):
        return unsure
    # (正解の無い表は比べないので, 見分けなくてよい)
    if any(name not in frame.columns for name in found.truth):
        return None
    marked = marked_rows(frame)
    # 全ての列で学習に使った行と分かった行は, 残りの列でも必ず合う (正解は
    # 学習に使った行と違うことがある)
    known = pd.Series(
        [digest in found.rest for digest in row_digests(frame, rest)],
        index=frame.index
    )
    if (marked & ~known).any():
        return unsure
    names = pd.Series([
        found.splits.get(digest, "")
        for digest in row_digests(frame, [*rest, *found.truth])
    ], index=frame.index)
    added = ~marked & (names != "")
    frame.loc[added, "learned"] = names[added]

    return None
