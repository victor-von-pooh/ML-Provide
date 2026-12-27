"""
元のデータセットのテスト用の分割の結果に, 前処理で落ちた ID の列と,
今のやり方の値を戻す

分割のファイルは前処理の後の列で, 前処理で落とした ID の列 (会員の ID
など) も, 今のやり方の値の列も無い. 問題の設定の元のデータと, 学習の
データセットのレシピから分割の行を元のデータの行の位置に戻し, その位置の
値を結果の表に並べる
"""

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import yaml
from ml_eda import load_data, load_recipe
from ml_eda.pipeline import ROW_COLUMN, SPLIT_COLUMN, apply_recipe
from ml_eda.tidy import SHAPE_STEPS
from ml_inference.target_unit import target_steps

from ml_provide.checks import FEW_ROWS
from ml_provide.class_words import label_text
from ml_provide.problem_files import bundle_problem, problem_file, read_problem
from ml_provide.rivals import (
    ABSENT_CHANGED,
    ABSENT_MISSING,
    ABSENT_SOURCE,
    ABSENT_TRUTH,
    CURRENT_COLUMN,
    current_values,
    usable_rule,
)
from ml_provide.sentences import inner
from ml_provide.splits import SPLIT_SAME, find_test_split

LOGGER = logging.getLogger(__name__)

# 分割の名前 (推論に選べるテスト用の分割)
SPLIT = "test"

# 戻せなかった結果が残す, 画面に出す短い理由の接頭辞
PREFIX = "ID の列を戻せません"

# 求めた値をキャッシュする数の上限 (推論のたびに元のデータを読み直さない)
CACHE_LIMIT = 8

# 元のデータの更新時刻を同じと見なす差 (秒)
MODIFIED_TOLERANCE = 1e-3

# 分割の目的の列と元のデータの目的の列を同じと見なす差 (最も大きい値に
# 対する割合. 標準化などを元に戻した値の丸めのため)
TRUTH_TOLERANCE = 1e-5


class SourceError(ValueError):
    """
    元のデータが, 学習に使ったときのファイルではない場合の例外

    Attributes
    ----------
    absent: str
        今のやり方と比べられない理由 (rivals.ABSENT_CHANGED か
        ABSENT_MISSING)
    """

    def __init__(self, message: str, absent: str) -> None:
        """
        理由を持つ例外を作る関数

        Parameters
        ----------
        message: str
            値を戻せない理由の文
        absent: str
            今のやり方と比べられない理由

        Returns
        ----------
        None
        """
        super().__init__(message)
        self.absent = absent


@dataclass(frozen=True)
class SourceRows:
    """
    分割の行の並びにした, 元のデータの値

    Attributes
    ----------
    rows: int
        分割の行の数
    ids: Optional[pd.DataFrame]
        ID の列 (戻せなければ None)
    reason: Optional[str]
        ID の列を戻せない理由
    current: Optional[pd.Series]
        今のやり方の値 (決まりが無いか, 作れなければ None)
    truth: Optional[pd.Series]
        目的の列の値 (今のやり方の値を作ったときだけ. 行が合っているかを
        確かめる)
    """

    rows: int
    ids: Optional[pd.DataFrame]
    reason: Optional[str]
    current: Optional[pd.Series]
    truth: Optional[pd.Series]


# 求めた値 (鍵は場所と, 元のデータと問題の設定とデータセットのバージョンと,
# 今のやり方の決まり)
CACHE: "OrderedDict[tuple[Any, ...], SourceRows]" = OrderedDict()


def id_candidates(
    problem: dict[str, Any], raw: pd.DataFrame
) -> list[str]:
    """
    問題の設定の使ってはいけない列から, ID の列の候補を選ぶ関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    raw: pd.DataFrame
        元のデータ

    Returns
    ----------
    names: list[str]
        元のデータにある文字か整数の列で, 全ての行で値が揃って重ならない
        列 (連絡したかのような重なる列と, 所得のような小数の列は除く)
    """
    # 使ってはいけない列は ID と個人の情報など (問題の設定の答え)
    forbidden = ml_quest.get_value(problem, "information.forbidden") or []
    names: list[str] = []
    for name in forbidden:
        if not isinstance(name, str) or name not in raw.columns:
            continue
        column = raw[name]
        kind = (
            pd.api.types.is_integer_dtype(column)
            or pd.api.types.is_string_dtype(column)
            or pd.api.types.is_object_dtype(column)
        )
        if kind and column.notna().all() and column.is_unique:
            names.append(name)

    return names


def same_source(source: Path, recorded: dict[str, Any]) -> bool:
    """
    元のデータが学習のときと同じファイルかを返す関数

    Parameters
    ----------
    source: Path
        問題の設定の元のデータ
    recorded: dict[str, Any]
        データセットの説明が記録した読み込み元 (size, modified)

    Returns
    ----------
    same: bool
        記録した大きさと更新時刻が合うか (記録の無い項目は比べない)
    """
    stat = source.stat()
    size, modified = recorded.get("size"), recorded.get("modified")
    same = True
    if isinstance(size, int) and size != stat.st_size:
        same = False
    if isinstance(modified, (int, float)) and (
        abs(float(modified) - stat.st_mtime) > MODIFIED_TOLERANCE
    ):
        same = False

    return same


def read_rows(
    entry: dict[str, Any], dataset: Path, rows: int,
    rule: Optional[dict[str, Any]], target: Optional[str]
) -> SourceRows:
    """
    テスト用の分割の行ごとの ID と今のやり方の値を, 元のデータから読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    dataset: Path
        学習のデータセットのディレクトリ
    rows: int
        推論した分割の行の数
    rule: Optional[dict[str, Any]]
        今のやり方の決まり (rivals.linked_rule. 無ければ ID だけを読む)
    target: Optional[str]
        比べる正解の列

    Returns
    ----------
    found: SourceRows
        分割の行の並びの値 (同じ元のデータと問題の設定とデータセットなら
        キャッシュした値)

    Raises
    ----------
    ValueError
        戻せない場合 (理由付き)
    """
    # 問題の設定の元のデータ
    text = entry.get("problem")
    if not isinstance(text, str):
        raise ValueError("問題の設定をつないでいません。")
    try:
        place = problem_file(text)
        problem = bundle_problem(read_problem(place), entry)
        source = Path(str(problem["data"]["source"])).expanduser()
    except Exception as error:
        raise ValueError("問題の設定の元のデータを読めません。") from error
    if not source.is_file():
        raise SourceError(
            "問題の設定の元のデータがありません。", ABSENT_MISSING
        )

    # 学習のときの読み方 (データセットの説明の読み込み元) で読む
    try:
        info = yaml.safe_load(
            (dataset / "dataset.yaml").read_text(encoding="utf-8")
        )
        recorded = info["source"]
        recipe_file = dataset / str(info.get("recipe", "recipe.yaml"))
        key = (
            str(dataset), str(source), str(place), problem.get("updated_at"),
            place.stat().st_mtime, source.stat().st_size,
            source.stat().st_mtime, recipe_file.stat().st_mtime,
            (dataset / "dataset.yaml").stat().st_mtime,
            None if rule is None else (repr(rule), target),
        )
    except Exception as error:
        raise ValueError("学習のデータセットの説明を読めません。") from error
    if key in CACHE:
        CACHE.move_to_end(key)
        found = CACHE[key]
    else:
        if not same_source(source, recorded):
            raise SourceError(
                "元のデータが学習のときから変わっています。", ABSENT_CHANGED
            )
        found = compute_rows(
            problem, source, recorded, recipe_file, rule, target
        )
        CACHE[key] = found
        while len(CACHE) > CACHE_LIMIT:
            CACHE.popitem(last=False)
    if found.rows != rows:
        raise ValueError("元のデータから分けた行の数が合いません。")

    return found


def compute_rows(
    problem: dict[str, Any], source: Path, recorded: dict[str, Any],
    recipe_file: Path, rule: Optional[dict[str, Any]], target: Optional[str]
) -> SourceRows:
    """
    元のデータを読み, 分割の行の並びの ID と今のやり方の値を求める関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    source: Path
        元のデータ
    recorded: dict[str, Any]
        データセットの説明が記録した読み込み元 (loader, options, columns)
    recipe_file: Path
        データセットのレシピ
    rule: Optional[dict[str, Any]]
        今のやり方の決まり (無ければ ID だけを求める)
    target: Optional[str]
        比べる正解の列

    Returns
    ----------
    found: SourceRows
        分割の行の並びの値. ID の列が決まらない問題では, ID の代わりに
        理由を持つ (今のやり方の値は ID が無くても求める)

    Raises
    ----------
    ValueError
        分割の行を元のデータの行に戻せない場合 (理由付き)
    """
    try:
        options = recorded.get("options") or {}
        raw = load_data(source, loader=recorded.get("loader"), **options)
        recipe = load_recipe(recipe_file)
        result, _ = apply_recipe(raw, recipe)
    except Exception as error:
        raise ValueError(
            f"元のデータにレシピをかけられません ({inner(error)})。"
        ) from error
    columns = recorded.get("columns")
    if isinstance(columns, list) and columns != [
        str(name) for name in raw.frame.columns
    ]:
        raise ValueError("元のデータの列が学習のときから変わっています。")
    # 分割の行の並びのまま元のデータの行の位置へ
    positions = result.loc[
        result[SPLIT_COLUMN] == SPLIT, ROW_COLUMN
    ].tolist()
    names = id_candidates(problem, raw.frame)
    ids: Optional[pd.DataFrame] = None
    reason: Optional[str] = None
    if not names:
        reason = "問題の設定に ID の列がありません。"
    elif len(names) > 1:
        reason = f"ID の列の候補が複数あります ({'、'.join(names)})。"
    else:
        ids = raw.frame.iloc[positions][names].reset_index(drop=True)

    # 今のやり方の値は, 前の期の行も要るので元の表の全ての行で作ってから
    # 分割の行だけにする. 行をまとめるか足す前処理があると, 元の表の行の
    # 位置が分割の行と合わない
    current: Optional[pd.Series] = None
    truth: Optional[pd.Series] = None
    shaped = any(
        step.get("op") in SHAPE_STEPS for step in recipe.get("steps") or []
    )
    if rule is not None and target in raw.frame.columns and not shaped:
        values = current_values(raw.frame, rule, str(target))
        if values is not None:
            current = values.iloc[positions].reset_index(drop=True)
            truth = raw.frame[target].iloc[positions].reset_index(drop=True)
    found = SourceRows(
        rows=len(positions), ids=ids, reason=reason, current=current,
        truth=truth
    )

    return found


def same_truth(
    ours: pd.Series, theirs: pd.Series, classes: bool
) -> bool:
    """
    分割の目的の列と, 元のデータから求めた目的の列が同じ行のものかを返す
    関数

    データセットを分け直したときの行の選び方が学習のときと違うと, 行の数が
    同じでも別の行の値を並べてしまうため

    Parameters
    ----------
    ours: pd.Series
        結果の表の目的の列 (元の単位か, クラスの名前)
    theirs: pd.Series
        元のデータの目的の列 (分割の行の並び)
    classes: bool
        分類の目的の列か

    Returns
    ----------
    same: bool
        数なら, 差が丸めの範囲か (外れ値を丸めて学習した分割は, 学習・評価
        でも今のやり方と比べないので False のまま). 分類なら, 値どうしが
        1 対 1 に決まるか (元のデータの番号を言葉で答える結果があるので,
        文字では比べない)
    """
    if classes:
        pairs = set(zip(ours.map(label_text), theirs.map(label_text),
                        strict=True))
        same = len(pairs) == len({pair[0] for pair in pairs}) == len(
            {pair[1] for pair in pairs}
        )
        return same
    mine = pd.to_numeric(ours, errors="coerce").to_numpy(dtype=float)
    source = pd.to_numeric(theirs, errors="coerce").to_numpy(dtype=float)
    margin = TRUTH_TOLERANCE * float(np.abs(source).max(initial=0.0))
    same = bool((np.abs(mine - source) <= margin).all())

    return same


def readable_rule(
    recipe: dict[str, Any], rule: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    元のデータを読めないときに, 分割の列だけで今のやり方の値を読める決まりを
    返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        データセットのレシピ
    rule: dict[str, Any]
        今のやり方の決まり

    Returns
    ----------
    readable: Optional[dict[str, Any]]
        過去の値の決まり (元の単位に戻した目的の列で数える) か, 前処理で値を
        変えていない列の決まりなら, そのまま. 前処理で値を変えた列は, 元の
        値と違う単位で比べてしまうので None
    """
    if rule.get("type") == "column" and target_steps(
        recipe, str(rule.get("column"))
    ):
        return None

    return rule


def restore_current(
    entry: dict[str, Any], recipe: dict[str, Any], dataset: str,
    frame: pd.DataFrame, rule: Optional[dict[str, Any]], target: str
) -> dict[str, Any]:
    """
    推論の結果の表に今のやり方の値の列を足し, その列を読む決まりを返す関数

    テスト用の分割には前処理で落とした今のやり方の列が無いので, 元のデータ
    から作る. どの失敗でも推論は成功させる

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    recipe: dict[str, Any]
        データセットのレシピ
    dataset: str
        見つけた学習のデータセットの場所
    frame: pd.DataFrame
        推論の結果の表 (作れれば列を足す)
    rule: Optional[dict[str, Any]]
        つないだ問題の今のやり方の決まり (rivals.linked_rule)
    target: str
        比べる正解の列

    Returns
    ----------
    split: dict[str, Any]
        rule (結果の表から今のやり方の値を読む決まり. 足せなければ
        readable_rule) と reason (足せない理由. rivals の ABSENT_SOURCE,
        ABSENT_CHANGED, ABSENT_MISSING, ABSENT_TRUTH のどれか)
    """
    if rule is None:
        return {"rule": None, "reason": None}
    fallback = {
        "rule": readable_rule(recipe, rule), "reason": ABSENT_SOURCE,
    }
    if CURRENT_COLUMN in frame.columns or target not in frame.columns:
        return fallback
    try:
        found = read_rows(entry, Path(dataset), len(frame), rule, target)
        if found.current is None or found.truth is None:
            return fallback
        if not same_truth(frame[target], found.truth, "positive" in rule):
            return {"rule": None, "reason": ABSENT_TRUTH}
        frame[CURRENT_COLUMN] = found.current.to_numpy()
    except SourceError as error:
        LOGGER.info("今のやり方の値を戻せません: %s", error)
        return {**fallback, "reason": error.absent}
    except ValueError as error:
        LOGGER.info("今のやり方の値を戻せません: %s", error)
        return fallback
    except Exception as error:
        # 型だけをログに (中身はユーザーのデータの値を含みうる)
        LOGGER.warning(
            "今のやり方の値を戻せません: %s", type(error).__name__
        )
        return fallback
    # (分類は, 行動したかの列でなく, 選んだクラスを足している)
    split = {"rule": {
        "type": "column", "column": CURRENT_COLUMN,
        **({"answers": True} if "positive" in rule else {}),
    }, "reason": None}

    return split


def split_compares(
    entry: dict[str, Any], bundle: ml_inference.Bundle,
    rule: Optional[dict[str, Any]], target: str
) -> bool:
    """
    テスト用の分割で推論し直せば, 今のやり方と比べられるかを返す関数

    渡した表の結果で, 次にすることに分割での推論を勧めてよいかを決める

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    rule: Optional[dict[str, Any]]
        つないだ問題の今のやり方の決まり (rivals.linked_rule)
    target: str
        比べる正解の列

    Returns
    ----------
    compares: bool
        分割を選べて, データセットが学習のときのままで, 行が FEW_ROWS 以上
        あり, 分割の行の今のやり方の値を, 元のデータか分割に残った列から
        作れれば True
    """
    found = find_test_split(entry)
    if rule is None or found["split"] is None or (
        found["state"] != SPLIT_SAME or int(found["rows"]) < FEW_ROWS
    ):
        return False
    # 推論の結果と同じように, 目的の列が元の単位の表で値を作れるかを確かめる
    try:
        frame = ml_inference.read_source(bundle, {
            "dataset": found["dataset"], "split": found["split"]
        }).frame
    except Exception as error:
        # 型だけをログに (中身はユーザーのデータの値を含みうる)
        LOGGER.info("分割を読めません: %s", type(error).__name__)
        return False
    split = restore_current(
        entry, bundle.dataset.recipe, str(found["dataset"]), frame, rule,
        target
    )
    usable, _ = usable_rule(rule, frame, target, split)
    compares = usable is not None

    return compares


def restore_ids(
    entry: dict[str, Any], dataset: str, frame: pd.DataFrame,
    rule: Optional[dict[str, Any]] = None, target: Optional[str] = None
) -> dict[str, Any]:
    """
    推論の結果の表の先頭に, ID の列を戻す関数

    どの失敗でも推論は成功させ, 理由を返す

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    dataset: str
        見つけた学習のデータセットの場所
    frame: pd.DataFrame
        推論の結果の表 (戻せれば先頭に列を足す)
    rule: Optional[dict[str, Any]] = None
        今のやり方の決まり (restore_current と同じものを渡すと, 元のデータを
        1 回だけ読む)
    target: Optional[str] = None
        比べる正解の列

    Returns
    ----------
    restored: dict[str, Any]
        columns (足した列の名前), note (戻せなかった理由. 戻せれば None)
    """
    try:
        found = read_rows(entry, Path(dataset), len(frame), rule, target)
        if found.ids is None:
            raise ValueError(str(found.reason))
        ids = found.ids
        names = list(ids.columns)
        if any(name in frame.columns for name in names):
            raise ValueError(f"表に同じ名前の列があります ({'、'.join(names)})。")
        for position, name in enumerate(names):
            frame.insert(position, name, ids[name].to_numpy())
        restored: dict[str, Any] = {"columns": names, "note": None}
    except ValueError as error:
        restored = {"columns": [], "note": f"{PREFIX} ({inner(error)})。"}
    except Exception as error:
        # 型だけをログに (中身はユーザーのデータの値を含みうる)
        LOGGER.warning("ID の列を戻せません: %s", type(error).__name__)
        restored = {
            "columns": [], "note": f"{PREFIX} (想定していないエラーです)。"
        }

    return restored
