"""
元のデータセットのテスト用の分割の結果に, 前処理で落ちた ID の列を戻す

分割のファイルは前処理の後の列で, 前処理で落とした ID の列 (会員の ID
など) が無い. 問題の設定の元のデータと, 学習のデータセットのレシピから
分割の行を元のデータの行の位置に戻し, その位置の ID を結果の表に並べる
"""

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import ml_quest
import pandas as pd
import yaml
from ml_eda import load_data, load_recipe
from ml_eda.pipeline import ROW_COLUMN, SPLIT_COLUMN, apply_recipe

from ml_provide.problem_files import bundle_problem, problem_file, read_problem
from ml_provide.sentences import inner

LOGGER = logging.getLogger(__name__)

# 分割の名前 (推論に選べるテスト用の分割)
SPLIT = "test"

# 戻せなかった結果が残す, 画面に出す短い理由の接頭辞
PREFIX = "ID の列を戻せません"

# 求めた ID の表をキャッシュする数の上限 (推論のたびに元のデータを読み直さない)
CACHE_LIMIT = 8

# 元のデータの更新時刻を同じと見なす差 (秒)
MODIFIED_TOLERANCE = 1e-3

# 求めた ID の表 (鍵は場所と, 元のデータと問題の設定とデータセットのバージョン)
CACHE: "OrderedDict[tuple[Any, ...], pd.DataFrame]" = OrderedDict()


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


def read_ids(
    entry: dict[str, Any], dataset: Path, rows: int
) -> pd.DataFrame:
    """
    テスト用の分割の行ごとの ID の列を, 元のデータから読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    dataset: Path
        学習のデータセットのディレクトリ
    rows: int
        推論した分割の行の数

    Returns
    ----------
    ids: pd.DataFrame
        分割の行の並びの ID の列 (同じ元のデータと問題の設定とデータ
        セットならキャッシュした表)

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
        raise ValueError("問題の設定の元のデータがありません。")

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
        )
    except Exception as error:
        raise ValueError("学習のデータセットの説明を読めません。") from error
    if key in CACHE:
        CACHE.move_to_end(key)
        ids = CACHE[key]
    else:
        if not same_source(source, recorded):
            raise ValueError("元のデータが学習のときから変わっています。")
        ids = compute_ids(problem, source, recorded, recipe_file)
        CACHE[key] = ids
        while len(CACHE) > CACHE_LIMIT:
            CACHE.popitem(last=False)
    if len(ids) != rows:
        raise ValueError("元のデータから分けた行の数が合いません。")

    return ids


def compute_ids(
    problem: dict[str, Any], source: Path, recorded: dict[str, Any],
    recipe_file: Path
) -> pd.DataFrame:
    """
    元のデータを読み, 分割の行の並びの ID の表を求める関数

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

    Returns
    ----------
    ids: pd.DataFrame
        分割の行の並びの ID の列

    Raises
    ----------
    ValueError
        戻せない場合 (理由付き)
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
    names = id_candidates(problem, raw.frame)
    if not names:
        raise ValueError("問題の設定に ID の列がありません。")
    if len(names) > 1:
        raise ValueError(
            f"ID の列の候補が複数あります ({'、'.join(names)})。"
        )

    # 分割の行の並びのまま元のデータの行の位置へ
    positions = result.loc[result[SPLIT_COLUMN] == SPLIT, ROW_COLUMN]
    rest: pd.DataFrame = raw.frame.iloc[positions.tolist()][names]
    ids: pd.DataFrame = rest.reset_index(drop=True)

    return ids


def restore_ids(
    entry: dict[str, Any], dataset: str, frame: pd.DataFrame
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

    Returns
    ----------
    restored: dict[str, Any]
        columns (足した列の名前), note (戻せなかった理由. 戻せれば None)
    """
    try:
        ids = read_ids(entry, Path(dataset), len(frame))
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
