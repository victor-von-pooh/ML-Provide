"""
元のデータセットのテスト用の分割の結果に, 前処理で落ちた ID の列を戻す

分割のファイルは前処理の後の列で, 前処理で落とした ID の列 (会員の ID
など) が無い. 問題の設定の元のデータと, 学習のデータセットのレシピから
分割の行を元のデータの行の位置に戻し, その位置の ID を結果の表に並べる
"""

from pathlib import Path
from typing import Any

import ml_quest
import pandas as pd
import yaml
from ml_eda import load_data, load_recipe
from ml_eda.pipeline import ROW_COLUMN, SPLIT_COLUMN, apply_recipe

from ml_provide.problem_files import problem_file, read_problem

# 分割の名前 (推論に選べるテスト用の分割)
SPLIT = "test"

# 戻せなかった結果が残す, 画面に出す短い理由の接頭辞
PREFIX = "ID の列を戻せません"


def id_candidates(
    problem: dict[str, Any], raw: pd.DataFrame
) -> list[str]:
    """
    問題の設定の使ってはいけない列から, ID の列を選ぶ関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    raw: pd.DataFrame
        元のデータ

    Returns
    ----------
    names: list[str]
        元のデータにあり, 全ての行で値が揃って重ならない列 (1 件の単位
        を見分ける ID の性質を持つ列. 連絡したかのような列は除く)
    """
    # 使ってはいけない列は ID と個人の情報など (問題の設定の答え)
    forbidden = ml_quest.get_value(problem, "information.forbidden") or []
    names: list[str] = []
    for name in forbidden:
        if not isinstance(name, str) or name not in raw.columns:
            continue
        column = raw[name]
        if column.notna().all() and column.is_unique:
            names.append(name)

    return names


def read_ids(
    entry: dict[str, Any], dataset: Path, rows: int
) -> pd.DataFrame:
    """
    テスト用の分割の行ごとの ID の列を, 元のデータから読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        一式の登録
    dataset: Path
        学習のデータセットのディレクトリ
    rows: int
        推論した分割の行の数

    Returns
    ----------
    ids: pd.DataFrame
        分割の行の並びの ID の列

    Raises
    ----------
    ValueError
        戻せない場合 (理由付き)
    """
    # 問題の設定の元のデータ
    text = entry.get("problem")
    if not isinstance(text, str):
        raise ValueError("問題の設定をつないでいません")
    try:
        problem = read_problem(problem_file(text))
        source = Path(str(problem["data"]["source"])).expanduser()
        options = problem["data"].get("options") or {}
        loader = problem["data"].get("loader")
    except Exception as error:
        raise ValueError("問題の設定の元のデータを読めません") from error
    if not source.is_file():
        raise ValueError("問題の設定の元のデータがありません")

    # 学習のときの元のデータと同じ大きさのファイルだけ
    info = yaml.safe_load((dataset / "dataset.yaml").read_text("utf-8"))
    size = (info.get("source") or {}).get("size")
    if isinstance(size, int) and size != source.stat().st_size:
        raise ValueError("元のデータが学習のときから変わっています")
    try:
        raw = load_data(source, loader=loader, **options)
        recipe = load_recipe(dataset / str(info.get("recipe", "recipe.yaml")))
        result, _ = apply_recipe(raw, recipe)
    except Exception as error:
        raise ValueError(
            f"元のデータにレシピをかけられません ({error})"
        ) from error
    names = id_candidates(problem, raw.frame)
    if not names:
        raise ValueError("問題の設定に ID の列がありません")

    # 分割の行の並びのまま元のデータの行の位置へ
    positions = result.loc[result[SPLIT_COLUMN] == SPLIT, ROW_COLUMN]
    if len(positions) != rows:
        raise ValueError("元のデータから分けた行の数が合いません")
    rest: pd.DataFrame = raw.frame.iloc[positions.tolist()][names]
    ids: pd.DataFrame = rest.reset_index(drop=True)

    return ids


def restore_ids(
    entry: dict[str, Any], dataset: str, frame: pd.DataFrame
) -> dict[str, Any]:
    """
    推論の結果の表の先頭に, ID の列を戻す関数

    Parameters
    ----------
    entry: dict[str, Any]
        一式の登録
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
    except ValueError as error:
        failed: dict[str, Any] = {
            "columns": [], "note": f"{PREFIX} ({error})"
        }
        return failed

    # 同じ名前の列は元の列を残し, ID の列は名前を変える
    names = []
    for position, name in enumerate(ids.columns):
        label = name if name not in frame.columns else f"{name} (ID)"
        frame.insert(position, label, ids[name].to_numpy())
        names.append(label)
    restored: dict[str, Any] = {"columns": names, "note": None}

    return restored
