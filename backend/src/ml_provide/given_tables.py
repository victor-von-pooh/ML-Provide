"""
写真や音声や点群で学習しても, 式が表の列だけを使う推論パッケージ (種類の名前から絵を
作るモデルなど) に, どの列に何を書いた表を渡せばよいかを伝える仕組み

学習のデータはフォルダなので, 伝えなければ, 作りたい物を先に渡すように見える. 列に書く
ものは, 前処理の手順の記録と, 学習したデータの列の記録から決める
"""
import importlib.util
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ml_provide.cache import read_bundle
from ml_provide.image_ranges import unchanged_dataset
from ml_provide.splits import find_run

# 表の入力データの種類
TABLE_KINDS = ("table", "timeseries")

# 表の代わりに, 値の配列 (.npz と .npy) も読める部品. 無い前の版では表だけを読める
VALUE_READER = "ml_inference.value_files"

# 列に書くもの. 種類の名前, 数, 文, 日時と, 記録から決められない値
NAME, NUMBER, TEXT, DATE, VALUE = "name", "number", "text", "date", "value"

# 列に書くものを決める手順
NAME_STEPS = ("label_encode", "one_hot")
STEP_KINDS = {"datetime_parts": DATE}
CAST_KINDS = {"int": NUMBER, "float": NUMBER, "datetime": DATE}
TYPE_KINDS = {"integer": NUMBER, "float": NUMBER, "datetime": DATE}

# 列の値の大きさを変えない手順 (書き出した表の値が, 渡す表の値と同じ)
SAME_STEPS = ("cast", "filter_rows", "drop_missing", "drop_duplicates",
              "impute")

# 前の行や後の行の値を使うか, 行をまとめる手順 (続けて記録した行が要るので, 例の行は
# 作らない)
ROWS_STEPS = ("neighbor_rows", "lag", "fill_dates", "aggregate_rows")

# 画面に出す種類の名前の数と, 例の行の数
SHOWN_NAMES = 5
EXAMPLE_ROWS = 3

# 範囲だけが分かる数の列の, 例に出す所 (0 が最小, 1 が最大) と桁
PLACES = (0.25, 0.5, 0.75)
DIGITS = 3


def given_table(
    entry: dict[str, Any], description: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    表だけを渡せばよい推論パッケージの, 渡す表の説明を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    description: Optional[dict[str, Any]]
        推論パッケージの説明 (読めなければ None)

    Returns
    ----------
    table: Optional[dict[str, Any]]
        unneeded (渡さなくてよいファイルの種類), columns (列ごとの name, kind,
        種類の名前の始めの SHOWN_NAMES 個 names と, 名前の数 count), rows (例の行.
        作れなければ空), arrays (表の代わりに値の配列も渡せるか). ファイルで学習し
        て表の列だけを使う式でなければ None
    """
    if not description or not description.get("formula") or (
        description.get("kind") not in TABLE_KINDS
    ):
        return None
    dataset = read_bundle(str(entry["path"])).dataset
    materials = dataset.info.get("materials") or []
    if not materials or materials[0]["kind"] in TABLE_KINDS:
        return None
    steps = dataset.recipe.get("steps") or []
    written = (dataset.info.get("written") or {}).get("columns") or {}
    texts = {item.get("column") for item in materials
             if item["kind"] == TEXT}
    columns, cells = [], []
    for name in description.get("features") or []:
        record = written.get(name) or {}
        kind = TEXT if name in texts else column_kind(name, steps, record)
        names = learned_names(name, steps, record) if kind == NAME else []
        columns.append({"name": name, "kind": kind,
                        "names": names[:SHOWN_NAMES], "count": len(names)})
        cells.append(names if kind == NAME else (
            example_numbers(record) or example_numbers(
                trained_range(entry, name, steps)
            ) if kind == NUMBER else []
        ))
    if not columns:
        return None
    near = any(step["op"] in ROWS_STEPS for step in steps)
    count = 0 if near or not all(cells) else min(
        EXAMPLE_ROWS, max(len(values) for values in cells)
    )

    # 画像などで学習したときは, 値の配列を手元に持っていないので伝えない
    arrays = materials[0]["kind"] == "array" and (
        importlib.util.find_spec(VALUE_READER) is not None
    )
    table = {
        "unneeded": materials[0]["kind"], "columns": columns,
        "rows": [[values[row % len(values)] for values in cells]
                 for row in range(count)],
        "arrays": arrays,
    }

    return table


def step_columns(step: dict[str, Any]) -> list[str]:
    """
    前処理の手順が直す列の名前を返す関数

    Parameters
    ----------
    step: dict[str, Any]
        レシピの手順

    Returns
    ----------
    names: list[str]
        列の名前 (学習のときに決めた並び. 無ければ手順に書いた並び)
    """
    columns = (step.get("state") or {}).get("columns") or step.get("columns")
    names = [str(name) for name in columns] if isinstance(
        columns, list
    ) else []

    return names


def column_kind(
    name: str, steps: list[dict[str, Any]], record: dict[str, Any]
) -> str:
    """
    表の列に書くものを決める関数

    Parameters
    ----------
    name: str
        列の名前
    steps: list[dict[str, Any]]
        レシピの手順
    record: dict[str, Any]
        学習したデータの列の記録 (無ければ空)

    Returns
    ----------
    kind: str
        NAME, NUMBER, DATE, VALUE のどれか. 種類を番号に直す手順があれば, 前に数に
        直していても NAME (使える値が決まっている)
    """
    used = [step for step in steps if name in step_columns(step)]
    if any(step["op"] in NAME_STEPS for step in used):
        return NAME
    for step in used:
        kind = CAST_KINDS.get(str(step.get("to"))) if (
            step["op"] == "cast"
        ) else STEP_KINDS.get(step["op"])
        if kind is not None:
            return kind

    return TYPE_KINDS.get(str(record.get("type")), VALUE)


def learned_names(
    name: str, steps: list[dict[str, Any]], record: dict[str, Any]
) -> list[str]:
    """
    種類の列に書ける名前を返す関数

    Parameters
    ----------
    name: str
        列の名前
    steps: list[dict[str, Any]]
        レシピの手順
    record: dict[str, Any]
        学習したデータの列の記録 (無ければ空)

    Returns
    ----------
    names: list[str]
        名前 (番号の順). 番号だけを付けて学習に 1 件も無かった名前は, 学んでいないの
        で除く
    """
    listed: list[Any] = next((
        step["state"]["categories"][name] for step in steps
        if step["op"] in NAME_STEPS
        and name in ((step.get("state") or {}).get("categories") or {})
    ), [])
    seen = record.get("values")
    learned = None if seen is None else {str(value) for value in seen}
    names = [str(value) for value in listed
             if learned is None or str(value) in learned]

    return names


def example_numbers(record: dict[str, Any]) -> list[str]:
    """
    数の列の, 例に出す値を返す関数

    Parameters
    ----------
    record: dict[str, Any]
        学習したデータの列の記録 (無ければ空)

    Returns
    ----------
    numbers: list[str]
        学習した範囲の中の, 小さいもの, 中ほど, 大きいもの. 範囲の両端が整数なら, 整
        数だけを返す (記録に値も, 数の範囲も無ければ空)
    """
    try:
        values = sorted({float(value) for value in record.get("values") or []})
    except (TypeError, ValueError):
        return []
    if values:
        picked = [values[round((len(values) - 1) * place)]
                  for place in (0, 0.5, 1)]
        return [*dict.fromkeys(f"{value:.12g}" for value in picked)]
    low, high = record.get("min"), record.get("max")
    if not isinstance(low, (int, float)) or not isinstance(
        high, (int, float)
    ):
        return []

    # 写真などと一緒に置いた表の列は, 整数でも記録の型が文字なので, 型では決めない
    whole = isinstance(low, int) and isinstance(high, int)
    picked = [low + (high - low) * place for place in PLACES]
    numbers = [str(round(value)) if whole else f"{value:.{DIGITS}g}"
               for value in picked]

    return [*dict.fromkeys(numbers)]


def trained_range(
    entry: dict[str, Any], name: str, steps: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    学習に使った表が残っていれば, 数の列の範囲を読む関数

    前に書き出したデータセットでは, 文字で読む表 (写真と一緒に置いた metadata.csv な
    ど) の列に値の種類が多いと, 学習したデータの記録に範囲が無い

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    name: str
        列の名前
    steps: list[dict[str, Any]]
        レシピの手順

    Returns
    ----------
    record: dict[str, Any]
        min, max (整数の列なら整数. 表が無いか, 学習の後に書き出し直したか, 前処理で
        値の大きさを変えていれば空)
    """
    if any(name in step_columns(step) and step["op"] not in SAME_STEPS
           for step in steps):
        return {}
    try:
        run = find_run(Path(str(entry.get("copied_from") or entry["path"])))
        root = None if run is None else unchanged_dataset(run)
        if root is None:
            return {}
        column = pd.read_parquet(
            root / "train.parquet", columns=[name]
        )[name].dropna()
        low, high = float(column.min()), float(column.max())
        whole = pd.api.types.is_integer_dtype(column)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return {}
    record = {} if pd.isna(low) or pd.isna(high) else {
        "min": int(low) if whole else low,
        "max": int(high) if whole else high,
    }

    return record
