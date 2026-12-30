"""
推論するデータの中で, 入力と正解に選べる数値の配列を調べる関数

配列の名前が学習のときと違っても, 名前を変えて保存し直さずに推論し, 正解と比べ
られるようにする. 選んだ名前は, 推論の読み込みの設定として渡す
"""
from pathlib import Path
from typing import Any, Optional

import ml_inference
from ml_eda import load_data
from ml_eda.arrayprep import dtype_reason
from ml_eda.arrays import file_headers
from ml_inference.arrayinput import FILE_LOADER, array_loader, raw_shape

from ml_provide.array_items import loaded_data, opened_source

# 1 件に何種類かの配列を組にして読む, フォルダの読み込みの設定
PAIRED = {"folders": "pair"}


def item_core(shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    1 件の配列の形から, 長さ 1 の軸を除いた形を返す関数

    1 チャンネルの配列は, チャンネルの軸を付けても省いても同じ 1 件のため

    Parameters
    ----------
    shape: tuple[int, ...]
        1 件の配列の形

    Returns
    ----------
    core: tuple[int, ...]
        長さ 1 の軸を除いた形
    """
    core = tuple(int(size) for size in shape if size != 1)

    return core


def learned_cores(side: dict[str, Any]) -> set[tuple[int, ...]]:
    """
    学習のときと同じ 1 件として読める, 配列の形を返す関数

    Parameters
    ----------
    side: dict[str, Any]
        dataset.yaml の arrays の input か target

    Returns
    ----------
    cores: set[tuple[int, ...]]
        item_core の形. 読み込みはチャンネルの軸を形から決めるので, 学習のときの
        並びのほかに, チャンネルを先頭と最後に置いた並びも
    """
    raw = raw_shape(side)
    space = raw_shape({**side, "channel_axis": None})
    channels = int(side["shape"][0])
    cores = {item_core(shape) for shape in (
        raw, (channels, *space), (*space, channels)
    )}

    return cores


def file_arrays(path: Path) -> dict[str, tuple[int, ...]]:
    """
    全ての件を 1 つにまとめた .npz の中の, 数値の配列の 1 件の形を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル

    Returns
    ----------
    shapes: dict[str, tuple[int, ...]]
        名前から, 先頭の件の軸を除いた形
    """
    shapes = {
        name: tuple(shape[1:]) for name, (shape, dtype)
        in file_headers(path).items() if shape and dtype_reason(dtype) is None
    }

    return shapes


def folder_arrays(
    source: Path
) -> tuple[Optional[str], dict[str, tuple[int, ...]]]:
    """
    1 件に何種類かの配列を置いたフォルダか, 1 件だけの .npz の, 種類ごとの形を
    返す関数

    Parameters
    ----------
    source: Path
        フォルダか, 1 件だけを入れた .npz

    Returns
    ----------
    found: tuple[Optional[str], dict[str, tuple[int, ...]]]
        読み込みが入力とみなした種類と, 種類の名前から 1 件の形. 組として読めない
        置き方では None と空
    """
    try:
        record = load_data(source, "array_folder", **PAIRED).source
    except (OSError, ValueError):
        return None, {}
    sides = [side for side in record["arrays"].values() if side is not None]
    shapes = {side["name"]: tuple(raw_shape(side)) for side in sides} | {
        item["place"]: tuple(item["shape"])
        for item in record.get("paired_arrays") or []
    }

    return record["arrays"]["input"]["name"], shapes


def listed(shapes: dict[str, tuple[int, ...]]) -> list[dict[str, Any]]:
    """
    配列の名前と形を, 画面に返す並びにする関数

    Parameters
    ----------
    shapes: dict[str, tuple[int, ...]]
        名前から 1 件の形

    Returns
    ----------
    items: list[dict[str, Any]]
        name と shape (長さ 1 の軸を除いた形) の並び
    """
    items = [{"name": name, "shape": [*item_core(shape)]}
             for name, shape in shapes.items()]

    return items


def array_choices(
    bundle: ml_inference.Bundle, source: Path, options: dict[str, Any]
) -> dict[str, Any]:
    """
    推論するデータの中で, 入力と正解に選べる配列を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (入力が数値の配列でなければ, 選べる配列は無い)
    source: Path
        推論するデータ
    options: dict[str, Any]
        今の読み込みの設定

    Returns
    ----------
    choices: dict[str, Any]
        input (初めに選んでおく入力の名前. 決まらなければ None), inputs と
        targets (選べる配列の name と shape. 学習のときと同じ形のものだけ),
        others (形が違うので選べない配列), options (選んだ名前と一緒に渡す設定).
        名前で選ぶ配列の無いデータは, どれも空
    """
    sides = (bundle.dataset.info if bundle.dataset else {}).get("arrays") or {}
    empty: dict[str, Any] = {
        "input": None, "inputs": [], "targets": [], "others": [],
        "options": {},
    }
    if not sides.get("input"):
        return empty
    # HDF5 は, 推論と同じく .npz に広げて読む. 読めない理由は推論のときに出す
    try:
        source = opened_source(source)
    except ValueError:
        return empty
    if source.is_file() and source.suffix.lower() != ".npz":
        return empty
    # 今の設定で読めれば, 入力に使っている配列が分かる
    try:
        record = loaded_data(bundle, source, options).source
    except Exception:
        record = {}
    used = ((record.get("arrays") or {}).get("input") or {}).get("name")

    # metadata.csv に正解の .npy の場所を書いたフォルダは, 列で選ぶ
    places = (record.get("array_choice") or {}).get("places") or []
    if source.is_dir() and places and sides.get("target"):
        return {**empty, "targets": [
            {"name": name, "shape": None} for name in places
        ]}

    stacked = source.is_file() and array_loader(
        source, sides["input"], name=used
    ) == FILE_LOADER
    main, shapes = (None, file_arrays(source)) if stacked else (
        folder_arrays(source)
    )
    fits: dict[str, dict[str, tuple[int, ...]]] = {}
    for key in ("input", "target"):
        cores = learned_cores(sides[key]) if sides.get(key) else set()
        # 1 回の計算の全ての時刻を並べたファイルでは, 先頭に時刻の軸がある
        fits[key] = {
            name: shape for name, shape in shapes.items()
            if item_core(shape) in cores or (
                not stacked and item_core(shape)[1:] in cores
            )
        }
    first = next((
        name for name in (used, sides["input"]["name"], main)
        if name in fits["input"]
    ), None)
    if first is None and len(fits["input"]) == 1:
        first = next(iter(fits["input"]))
    choices = {
        "input": first, "inputs": listed(fits["input"]),
        "targets": listed(fits["target"]),
        "others": listed({
            name: shape for name, shape in shapes.items()
            if name not in fits["input"] and name not in fits["target"]
        }),
        "options": {} if stacked else dict(PAIRED),
    }

    return choices
