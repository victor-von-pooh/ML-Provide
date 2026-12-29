"""
ロボットの実演から学んだ, 何歩分かの操作の結果を, 数の表にする関数

結果の配列 (歩数, 操作の数) を, 1 件を 1 行にして, 歩と操作の名前の付いた列に並べ
る. まとめて出す歩が多いと列が千を超えるので, 予測の表には書かず, 画面に出す行と
CSV を渡すときに配列のファイルから読む
"""
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd

from ml_provide.array_items import without_errors

# ML-EDA が実演の記録から作る, 何歩か先の操作の列 (歩は 0 から, 操作の名前)
ACTION = re.compile(r"action_(\d+)_(.+)", re.DOTALL)

# CSV を 1 度に書く件の数
CHUNK = 500


def step_info(bundle: Any) -> Optional[dict[str, Any]]:
    """
    推論パッケージの出力が何歩分かの操作なら, 歩数と操作の名前を返す関数

    学習に使った表の操作の列と, 1 件の出力の形が合うかで見分ける

    Parameters
    ----------
    bundle: Any
        推論した推論パッケージ (ML-Inference の Bundle)

    Returns
    ----------
    info: Optional[dict[str, Any]]
        steps (歩数) と names (1 歩の操作の名前の並び). 何歩分かの操作でな
        ければ None
    """
    dataset = getattr(bundle, "dataset", None)
    if bundle.form != "array" or dataset is None:
        return None
    found: dict[int, list[str]] = {}
    for item in dataset.info.get("features") or []:
        matched = ACTION.fullmatch(str(item.get("name")))
        if matched:
            found.setdefault(int(matched[1]), []).append(matched[2])
    names, steps = found.get(0, []), len(found)
    shape = bundle.output_info.get("target_shape") or []
    info = {"steps": steps, "names": names} if (
        names and list(shape) == [1, steps, len(names)]
        and all(found.get(step) == names for step in range(steps))
    ) else None

    return info


def step_columns(info: dict[str, Any]) -> list[str]:
    """
    何歩分かの操作を並べる列の名前を返す関数

    Parameters
    ----------
    info: dict[str, Any]
        step_info の返り値

    Returns
    ----------
    columns: list[str]
        1 歩先の全ての操作, 2 歩先の全ての操作, の順の名前
    """
    columns = [f"{step + 1} 歩先の {name}" for step in range(info["steps"])
               for name in info["names"]]

    return columns


def step_view(info: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """
    結果に残した歩数と操作の名前に, 列の名前を足す関数

    Parameters
    ----------
    info: Optional[dict[str, Any]]
        結果に残した step_info の返り値 (無ければ None)

    Returns
    ----------
    view: Optional[dict[str, Any]]
        steps, names, columns (何歩分かの操作の結果でなければ None)
    """
    view = None if not info else {**info, "columns": step_columns(info)}

    return view


def array_files(place: Path, frame: pd.DataFrame) -> list[Optional[Path]]:
    """
    予測の表の行ごとの, 配列のファイルの場所を返す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    frame: pd.DataFrame
        予測の表の行 (artifact の列に, 配列のファイルの場所がある)

    Returns
    ----------
    files: list[Optional[Path]]
        行の順の場所 (推論しなかった行は None)

    Raises
    ----------
    ValueError
        場所が結果の外を指すか, ファイルが無い場合
    """
    files = [
        ml_inference.artifact_path(place, given)
        if isinstance(given, str) and given else None
        for given in frame["artifact"]
    ]
    lost = [file.name for file in files if file and not file.is_file()]
    if lost:
        raise ValueError(
            f"結果の配列のファイルが {len(lost):,} 件分ありません ({lost[0]} など)。"
            "推論し直してください。"
        )

    return files


def with_steps(
    place: Path, frame: pd.DataFrame, info: dict[str, Any]
) -> pd.DataFrame:
    """
    予測の表の行に, 何歩分かの操作の列を足す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    frame: pd.DataFrame
        予測の表の行
    info: dict[str, Any]
        結果に残した step_info の返り値

    Returns
    ----------
    joined: pd.DataFrame
        列を足した表 (推論しなかった行の値は欠けたまま)

    Raises
    ----------
    ValueError
        配列のファイルが無いか, 読めない場合
    """
    columns = step_columns(info)
    values = np.full((len(frame), len(columns)), np.nan, dtype=np.float32)
    for at, file in enumerate(array_files(place, frame)):
        if file is None:
            continue
        try:
            values[at] = np.load(file, allow_pickle=False).reshape(-1)
        except (EOFError, OSError, ValueError) as error:
            raise ValueError(
                f"結果の配列のファイル {file.name} を読めません。推論し直してくださ"
                "い。"
            ) from error
    made = pd.DataFrame(values, columns=columns, index=frame.index)

    # 前に受け取った CSV を渡した結果には, 同じ名前の列がある. 新しい値だけを残す
    kept = frame[[name for name in frame if name not in set(columns)]]
    joined = pd.concat([kept, made], axis=1)

    return joined


def csv_parts(
    place: Path, meta: dict[str, Any], count: int = CHUNK
) -> Iterator[bytes]:
    """
    何歩分かの操作の列を足した予測の CSV を, 数百件ずつ作る関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    count: int = CHUNK
        1 度に作る件の数

    Returns
    ----------
    parts: Iterator[bytes]
        つなぐと 1 つの CSV になる中身 (他の列は元の文字のまま)
    """
    tables = pd.read_csv(
        place / "predictions.csv", encoding="utf-8-sig", dtype=str,
        keep_default_na=False, chunksize=count
    )
    for number, frame in enumerate(tables):
        text = with_steps(
            place, without_errors(frame, meta), meta["step_values"]
        ).to_csv(index=False, header=number == 0)
        yield text.encode("utf-8" if number else "utf-8-sig")
