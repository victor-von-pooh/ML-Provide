"""
長さの違う配列をそろえて学習した推論パッケージの結果で, 1 件ごとの入力, 正解, 予測を
並べるテスト

読み込みがそろえた件を, 推論のときと違うデータと取り違えないことと, 本当に変わったデ
ータは並べないことを確かめる
"""
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import ml_eda
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from test_array_bundle import (
    arrays,
    client,  # noqa: F401
    create,
    infer,
    predicted,
    rewrite,
)

from ml_provide import array_items
from ml_provide.item_lengths import PART_NOTES

# 学習でそろえた長さと, 推論する 3 件 (短い, 同じ, 長い) の元の長さ
LENGTH = 30
COUNTS = (12, LENGTH, 45)

# チャンネルの数
CHANNELS = 4


def recordings(counts: tuple[int, ...], seed: int = 0) -> list[np.ndarray]:
    """
    長さの違う (チャンネル, 時刻) の配列を作る関数

    埋めた所が範囲と平均を変えるように, 値は 0 から離す

    Parameters
    ----------
    counts: tuple[int, ...]
        件ごとの長さ
    seed: int = 0
        乱数の種

    Returns
    ----------
    items: list[np.ndarray]
        件ごとの配列
    """
    rng = np.random.default_rng(seed)
    items = [
        (rng.normal(size=(CHANNELS, count)) + 5).astype(np.float32)
        for count in counts
    ]

    return items


def fitted(item: np.ndarray, cut: str = "start") -> np.ndarray:
    """
    読み込みと同じように, 1 件を LENGTH にそろえる関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 時刻) の 1 件
    cut: str = "start"
        長い件で残す位置 (start か center)

    Returns
    ----------
    even: np.ndarray
        短い件は後ろを 0 で埋め, 長い件は切った配列
    """
    spare = item.shape[1] - LENGTH
    first = max(spare, 0) // 2 if cut == "center" else 0
    even = np.pad(item[:, first:first + LENGTH], ((0, 0), (0, max(-spare, 0))))

    return even


def placed(root: Path, items: list[np.ndarray], last: bool) -> None:
    """
    入力と正解を, 1 件ずつのファイルに書く関数 (正解は入力と同じ値)

    Parameters
    ----------
    root: Path
        書くフォルダ
    items: list[np.ndarray]
        件ごとの (チャンネル, 時刻) の配列
    last: bool
        チャンネルを最後の軸に置くか

    Returns
    ----------
    None
    """
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        for number, item in enumerate(items):
            np.save(root / name / f"{number}.npy", item.T if last else item)


def ranges(items: list[np.ndarray], prefix: str = "") -> dict[str, Any]:
    """
    結果の表に残る, 件ごとのファイルの値の範囲の列を返す関数

    Parameters
    ----------
    items: list[np.ndarray]
        件ごとの, ファイルに入っている配列
    prefix: str = ""
        列の名前の前に付く文字

    Returns
    ----------
    columns: dict[str, Any]
        最小, 最大, 平均の列
    """
    columns = {
        f"{prefix}{name}": [getattr(item, name)() for item in items]
        for name in ("min", "max", "mean")
    }

    return columns


@pytest.mark.parametrize("cut", ["start", "center"])
@pytest.mark.parametrize("axis", [0, -1, None])
def test_fitted_items_are_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis: Optional[int],
    cut: str
) -> None:
    """
    短い件は埋めた所を除き, 長い件は使った所だけだと断って並べることと, 変わった
    データは並べないことを, チャンネルの軸の位置ごとに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替えの道具
    axis: Optional[int]
        元の並びのチャンネルの軸 (None は, 読むときに足した軸)
    cut: str
        長い件で残す位置

    Returns
    ----------
    None
    """
    items = recordings(COUNTS)
    if axis is None:
        items = [item[:1] for item in items]
    even = [fitted(item, cut) for item in items]
    # 元の並びは, 0 が (チャンネル, 時刻), -1 が (時刻, チャンネル), None が (時刻,)
    side = {"channel_axis": axis, "shape": [len(items[0]), LENGTH], "fitted": {
        "axis": 1 if axis == 0 else 0, "length": LENGTH, "cut": cut,
        "column": "length"
    }}
    placed(tmp_path, even, False)
    read = ml_eda.load_data(tmp_path)
    data = replace(
        read, frame=read.frame.assign(length=COUNTS),
        source={**read.source, "arrays": {"input": side, "target": side}}
    )
    monkeypatch.setattr(
        array_items, "result_data", lambda *given: (data, None)
    )
    names = read.frame["target"].tolist()
    shown = [item[:, :LENGTH] for item in even]
    shown[0] = items[0]
    frame = pd.DataFrame({
        "path": read.frame["path"], "target": names, "rmse": [1.0] * 3,
        **ranges(items), **ranges(items, "target_")
    })
    meta = {"source_path": str(tmp_path), "truth_metric": {"column": "target"}}
    for row, own in enumerate(shown):
        item, note = array_items.item_input(meta, frame, row, None)
        truth, told = array_items.item_truth(meta, frame, row, None, own + 1)
        for found in (item, truth):
            assert found is not None
            np.testing.assert_array_equal(found, own)
        texts = [PART_NOTES[key].format(
            count=COUNTS[2], size=LENGTH,
            place="先頭" if cut == "start" else "真ん中"
        ) for key in ("input", "target")]
        assert [note, told] == (texts if row == 2 else [None, None])

    # 元の値の範囲を出た件と, 埋めた所のほかの平均が変わった件
    for row, column in ((0, "mean"), (2, "max"), (2, "min")):
        changed = frame.copy()
        for name in (column, f"target_{column}"):
            changed.loc[row, name] = 5.0
        assert array_items.item_input(meta, changed, row, None) == (
            None, array_items.CHANGED.format(what="入力")
        )
        assert array_items.item_truth(
            meta, changed, row, None, shown[row] + 1
        ) == (None, array_items.CHANGED.format(what="正解"))


@pytest.mark.parametrize("last, cells", [(False, 1), (True, 2)])
def test_uneven_results_are_shown(
    tmp_path: Path, client: TestClient, last: bool, cells: int  # noqa: F811
) -> None:
    """
    長さの違うファイルで学習した推論パッケージに, 長さの違う 3 件を渡し, どの件も入
    力, 正解, 予測, 差が並ぶことを, 推論から通して確かめる関数 (格子を粗くした学習で
    も)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    last: bool
        チャンネルを最後の軸に置くか
    cells: int
        格子を粗くして学習するなら, 1 つにまとめる点の数

    Returns
    ----------
    None
    """
    pytest.importorskip(
        "ml_eda.lengths", reason="長さの違う配列をそろえて読めるのは、この機能のあ"
        "る ML-EDA だけ"
    )
    pytest.importorskip(
        "ml_inference.uneven", reason="長さの違う配列を推論できるのは、この機能の"
        "ある ML-Inference だけ"
    )
    placed(tmp_path / "set", recordings((10, 20, LENGTH) * 4), last)
    ml_eda.export_dataset(ml_eda.load_data(tmp_path / "set"), {
        "target": "target", "task": "regression", "steps": [],
        "item_steps": [
            *([{"op": "coarsen_array", "cells": cells, "method": "mean"}]
              if cells > 1 else []),
            {"op": "standardize_array"},
        ],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, tmp_path / "dataset")
    # 幅 1 の畳み込みで, 入力をそのまま通してずれだけを足す
    (tmp_path / "model.yaml").write_text(yaml.safe_dump({
        "format_version": 1,
        "inputs": {"x": {"shape": [2, CHANNELS, LENGTH // cells]}},
        "nodes": {"shift": {
            "unit": "nn.Conv1d", "inputs": "x",
            "params": {"in_channels": CHANNELS, "out_channels": CHANNELS,
                       "kernel_size": 1}
        }},
        "outputs": {"y": "shift"},
    }), encoding="utf-8")
    torch.save({"nodes.shift.weight": torch.eye(CHANNELS)[:, :, None],
                "nodes.shift.bias": torch.full((CHANNELS,), 0.5)},
               tmp_path / "w.pt")
    bundle = create(client, {
        "spec": str(tmp_path / "model.yaml"),
        "dataset": str(tmp_path / "dataset"), "weights": str(tmp_path / "w.pt")
    }, "train")
    items = recordings(COUNTS, 1)
    placed(tmp_path / "new", items, last)
    result = infer(client, bundle, tmp_path / "new")
    for row, item in enumerate(items):
        own = predicted(client, result, row)
        size = min(COUNTS[row], LENGTH)
        points = size // cells
        assert own.shape == (
            (points, CHANNELS) if last else (CHANNELS, points)
        )
        given = arrays(client, result, row, side="input")
        view = arrays(client, result, row)
        assert given["panels"]["input"]["shape"] == [CHANNELS, size]
        assert set(view["panels"]) == {"target", "prediction", "diff"}
        assert view["panels"]["target"]["values"] == pytest.approx(
            item[0, :size].reshape(points, cells).mean(axis=1), abs=1e-3
        )
        assert [bool(given["note"]), bool(view["note"])] == [row == 2] * 2

    # 本当に書き換えた件は並べない
    for name in ("inputs", "targets"):
        file = tmp_path / "new" / name / "0.npy"
        rewrite(file, values=np.load(file) * 1.1)
    assert arrays(client, result, 0, side="input")["note"] == (
        array_items.CHANGED.format(what="入力")
    )
    assert arrays(client, result, 0)["note"] == (
        array_items.CHANGED.format(what="正解")
    )
