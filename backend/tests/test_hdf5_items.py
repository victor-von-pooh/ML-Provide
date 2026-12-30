"""
HDF5 を推論した結果でも, 同じ中身の .npz を推論した結果と同じ 1 件の図が出て, 選べる配
列も同じになることのテスト
"""
from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_inference import arrayinput
from test_array_bundle import (  # noqa: F401
    arrays,
    client,
    create,
    fields,
    infer,
    write_parts,
)
from test_array_choice import choices

pytestmark = pytest.mark.skipif(
    not hasattr(ml_eda, "open_hdf5")
    or not getattr(arrayinput, "READS_HDF5", False),
    reason="HDF5 を読まない ML-EDA か ML-Inference"
)

# 件の数
COUNT = 3


def write_both(
    root: Path, way: str, **values: np.ndarray
) -> tuple[Path, Path]:
    """
    同じ中身を, HDF5 と .npz で書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    way: str
        HDF5 の置き方 (groups は 1 件を 1 つのグループ, files は 1 件を 1 つのファイ
        ル, whole は全ての件を 1 つの配列)
    **values: np.ndarray
        名前から, 件を先頭の軸に並べた配列

    Returns
    ----------
    places: tuple[Path, Path]
        HDF5 と .npz の場所
    """
    h5py = pytest.importorskip("h5py")
    root.mkdir()
    if way == "whole":
        with h5py.File(root / "new.h5", "w") as file:
            for name, items in values.items():
                file[name] = items
        np.savez(root / "new.npz", **values)
        return root / "new.h5", root / "new.npz"
    held, packed = root / "held", root / "packed"
    held.mkdir()
    packed.mkdir()
    for index in range(COUNT):
        item = {name: items[index] for name, items in values.items()}
        np.savez(packed / f"run_{index}.npz", **item)
        name = "all.h5" if way == "groups" else f"run_{index}.h5"
        with h5py.File(held / name, "a") as file:
            for key, value in item.items():
                file[f"run_{index}/{key}" if way == "groups" else key] = value

    return held / "all.h5" if way == "groups" else held, packed


@pytest.mark.parametrize("way", ["groups", "files", "whole"])
def test_items_are_shown(
    tmp_path: Path, client: TestClient, way: str  # noqa: F811
) -> None:
    """
    入力, 正解, 差の図と, 入力と正解に選べる配列が .npz と同じになる

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    way: str
        HDF5 の置き方

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(COUNT, 1)
    # HDF5 は名前の順に並べるので, .npz も同じ順に入れる
    places = write_both(tmp_path / "new", way, x=values, y=values,
                        z=fields(COUNT, 2))
    found = [choices(client, bundle, place) for place in places]
    assert found[0] == found[1] and found[0]["input"] == "x"
    options = {**found[0]["options"], "input": "x", "target": "y"}
    results = [infer(client, bundle, place, options) for place in places]
    for row in range(COUNT):
        for side in ("input", "output"):
            query: dict[str, Any] = {"side": side} if side == "input" else {}
            views = [arrays(client, result, row, **query)
                     for result in results]
            assert views[0] == views[1], (row, side)
            assert not views[0]["note"]
            assert set(views[0]["panels"]) == (
                {"input"} if query else {"target", "prediction", "diff"}
            )


def test_unread_file_has_no_choices(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    読めない HDF5 では, 選べる配列を空にして, 推論のときに理由を出す

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    pytest.importorskip("h5py")
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    place = tmp_path / "new.h5"
    place.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(100))
    assert choices(client, bundle, place)["inputs"] == []
    failed = client.post(
        f"/api/bundles/{bundle['id']}/predict", json={"source": str(place)}
    )
    assert failed.status_code == 400
    assert "new.h5" in failed.json()["detail"]
