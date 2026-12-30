"""
結果の 1 件から取り出した立体を STL, 平面の形を DXF で受け取る API のテスト
"""
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_pictures import RESULT, write_result

SOLID = {"form": "surface", "relation": ">=", "cell": [0.5, 0.5, 0.5]}
FLAT = {"form": "outline", "relation": "<=", "cell": [2.0, 2.0]}


def box(*sides: int) -> np.ndarray:
    """
    条件を満たす箱の中で -1, 外で 1 になる, 20 マスの配列を作る関数

    Parameters
    ----------
    sides: int
        箱の辺のマスの数

    Returns
    ----------
    values: np.ndarray
        左右の差の値
    """
    values = np.ones((20,) * len(sides), np.float32)
    values[tuple(slice(4, 4 + side) for side in sides)] = -1

    return values


def write_shapes(
    home: Path, arrays: list[Any], hint: dict[str, Any], **more: Any
) -> None:
    """
    形を取り出す式の結果を, 保存場所に書く関数

    Parameters
    ----------
    home: Path
        保存場所を置いた一時ディレクトリ
    arrays: list[Any]
        行ごとの配列 (推論しなかった行は None)
    hint: dict[str, Any]
        形の取り出し方
    more: Any
        write_result に渡す項目

    Returns
    ----------
    None
    """
    formula = {"name": "部品", "formula": "u >= 0.5", "whole": False,
               "seed": None, "sentences": [], "shape": hint}
    write_result(home, arrays, output_form="array", formula=formula, **more)


def told(client: TestClient, row: int = 0) -> dict[str, Any]:  # noqa: F811
    """
    取り出した形の文を受け取る関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    row: int = 0
        行の位置

    Returns
    ----------
    answer: dict[str, Any]
        文
    """
    response = client.get(f"/api/results/{RESULT}/artifacts/{row}/shape")
    assert response.status_code == 200, response.text
    answer: dict[str, Any] = response.json()

    return answer


def test_solid_as_stl(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    立体は 1 マスの大きさを掛けた寸法の STL で受け取る. 件ごとに別の大きさになり, 文
    にも同じ寸法を書く. 作ったファイルは渡した後に残さない

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        一時ファイルの場所を替える道具

    Returns
    ----------
    None
    """
    (tmp_path / "made").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "made"))
    write_shapes(tmp_path, [box(12, 8, 6), box(6, 8, 12)[None]], SOLID)
    for row, sizes in enumerate(([6, 4, 3], [3, 4, 6])):
        answer = told(client, row)
        assert answer["suffix"] == ".stl" and answer["made"]
        assert answer["sentences"][0].startswith("、".join(
            f"{letter} の長さ {size}"
            for letter, size in zip("xyz", sizes, strict=True)
        ))
        response = client.get(
            f"/api/results/{RESULT}/artifacts/{row}/shape/file"
        )
        assert response.status_code == 200, response.text
        assert f'"{row:06d}.stl"' in response.headers["content-disposition"]
        count = int(np.frombuffer(response.content, "<u4", 1, 80)[0])
        assert len(response.content) == 84 + 50 * count
        faces = np.frombuffer(response.content, np.dtype([
            ("numbers", "<f4", (4, 3)), ("rest", "<u2")
        ]), count, 84)["numbers"][:, 1:].reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(faces, axis=0), sizes, atol=1e-5)
    assert not any((tmp_path / "made").iterdir())


def test_shape_keeps_its_range(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    条件と座標から答えるモデルの結果は座標の範囲のとおりの場所と寸法で受け取る

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    axes = [{"name": name, "low": low, "high": low + 1.9}
            for name, low in (("x", -1), ("y", 0), ("高さ", 2))]
    write_shapes(tmp_path, [box(12, 8, 6), box(6, 8, 12)[None]],
                 {"form": "surface", "relation": ">=", "axes": axes})
    for row, sizes in enumerate(([12, 8, 6], [6, 8, 12])):
        assert told(client, row)["made"]
        content = client.get(
            f"/api/results/{RESULT}/artifacts/{row}/shape/file"
        ).content
        count = int(np.frombuffer(content, "<u4", 1, 80)[0])
        points = np.frombuffer(content, np.dtype([
            ("numbers", "<f4", (4, 3)), ("rest", "<u2")
        ]), count, 84)["numbers"][:, 1:].reshape(-1, 3)
        np.testing.assert_allclose(
            points.min(axis=0), np.array([-1, 0, 2]) + 0.35, atol=1e-5
        )
        np.testing.assert_allclose(np.ptp(points, axis=0),
                                   np.array(sizes) / 10, atol=1e-5)


def test_flat_as_dxf(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    平面の形は渡したファイルの名前を付けた DXF で受け取る

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    write_shapes(tmp_path, [box(5, 10)], FLAT, paths=["板/01.npy"])
    answer = told(client)
    assert answer["suffix"] == ".dxf" and answer["made"]
    assert answer["sentences"][0].startswith("横 20、縦 10、面積 ")
    response = client.get(f"/api/results/{RESULT}/artifacts/0/shape/file")
    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"].endswith(
        "%E6%9D%BF_01.dxf"
    )
    assert "SECTION" in response.text and "VERTEX" in response.text
    assert response.text.rstrip().endswith("EOF")


def test_no_shape(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    条件を満たすマスの無い件は理由を伝えてファイルを作らず, 推論しなかった件は断る

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    write_shapes(tmp_path, [np.ones((9, 9, 9), np.float32), None], SOLID)
    answer = told(client)
    assert not answer["made"] and answer["suffix"] == ".stl"
    assert len(answer["sentences"]) == 1
    assert "条件を満たすマスがありません" in answer["sentences"][0]
    place = f"/api/results/{RESULT}/artifacts"
    refused = client.get(f"{place}/0/shape/file")
    assert refused.status_code == 400
    assert refused.json()["detail"] == answer["sentences"][0]
    for row in (1, 2):
        for end in ("shape", "shape/file"):
            assert client.get(f"{place}/{row}/{end}").status_code == 404


@pytest.mark.parametrize("formula", [None, {"name": "量", "sentences": []}])
def test_other_results(
    client: TestClient, tmp_path: Path, formula: Any  # noqa: F811
) -> None:
    """
    形を取り出す式でない結果では .npy で受け取るように伝えて断る

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    formula: Any
        結果に残した式の情報

    Returns
    ----------
    None
    """
    write_result(tmp_path, [box(5, 5, 5)], output_form="array",
                 formula=formula)
    for end in ("shape", "shape/file"):
        response = client.get(f"/api/results/{RESULT}/artifacts/0/{end}")
        assert response.status_code == 404
        assert ".npy で受け取ってください" in response.json()["detail"]
