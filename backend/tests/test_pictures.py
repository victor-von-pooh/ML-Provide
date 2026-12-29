"""
結果の画像を, 画面と同じ明るさの .png で受け取る API のテスト
"""
import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from test_api import TOKEN, client  # noqa: F401
from test_side_by_side import trained

from ml_provide.app import create_app
from ml_provide.briefs import value_text
from ml_provide.shades import SHADES, Shade, cut_values, decide_shade

RESULT = "20261229-120000-abcdef"


def made_picture(seed: int = 0, light: float = 1.0) -> np.ndarray:
    """
    左が黒く右が明るい, 少しだけ値の揺れた 3 色の画像を作る関数

    Parameters
    ----------
    seed: int = 0
        乱数の種
    light: float = 1.0
        一番明るい所の値

    Returns
    ----------
    picture: np.ndarray
        (3, 高さ, 幅) の値
    """
    noise = np.random.default_rng(seed).normal(0, 0.01, (3, 24, 24))
    picture = (np.linspace(0, light, 24) + noise).astype(np.float32)

    return picture


def write_result(
    home: Path, arrays: list[Optional[np.ndarray]],
    paths: Optional[list[str]] = None, place: Optional[Path] = None,
    **more: Any
) -> Path:
    """
    画像の出力の結果を, 保存場所に書く関数

    Parameters
    ----------
    home: Path
        保存場所を置いた一時ディレクトリ
    arrays: list[Optional[np.ndarray]]
        行ごとの画像 (推論しなかった行は None)
    paths: Optional[list[str]] = None
        行ごとの, 渡したファイルの場所 (省くと書かない)
    place: Optional[Path] = None
        推論パッケージの場所 (省くと, 無い場所)
    more: Any
        result.yaml に足す項目

    Returns
    ----------
    folder: Path
        結果のディレクトリ
    """
    folder = home / "home" / "results" / RESULT
    (folder / "artifacts").mkdir(parents=True)
    names = []
    for row, array in enumerate(arrays):
        names.append("" if array is None else f"artifacts/{row:06d}.npy")
        if array is not None:
            np.save(folder / names[-1], array)
    pd.DataFrame({
        **({} if paths is None else {"path": paths}),
        "status": ["ok" if name else "skipped" for name in names],
        "reason": ["" if name else "読めません。" for name in names],
        "artifact": names,
    }).to_csv(folder / "predictions.csv", index=False)
    done = sum(map(bool, names))
    (folder / "result.yaml").write_text(yaml.safe_dump({
        "format_version": 2, "bundle_id": "0" * 12,
        "bundle": {"name": "絵", "path": str(place or folder / "missing")},
        "summary": {"rows": len(names), "predicted": done,
                    "skipped": len(names) - done},
        "sentences": [], "rules": {}, "output_form": "image",
        "column_output": False, "role": "predict",
        "artifacts": {"directory": "artifacts", "column": "artifact",
                      "format": "npy", "count": done, "form": "image"},
        **more,
    }, allow_unicode=True), encoding="utf-8")

    return folder


def shown(client: TestClient, row: int = 0) -> dict[str, Any]:  # noqa: F811
    """
    画面に描く見本を取る関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    row: int = 0
        行の位置

    Returns
    ----------
    preview: dict[str, Any]
        見本
    """
    response = client.get(f"/api/results/{RESULT}/artifacts/{row}")
    assert response.status_code == 200, response.text
    preview: dict[str, Any] = response.json()

    return preview


def received(client: TestClient, row: int = 0) -> np.ndarray:  # noqa: F811
    """
    1 件の .png を受け取って, 画素を読む関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    row: int = 0
        行の位置

    Returns
    ----------
    pixels: np.ndarray
        0 から 255 の画素
    """
    response = client.get(f"/api/results/{RESULT}/artifacts/{row}/picture")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    pixels = np.asarray(Image.open(io.BytesIO(response.content)))

    return pixels


def test_same_picture_as_screen(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    .png は画面と同じ絵で, 暗い画像は, 明るい画像と同じ決まりで暗いまま描く. 少しだけ
    外れた値は切り, 個数を伝える. 保存した値は変えない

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
    bright, dark = made_picture(), made_picture(1, 0.2)
    bright[:, 0, 0] = [-0.05, 1.08, 0.5]
    folder = write_result(tmp_path, [bright, dark], ["a.png", "b.png"])
    for row, array in enumerate((bright, dark)):
        preview, pixels = shown(client, row), received(client, row)
        assert preview["view"] == "image"
        np.testing.assert_array_equal(pixels, preview["image"])
        assert preview["shade"] == (
            "0 を黒、1 を白にして描いている。この結果の全ての画像で同じにしている。"
        )
        # (0.002 より小さいはみ出しは, 描いた色が変わらないので数えない)
        half = 0.5 / 255
        count = int(((array < -half) | (array > 1 + half)).sum())
        assert count > 0 and preview["cut"].startswith(
            f"この範囲の外の値が {count} 個 (全体の "
        )
        np.testing.assert_array_equal(
            np.load(folder / f"artifacts/{row:06d}.npy"), array
        )
    assert received(client, 0)[0, 0].tolist() == [0, 255, 128]
    assert received(client, 1).max() < 65


def test_difference_is_stretched(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    画像どうしの差のように, 画像の範囲から大きく外れる値は, 0 より小さい値を真っ黒に
    せず, 結果の全ての画像で同じ黒と白に引き伸ばし, 理由と境目を伝える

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
    first = made_picture(light=0.4) - made_picture(1, 0.4)[:, :, ::-1]
    second = first * 0.5
    write_result(tmp_path, [first, second])
    low, high = float(first.min()), float(first.max())
    for row, array in enumerate((first, second)):
        preview = shown(client, row)
        np.testing.assert_array_equal(received(client, row), preview["image"])
        expected = (np.moveaxis(array, 0, -1) - low) / (high - low) * 255
        assert np.abs(np.array(preview["image"]) - expected).max() <= 0.51
        assert "(1% までなら、画像の範囲に収まるとみなす)" in preview["shade"]
        assert "0 を黒、1 を白とすると、" in preview["shade"]
        assert "この結果の全ての画像で同じ" in preview["shade"]
        assert preview["cut"] is None


def test_all_pictures_in_zip(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    全ての件の .png を, 件の名前で zip にまとめ, 切った値の数を一覧に書く. 推論しな
    かった件は入れず, 数を伝える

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
    plain = made_picture().clip(0, 1)
    over = plain.copy()
    over[0, 0, :5] = 1.05
    write_result(tmp_path, [plain, over, None, plain, plain],
                 ["丸/01.png", "丸_01.jpg", "bad.png", "", "A.PNG"])
    response = client.get(f"/api/results/{RESULT}/pictures")
    assert response.status_code == 200, response.text
    assert json.loads(response.headers["x-pictures"]) == {
        "count": 4, "cut": 1, "values": 5, "skipped": 1
    }
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    names = ["丸_01.png", "丸_01_000001.png", "000003.png", "A.png"]
    assert archive.namelist() == [*names, "一覧.csv"]
    for row, name in zip((0, 1, 3, 4), names, strict=True):
        pixels = np.asarray(Image.open(io.BytesIO(archive.read(name))))
        np.testing.assert_array_equal(pixels, received(client, row))
    listed = list(csv.DictReader(io.StringIO(
        archive.read("一覧.csv").decode("utf-8-sig")
    )))
    assert [item["画像"] for item in listed] == names
    assert [item["件"] for item in listed][:2] == ["丸/01.png", "丸_01.jpg"]
    assert [item["黒か白に切った値の数"] for item in listed] == [
        "0", "5", "0", "0"
    ]
    assert {(item["黒にした値"], item["白にした値"]) for item in listed} == {
        ("0", "1")
    }

    # 1 枚ずつ受け取るときも同じ名前
    one = client.get(f"/api/results/{RESULT}/artifacts/0/picture")
    assert "%E4%B8%B8_01.png" in one.headers["content-disposition"]
    assert client.get(
        f"/api/results/{RESULT}/artifacts/2/picture"
    ).status_code == 404


@pytest.mark.parametrize("shape", [(8, 8), (3, 8, 8), (5, 8, 8, 8)])
def test_preview_has_the_name(
    client: TestClient, tmp_path: Path, shape: tuple[int, ...]  # noqa: F811
) -> None:
    """
    1 件の見本に, 渡したファイルの名前が入る. 推論しなかった件が前にあっても, 選んだ件
    の名前になる

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    shape: tuple[int, ...]
        1 件の配列の形

    Returns
    ----------
    None
    """
    array = np.random.default_rng(0).random(shape)
    names = ["左/01.png", "左/02.png", "左/03.png"]
    write_result(tmp_path, [array, None, array], names)
    assert [shown(client, row)["name"] for row in (0, 2)] == names[::2]


def test_made_items_have_no_name(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    ファイルを渡さずに作った画像には, 名前が無い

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
    write_result(tmp_path, [np.zeros((8, 8))])
    assert shown(client)["name"] is None


@pytest.mark.parametrize("shape", [(2, 8, 8), (4, 8, 8), (5, 8, 8, 8)])
def test_other_arrays_stay(
    client: TestClient, tmp_path: Path, shape: tuple[int, ...]  # noqa: F811
) -> None:
    """
    白黒でも 3 色でもない配列は, 描き方を変えず, .png では渡さない

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    shape: tuple[int, ...]
        1 件の配列の形

    Returns
    ----------
    None
    """
    write_result(tmp_path, [np.random.default_rng(0).random(shape)])
    assert "shade" not in shown(client)
    for path in ("artifacts/0/picture", "pictures"):
        response = client.get(f"/api/results/{RESULT}/{path}")
        assert response.status_code == 404
        assert "白黒か 3 色の画像ではない" in response.json()["detail"]


@pytest.mark.parametrize("channels, formula, picture", [
    (1, True, True), (3, True, False), (None, True, False),
    (None, False, True)
])
def test_gray_or_depth(
    client: TestClient, tmp_path: Path, channels: Optional[int],  # noqa: F811
    formula: bool, picture: bool
) -> None:
    """
    1 色の配列は, 白黒の画像で学習したときだけ白黒の画像とみなす. カラー写真から求めた
    深度などは, 結果の一番小さい値を黒, 一番大きい値を白にして描き, その値を伝える

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    channels: Optional[int]
        学習した画像の色の数 (記録が無ければ None)
    formula: bool
        書いた式で求めた結果か
    picture: bool
        白黒の画像とみなすか

    Returns
    ----------
    None
    """
    place = tmp_path / "bundle"
    if channels is not None:
        (place / "dataset").mkdir(parents=True)
        (place / "inference.yaml").write_text("dataset: dataset\n")
        (place / "dataset/dataset.yaml").write_text(yaml.safe_dump({
            "kind": "image", "splits": {"train": {
                "shape": [8, channels, 24, 24]
            }}
        }))
    array = made_picture(light=0.5)[:1].clip(0.1, 1)
    write_result(tmp_path, [array], place=place, **(
        {"formula": {"name": "深度", "formula": "D(image)", "sentences": []}}
        if formula else {}
    ))
    preview = shown(client)
    drawn = np.array(preview["image"])
    assert preview["shade"] == (
        f"{'0' if picture else '0.1'} を黒、"
        f"{'1' if picture else value_text(float(array.max()))} を白にして描い"
        "ている。この結果の全ての画像で同じにしている。"
    )
    assert (drawn.min(), drawn.max() < 140) == (
        (26, True) if picture else (0, False)
    )
    np.testing.assert_array_equal(received(client), drawn)


def test_depth_keeps_its_order(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    カラー写真から求めた深度は, 件どうしで濃さを比べられるように同じ黒と白で描き, 数
    でない値は範囲を決めるのに使わない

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
    near = np.linspace(0.9, 2, 64, dtype=np.float32).reshape(1, 8, 8)
    far = near + 3.2
    far[0, 0, 0] = np.inf
    near[0, 7, 7] = np.nan
    write_result(tmp_path, [near, far], formula={
        "name": "深度", "formula": "D(image)", "sentences": []
    })
    drawn = []
    for row in (0, 1):
        preview = shown(client, row)
        assert preview["shade"].startswith("0.9 を黒、5.2 を白にして描いて")
        assert preview["cut"].startswith("この範囲の外の値が 1 個")
        np.testing.assert_array_equal(received(client, row), preview["image"])
        drawn.append(np.array(preview["image"]))
    assert drawn[0].max() < 70 and drawn[1][0, 1:].min() > 185


@pytest.mark.parametrize("formula", [True, False])
def test_faint_items_get_their_own_range(
    client: TestClient, tmp_path: Path, formula: bool  # noqa: F811
) -> None:
    """
    件ごとに値の大きさが何倍も違う場は, 1 件ごとに, その件の一番小さい値を黒, 一番大き
    い値を白にし, 画面と .png と zip の一覧で同じ値を使う

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    formula: bool
        書いた式で求めた値か

    Returns
    ----------
    None
    """
    wave = np.sin(np.linspace(0, 6, 64, dtype=np.float32)).reshape(1, 8, 8)
    fields = [wave * size for size in (0.01, 0.1, 1, 10, 100)]
    fields[2][0, 0, 0] = np.nan
    write_result(tmp_path, fields, **({"formula": {
        "name": "場", "formula": "G(条件)", "sentences": []
    }} if formula else {}))
    ends = [(float(np.nanmin(array)), float(np.nanmax(array)))
            for array in fields]
    for row, (low, high) in enumerate(ends):
        preview, pixels = shown(client, row), received(client, row)
        np.testing.assert_array_equal(pixels, preview["image"])
        assert (pixels.min(), pixels.max()) == (0, 255)
        assert preview["shade"] == (
            f"{value_text(low)} を黒、{value_text(high)} を白にして描いている。"
            "件ごとに値の大きさが違うので、この件だけの範囲にしている。"
        )
    response = client.get(f"/api/results/{RESULT}/pictures")
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    listed = list(csv.DictReader(io.StringIO(
        archive.read("一覧.csv").decode("utf-8-sig")
    )))
    np.testing.assert_allclose(
        [(float(item["黒にした値"]), float(item["白にした値"]))
         for item in listed], ends, rtol=1e-5
    )


def test_few_faint_items_share_the_range(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    部屋の深度のように, 値の幅が近い件が多ければ, 幅の狭い件やどこも同じ値の件が混ざっ
    ても, 全ての件を同じ黒と白で描き続ける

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
    slope = np.linspace(0, 1, 64, dtype=np.float32).reshape(1, 8, 8)
    # (壁に近づいた 1 件と, 何も測れなかった 2 件)
    ends = [(0.8, 4.5), (0.9, 5.1), (0.8, 4.7), (1.0, 4.9), (0.9, 4.6),
            (0.9, 1.1), (0, 0), (0, 0)]
    write_result(tmp_path, [low + slope * (high - low) for low, high in ends],
                 formula={
        "name": "深度", "formula": "D(image)", "sentences": []
    })
    for row in range(len(ends)):
        assert shown(client, row)["shade"] == (
            "0 を黒、5.1 を白にして描いている。この結果の全ての画像で同じにしている。"
        )


def test_range_of_shades(tmp_path: Path) -> None:
    """
    標準化した画像で学んだモデルは, 学習した画像の黒から白までで描く. 書いた式で 0 か
    ら 1 に戻していれば, 0 から 1 で描く. 小さな差は, はみ出しが小さくても画像とみな
    さない

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    place = trained(tmp_path / "normal", [{"op": "normalize", "state": {
        "mean": [0.5, 0.4, 0.3], "std": [0.5, 0.2, 0.3]
    }}])
    values = np.random.default_rng(0).random((4000, 3))
    mean, std = np.array([0.5, 0.4, 0.3]), np.array([0.5, 0.2, 0.3])
    found = decide_shade(place, (values - mean) / std, 3)
    assert found.reason == "" and found.low == pytest.approx([-1, -2, -1])
    assert found.high == pytest.approx([1, 3, 7 / 3])
    assert decide_shade(place, values, 3) == Shade([0.0], [1.0])

    small = np.random.default_rng(0).normal(0, 0.02, (4000, 3))
    found = decide_shade(tmp_path, small, 3)
    assert "値の広がりも" in found.reason
    assert found.low == [small.min()] and found.high == [small.max()]
    # -1 から 1 に広がる値は, その範囲で描く (0 は中間の灰色になる)
    assert decide_shade(tmp_path, values - values[::-1], 3) == (
        Shade([-1.0], [1.0])
    )
    # 暗いだけの画像は, 暗いまま描く
    dark = np.abs(small)
    assert decide_shade(tmp_path, dark, 3) == Shade([0.0], [1.0])
    assert cut_values(np.full((3, 4, 4), 1.001), Shade([0.0], [1.0])) == 0


def test_shade_after_restart(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    前から残っている結果も, 起動し直した後に, 同じ決まりで描く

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
    write_result(tmp_path, [made_picture()])
    before = shown(client)
    SHADES.clear()
    again = TestClient(create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    ), headers={"x-provide-token": TOKEN})
    assert shown(again) == before
