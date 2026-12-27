"""
画像か音声のフォルダを, 評価に使う件と残りの件に分けて書き出す API のテスト
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model
from test_api import client  # noqa: F401
from test_audio_bundle import write_wave
from test_measurements import CHOOSE, evaluation_of, post
from test_photo_bundles import flat_spec
from test_set_aside_api import add_split, call
from torch import nn, optim

from ml_provide import set_aside as set_aside_module

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")

# 学習用, 検証用, テスト用に分ける割合
SPLIT = {"method": "random", "valid": 0.2, "test": 0.3, "seed": 0}


def write_folder(root: Path, layout: str) -> None:
    """
    2 つのクラスが 20 件ずつの, 画像か音声のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        classes (画像のクラスのフォルダ), table (画像と直下のラベルの表),
        sounds (音声のクラスのフォルダ)

    Returns
    ----------
    None
    """
    rows = ["path,label"]
    for light, label in ((True, "明るい"), (False, "暗い")):
        for number in range(20):
            rng = np.random.default_rng([number, light])
            folder = root / ("files" if layout == "table" else label)
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{label}{number:02d}"
            if layout == "sounds":
                write_wave(folder / f"{name}.wav",
                           (0.3 if light else -0.3) + rng.normal(0, 0.1, 800))
                continue
            pixels = (180 if light else 70) + rng.normal(0, 20, (8, 8, 3))
            Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(
                folder / f"{name}.png"
            )
            rows.append(f"files/{name}.png,{label}")
    if layout == "table":
        (root / "labels.csv").write_text("\n".join(rows), encoding="utf-8")


def add_folder(
    api: TestClient, root: Path, name: str, source: Path, steps: int = 60,
    options: Optional[dict[str, Any]] = None, loader: Optional[str] = None
) -> str:
    """
    フォルダのデータで学習した分類の推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        作業のディレクトリ
    name: str
        名前
    source: Path
        学習のデータのフォルダ
    steps: int = 60
        重みを更新する回数
    options: Optional[dict[str, Any]] = None
        読み込みの設定
    loader: Optional[str] = None
        読み込みの名前 (無ければフォルダの中身から決まる)

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    data = load_data(source, loader=loader, **(options or {}))
    place = root / name
    export_dataset(data, {
        "format_version": 1, "task": "classification", "target": "label",
        "split": SPLIT, "item_steps": [
            {"op": "fix_length", "seconds": 0.1}
            if any(source.rglob("*.wav")) else {"op": "normalize"}
        ],
    }, place / "dataset")
    dataset = load_dataset(place / "dataset")
    x, y = dataset.arrays("train")
    spec = flat_spec(list(x.shape[1:]), 2)
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        nn.CrossEntropyLoss()(
            model(torch.from_numpy(np.array(x))),
            torch.from_numpy(np.array(y))
        ).backward()
        optimizer.step()
    torch.save(model.state_dict(), place / "w.pt")
    ml_inference.make_bundle(place / "bundle", spec, place / "dataset",
                             place / "w.pt")
    response = api.post("/api/bundles", json={
        "path": str(place / "bundle"), "name": name
    })
    assert response.status_code == 201, response.text
    bundle: str = response.json()["id"]

    return bundle


@pytest.mark.parametrize("layout", ["classes", "table", "sounds"])
def test_next_answer_compares_on_same_items(
    client: TestClient, tmp_path: Path, layout: str  # noqa: F811
) -> None:
    """
    フォルダを取り分け, 残りで学習した次のモデルを, 前のモデルと同じ件で比べ
    た答えが返ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    layout: str
        フォルダの置き方

    Returns
    ----------
    None
    """
    source = tmp_path / "写真"
    write_folder(source, layout)
    # 学習の足りないモデルと, 残りで十分に学習したモデル
    first = add_folder(client, tmp_path, "前", source, steps=0)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = call(client, first, source, directory)
    assert status == 200, found
    assert set(found) == {"evaluation", "rest", "excluded", "reason", "unit"}
    assert found["reason"] is None and found["excluded"] == 0
    assert found["unit"] == "件"
    evaluation, rest = found["evaluation"], found["rest"]
    assert [evaluation["rows"], rest["rows"]] == [12, 28]
    assert Path(evaluation["path"]) == directory / "写真_evaluation"
    assert Path(rest["path"]) == directory / "写真_rest"

    # 返った場所, 読み込みの名前, 設定のままで, 学習と評価ができる
    second = add_folder(client, tmp_path, "次", Path(rest["path"]),
                        options=rest["options"], loader=rest["loader"])
    view = post(
        client, second, evaluation_of(
            Path(evaluation["path"]), "accuracy", "higher",
            loader=evaluation["loader"], options=evaluation["options"]
        ), question=CHOOSE, other_bundle=first, set_aside=True
    )
    for side in (view["measurement"], view["other"]["measurement"]):
        assert side["learned_checked"] is True
        assert not any(side["left_out"].values())
        assert side["metrics"][0]["count"] == 12
    assert view["measurement"]["metrics"][0]["value"] == 1
    assert view["answer"]["answer"] == "first"


def add_image(source: Path) -> None:
    """
    フォルダに画像を 1 枚足す関数

    Parameters
    ----------
    source: Path
        フォルダ

    Returns
    ----------
    None
    """
    Image.new("RGB", (8, 8)).save(source / "暗い" / "足した.png")


def swap_images(source: Path) -> None:
    """
    2 枚の画像の中身を, 大きさをそろえたまま入れ替える関数

    Parameters
    ----------
    source: Path
        フォルダ

    Returns
    ----------
    None
    """
    paths = [source / "明るい/明るい00.png", source / "暗い/暗い00.png"]
    contents = [path.read_bytes() for path in paths]
    longest = max(map(len, contents))
    for path, content in zip(paths, reversed(contents), strict=True):
        path.write_bytes(content.ljust(longest, b"\0"))


def remove_image(source: Path) -> None:
    """
    フォルダの画像を 1 枚消す関数

    Parameters
    ----------
    source: Path
        フォルダ

    Returns
    ----------
    None
    """
    (source / "明るい/明るい01.png").unlink()


def leave_mark(source: Path) -> None:
    """
    フォルダを開いただけで OS が作るファイルを置く関数

    Parameters
    ----------
    source: Path
        フォルダ

    Returns
    ----------
    None
    """
    (source / "明るい/.DS_Store").write_bytes(b"x")
    (source / ".cache").mkdir()
    (source / ".cache/memo").write_bytes(b"x")


@pytest.mark.parametrize(("change", "noticed"), [
    (add_image, True), (swap_images, True), (remove_image, True),
    (leave_mark, False),
])
def test_notices_changed_folder(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], None],
    noticed: bool
) -> None:
    """
    取り分けている間にフォルダの画像が変わったら, 書き出したものを消して断る
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        取り分ける関数の置き換え
    change: Callable[[Path], None]
        取り分けた後にフォルダを変える関数
    noticed: bool
        変わったと知らせるか

    Returns
    ----------
    None
    """
    source = tmp_path / "写真"
    write_folder(source, "classes")
    bundle = add_folder(client, tmp_path, "前", source, steps=0)
    original = ml_inference.set_aside_rows

    def changing(*args: Any) -> dict[str, Any]:
        found: dict[str, Any] = original(*args)
        change(source)

        return found

    monkeypatch.setattr(ml_inference, "set_aside_rows", changing)
    directory = tmp_path / "上" / "評価"
    status, found = call(client, bundle, source, directory)
    if noticed:
        assert (status, found["detail"]) == (400, set_aside_module.CHANGED)
        assert not directory.parent.exists()
    else:
        assert status == 200 and found["reason"] is None


def test_folder_stamp_does_not_read_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    フォルダの印を, 中のファイルを開かずに作ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ファイルを開く関数の置き換え

    Returns
    ----------
    None
    """
    (tmp_path / "a").mkdir()
    (tmp_path / "a/1.png").write_bytes(b"1")
    os.symlink(tmp_path / "無い.png", tmp_path / "a/2.png")

    def refuse(*args: Any, **options: Any) -> Any:
        raise AssertionError("ファイルを開いた")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", refuse)
        patch.setattr("io.open", refuse)
        before = set_aside_module.folder_stamp(tmp_path)
        assert set_aside_module.folder_stamp(tmp_path) == before
    (tmp_path / "a/2.png").unlink()
    assert set_aside_module.folder_stamp(tmp_path) != before


def test_tells_why_folder_is_not_set_aside(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    取り分けられないフォルダでは理由が返り, 何も書き出さないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        フォルダの中を数え上げる関数の置き換え

    Returns
    ----------
    None
    """
    source = tmp_path / "写真"
    write_folder(source, "classes")
    bundle = add_folder(client, tmp_path, "前", source, steps=0)
    directory = tmp_path / "上" / "評価"

    # 書き出す場所が元のデータの中
    status, found = call(client, bundle, source, source / "評価")
    assert status == 400 and "元のデータのフォルダの中" in found["detail"]
    assert not (source / "評価").exists()

    # 学習に使った画像のどれかが無い
    used = load_dataset(tmp_path / "前/dataset").frames["train"]["path"]
    (source / used.iloc[0]).unlink()
    status, found = call(client, bundle, source, directory)
    assert status == 200 and found["evaluation"] is None
    assert found["unit"] == "件" and found["reason"].endswith("。")
    assert not directory.parent.exists()

    # 表のモデル (間違えて選んだ大きなフォルダの中を, 数え上げずに返す)
    table, _ = add_split(client, tmp_path)
    monkeypatch.setattr(set_aside_module, "folder_stamp", None)
    status, found = call(client, table, source, directory)
    assert status == 200 and found["evaluation"] is None
    assert found["reason"].endswith("。")
    assert not directory.parent.exists()
