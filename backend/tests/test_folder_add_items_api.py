"""
画像のフォルダの評価に, 後から集めたデータを足す API のテスト

足せるかを決めるのは ML-Inference なので, 足す関数を置き換えて, API がフォルダ
を自分では断らないことと, 途中で変わったことに気付くことを確かめる
"""

import shutil
from pathlib import Path
from typing import Any, Optional

import ml_inference
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_mask_measurements import add_masks, data_in, write_scenes
from test_set_aside_api import add_split

from ml_provide import add_items as add_items_module
from ml_provide import set_aside as set_aside_module


def add_folders(
    api: TestClient, directory: Path,
    data: dict[str, tuple[Path, Path, dict[str, Any]]], bundle: str
) -> tuple[int, dict[str, Any]]:
    """
    フォルダの評価にデータを足す API を呼ぶ関数

    Parameters
    ----------
    api: TestClient
        クライアント
    directory: Path
        書き出すフォルダ
    data: dict[str, tuple[Path, Path, dict[str, Any]]]
        evaluation, source, trained の, 渡す場所, 領域のフォルダ, 設定
    bundle: str
        推論パッケージの id

    Returns
    ----------
    answer: tuple[int, dict[str, Any]]
        状態の番号と, 返ってきた中身
    """
    evaluation, source, trained = (
        data[name] for name in ("evaluation", "source", "trained")
    )
    response = api.post("/api/evaluations/add-items", json={
        "evaluation": str(evaluation[0]), "evaluation_options": evaluation[2],
        "source": str(source[0]), "options": source[2],
        "models": [{"bundle": bundle, "source": str(trained[0]),
                    "options": trained[2]}],
        "directory": str(directory),
    })

    return response.status_code, response.json()


@pytest.mark.parametrize("changed", ["images", "masks", None])
@pytest.mark.parametrize("role", ["evaluation", "source", "trained"])
def test_changed_folder_is_named(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, role: str, changed: Optional[str]
) -> None:
    """
    書き出している間に, 画像か, 別の場所に置いた領域が変わったら, 書き出したも
    のを消し, どのフォルダが変わったかを挙げて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数の置き換え
    role: str
        途中で変わるデータ
    changed: Optional[str]
        変わるフォルダ (何も変わらなければ None)

    Returns
    ----------
    None
    """
    bundle = add_masks(client, tmp_path, "前",
                       write_scenes(tmp_path / "写真"))
    data = {name: data_in(tmp_path / name / f"{name} の画像", "apart")
            for name in ("evaluation", "source", "trained")}
    directory = tmp_path / "上" / "評価"
    side = {"path": str(directory), "rows": 9, "options": {}, "loader": None}

    def changing(
        evaluation: Path, source: Path, target: Path,
        models: list[dict[str, Any]], *options: Any
    ) -> dict[str, Any]:
        assert [evaluation, source, models[0]["path"]] == [
            place.resolve() for place, _, _ in data.values()
        ]
        assert [*options[:2], models[0]["options"]] == [
            given for _, _, given in data.values()
        ]
        shutil.copytree(evaluation, target)
        place, masks, _ = data[role]
        folder = {"images": place / "images", "masks": masks}.get(
            changed or ""
        )
        if folder is not None:
            shutil.copy(folder / "写真100.png", folder / "写真101.png")

        return {"evaluation": side, "reason": None, "reason_model": None}

    monkeypatch.setattr(ml_inference, "add_evaluation_items", changing)
    status, found = add_folders(client, directory, data, bundle)
    if changed is None:
        assert (status, found["evaluation"]) == (200, side)
        assert directory.exists()
        return
    what = {
        "evaluation": add_items_module.EVALUATION,
        "source": add_items_module.SOURCE,
        "trained": add_items_module.TRAINED.format(model="前"),
    }[role]
    place, masks, _ = data[role]
    assert (status, found["detail"]) == (
        400, add_items_module.CHANGED.format(
            what=what, file=(place if changed == "images" else masks).name
        )
    )
    assert not directory.parent.exists()


def test_reason_of_folders_is_passed(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    表のモデルに間違えて大きなフォルダを渡されても, 中を数え上げずに,
    ML-Inference の返した理由をそのまま返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数と, フォルダの印を取る関数の置き換え

    Returns
    ----------
    None
    """
    bundle, _ = add_split(client, tmp_path)
    folder = (write_scenes(tmp_path / "写真"), tmp_path, {})
    answer = {"evaluation": None, "added": 0, "unit": "件",
              "reason": "評価に足せません。", "reason_model": None}
    monkeypatch.setattr(ml_inference, "add_evaluation_items",
                        lambda *_: answer)
    monkeypatch.setattr(set_aside_module, "folder_stamp", None)
    found = add_folders(client, tmp_path / "上" / "評価", dict.fromkeys(
        ("evaluation", "source", "trained"), folder
    ), bundle)
    assert found == (200, answer)
    assert not (tmp_path / "上").exists()
