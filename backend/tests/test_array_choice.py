"""
推論するデータの中の配列の名前が学習のときと違っても, 入力と正解の配列を選べば,
保存し直さずに正解と比べられることのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from test_array_bundle import (  # noqa: F401
    HEIGHT,
    WIDTH,
    client,
    create,
    fields,
    infer,
    write_parts,
)

# 件の数と, 1 件の形
COUNT = 3
SHAPE = [2, HEIGHT, WIDTH]

# 1 件に何種類かの配列を置く形. 1 件を 1 つの .npz, 計算ごとのフォルダ, 種類ごと
# のフォルダ
LAYOUTS = ("npz", "runs", "kinds")


def write_kinds(
    root: Path, layout: str, kinds: dict[str, np.ndarray]
) -> Path:
    """
    何種類かの配列を, 件ごとのファイルに分けて書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        置き方 (LAYOUTS)
    kinds: dict[str, np.ndarray]
        種類の名前から, 件を先頭の軸に並べた配列

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    root.mkdir()
    for index in range(COUNT):
        held = {name: values[index] for name, values in kinds.items()}
        if layout == "npz":
            np.savez(root / f"run_{index}.npz", **held)
            continue
        for name, value in held.items():
            place = root / (f"run_{index}/{name}.npy" if layout == "runs"
                            else f"{name}/{index}.npy")
            place.parent.mkdir(exist_ok=True)
            np.save(place, value)

    return root


def choices(
    client: TestClient, bundle: dict[str, Any], source: Path,  # noqa: F811
    options: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    選べる配列を返す API を呼ぶ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: dict[str, Any]
        推論パッケージ
    source: Path
        推論するデータ
    options: Optional[dict[str, Any]] = None
        今の読み込みの設定

    Returns
    ----------
    found: dict[str, Any]
        API の返り値
    """
    response = client.post(
        f"/api/bundles/{bundle['id']}/arrays",
        json={"source": str(source), "options": options}
    )
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()

    return found


def named(items: list[dict[str, Any]]) -> list[str]:
    """
    選べる配列の名前を返す関数

    Parameters
    ----------
    items: list[dict[str, Any]]
        inputs, targets, others のどれか

    Returns
    ----------
    names: list[str]
        名前の順に並べた名前
    """
    names = sorted(item["name"] for item in items)

    return names


def test_truth_in_a_file_is_chosen(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    正解の名前が学習のときと違う .npz で, 形の合う配列だけを正解に選べて, 選んで推
    論し直すと誤差が出ることを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values, other = fields(COUNT, 1), fields(COUNT, 2)
    source = tmp_path / "new.npz"
    np.savez(source, x=values, truth=values, second=other,
             depth=values[:, 0], id=np.arange(COUNT))
    assert infer(client, bundle, source)["truth_metric"]["rows"] == 0

    found = choices(client, bundle, source)
    assert found["input"] == "x"
    assert named(found["targets"]) == ["second", "truth", "x"]
    assert found["targets"][0]["shape"] == SHAPE
    assert named(found["others"]) == ["depth", "id"]
    assert found["options"] == {}
    result = infer(client, bundle, source, {"input": "x", "target": "truth"})
    assert result["truth_metric"]["rows"] == COUNT
    assert result["truth_metric"]["value"] is not None


def test_unknown_input_is_chosen(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    入力の名前も学習のときと違って推論できない .npz で, 入力を決めずに, 選べる配列
    を返すことを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(COUNT, 1)
    source = tmp_path / "new.npz"
    np.savez(source, temp=values, truth=values)
    failed = client.post(
        f"/api/bundles/{bundle['id']}/predict", json={"source": str(source)}
    )
    assert failed.status_code == 400
    assert "「入力の配列」" in failed.json()["detail"]

    found = choices(client, bundle, source)
    assert found["input"] is None
    assert named(found["inputs"]) == ["temp", "truth"]
    result = infer(client, bundle, source,
                   {"input": "temp", "target": "truth"})
    assert result["truth_metric"]["rows"] == COUNT


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("names", [
    ("x", "truth", "second"), ("inputs", "answers", "masks2")
])
def test_truth_beside_the_input_is_chosen(
    tmp_path: Path, client: TestClient, layout: str,  # noqa: F811
    names: tuple[str, ...]
) -> None:
    """
    1 件ごとのファイルに分けたデータでも, 返した設定と選んだ名前を渡せば, 正解の配
    列を入力に数えずに, 全ての件を正解と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    layout: str
        置き方
    names: tuple[str, ...]
        入力, 正解, ほかの配列の名前

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(COUNT, 1)
    source = write_kinds(tmp_path / "new", layout, {
        names[0]: values, names[1]: values, names[2]: fields(COUNT, 2)
    })
    found = choices(client, bundle, source)
    assert found["input"] == names[0]
    assert named(found["targets"]) == sorted(names)
    result = infer(client, bundle, source, {
        **found["options"], "input": names[0], "target": names[1]
    })
    assert result["summary"]["rows"] == COUNT
    assert result["truth_metric"]["rows"] == COUNT


def test_listed_truth_is_chosen(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    metadata.csv に正解の場所を書いたフォルダでは, その列を選べることを確かめる関
    数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(COUNT, 1)
    source = write_kinds(tmp_path / "new", "kinds", {
        "inputs": values, "answers": values, "second": fields(COUNT, 2)
    })
    rows = ["file_name,truth,rough", *(
        f"inputs/{index}.npy,answers/{index}.npy,second/{index}.npy"
        for index in range(COUNT)
    )]
    (source / "metadata.csv").write_text("\n".join(rows), encoding="utf-8")
    found = choices(client, bundle, source)
    assert found["inputs"] == [] and found["options"] == {}
    assert named(found["targets"]) == ["rough", "truth"]
    result = infer(client, bundle, source, {"target": "truth"})
    assert result["truth_metric"]["rows"] == COUNT


def test_nothing_to_choose(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    入力だけの .npy では何も選べず, 無い場所は理由を付けて断ることを確かめる関数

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
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    np.save(tmp_path / "only.npy", fields(COUNT, 1))
    found = choices(client, bundle, tmp_path / "only.npy")
    assert found["inputs"] == [] and found["targets"] == []
    lost = client.post(f"/api/bundles/{bundle['id']}/arrays",
                       json={"source": str(tmp_path / "lost.npz")})
    assert lost.status_code == 400
    assert "がありません。" in lost.json()["detail"]


def test_input_of_labels_is_chosen(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    配列から種類を当てる推論パッケージでも, 入力の名前が学習のときと違って止まった
    データの配列を選べば, 推論できることを確かめる関数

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
    values = fields(24, 0)
    np.savez(tmp_path / "old.npz", x=values, y=np.array(["a", "b"] * 12))
    export_dataset(load_data(tmp_path / "old.npz"), {
        "target": "y", "task": "classification", "steps": [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, tmp_path / "dataset")
    size = int(np.prod(SHAPE))
    (tmp_path / "model.yaml").write_text(yaml.safe_dump({
        "format_version": 1, "inputs": {"x": {"shape": [2, *SHAPE]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "head": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": size, "out_features": 2}},
        },
        "outputs": {"y": "head"},
    }), encoding="utf-8")
    torch.save({"nodes.head.weight": torch.zeros(2, size),
                "nodes.head.bias": torch.zeros(2)}, tmp_path / "w.pt")
    made = client.post("/api/bundles/create", json={
        "spec": str(tmp_path / "model.yaml"), "name": "m",
        "dataset": str(tmp_path / "dataset"),
        "weights": str(tmp_path / "w.pt"),
    })
    assert made.status_code == 201, made.text
    bundle = made.json()
    source = tmp_path / "new.npz"
    np.savez(source, temp=fields(COUNT, 1), wind=fields(COUNT, 2))
    failed = client.post(
        f"/api/bundles/{bundle['id']}/predict", json={"source": str(source)}
    )
    assert failed.status_code == 400
    assert "「入力の配列」" in failed.json()["detail"]

    found = choices(client, bundle, source)
    assert named(found["inputs"]) == ["temp", "wind"]
    assert found["input"] is None and found["targets"] == []
    result = infer(client, bundle, source, {"input": "temp"})
    assert result["summary"]["predicted"] == COUNT
