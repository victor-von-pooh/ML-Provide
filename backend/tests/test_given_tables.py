"""
写真で学習しても, 表の列だけから計算する式の推論パッケージに, 渡す表の説明が出るテス
ト
"""
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle
from ml_modelcontrol import build_model
from test_formula_values import PICTURE, client, layer, write_pictures

from ml_provide import given_tables
from ml_provide.given_tables import (
    column_kind,
    example_numbers,
    given_table,
)

# 学習に使う写真の枚数と, 種類の名前 (番号の順)
COUNT = 12
SHAPES = ["三角", "丸", "四角"]

# 種類の列を番号に, 数の列を数にする手順
STEPS = [
    {"op": "label_encode", "columns": ["形"], "categories": SHAPES},
    {"op": "cast", "columns": ["横"], "to": "float"},
]

__all__ = ["client"]


def write_signs(root: Path, table: dict[str, Any]) -> Path:
    """
    写真と, 写真ごとの行の表を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    table: dict[str, Any]
        表の列の名前から値

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    count = len(next(iter(table.values())))
    folder = write_pictures(root / "pictures", count)
    pd.DataFrame({
        "file_name": [f"{index}.png" for index in range(count)], **table
    }).to_csv(folder / "metadata.csv", index=False)

    return folder


def make(
    root: Path, source: Path, steps: list[dict[str, Any]],
    inputs: dict[str, Optional[str]], place: Optional[Path] = None,
    ranged: bool = True
) -> Path:
    """
    入力ごとのモデルの和で写真を作る式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (dataset にデータセットを書く)
    source: Path
        学習に使うデータ
    steps: list[dict[str, Any]]
        データセットのレシピの手順
    inputs: dict[str, Optional[str]]
        入力の名前から, 使う列の名前 (写真なら None)
    place: Optional[Path] = None
        推論パッケージを書く場所 (None なら root の bundle)
    ranged: bool = True
        列の記録に値の範囲を残すか (False なら, 範囲を残さなかったころのデータセット
        と同じ形にする)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    columns = [name for name in inputs.values() if name is not None]
    folder = source.is_dir()
    recipe = {
        "format_version": 1, "steps": steps,
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    if folder:
        recipe["materials"] = [
            {"name": "columns", "kind": "table", "columns": columns}
        ]
    export_dataset(load_data(source), recipe, root / "dataset")
    if not ranged:
        file = root / "dataset" / "dataset.yaml"
        info = yaml.safe_load(file.read_text(encoding="utf-8"))
        for column in info["written"]["columns"].values():
            column.pop("min", None)
            column.pop("max", None)
        file.write_text(yaml.safe_dump(
            info, allow_unicode=True, sort_keys=False
        ), encoding="utf-8")
    head = "columns." if folder else ""
    sizes = {name: PICTURE if column is None else (1,)
             for name, column in inputs.items()}
    made = {
        "format_version": 4, "name": "絵",
        "formula": " + ".join(f"g_{name}({name})" for name in inputs),
        "inputs": {name: {
            "shape": [2, *sizes[name]], "dtype": "float32",
            "source": "x" if column is None else f"{head}{column}",
        } for name, column in inputs.items()},
        "models": {f"g_{name}": {"spec": layer(sizes[name], PICTURE),
                                 "inputs": [name]} for name in inputs},
        "outputs": {"value": {"shape": [2, *PICTURE], "dtype": "float32"}},
    }
    weights = root / "weights.pt"
    torch.save(build_model(made, seed=0).state_dict(), weights)
    bundle = place or root / "bundle"
    make_bundle(bundle, made, root / "dataset", weights)

    return bundle


def given(client: TestClient, bundle: Path) -> dict[str, Any]:
    """
    推論パッケージを登録し, 1 つの画面に出す中身を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: Path
        推論パッケージ

    Returns
    ----------
    view: dict[str, Any]
        登録と説明 (渡す表の説明は given_table)
    """
    added = client.post("/api/bundles", json={"path": str(bundle)})
    assert added.status_code == 201, added.text
    view = client.get(f"/api/bundles/{added.json()['id']}").json()
    assert view["ok"], view["error"]

    return view


def test_table_is_told_and_works(client: TestClient, tmp_path: Path) -> None:
    """
    列ごとに書くものと使える種類の名前が出て, 例の行をそのまま渡すと計算できることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_signs(tmp_path, {
        "形": [SHAPES[index % 3] for index in range(COUNT)],
        "横": [6 + index for index in range(COUNT)],
    })
    view = given(client, make(
        tmp_path, folder, STEPS, {"shape": "形", "width": "横"}
    ))
    table = view["given_table"]
    assert table["unneeded"] == "image"
    assert table["columns"] == [
        {"name": "形", "kind": "name", "names": SHAPES, "count": 3},
        {"name": "横", "kind": "number", "names": [], "count": 0},
    ]
    assert [name for name, _ in table["rows"]] == SHAPES
    assert all(6 <= float(number) <= 5 + COUNT for _, number in table["rows"])
    path = tmp_path / "例.csv"
    pd.DataFrame(table["rows"], columns=["形", "横"]).to_csv(path, index=False)
    done = client.post(
        f"/api/bundles/{view['id']}/predict", json={"source": str(path)}
    )
    assert done.status_code == 201, done.text
    summary = done.json()["summary"]
    assert (summary["rows"], summary["skipped"]) == (3, 0)


def test_many_names(client: TestClient, tmp_path: Path) -> None:
    """
    種類の名前が多ければ始めの 5 つと数を返し, 学習に 1 件も無かった名前は言わないこ
    とを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = [f"印{index}" for index in range(8)]
    folder = write_signs(tmp_path, {"形": names[1:] * 6})
    table = given(client, make(tmp_path, folder, [
        {"op": "label_encode", "columns": ["形"], "categories": names}
    ], {"shape": "形"}))["given_table"]
    assert table["columns"] == [
        {"name": "形", "kind": "name", "names": names[1:6], "count": 7}
    ]
    assert table["rows"] == [[name] for name in names[1:4]]


@pytest.mark.parametrize("to, widths", [
    ("float", [round(1.01 + 0.037 * index, 3) for index in range(80)]),
    ("int", [*range(80)]),
])
def test_range_from_trained_data(
    client: TestClient, tmp_path: Path, to: str, widths: list[float]
) -> None:
    """
    記録に値の範囲が無い数の列では, 学習したデータが残っていて変わっていないときだけ,
    その範囲から例を作ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    to: str
        列を直す型
    widths: list[float]
        列の値

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    run = project / "outputs" / "draw" / "1" / "10-00-00"
    marker = project / "configs" / "default" / "train.yaml"
    for folder in (run, marker.parent):
        folder.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")
    source = write_signs(project, {"横": widths})
    (run / "run.json").write_text(json.dumps({"status": "completed"}))
    (run / "config.yaml").write_text("data: {dataset: dataset}\n")
    bundle = make(
        project, source, [{"op": "cast", "columns": ["横"], "to": to}],
        {"width": "横"}, run / "inference", ranged=False
    )
    # 学習の起動の記録が無ければ, 学習のときのままかが分からない
    view = given(client, bundle)
    entry, description = {"path": str(bundle)}, view["description"]
    assert view["given_table"]["rows"] == []

    file = project / "dataset" / "dataset.yaml"
    (run / "source.yaml").write_text(yaml.safe_dump({"dataset": {
        "path": "dataset", "status": "hashed",
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }}), encoding="utf-8")
    # 保存場所にコピーした推論パッケージは, コピー元の学習からたどる
    copied = shutil.copytree(bundle, tmp_path / "copied")
    for place in (entry, {"path": str(copied), "copied_from": str(bundle)}):
        table = given_table(place, description)
        numbers = [float(cell) for cell, in table["rows"]]
        assert len(numbers) == 3
        assert widths[0] < numbers[0] < numbers[1] < numbers[2] < widths[-1]
        assert to == "float" or all(cell.isdigit() for cell, in table["rows"])

    with file.open("a", encoding="utf-8") as stream:
        stream.write("# 書き出し直した\n")
    table = given_table(entry, description)
    assert table["columns"][0]["kind"] == "number"
    assert table["rows"] == []


@pytest.mark.parametrize("record, numbers", [
    ({"type": "text", "min": 0, "max": 59}, ["15", "30", "44"]),
    ({"type": "text", "min": 0.0, "max": 59.0}, ["14.8", "29.5", "44.2"]),
    ({"type": "text", "min": -0.5, "max": 1.5}, ["0", "0.5", "1"]),
    ({"type": "integer", "min": 0, "max": 59}, ["15", "30", "44"]),
    ({"type": "text", "min": "2024-01-01 00:00:00",
      "max": "2024-02-29 00:00:00"}, []),
    ({"type": "text"}, []),
])
def test_example_numbers(record: dict[str, Any], numbers: list[str]) -> None:
    """
    範囲だけが分かる列の例を, 両端が整数なら整数だけで作ることを確かめる関数

    Parameters
    ----------
    record: dict[str, Any]
        学習したデータの列の記録. 写真と一緒に置いた表の列の型は, 数でも text
    numbers: list[str]
        例に出す値

    Returns
    ----------
    None
    """
    assert example_numbers({**record, "kinds": 60}) == numbers


@pytest.mark.parametrize("trained, reader, told", [
    ("array", "json", True), ("array", "no_such_reader", False),
    ("image", "json", False),
])
def test_value_arrays_are_told(
    trained: str, reader: str, told: bool, client: TestClient,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数値の配列で学習し, 値の配列を読む部品もあるときだけ, 表の代わりに値の配列も渡せる
    と伝えることを確かめる関数

    Parameters
    ----------
    trained: str
        学習に使ったファイルの種類
    reader: str
        値の配列を読む部品とみなすモジュールの名前
    told: bool
        伝えるか
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        部品の名前を差し替える道具

    Returns
    ----------
    None
    """
    folder = write_signs(tmp_path, {"横": range(COUNT)})
    if trained == "array":
        rows = pd.read_csv(folder / "metadata.csv")
        for name in rows["file_name"]:
            (folder / name).unlink()
            values = np.full(PICTURE, 0.5, dtype=np.float32)
            np.save(folder / f"{Path(name).stem}.npy", values)
        rows["file_name"] = rows["file_name"].str.replace(".png", ".npy")
        rows.to_csv(folder / "metadata.csv", index=False)
    monkeypatch.setattr(given_tables, "VALUE_READER", reader)
    table = given(client, make(
        tmp_path, folder, STEPS[1:], {"width": "横"}
    ))["given_table"]
    assert (table["unneeded"], table["arrays"]) == (trained, told)


def test_others_are_not_told(client: TestClient, tmp_path: Path) -> None:
    """
    写真と表の列の両方を使う式, 表で学習した式, 乱数だけから作る式, 読めない推論パッ
    ケージでは, 渡す表の説明が無いことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    roots = [tmp_path / "both", tmp_path / "table"]
    for root in roots:
        root.mkdir()
    folder = write_signs(roots[0], {"横": range(COUNT)})
    both = make(roots[0], folder, STEPS[1:], {"photo": None, "width": "横"})
    file = roots[1] / "表.csv"
    pd.DataFrame({"横": range(COUNT)}).to_csv(file, index=False)
    table = make(roots[1], file, [], {"width": "横"})
    for place in (both, table):
        assert given(client, place)["given_table"] is None
    noise = {"kind": "noise", "formula": {"name": "絵"}}
    for description in (None, noise):
        assert given_table({"path": str(tmp_path)}, description) is None


@pytest.mark.parametrize("steps, record, kind", [
    ([{"op": "cast", "columns": ["a"], "to": "str"},
      {"op": "one_hot", "columns": ["a"]}], {}, "name"),
    ([{"op": "standardize", "state": {"columns": ["a"]}}],
     {"type": "integer"}, "number"),
    ([{"op": "cast", "columns": ["a"], "to": "datetime"}], {}, "date"),
    ([{"op": "datetime_parts", "columns": ["a"]}], {"type": "text"}, "date"),
    ([{"op": "cast", "columns": ["b"], "to": "float"}], {"type": "text"},
     "value"),
])
def test_column_kind(
    steps: list[dict[str, Any]], record: dict[str, Any], kind: str
) -> None:
    """
    列に書くものを, 前処理の手順と学習したデータの記録から決めることを確かめる関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        レシピの手順
    record: dict[str, Any]
        学習したデータの列の記録
    kind: str
        列に書くもの

    Returns
    ----------
    None
    """
    assert column_kind("a", steps, record) == kind
