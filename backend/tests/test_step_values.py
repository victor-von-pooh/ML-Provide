"""
ロボットの実演から学んだ何歩分かの操作の結果を, 歩と操作の名前の付いた列で受け取れ
るかを確認するテスト
"""
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_formula_inputs import infer
from test_formula_values import client, layer

from ml_provide.step_values import csv_parts

# まとめて出す歩数と, 1 歩の操作の名前
STEPS, NAMES = 3, ["dx", "手首 角度"]
COLUMNS = [f"{step} 歩先の {name}" for step in (1, 2, 3) for name in NAMES]
ACTIONS = [f"action_{step}_{name}" for step in range(STEPS) for name in NAMES]

__all__ = ["client"]


def predicted(
    client: TestClient, root: Path, actions: list[str]
) -> dict[str, Any]:
    """
    1 つの状態から 3 x 2 の並びを求める推論の結果を作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        作業のディレクトリ
    actions: list[str]
        学習の表の, 状態のほかの列

    Returns
    ----------
    result: dict[str, Any]
        結果のまとめ
    """
    table = pd.DataFrame({"state_x": np.linspace(-1.0, 1.0, 12)})
    for place, name in enumerate(actions):
        table[name] = table["state_x"] * place + 0.5
    table.to_csv(root / "robot.csv", index=False)
    result_id = infer(client, root, root / "robot.csv", {
        "inputs": {"x": {"shape": [2, 1], "dtype": "float32",
                         "source": "state_x"}},
        "models": {"g": {"spec": layer((1,), (STEPS, len(NAMES))),
                         "inputs": ["x"]}},
        "outputs": {"value": {"shape": [2, STEPS, len(NAMES)],
                              "dtype": "float32"}},
    })
    result: dict[str, Any] = client.get(f"/api/results/{result_id}").json()

    return result


def arrays_of(client: TestClient, result_id: str, rows: list[int]) -> Any:
    """
    行の出力の配列を, 1 件 1 行に並べて返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result_id: str
        結果の id
    rows: list[int]
        行の位置

    Returns
    ----------
    values: Any
        (行の数, 歩数 x 操作の数) の配列
    """
    values = np.stack([
        np.load(io.BytesIO(client.get(
            f"/api/results/{result_id}/artifacts/{row}/file"
        ).content)).reshape(-1) for row in rows
    ])

    return values


def test_steps_become_columns(client: TestClient, tmp_path: Path) -> None:
    """
    画面の行と CSV に, 1 歩先の全ての操作, 2 歩先の全ての操作, の順の列が付き, 値が
    配列のファイルと同じになることを確かめる関数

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
    result = predicted(client, tmp_path, ACTIONS)
    assert result["step_values"] == {
        "steps": STEPS, "names": NAMES, "columns": COLUMNS
    }
    place = f"/api/results/{result['id']}"
    plain = client.get(f"{place}/rows", params={"limit": 4}).json()
    assert not set(COLUMNS) & set(plain["columns"])
    shown = client.get(
        f"{place}/rows", params={"offset": 3, "limit": 4, "steps": True}
    ).json()
    assert shown["columns"] == [*plain["columns"], *COLUMNS]
    assert np.allclose(
        [[row[name] for name in COLUMNS] for row in shown["rows"]],
        arrays_of(client, result["id"], [3, 4, 5, 6]), atol=1e-6
    )

    # CSV は全ての件. 何度かに分けて作っても同じ中身になる
    given = client.get(f"{place}/download")
    assert given.headers["content-disposition"] == (
        f'attachment; filename="predictions-{result["id"]}.csv"'
    )
    table = pd.read_csv(io.BytesIO(given.content), encoding="utf-8-sig")
    assert list(table) == [*result["columns"], *COLUMNS]
    assert np.allclose(table[COLUMNS],
                       arrays_of(client, result["id"], [*range(12)]))
    folder = next(tmp_path.rglob("predictions.csv")).parent
    parts = [*csv_parts(folder, {"step_values": result["step_values"]}, 5)]
    assert len(parts) == 3 and b"".join(parts) == given.content


def test_received_table_can_be_given(
    client: TestClient, tmp_path: Path
) -> None:
    """
    受け取った CSV をまた渡すと, 新しい値だけの列になり, 推論しなかった行の値は空に
    なることを確かめる関数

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
    result = predicted(client, tmp_path, ACTIONS)
    table = pd.read_csv(io.BytesIO(
        client.get(f"/api/results/{result['id']}/download").content
    ), encoding="utf-8-sig")
    again = table[["state_x", *COLUMNS]].copy()
    again.loc[1, "state_x"] = np.nan
    again[COLUMNS] = 100.0
    again.to_csv(tmp_path / "again.csv", index=False)
    done = client.post(
        f"/api/bundles/{result['bundle_id']}/predict",
        json={"source": str(tmp_path / "again.csv")}
    ).json()
    assert done["summary"]["skipped"] == 1
    made = pd.read_csv(io.BytesIO(
        client.get(f"/api/results/{done['id']}/download").content
    ), encoding="utf-8-sig")
    assert [name for name in made if "歩先" in name] == COLUMNS
    assert made.loc[1, COLUMNS].isna().all()
    kept = [0, *range(2, 12)]
    assert np.allclose(made.loc[kept, COLUMNS], table.loc[kept, COLUMNS])


@pytest.mark.parametrize("actions", [
    ["heat", "width"], ACTIONS[:4], [*ACTIONS, "action_3_dx"],
    [*ACTIONS[:4], "action_2_dx", "action_2_dy"],
    [name.replace("action_2", "action_4") for name in ACTIONS]
])
def test_other_arrays_have_no_columns(
    client: TestClient, tmp_path: Path, actions: list[str]
) -> None:
    """
    学習の表の操作の列と形の合わない並びには, 操作の名前を付けないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    actions: list[str]
        学習の表の, 状態のほかの列

    Returns
    ----------
    None
    """
    result = predicted(client, tmp_path, actions)
    assert result["step_values"] is None
    place = f"/api/results/{result['id']}"
    shown = client.get(f"{place}/rows", params={"steps": True}).json()
    text = client.get(f"{place}/download").content.decode("utf-8-sig")
    assert "歩先" not in "".join(shown["columns"]) + text


def test_lost_arrays_are_told(client: TestClient, tmp_path: Path) -> None:
    """
    配列のファイルが無いか壊れているとき, 途中まで受け取る前に伝えることを確かめる
    関数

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
    result = predicted(client, tmp_path, ACTIONS)
    place = f"/api/results/{result['id']}"
    folder = next(tmp_path.rglob("artifacts"))
    (folder / "000002.npy").write_bytes(b"")
    broken = client.get(f"{place}/rows", params={"steps": True})
    assert broken.status_code == 400
    assert broken.json()["detail"] == (
        "結果の配列のファイル 000002.npy を読めません。推論し直してください。"
    )
    (folder / "000002.npy").unlink()
    for given in (client.get(f"{place}/download"),
                  client.get(f"{place}/rows", params={"steps": True})):
        assert given.status_code == 400
        assert given.json()["detail"] == (
            "結果の配列のファイルが 1 件分ありません (000002.npy など)。推論し直"
            "してください。"
        )
    assert client.get(f"{place}/rows").status_code == 200
