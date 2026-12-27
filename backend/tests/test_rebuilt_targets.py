"""
目的の値を条件や番号や自作の手順で作り直して学習した量のモデルで, 予測を元の
値の正解や今のやり方と比べず, 同じ単位の値とだけ比べることのテスト
"""

import shutil
from pathlib import Path
from typing import Any

import ml_inference
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_eda import STEPS, Step, load_dataset
from ml_quest import REBUILT_UNIT
from test_api import client  # noqa: F401
from test_measure_rivals import constant_table
from test_measurements import (
    add_model,
    amount_problem,
    amount_rows,
    evaluation_of,
    refused,
)
from test_rival_units import errors_table, spec_of
from verdict_helpers import write_evaluation

from ml_provide import api as api_module
from ml_provide import class_words
from ml_provide.class_words import (
    REBUILT_NEXT,
    REBUILT_REASON,
    answered,
    rebuilt_truth,
)

# 目的の値を変える手順
LOG = {"op": "log", "columns": ["y"]}
ABOVE = {"op": "condition", "column": "y", "compare": ">", "value": 5}
CODE = {"op": "label_encode", "columns": ["y"]}
HALF = {"op": "halved", "columns": ["y"]}
SCALE = {"op": "standardize", "columns": ["y"]}


@pytest.fixture(autouse=True)
def halved_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    値を半分にする自作の手順を, 手順の登録簿に足す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        テストの後に登録簿を戻すための差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setitem(STEPS, "halved", Step(
        name="halved", description="半分にする", params={"columns": "列"},
        fit=None, apply=lambda frame, params, state: frame.assign(**{
            name: frame[name] / 2 for name in params["columns"]
        })
    ))


def add_rebuilt(
    api: TestClient, root: Path, steps: list[dict[str, Any]]
) -> tuple[str, Path]:
    """
    目的の値を変えて学習した推論パッケージと, 正解の列を持つ新しい表を作る
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    steps: list[dict[str, Any]]
        目的の値を変える手順

    Returns
    ----------
    made: tuple[str, Path]
        推論パッケージの id と, 新しい表の場所
    """
    train = amount_rows(12)[["x", "y"]] + 1.0
    train["x"] += 1000.0
    bundle = add_model(api, root, "量", train, {
        "target": "y", "task": "regression", "steps": steps,
    }, [[1.0]], [0.0], constant_table({"平均値": 0.5, "中央値": 0.4}))
    csv = root / "rows.csv"
    amount_rows()[["x", "y"]].assign(
        y=lambda frame: frame["y"] + 1.0
    ).to_csv(csv, index=False)

    return bundle, csv


@pytest.mark.parametrize(("steps", "names"), [
    ([ABOVE], "条件で列を作る"),
    ([CODE], "ラベルエンコード"),
    ([LOG, HALF], "halved"),
    ([HALF, ABOVE], "halved」と「条件で列を作る"),
], ids=["condition", "code", "log-half", "both"])
def test_rebuilt_target_is_not_compared(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], names: str
) -> None:
    """
    元の値の表を推論しても正解と比べず, 結論で理由と次にすることを伝え, 評価
    で測ろうとすると理由を言って断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        目的の値を変える手順
    names: str
        理由に出る手順の名前

    Returns
    ----------
    None
    """
    bundle, csv = add_rebuilt(client, tmp_path, steps)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(csv)})
    assert response.status_code == 201, response.text
    view = response.json()
    reason = REBUILT_REASON.format(target="y", steps=names)
    assert (view["check"], view["has_target"]) == (None, False)
    assert view["brief"]["level"] == "unknown"
    assert view["brief"]["reason"] == reason
    assert view["brief"]["next"] == REBUILT_NEXT
    assert names in refused(client, bundle, evaluation_of(csv))

    # 正解の列の無い表でも, 「正解のある表を渡して」とは案内しない
    bare = tmp_path / "bare.csv"
    pd.read_csv(csv).drop(columns=["y"]).to_csv(bare, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(bare)})
    assert response.json()["brief"]["next"] == REBUILT_NEXT


def test_restorable_target_is_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    元の値に戻せる変え方なら今までどおり正解と比べ, 戻せない変え方でも書き
    出した分割の正解とは比べることを確かめる関数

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
    bundle, csv = add_rebuilt(client, tmp_path / "log", [LOG])
    view = client.post(f"/api/bundles/{bundle}/predict",
                       json={"source": str(csv)}).json()
    assert view["check"]["rows"] == 40

    bundle, csv = add_rebuilt(client, tmp_path / "code", [CODE])
    path = client.get(f"/api/bundles/{bundle}").json()["path"]
    loaded = ml_inference.load_bundle(path)
    assert rebuilt_truth(loaded) is not None
    assert answered(loaded, lambda _: {}, settled=True) == (loaded, {}, None)


def test_saved_result_is_not_compared_again(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単位の違う正解と比べて保存した前の結果も, 結論を出し直すと比べるのを
    やめることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        前の頃の動きへの差し替え

    Returns
    ----------
    None
    """
    bundle, csv = add_rebuilt(client, tmp_path, [ABOVE])
    with monkeypatch.context() as patch:
        patch.setattr(class_words, "rebuilt_truth", lambda _: None)
        patch.setattr(api_module, "rebuilt_truth", lambda _: None)
        saved = client.post(f"/api/bundles/{bundle}/predict",
                            json={"source": str(csv)}).json()
    assert saved["check"]["rows"] == 40
    response = client.post(f"/api/results/{saved['id']}/conclude",
                           json={"rules": {}})
    assert response.status_code == 200, response.text
    view = response.json()
    assert view["check"] is None
    assert view["brief"]["next"] == REBUILT_NEXT


@pytest.mark.parametrize("step", [ABOVE, CODE, HALF],
                         ids=["condition", "code", "half"])
@pytest.mark.parametrize("written", [True, False])
def test_rebuilt_table_is_not_restored(
    client: TestClient, tmp_path: Path,  # noqa: F811
    step: dict[str, Any], written: bool
) -> None:
    """
    作り直した目的の値を標準化して学習した実験で, 評価の表が作り直した値の
    単位なら戻さずに使い, 前処理の後の単位なら作り直した値まで戻すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    step: dict[str, Any]
        目的の値を作り直す手順
    written: bool
        評価の表が作り直した値の単位か (偽なら, 単位を書かない前の表)

    Returns
    ----------
    None
    """
    # 標準化の前の値は, 標準化をかけない同じデータから読む
    made = {}
    for name, steps in (("前", [step]), ("後", [step, SCALE])):
        bundle, _ = add_rebuilt(client, tmp_path / name, steps)
        made[name] = load_dataset(
            tmp_path / name / "量" / "dataset"
        ).frames["train"]["y"].astype(float)
    truth, changed = made["前"], made["後"]
    assert abs(truth.mean() - changed.mean()) > 0.1
    run = tmp_path / "後" / "量" / "run"
    write_evaluation(run, "trivial_test", constant_table({
        "平均値": float((truth if written else changed).mean())
    }))
    if written:
        write_evaluation(run, "target_errors_test",
                         errors_table(REBUILT_UNIT))
    mean = float(truth.mean())
    assert spec_of(client, bundle)["answers"] == [{
        "name": f"常に平均値 ({mean:.4g}) を返すモデル",
        "answer": pytest.approx(mean, rel=1e-5),
    }]


@pytest.mark.parametrize(("step", "compared"), [
    (LOG, True), (ABOVE, False), (CODE, False), (HALF, False),
], ids=["log", "condition", "code", "half"])
def test_rebuilt_target_drops_current(
    client: TestClient, tmp_path: Path,  # noqa: F811
    step: dict[str, Any], compared: bool
) -> None:
    """
    書き出した分割に今のやり方の列が残っていても, 作り直した目的の値とは単位
    が違うので比べず, 元の値に戻せる変え方なら比べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    step: dict[str, Any]
        目的の値を変える手順
    compared: bool
        今のやり方と比べるか

    Returns
    ----------
    None
    """
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    rows = amount_rows(60)[["x", "guess", "y"]]
    rows[["guess", "y"]] = rows[["guess", "y"]].abs()
    bundle = add_model(client, tmp_path, "量", rows, {
        "target": "y", "task": "regression", "steps": [step],
        "split": {"method": "random", "valid": 0.2, "test": 0.4, "seed": 0},
    }, [[0.0, 0.0]], [0.5], constant_table({"中央値": 0.4}))

    # 書き出した分割を選べるように, 推論パッケージを学習の結果の中に置く
    place = tmp_path / "量"
    marker = place / "configs" / "default" / "train.yaml"
    marker.parent.mkdir(parents=True)
    marker.write_text("data: {}\n", encoding="utf-8")
    (place / "run" / "config.yaml").write_text(
        yaml.safe_dump({"data": {"dataset": "dataset"}}), encoding="utf-8"
    )
    path = client.get(f"/api/bundles/{bundle}").json()["path"]
    shutil.copytree(path, place / "run" / "inference")
    made = client.post("/api/bundles", json={
        "path": str(place / "run" / "inference"), "problem": problem,
    })
    assert made.status_code == 201, made.text
    response = client.post(f"/api/bundles/{made.json()['id']}/predict",
                           json={"split": "test"})
    assert response.status_code == 201, response.text
    check = response.json()["check"]
    named = [name for name in check["rival_names"] if "今のやり方" in name]
    assert len(check["rival_names"]) == 1 + int(compared)
    assert len(named) == int(compared)
