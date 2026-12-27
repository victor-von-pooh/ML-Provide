"""
数値の配列の推論パッケージ (出力の形 array) の, 予測の値の単位のテスト

チャンネルは 2 つで, 単位を大きく変える (300 前後と 0.01 前後). 1 つだと,
元の単位に戻す軸やチャンネルを間違えても正しく見えるため
"""
import io
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data

from ml_provide import api, value_units
from ml_provide.app import create_app
from ml_provide.briefs import (
    OUTPUT_REFERENCE,
    OUTPUT_UNCOMPARED,
    TRUTH_REFERENCE,
    unscaled_brief,
)
from ml_provide.value_units import (
    NEEDLESS_SCALE,
    UNIT_NOTES,
    with_value_unit,
)

# テストで使うトークン
TOKEN = "test-token"

# 1 件の縦と横 (違う数にして, 軸の取り違えに気付けるようにする)
HEIGHT, WIDTH = 6, 5

# チャンネルごとの中心と幅
CENTERS = np.array([300.0, 0.0])
SCALES = np.array([20.0, 0.01])

# モデルの出力のずれ (標準化した値で, チャンネルごと)
SHIFTS = np.array([0.5, -1.0])


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きのクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def fields(count: int, seed: int) -> np.ndarray:
    """
    単位の違う 2 チャンネルの場を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    values: np.ndarray
        (件数, 2, 縦, 横) の float32
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, 2, HEIGHT, WIDTH))
    values = CENTERS[:, None, None] + SCALES[:, None, None] * noise

    return values.astype(np.float32)


def write_parts(root: Path, last: bool = False) -> dict[str, str]:
    """
    推論パッケージの元になる, モデルの定義, データセット, 重みを書く関数

    正解は入力と同じ場にし, モデルは標準化した入力に, チャンネルごとに違う
    ずれを足して返す. 正しいチャンネルの幅で戻せば, 誤差はずれと幅の積になる

    Parameters
    ----------
    root: Path
        書くディレクトリ
    last: bool = False
        チャンネルを最後の軸に置くか (省くと先頭)

    Returns
    ----------
    parts: dict[str, str]
        推論パッケージを作る API の spec, dataset, weights
    """
    root.mkdir(parents=True, exist_ok=True)
    values = fields(24, 0)
    if last:
        values = np.moveaxis(values, 1, -1)
    np.savez(root / "fields.npz", x=values, y=values)
    recipe = {
        "target": "target", "task": "regression", "steps": [],
        "item_steps": [{"op": "standardize_array"}],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "fields.npz"), recipe, root / "dataset")

    # 幅 1 の畳み込みで, 入力をそのまま通してずれだけを足す
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 2, HEIGHT, WIDTH]}},
        "nodes": {
            "shift": {"unit": "nn.Conv2d",
                      "params": {"in_channels": 2, "out_channels": 2,
                                 "kernel_size": 1},
                      "inputs": "x"},
        },
        "outputs": {"y": "shift"},
    }
    (root / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    torch.save({"nodes.shift.weight": torch.eye(2)[:, :, None, None],
                "nodes.shift.bias": torch.tensor(SHIFTS).float()},
               root / "w.pt")
    parts = {"spec": str(root / "model.yaml"), "dataset": str(root / "dataset"),
             "weights": str(root / "w.pt")}

    return parts


def create(
    client: TestClient, parts: dict[str, str], scale: Any, name: str = "m"
) -> dict[str, Any]:
    """
    推論パッケージを作る画面と同じ API で, 推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    parts: dict[str, str]
        write_parts の値
    scale: Any
        target_scale (train, チャンネルごとの center と scale, None)
    name: str = "m"
        推論パッケージの名前

    Returns
    ----------
    bundle: dict[str, Any]
        登録した推論パッケージ
    """
    response = client.post("/api/bundles/create", json={
        **parts, "name": name, "form": "array", "target_scale": scale
    })
    assert response.status_code == 201, response.text
    bundle: dict[str, Any] = response.json()

    return bundle


def infer(
    client: TestClient, bundle: dict[str, Any], source: Path,
    options: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    推論して結果を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: dict[str, Any]
        推論パッケージ
    source: Path
        推論するデータ
    options: Optional[dict[str, Any]] = None
        読み込みの設定

    Returns
    ----------
    result: dict[str, Any]
        結果
    """
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(source), "options": options}
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()

    return result


def predicted(
    client: TestClient, result: dict[str, Any], row: int
) -> np.ndarray:
    """
    結果の行の, 書き出した予測の配列を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    result: dict[str, Any]
        結果
    row: int
        行の位置

    Returns
    ----------
    values: np.ndarray
        予測 (学習のデータと同じ軸の並び)
    """
    response = client.get(f"/api/results/{result['id']}/artifacts/{row}/file")
    assert response.status_code == 200, response.text
    values: np.ndarray = np.load(io.BytesIO(response.content))

    return values


def learned(client: TestClient, place: Path) -> dict[str, Any]:
    """
    作る画面で選んだ場所の, 学習の記録から分かる正解の標準化を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    place: Path
        実験のフォルダか重みのファイル

    Returns
    ----------
    found: dict[str, Any]
        API の array_scale
    """
    response = client.get(
        "/api/experiments/verdict", params={"path": str(place)}
    )
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()["array_scale"]

    return found


def write_run(
    root: Path, parts: dict[str, str], scale: Any, correct: int = 95
) -> Path:
    """
    学習のコードが残す実験のフォルダ (重み, 比べる相手との評価, 中の推論
    パッケージの説明) を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    parts: dict[str, str]
        write_parts の値
    scale: Any
        実験の中の推論パッケージが持つ target_scale
    correct: int = 95
        評価の 100 件のうち, モデルが正解した件 (比べる相手は 40 件)

    Returns
    ----------
    run: Path
        実験のフォルダ
    """
    run = root / "outputs" / "fields" / "2026-01-01" / "00-00-00"
    (run / "inference").mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    (run / "final_model.pt").write_bytes(Path(parts["weights"]).read_bytes())
    (run / "inference" / "inference.yaml").write_text(yaml.safe_dump({
        "output": {"form": "array"}, "model": {"target_scale": scale},
    }), encoding="utf-8")
    (run / "evaluations").mkdir()
    (run / "evaluations" / "trivial_test.json").write_text(json.dumps({
        "name": "trivial_test", "split": "test", "kind": "table", "x": None,
        "columns": ["rows", "correct", "trivial_correct", "trivial_answer"],
        "rows": [{"rows": 100, "correct": correct, "trivial_correct": 40,
                  "trivial_answer": "平均"}],
        "description": None, "baseline": "いつも平均", "guard": False,
        "epoch": 1, "created_at": "2026-01-01T09:00:00+09:00",
    }), encoding="utf-8")

    return run


@pytest.mark.parametrize("last", [False, True])
def test_scale_is_restored_by_channel(
    tmp_path: Path, client: TestClient, last: bool
) -> None:
    """
    学習用の正解から戻した予測が, チャンネルごとの元の単位になることを,
    チャンネルが先頭の軸の配列と, 最後の軸の配列で確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    last: bool
        チャンネルを最後の軸に置くか

    Returns
    ----------
    None
    """
    parts = write_parts(tmp_path / "parts", last)
    described = client.get(
        "/api/datasets/describe", params={"path": parts["dataset"]}
    ).json()
    assert described["array_target"] == {
        "name": "y", "shape": [2, HEIGHT, WIDTH], "channels": ["y0", "y1"]
    }

    bundle = create(client, parts, "train")
    assert bundle["value_unit"] == "original"
    assert bundle["unit_note"] is None
    values = fields(5, 1)
    placed = np.moveaxis(values, 1, -1) if last else values
    np.savez(tmp_path / "test.npz", x=placed, y=placed)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "original"
    assert result["unit_note"] is None

    # 正解と入力は同じ場なので, 差はチャンネルごとのずれと幅の積になる
    scale = yaml.safe_load(
        (Path(bundle["path"]) / "inference.yaml").read_text(encoding="utf-8")
    )["model"]["target_scale"]["scale"]
    assert scale == pytest.approx(SCALES, rel=0.2)
    diff = predicted(client, result, 2) - placed[2]
    for channel in (0, 1):
        part = diff[..., channel] if last else diff[channel]
        shift = SHIFTS[channel] * scale[channel]
        assert part == pytest.approx(
            np.full((HEIGHT, WIDTH), shift), rel=0.02, abs=abs(shift) * 0.02
        )
    assert any("RMSE は" in point for point in result["brief"]["points"])
    # 結論には, 単位の違いに気付ける値の範囲を, チャンネルごとに残す
    assert any(
        "予測の値の範囲は、y0 が" in text for text in result["sentences"]
    )


def test_written_scale_is_used_in_channel_order(
    tmp_path: Path, client: TestClient
) -> None:
    """
    画面で書いた, チャンネルの順の中心と幅で戻すことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    bundle = create(client, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    assert bundle["value_unit"] == "original"
    values = fields(3, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    high, low = predicted(client, result, 0)
    assert high.mean() == pytest.approx(310, abs=20)
    assert np.abs(low).max() < 0.1


def test_unscaled_prediction_is_warned(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化して学習した実験から, 元の単位に戻さずに作った推論パッケージと結果
    に, 標準化されたままの値だという注意が出て, 正解と比べた数を使わない
    ことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": CENTERS.tolist(), "scale": SCALES.tolist()
    })
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "standardized"
    assert bundle["unit_note"] == UNIT_NOTES["standardized"]
    assert "標準化されたままの値" in bundle["unit_note"]["text"]
    # 直し方は, 押すボタンと選ぶ欄の名前まで書く
    for name in ("推論パッケージを足す", "学習の結果から作る", "予測の値の単位"):
        assert f"「{name}」" in bundle["unit_note"]["next"]

    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "standardized"
    assert result["unit_note"] == UNIT_NOTES["standardized"]
    # 学習のときの評価が良くても, 値を使えないので判定できないにする
    brief = result["brief"]
    assert result["experiment_verdict"]["level"] == "good"
    assert (brief["verdict"], brief["level"]) == ("unknown", "unknown")
    assert brief["reason"].startswith("予測が標準化されたままの値なので")
    assert "「予測の値の単位」" in brief["next"]
    assert not any("RMSE は" in point for point in brief["points"])

    # 単位を残す前に推論した結果も, 推論パッケージから見分ける
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    assert meta.pop("value_unit") == "standardized"
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    again = client.get(f"/api/results/{result['id']}").json()
    assert again["value_unit"] == "standardized"
    assert again["brief"]["level"] == "unknown"
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["level"] == "unknown"


def test_unscaled_result_is_not_judged_by_training(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化されたままの予測の判定を灰にした結果では, 正解の配列が無くても形が
    違っても, 学習のときの評価で判定したとは言わず, その数を判定に使った数に
    しないことを確かめる関数. 学習のときの評価が比べる相手に負けていれば, 赤の
    ままにし, 判定に使ったと言う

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
    parts = write_parts(tmp_path / "parts")
    scale = {"center": CENTERS.tolist(), "scale": SCALES.tolist()}
    values = fields(4, 1)
    for name, truth in (("none", {}), ("shape", {"y": values[..., :3]}),
                        ("same", {"y": values})):
        np.savez(tmp_path / f"{name}.npz", x=values, **truth)

    briefs = {}
    for level, correct in (("good", 95), ("bad", 10)):
        run = write_run(tmp_path / level, parts, scale, correct)
        bundle = create(client, {**parts, "weights": str(run)}, None, level)
        for name in ("none", "shape", "same"):
            result = infer(client, bundle, tmp_path / f"{name}.npz")
            assert result["experiment_verdict"]["level"] == level
            briefs[level, name] = result["brief"]

    for (level, name), brief in briefs.items():
        text = "\n".join([brief["reason"], *brief["points"]])
        roles = [item["role"] for item in brief["measures"]]
        assert brief["points"][0].startswith("予測が標準化されたままの値なので")
        assert brief["next"] == UNIT_NOTES["standardized"]["next"]
        if name != "same":
            assert "正解と比べていません" in text
        if level == "good":
            assert brief["level"] == "unknown"
            assert TRUTH_REFERENCE not in text and "basis" not in brief
            assert roles and set(roles) == {"other"}
        else:
            assert (brief["level"], brief["verdict"]) == ("bad", "unreliable")
            assert not brief["reason"].startswith("予測が標準化された")
            assert (TRUTH_REFERENCE in text) == (name != "same")
            assert roles[0] == "basis"

    # 正解と比べた記録の無い前の結果の, 学習のときの評価で判定したという文
    old = {"level": "good", "points": [OUTPUT_REFERENCE], "next": "a"}
    found = unscaled_brief(old, {"value_unit": "standardized"})
    assert found["points"][1:] == [OUTPUT_UNCOMPARED]


def test_result_opens_without_the_unit(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単位を残す前に推論した結果で, 単位を見分けるときにエラーになっても, 結果の
    画面と一覧を開けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    bundle = create(client, write_parts(tmp_path / "parts"), "train")
    values = fields(3, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    del meta["value_unit"]
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    asked = []

    def broken(*given: Any) -> None:
        """
        単位を見分ける関数の代わりに, エラーにする関数

        Parameters
        ----------
        given: Any
            元の関数の引数
        """
        asked.append(given)
        raise RuntimeError("壊れた記録")

    monkeypatch.setattr(value_units, "value_unit", broken)
    opened = client.get(f"/api/results/{result['id']}")
    assert opened.status_code == 200 and asked
    assert (opened.json()["value_unit"], opened.json()["unit_note"]) == (
        None, None
    )
    listed = client.get("/api/results")
    assert [item["id"] for item in listed.json()] == [result["id"]]


def test_unknown_training_is_noted(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化して学習したかが分からない推論パッケージでは, 言い切らずに断り,
    正解と比べた数は残すことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    bundle = create(client, parts, None)
    assert bundle["value_unit"] == "unsure"
    assert bundle["unit_note"] == UNIT_NOTES["unsure"]
    assert "標準化して学習したモデルなら" in bundle["unit_note"]["text"]
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    points = result["brief"]["points"]
    assert points[0] == UNIT_NOTES["unsure"]["text"]
    assert any("RMSE は" in point for point in points)


def test_plain_training_needs_no_note(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化せずに学習した実験 (平均 0 と標準偏差 1 を渡す学習のコード) から,
    戻さずに作った推論パッケージは, 元の単位の値として扱い, 注意を出さない
    ことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": [0.0, 0.0], "scale": [1.0, 1.0]
    })
    assert learned(client, run)["state"] == "plain"
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "original"
    assert bundle["unit_note"] is None
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["value_unit"] == "original"
    assert result["unit_note"] is None
    # 学習のときの評価の判定をそのまま使い, 正解と比べた数も出す
    assert result["brief"]["level"] == "good"
    assert any("RMSE は" in point for point in result["brief"]["points"])


def test_plain_training_is_not_restored(
    tmp_path: Path, client: TestClient
) -> None:
    """
    標準化せずに学習したと分かっている実験から, 戻す値を付けて作ろうとすると,
    理由と直し方を伝えて断り, 何も残さないことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    plain = {"center": [0.0, 0.0], "scale": [1.0, 1.0]}
    run = write_run(tmp_path, parts, plain)
    body = {**parts, "weights": str(run), "name": "m", "form": "array"}
    for scale in ("train", {"center": CENTERS.tolist(),
                            "scale": SCALES.tolist()}):
        response = client.post(
            "/api/bundles/create", json={**body, "target_scale": scale}
        )
        assert response.status_code == 400
        assert response.json()["detail"] == NEEDLESS_SCALE
    assert client.get("/api/bundles").json() == []
    assert not list((tmp_path / "home").glob("bundles/*"))

    # 値の変わらない 0 と 1 は, 学習のコードと同じ書き方なので断らない
    bundle = create(client, {**parts, "weights": str(run)}, plain)
    assert bundle["value_unit"] == "original"


def test_needlessly_restored_bundle_is_warned(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    標準化せずに学習したモデルに戻す値を付けた推論パッケージ (断る前に作った
    ものなど) では, 元の単位と言わずに注意と直し方を出し, 正解と比べた数を
    出さず, 判定しないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    parts = write_parts(tmp_path / "parts")
    run = write_run(tmp_path, parts, {
        "center": [0.0, 0.0], "scale": [1.0, 1.0]
    })
    monkeypatch.setattr(api, "needless_scale", lambda *_: False)
    bundle = create(client, {**parts, "weights": str(run)}, "train")
    assert bundle["value_unit"] == "rescaled"
    assert bundle["unit_note"] == UNIT_NOTES["rescaled"]
    values = fields(4, 1)
    np.savez(tmp_path / "test.npz", x=values, y=values)
    result = infer(client, bundle, tmp_path / "test.npz")
    assert result["unit_note"] == UNIT_NOTES["rescaled"]
    brief = result["brief"]
    assert result["experiment_verdict"]["level"] == "good"
    assert brief["level"] == "unknown"
    assert brief["reason"].startswith("標準化せずに学習したモデルの予測に")
    assert brief["next"] == UNIT_NOTES["rescaled"]["next"]
    assert not any("RMSE は" in point for point in brief["points"])


def test_other_outputs_are_left_alone(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数値の配列でない推論パッケージと結果には, 値の単位も注意も付かず, 要約も
    元のままなことを確かめる関数. 一覧では, 単位を見分けるためのファイルも
    読まない (推論パッケージが多いと, 一覧が遅くなるため)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    asked: list[Any] = []
    monkeypatch.setattr(api, "bundle_unit", asked.append)
    added = client.post("/api/samples").json()
    assert len(client.get("/api/bundles").json()) == len(added)
    assert asked == []
    assert {"class", "value"} <= {
        bundle["description"]["output"]["form"] for bundle in added
    }
    for bundle in added:
        assert (bundle["value_unit"], bundle["unit_note"]) == (None, None)
        result = infer(client, bundle, Path(bundle["sample_input"]))
        assert (result["value_unit"], result["unit_note"]) == (None, None)

    # 値の単位を持たない中身は, 同じものをそのまま返す
    brief = {"level": "good", "points": ["a"], "next": "b"}
    assert unscaled_brief(brief, {}) is brief
    assert unscaled_brief(brief, {"value_unit": "original"}) is brief
    for form in ("value", "class", "image", "text", None):
        meta = {"output_form": form, "bundle": {"path": str(tmp_path)}}
        assert with_value_unit(meta, None) is meta


def test_learned_scale_is_read_from_the_run(
    tmp_path: Path, client: TestClient
) -> None:
    """
    作る画面で選んだ実験の記録から, 標準化して学習したかと, 使った値を返す
    ことを確かめる関数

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
    parts = write_parts(tmp_path / "parts")
    unknown = {"state": "unknown", "center": None, "scale": None}

    # 標準化して学習した実験は, フォルダでも重みのファイルでも, 使った値まで
    scale = {"center": CENTERS.tolist(), "scale": SCALES.tolist()}
    run = write_run(tmp_path / "scaled", parts, scale)
    for place in (run, run / "final_model.pt"):
        assert learned(client, place) == {"state": "scaled", **scale}

    # 1 つでも標準化したチャンネルがあれば, 標準化した実験
    part = {"center": [0.0, 0.0], "scale": [1.0, 0.01]}
    run = write_run(tmp_path / "part", parts, part)
    assert learned(client, run) == {"state": "scaled", **part}

    # 戻す値を渡していない実験は, 標準化しなかったとは言い切らない
    run = write_run(tmp_path / "unstated", parts, None)
    assert learned(client, run) == {**unknown, "state": "unstated"}
    bundle = create(client, {**parts, "weights": str(run)}, None)
    assert bundle["value_unit"] == "unsure"

    # 記録の無い重み, 無い場所, 読めない値, 配列でない推論パッケージの実験
    assert learned(client, Path(parts["weights"])) == unknown
    assert learned(client, tmp_path / "none") == unknown
    for number, broken in enumerate((
        {"center": [0.0], "scale": [1.0, 1.0]}, {"center": 0.0, "scale": 1.0},
        {"center": ["a"], "scale": [1.0]}, "train",
    )):
        run = write_run(tmp_path / f"broken{number}", parts, broken)
        assert learned(client, run) == unknown
    (run / "inference" / "inference.yaml").write_text(yaml.safe_dump({
        "output": {"form": "value"}, "model": {"target_scale": scale},
    }), encoding="utf-8")
    assert learned(client, run) == unknown


def test_missing_truth_points_to_no_absent_field(
    tmp_path: Path, client: TestClient
) -> None:
    """
    正解の名前が学習のときと違うファイルの結果で, 比べていない理由と,
    画面に無い欄を指さない直し方を出すことを確かめる関数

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
    values = fields(3, 1)
    np.savez(tmp_path / "renamed.npz", x=values, truth=values)
    result = infer(client, bundle, tmp_path / "renamed.npz")
    points = [
        point for point in result["brief"]["points"]
        if "正解と比べていません" in point
    ]
    assert len(points) == 1
    assert "保存し直してください。" in points[0]
    assert "読み込みの設定" not in points[0]


def test_dataset_without_array_target(
    tmp_path: Path, client: TestClient
) -> None:
    """
    正解が数値の配列でないデータセットの説明は array_target が空なことを
    確かめる関数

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
    (tmp_path / "dataset.yaml").write_text(json.dumps({
        "format_version": 1, "kind": "table", "target": "price"
    }), encoding="utf-8")
    described = client.get(
        "/api/datasets/describe", params={"path": str(tmp_path)}
    ).json()
    assert described["array_target"] is None
