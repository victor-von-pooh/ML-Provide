import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import Data, describe_groups
from ml_modelcontrol import (
    LICENSE_STATUS_NAMES,
    UNKNOWN_REASON_NAMES,
    UNKNOWN_REASON_STEPS,
    register_unit,
)
from ml_quest import example_problem
from PIL import Image
from samples import FORECAST_SAMPLE, READY_SAMPLE
from torch import nn

import ml_provide.problems as problems_module
from ml_provide.app import create_app

# テストで使うトークン
TOKEN = "test-token"

# ダミーの出どころの種類の名前の表と前処理
CLASSES = ["cat", "dog", "bird"]
PREPROCESS = {
    "resize": 10, "crop": 8, "interpolation": "bilinear",
    "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
}

# ダミーの出どころの重みのファイルの名前
FILE = "tiny-0123abcd.pth"

# ダミーのライセンスの情報 (pretrained_info の形. ネットワークを使わない)
LICENSE = {
    "unit": "test.ProvideReadyNet", "model": "tiny", "hub_id": None,
    "revision": None, "pinned_revision": None, "license": None,
    "status": "unknown", "redistributable": False, "gated": False,
    "alert": True, "message": "ライセンスを確認してください",
    "source": "テストの情報", "url": None,
}


class ProvideReadyNet(nn.Module):
    def __init__(self, name: str = "tiny", weights: str = "V1"):
        # 親クラスのコンストラクタを呼び出す
        super().__init__()

        # 出どころの重み (チャンネルの平均をそのまま種類の logit に)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3, 3)
        with torch.no_grad():
            self.fc.weight.copy_(torch.eye(3) * 4.0)
            self.fc.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        チャンネルの平均から種類の logit を求める関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 3, 高さ, 幅) の画像

        Returns
        ----------
        out: torch.Tensor
            (件数, 3) の logit
        """
        # 平均して全結合
        out = self.fc(self.flatten(self.pool(x)))

        return out


register_unit(ProvideReadyNet, name="test.ProvideReadyNet", overwrite=True)


def tiny_weights(model: str, weights: str) -> dict[str, Any]:
    """
    ダミーの出どころの重みの説明を返す関数

    Parameters
    ----------
    model: str
        モデルの名前
    weights: str
        重みの名前 (DEFAULT は V1 に直す)

    Returns
    ----------
    found: dict[str, Any]
        READY_LIBRARIES の関数の結果の形
    """
    # 名前は 1 つだけ
    chosen = "V1" if weights == "DEFAULT" else weights
    if model != "tiny" or chosen != "V1":
        raise ValueError(f"{model} の重みに {weights} がありません (重み: V1)")
    found = {
        "unit": "test.ProvideReadyNet",
        "params": {"name": model, "weights": chosen},
        "classes": list(CLASSES), "input": "image",
        "preprocess": dict(PREPROCESS),
        "url": f"https://example.com/{FILE}", "file": FILE,
    }

    return found


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """
    ダミーの出どころを足し, 一時ディレクトリを保存場所にしたクライアントを
    作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    client: Iterator[TestClient]
        トークン付きのクライアント
    """
    # 出どころと重みの保存場所を差し替える (ネットワークを使わない)
    monkeypatch.setitem(ml_inference.READY_LIBRARIES, "test", tiny_weights)
    hub = torch.hub.get_dir()
    torch.hub.set_dir(str(tmp_path / "hub"))
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})
    yield client
    torch.hub.set_dir(hub)


def write_images(folder: Path) -> Path:
    """
    赤, 緑, 青の画像と読めないファイルを書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    # 大きさの違う 3 枚と, 壊れた 1 枚
    folder.mkdir()
    for index, (name, size) in enumerate(
        [("a_red", (20, 12)), ("b_green", (9, 30)), ("c_blue", (10, 10))]
    ):
        array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        array[:, :, index] = 255
        Image.fromarray(array).save(folder / f"{name}.png")
    (folder / "d_broken.png").write_bytes(b"not an image")

    return folder


def create_ready(client: TestClient, root: Path) -> Any:
    """
    ダミーの出どころの既製のモデルの推論パッケージを ML-Inference で作り,
    場所で登録する関数 (前に作った推論パッケージを読む場合)

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        推論パッケージを作るディレクトリ (root / "ready" に作る)

    Returns
    ----------
    response: Any
        登録の応答
    """
    # 重みはコピーせず, ライセンスの情報とハッシュ値を持つ推論パッケージ
    place = root / "ready"
    ml_inference.make_ready_bundle(
        place, "tiny", "V1", library="test", name="tiny",
        license=dict(LICENSE)
    )
    response = client.post("/api/bundles", json={"path": str(place)})

    return response


def test_ready_bundle_flow(tmp_path: Path, client: TestClient) -> None:
    """
    前に作った既製のモデルの推論パッケージを登録すると, 説明と重みの保存場所の
    有無を出し, 画像から種類の名前と確信度を推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 場所で登録 (重みはコピーせず, ライセンスの警告とハッシュ値を持つ)
    response = create_ready(client, tmp_path)
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["managed"] is False
    description = view["description"]
    assert description["kind"] == "ready"
    assert description["classes"] == CLASSES
    ready = description["ready"]
    assert ready["license"]["alert"] is True
    assert ready["weights_cached"] is False
    record = description["pretrained"][0]
    assert record["place"] == "source"
    assert len(record["sha256"]) == 64
    assert any("出どころから読み" in note for note in description["notes"])

    # 重みのライセンスのまとめ: 分類の名前, 分からない理由, 確認の手順,
    # クレジットの例 (保存場所の分からない出どころは無い)
    [entry] = description["licenses"]
    assert entry["trained"] is False
    assert entry["status_name"] == LICENSE_STATUS_NAMES["unknown"]
    assert entry["reason"] == UNKNOWN_REASON_NAMES["not_read"]
    assert entry["steps"] == UNKNOWN_REASON_STEPS["not_read"]
    assert entry["name"] == "test の tiny (重み V1)"
    assert entry["credit"] is None

    # 保存場所に重みのファイルを置くと, キャッシュした説明でも置いたと出す
    place = Path(ready["weights_file"])
    assert place.name == FILE
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_bytes(b"weights")
    again = client.get(f"/api/bundles/{view['id']}").json()
    assert again["description"]["ready"]["weights_cached"] is True

    # 画像のディレクトリを推論 (読めない画像は理由を付けて飛ばす)
    images = write_images(tmp_path / "images")
    response = client.post(
        f"/api/bundles/{view['id']}/predict",
        json={"source": str(images), "rules": {"min_confidence": None}},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["kind"] == "ready"
    # (結果にも推論したときのライセンスのまとめを残す)
    shown = client.get(f"/api/results/{result['id']}").json()
    assert shown["licenses"] == description["licenses"]
    assert result["summary"]["predicted"] == 3
    assert result["summary"]["skipped"] == 1
    rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
    predicted = {row["path"]: row for row in rows if row["status"] == "ok"}
    assert [
        predicted[name]["prediction"] for name in sorted(predicted)
    ] == CLASSES
    assert all(0.5 < row["confidence"] <= 1 for row in predicted.values())

    # 意思決定は使えない (データセットと予測誤差の記録が無い)
    response = client.post(
        f"/api/bundles/{view['id']}/predict",
        json={"source": str(images), "decision": {"type": "triage"}},
    )
    assert response.status_code == 400
    response = client.post(f"/api/results/{result['id']}/explain")
    assert response.status_code == 400

    # 場所で登録した推論パッケージは, 消しても登録を外すだけ
    folder = Path(view["path"])
    assert client.delete(f"/api/bundles/{view['id']}").status_code == 204
    assert folder.exists()


# 作り方が既製のモデルをそのままの問題の設定の見本
READY_EXAMPLE = READY_SAMPLE


def test_ready_problem_link(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    既製のモデルの推論パッケージに問題の設定をつなぐと, 結論の決め方が既定になり,
    意思決定は使えないと書き, 決めておいた重みとの食い違いを出すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        受け渡しの結論の決め方の差し替え

    Returns
    ----------
    None
    """
    # 骨組みと同じく, 問題の設定を持つプロジェクトの中に推論パッケージを作って登録
    project = tmp_path / "project"
    ml_quest.save_problem(example_problem(READY_EXAMPLE), project)
    ml_inference.make_ready_bundle(
        project / "outputs" / "inference", "tiny", "V1", library="test",
        conclusion={"min_confidence": 0.5}
    )
    response = client.post(
        "/api/bundles", json={"path": str(project / "outputs" / "inference")}
    )
    assert response.status_code == 201, response.text
    bundle_id = response.json()["id"]

    # つないでいなければ, 上のディレクトリの問題の設定が候補
    state = client.get(f"/api/bundles/{bundle_id}/problem").json()
    assert state["hint"] == str((project / "problem.yaml").resolve())

    # 受け渡しの結論の決め方を推論パッケージの既定値に重ねる
    handoff = ml_quest.handoff

    def with_rules(problem: dict) -> dict:
        stages = handoff(problem)
        stages["inference"]["conclusion"] = {"min_confidence": 0.8}
        return stages

    monkeypatch.setattr(ml_quest, "handoff", with_rules)
    response = client.put(
        f"/api/bundles/{bundle_id}/problem", json={"path": state["hint"]}
    )
    assert response.status_code == 200, response.text
    linked = response.json()["linked"]
    assert linked["handled"] is True and linked["decision"] is None
    assert linked["conclusion"] == {"min_confidence": 0.8}
    assert "意思決定を使えない" in linked["text"]

    # 見本は torchvision の ResNet18 なので, 出どころ, モデル, 重み, ハッシュ値が
    # 推論パッケージと違う
    issues = " / ".join(linked["issues"])
    for word in ("出どころ torchvision", "モデル resnet18",
                 "重み IMAGENET1K_V1", "重みのハッシュ値 8ec1484cdbb8"):
        assert word in issues, issues


def test_ready_problem_not_pretrained(
    tmp_path: Path, client: TestClient
) -> None:
    """
    作り方が既製のモデルをそのままでない問題の設定は, 既製のモデルの推論パッケージ
    につなぐと使わないと書き, 結論の決め方は推論パッケージの既定値のままにする
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 列の予測の問題の設定 (総菜を作る量)
    response = create_ready(client, tmp_path)
    assert response.status_code == 201, response.text
    bundle_id = response.json()["id"]
    folder = tmp_path / "problem"
    ml_quest.save_problem(example_problem(FORECAST_SAMPLE), folder)
    linked = client.put(
        f"/api/bundles/{bundle_id}/problem", json={"path": str(folder)}
    ).json()["linked"]
    assert linked["handled"] is False and linked["decision"] is None
    assert "既製のモデルをそのままではない" in linked["text"]
    assert linked["issues"] == []


def test_ready_issues_match(tmp_path: Path, client: TestClient) -> None:
    """
    決めておいた重みが推論パッケージと同じなら, 重みの名前の DEFAULT とハッシュ値の
    大文字も食い違いにしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    # 推論パッケージが読んだ重みのハッシュ値を大文字で決めておく
    ml_inference.make_ready_bundle(
        tmp_path / "bundle", "tiny", "V1", library="test"
    )
    bundle = ml_inference.load_bundle(tmp_path / "bundle")
    sha = bundle.info["model"]["pretrained"][0]["sha256"]
    planned = {"library": "test", "model": "tiny", "weights": "DEFAULT",
               "sha256": f" {sha.upper()} "}
    assert problems_module.ready_issues(bundle, planned) == []
    other = problems_module.ready_issues(
        bundle, {**planned, "sha256": "0" * 64, "model": None}
    )
    assert len(other) == 1 and "重みのハッシュ値" in other[0]

    # 推論パッケージの記録の大文字も小文字にして比べる
    bundle.info["model"]["pretrained"][0]["sha256"] = sha.upper()
    assert problems_module.ready_issues(bundle, planned) == []

    # 推論パッケージにハッシュ値の記録が無ければ, 違うとは言わずに確かめられないと
    # 出す (決めていなければ何も出さない)
    bundle.info["model"]["pretrained"][0].pop("sha256")
    unknown = problems_module.ready_issues(bundle, planned)
    assert len(unknown) == 1 and "確認できません" in unknown[0]
    assert "違います" not in unknown[0]
    assert problems_module.ready_issues(
        bundle, {**planned, "sha256": None}
    ) == []


def write_group_artifacts(root: Path, images: Path) -> Path:
    """
    骨組みと同じ手順で, 既製の埋め込みの群分けの成果物を書く関数

    埋め込みの推論パッケージ (form="vector") で画像を埋め込み, 赤とそれ以外を 2 つの
    群にする

    Parameters
    ----------
    root: Path
        一時ディレクトリ (埋め込みの推論パッケージを root / "embedder" に作る)
    images: Path
        画像のディレクトリ

    Returns
    ----------
    folder: Path
        成果物のディレクトリ
    """
    # 埋め込みの推論パッケージでの, 読めた画像だけの埋め込み (チャンネルの平均)
    info = ml_inference.make_ready_bundle(
        root / "embedder", "tiny", "V1", library="test", license=LICENSE,
        form="vector"
    )
    frame = ml_inference.predict(root / "embedder", images)
    frame = frame[frame["status"] == "ok"].reset_index(drop=True)
    points = np.stack(frame["output"].to_list())
    labels = (points[:, 0] <= points[:, 1:].max(1)).astype(int)
    centers = np.stack([points[labels == n].mean(0) for n in range(2)])

    # 群の中心, 割り当て, 群の安定性と群の要約 (ML-EDA の群の要約)
    folder = root / "grouping"
    (folder / "evaluations").mkdir(parents=True)
    sha256 = info["model"]["pretrained"][0]["sha256"]
    (folder / "group_centers.json").write_text(json.dumps({
        "k": 2,
        "ready": {"library": "test", "model": "tiny", "weights": "V1",
                  "sha256": sha256},
        "centers": centers.tolist(),
    }), encoding="utf-8")
    pd.DataFrame({"path": frame["path"], "group": labels,
                  "split": "train"}).to_csv(
        folder / "group_assignments.csv", index=False
    )
    summary = describe_groups(
        Data(kind="table", frame=frame[["width", "height"]]),
        columns=["width", "height"], labels=labels.tolist()
    )["groups"]
    stability = {
        "k": 2, "method": "seed", "repeats": 3, "ari": 1.0,
        "ari_baseline": 0.5, "ari_diff": 0.5, "ari_min": 1.0,
        "ari_min_baseline": 0.5, "ari_min_diff": 0.5, "silhouette": 0.9,
        "silhouette_baseline": 0.4, "silhouette_diff": 0.5,
    }
    (folder / "evaluations" / "group_stability.json").write_text(
        json.dumps({"rows": [stability], "epoch": None,
                    "baseline": "画素をそのまま分けたグループ"}),
        encoding="utf-8"
    )
    (folder / "evaluations" / "group_summary.json").write_text(
        json.dumps({"rows": summary}), encoding="utf-8"
    )

    return folder


def test_ready_vector_and_group_bundles(
    tmp_path: Path, client: TestClient
) -> None:
    """
    既製のモデルの埋め込みの推論パッケージ (form="vector") と既製の埋め込みの群分けの
    推論パッケージ (バージョン 10) を, 登録, 一覧, 推論でエラーなく扱い,
    読めない新しいバージョンは理由を出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    # 埋め込みの推論パッケージと, その埋め込みの群の中心から作った群分けのパッケージ
    images = write_images(tmp_path / "images")
    artifacts = write_group_artifacts(tmp_path, images)
    ml_inference.make_group_bundle(
        tmp_path / "group", artifacts, data=images, license=LICENSE
    )
    ids = {}
    for name in ("embedder", "group"):
        response = client.post(
            "/api/bundles", json={"path": str(tmp_path / name)}
        )
        assert response.status_code == 201, response.text
        ids[name] = response.json()["id"]

    # 一覧のエラーの無い説明 (出力の形, バージョン, 出どころ)
    views = {view["id"]: view for view in client.get("/api/bundles").json()}
    embedder = views[ids["embedder"]]
    group = views[ids["group"]]
    assert embedder["ok"] and group["ok"]
    assert embedder["description"]["output"]["form"] == "vector"
    assert embedder["description"]["column_output"] is False
    assert group["description"]["format_version"] == 17
    assert group["description"]["kind"] == "group"
    assert group["description"]["ready"]["model"] == "tiny"
    assert group["description"]["group"]["k"] == 2

    # 埋め込みの推論パッケージの推論は 1 件ごとのベクトル (読めない画像は飛ばす)
    response = client.post(
        f"/api/bundles/{ids['embedder']}/predict",
        json={"source": str(images)},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["output_form"] == "vector"
    assert result["summary"]["predicted"] == 3
    preview = client.get(f"/api/results/{result['id']}/artifacts/0").json()
    assert preview["form"] == "vector" and preview["shape"] == [3]

    # 群分けの推論パッケージの推論の, 群の要約と群の安定性と行ごとの群
    response = client.post(
        f"/api/bundles/{ids['group']}/predict", json={"source": str(images)}
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["output_form"] == "cluster"
    assert result["summary"]["k"] == 2
    assert result["summary"]["stability"]["ari"] == 1.0
    rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
    grouped = {row["path"]: row["group"] for row in rows
               if row["status"] == "ok"}
    assert grouped["a_red.png"] != grouped["b_green.png"]
    assert grouped["b_green.png"] == grouped["c_blue.png"]

    # 読めない新しいバージョンの, 理由付きの登録の断りと一覧の理由
    file = tmp_path / "group" / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    file.write_text(
        yaml.safe_dump({**info, "format_version": 99}, allow_unicode=True),
        encoding="utf-8"
    )
    views = {view["id"]: view for view in client.get("/api/bundles").json()}
    assert views[ids["group"]]["ok"] is False
    assert "99" in views[ids["group"]]["error"]
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "inference.yaml").write_text(
        file.read_text(encoding="utf-8"), encoding="utf-8"
    )
    response = client.post("/api/bundles", json={"path": str(copy)})
    assert response.status_code == 400
    assert "99" in response.json()["detail"]


def test_ready_group_result(tmp_path: Path, client: TestClient) -> None:
    """
    既製の埋め込みの群分けの推論パッケージ (バージョン 10) で写真を推論した結果が, 群の
    要約, 群の安定性, 群の代表の写真と群を作る列の記録を持ち, 読み直しても
    同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    # 赤とそれ以外の 2 つの群の推論パッケージの登録と, 写真のディレクトリの推論
    images = write_images(tmp_path / "images")
    artifacts = write_group_artifacts(tmp_path, images)
    ml_inference.make_group_bundle(
        tmp_path / "group", artifacts, data=images, license=LICENSE
    )
    response = client.post(
        "/api/bundles", json={"path": str(tmp_path / "group")}
    )
    assert response.status_code == 201, response.text
    bundle_id = response.json()["id"]
    response = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(images)}
    )
    assert response.status_code == 201, response.text
    result = response.json()

    # 群の要約 (列は写真の幅と高さ. 最後は全体) と, 学習の群の安定性
    summary = result["summary"]
    assert (summary["rows"], summary["predicted"], summary["skipped"]) == (
        4, 3, 1
    )
    groups = summary["groups"]
    assert [row["group"] for row in groups] == [0, 1, "全体"]
    assert [row["rows"] for row in groups] == [1, 2, 3]
    assert groups[0]["width"] == 20 and groups[0]["height"] == 12
    assert summary["stability"]["silhouette"] == 0.9
    assert "学習のグループの安定性" in result["sentences"][3]

    # 群に分けた写真で求めた遠さの上限 (バージョン 17). 同じ写真は遠くない
    assert summary["far"]["rows"] == 0
    assert [row["rows"] for row in summary["far"]["groups"]] == [0, 0]
    # 遠い行が無い分岐は, 上の遠い行の数 (0) と群ごとの数で確かめた. 文は ML-Inference が
    # 返すのでコピーせず, その分岐の文が出ていることを確かめる
    assert result["sentences"][2]
    assert result["grouping"]["far"]["quantile"] == 0.99
    rows = client.get(
        f"/api/results/{result['id']}/rows", params={"far": "true"}
    ).json()
    assert rows["total"] == 0

    # 群を作る列の記録 (写真の場所は文字のまま読む列)
    grouping = result["grouping"]
    assert grouping["k"] == 2
    assert grouping["columns"] == ["width", "height"]
    assert grouping["learned"][-1]["group"] == "全体"
    assert "path" in grouping["texts"]

    # 群の代表の写真 (結論と, 件数を変えて求めたもの) の写真の場所
    first = summary["representatives"][0]["rows"][0]
    assert first["values"]["path"] == "a_red.png"
    assert set(first["values"]) == {"path", "width", "height"}
    response = client.get(
        f"/api/results/{result['id']}/representatives",
        params={"count": 1},
    )
    assert response.status_code == 200, response.text
    found = response.json()["groups"]
    assert [len(item["rows"]) for item in found] == [1, 1]
    assert found[1]["rows"][0]["values"]["path"] in (
        "b_green.png", "c_blue.png"
    )

    # 群で絞った行と, 割り当てない写真の理由
    rows = client.get(
        f"/api/results/{result['id']}/rows", params={"group": 1}
    ).json()["rows"]
    assert sorted(row["path"] for row in rows) == [
        "b_green.png", "c_blue.png"
    ]
    rows = client.get(
        f"/api/results/{result['id']}/rows", params={"status": "skipped"}
    ).json()["rows"]
    assert [row["path"] for row in rows] == ["d_broken.png"]
    # 読めない理由の文は ML-Inference が返すのでコピーせず, 理由があることを確かめる
    assert rows[0]["reason"]

    # 読み直した結果の結論は推論の直後と同じ
    again = client.get(f"/api/results/{result['id']}").json()
    assert again["summary"]["groups"] == groups
    assert again["output_form"] == "cluster"

    # 写真の推論パッケージへの読み込みの設定の拒否
    response = client.post(
        f"/api/bundles/{bundle_id}/predict",
        json={"source": str(images), "options": {"loader": "image"}},
    )
    assert response.status_code == 400


def test_ready_group_photos(tmp_path: Path, client: TestClient) -> None:
    """
    既製の埋め込みの群分けの結果の写真の縮小画像が, 推論した写真の
    ディレクトリの中の画像だけを返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    # 群分けの推論パッケージと埋め込みのパッケージの登録と, 写真のディレクトリの推論
    images = write_images(tmp_path / "images")
    artifacts = write_group_artifacts(tmp_path, images)
    ml_inference.make_group_bundle(
        tmp_path / "group", artifacts, data=images, license=LICENSE
    )
    ids = {}
    for name in ("embedder", "group"):
        response = client.post(
            "/api/bundles", json={"path": str(tmp_path / name)}
        )
        assert response.status_code == 201, response.text
        ids[name] = response.json()["id"]
    results = {}
    for name in ("embedder", "group"):
        response = client.post(
            f"/api/bundles/{ids[name]}/predict",
            json={"source": str(images)},
        )
        assert response.status_code == 201, response.text
        results[name] = response.json()
    result = results["group"]
    assert result["grouping"]["photos"] is True
    url = f"/api/results/{result['id']}/group-photo"

    # 代表の写真の縮小画像 (PNG. 大きさは元のまま)
    first = result["summary"]["representatives"][0]["rows"][0]
    response = client.get(url, params={"path": first["values"]["path"]})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (20, 12)

    # 写真の場所の外 (.., 絶対の場所, 外を指すリンク) と, 画像でない
    # ファイルと無いファイルと NUL の文字を含む場所
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 4)).save(outside)
    (images / "link.png").symlink_to(outside)
    for given, word in [
        ("../outside.png", "の中のファイルではありません"),
        (str(outside), "の中のファイルではありません"),
        ("link.png", "の中のファイルではありません"),
        ("missing.png", "の中のファイルではありません"),
        ("a\x00.png", "の中のファイルではありません"),
        ("d_broken.png", "画像として読めません"),
    ]:
        response = client.get(url, params={"path": given})
        assert response.status_code == 400, given
        assert word in response.json()["detail"]

    # 1 枚の写真の推論は, その写真だけ
    response = client.post(
        f"/api/bundles/{ids['group']}/predict",
        json={"source": str(images / "a_red.png")},
    )
    assert response.status_code == 201, response.text
    single = f"/api/results/{response.json()['id']}/group-photo"
    path = client.get(
        f"/api/results/{response.json()['id']}/rows"
    ).json()["rows"][0]["path"]
    assert client.get(single, params={"path": path}).status_code == 200
    response = client.get(single, params={"path": "b_green.png"})
    assert response.status_code == 400

    # 写真を群に分けた結果でないものと, 無い結果
    response = client.get(
        f"/api/results/{results['embedder']['id']}/group-photo",
        params={"path": "a_red.png"},
    )
    assert response.status_code == 400
    assert "グループに分けた結果ではありません" in response.json()["detail"]
    response = client.get(
        "/api/results/none/group-photo", params={"path": "a_red.png"}
    )
    assert response.status_code == 404
