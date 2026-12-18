import json
import shutil
from pathlib import Path
from typing import Any

import ml_eda
import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from ml_quest.verdict import LEVEL_BADGES

from ml_provide import reasons
from ml_provide.app import cookie_name, create_api, create_app
from ml_provide.verdict_names import (
    REASON_HEADINGS,
    VERDICT_LABELS,
    VERDICT_NAMES,
)

# テストで使うトークン
TOKEN = "test-token"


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
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def linear_spec(width: int, outputs: int) -> dict[str, Any]:
    """
    全結合の 1 層のモデルの定義を返す関数

    Parameters
    ----------
    width: int
        入力の列の数
    outputs: int
        出力の幅

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, width]}},
        "nodes": {
            "head": {
                "unit": "nn.Linear",
                "params": {"in_features": width, "out_features": outputs},
                "inputs": "x",
            }
        },
        "outputs": {"logits": "head"},
    }

    return spec


def write_project(root: Path) -> dict[str, Path]:
    """
    表の分類のデータ, データセット, 定義, 実験のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        作るディレクトリ

    Returns
    ----------
    paths: dict[str, Path]
        csv, fresh (学習に使っていない行の表), dataset, spec, run の場所
    """
    # 2 クラスの表と, 書き出したデータセット
    rng = np.random.default_rng(0)
    root.mkdir(parents=True)
    frame = pd.DataFrame({
        "shop": rng.choice(["東", "西"], size=40),
        "a": rng.normal(size=40),
        "b": rng.normal(size=40),
        "label": rng.choice(["良", "悪"], size=40),
    })
    csv = root / "data.csv"
    frame.to_csv(csv, index=False)
    # 学習に使っていない行として推論に渡す表. 学習で削除する列 shop の値
    # だけを替えるので, 予測は同じで, 学習に使った行の指紋とは合わない
    fresh = root / "fresh.csv"
    frame.assign(
        shop=frame["shop"].map({"東": "北", "西": "南"})
    ).to_csv(fresh, index=False)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["shop"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(csv), recipe, dataset)

    # 定義と, 重みを持つ実験のディレクトリ
    spec = root / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(2, 2)), encoding="utf-8")
    run = root / "run"
    run.mkdir()
    torch.save(
        build_model(linear_spec(2, 2), seed=0).state_dict(),
        run / "final_model.pt"
    )
    paths = {"csv": csv, "fresh": fresh, "dataset": dataset, "spec": spec,
             "run": run}

    return paths


def create(client: TestClient, paths: dict[str, Path]) -> dict[str, Any]:
    """
    画面と同じ API で推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    paths: dict[str, Path]
        write_project の場所

    Returns
    ----------
    bundle: dict[str, Any]
        登録と説明
    """
    response = client.post("/api/bundles/create", json={
        "name": "reviews", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
        "conclusion": {"min_confidence": 0.55},
    })
    assert response.status_code == 201, response.text
    bundle: dict[str, Any] = response.json()

    return bundle


def test_names_come_from_the_libraries(client: TestClient) -> None:
    """
    /api/names が, 名前を ML-Quest, ML-EDA, ML-Inference の表のまま返すことを
    確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    names = client.get("/api/names").json()

    assert names == {
        "tasks": ml_quest.TASK_NAMES,
        "metrics": ml_quest.METRIC_NAMES,
        "kinds": ml_eda.KIND_NAMES,
        "entries": ml_eda.ENTRY_KIND_NAMES,
        "roles": ml_quest.ROLE_NAMES,
        "forms": ml_inference.FORM_NAMES,
        "splits": ml_inference.SPLIT_NAMES,
        "bundle_kinds": ml_inference.BUNDLE_KIND_NAMES,
        "guards": ml_eda.GUARD_NAMES,
        "origins": ml_eda.ORIGIN_NAMES,
        "scores": ml_inference.SCORE_NAMES,
        "verdicts": VERDICT_NAMES,
        "verdict_heads": VERDICT_LABELS,
        "reason_headings": REASON_HEADINGS,
        "level_badges": LEVEL_BADGES,
        "decision_fields": ml_quest.DECISION_FIELD_NAMES,
        "decision_type_fields": ml_quest.DECISION_TYPE_FIELD_NAMES,
        "decision_options": ml_quest.DECISION_OPTION_NAMES,
        "decision_types": ml_quest.DECISION_TYPE_NAMES,
        "learners": ml_quest.UPLIFT_LEARNER_NAMES,
        "outcomes": ml_quest.UPLIFT_OUTCOME_NAMES,
        "effect_units": ml_quest.EFFECT_UNIT_NAMES,
        "stabilities": ml_quest.GROUP_STABILITY_NAMES,
        "fallbacks": ml_inference.FALLBACK_NAMES,
        "cluster_columns": ml_inference.CLUSTER_COLUMN_NAMES,
        "cluster_statuses": ml_inference.CLUSTER_STATUS_NAMES,
        "evaluation_titles": ml_quest.EVALUATION_TITLES,
        "evaluation_columns": ml_quest.EVALUATION_COLUMN_NAMES,
        "options": ml_eda.OPTION_NAMES,
        "params": ml_eda.PARAM_NAMES,
    }
    # 推論パッケージの種類のうちタスクと同じ名前のものは, タスクの名前で出す
    assert {"anomaly", "uplift", "price", "demand", "group", "rank"} <= set(
        names["tasks"]
    )
    # 画面のテストが使うコピー (names.json) も /api/names と同じ中身
    copy = Path(__file__).parents[2] / "frontend/src/test/names.json"
    assert json.loads(copy.read_text(encoding="utf-8")) == names


def test_info_home_is_the_real_server_home(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    /api/info が, リンクを通るホームでも実パスで返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv("HOME", str(link))
    assert client.get("/api/info").json()["home"] == str(real.resolve())


def test_token_required(tmp_path: Path) -> None:
    """
    トークンの無い呼び出しを拒否することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    assert TestClient(app).get("/api/bundles").status_code == 401


def test_standalone_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単独の起動のアプリが確かめ, /api/auth, 画面の配信を持つことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        画面の保存場所の差し替え

    Returns
    ----------
    None
    """
    # ビルド済みの画面の代わり
    static_dir = (tmp_path / "static").resolve()
    (static_dir / "assets").mkdir(parents=True)
    (static_dir / "index.html").write_text("画面", encoding="utf-8")
    (static_dir / "assets" / "a.js").write_text("1", encoding="utf-8")
    monkeypatch.setattr("ml_provide.app.STATIC_DIR", static_dir)
    standalone = create_app(
        data_dir=tmp_path / "home", token=TOKEN,
        allowed_hosts=["testserver"], procedures=[], units=[]
    )
    client = TestClient(standalone)

    # 違うトークンは 401, 合うトークンは Cookie を置いて画面へ
    assert client.get("/api/auth?token=x").status_code == 401
    # GET でない /api/auth もトークンの確認の対象
    assert client.post(f"/api/auth?token={TOKEN}").status_code == 401
    assert client.get("/api/bundles").status_code == 401
    moved = client.get(f"/api/auth?token={TOKEN}", follow_redirects=False)
    assert moved.status_code == 303 and moved.headers["location"] == "/"
    assert cookie_name(TOKEN) in moved.cookies
    assert client.get("/api/bundles").json() == []

    # ヘッダーのトークンでも呼べる
    header = TestClient(standalone).get(
        "/api/bundles", headers={"x-provide-token": TOKEN}
    )
    assert header.status_code == 200

    # 別の Origin の書き込みは 403, 同じ Origin は受け付ける (無い推論パッケージ)
    foreign = client.delete(
        "/api/bundles/nothing", headers={"origin": "http://evil.example"}
    )
    assert foreign.status_code == 403
    same = client.delete(
        "/api/bundles/nothing", headers={"origin": "http://testserver"}
    )
    assert same.status_code == 404, same.text
    assert same.json()["detail"] == "推論パッケージ nothing が見つかりません。"

    # 別のホスト名は断る
    other = client.get("/api/bundles", headers={"host": "evil.example"})
    assert other.status_code == 400

    # 画面の配信と, 無い API と仕様の画面の 404 (ルートの仕様の画面も出さず,
    # 画面の中の移動先として index.html)
    assert client.get("/").text == "画面"
    assert client.get("/results").text == "画面"
    assert client.get("/assets/a.js").text == "1"
    for path in ["/api", "/api/nothing", "/api/openapi.json", "/api/docs"]:
        assert client.get(path).status_code == 404, path
    # 見つからない物の文は「<物> <識別子> が見つかりません」の形
    assert client.get("/api").json()["detail"] == (
        "API のエンドポイント /api が見つかりません。"
    )
    for path in ["/docs", "/openapi.json"]:
        assert client.get(path).text == "画面", path

    # HEAD も GET と同じく受け付け, 本体は返さない
    for path in ["/", "/results", "/assets/a.js"]:
        head = client.head(path)
        assert head.status_code == 200 and head.content == b"", path

    # NUL の字や長すぎる名前のように調べられないパスも index.html
    for path in ["/a%00b", "/" + "a" * 300, "/a/" + "b" * 300 + "/c"]:
        assert client.get(path).text == "画面", path


def test_empty_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """
    空のトークンを渡した場合にランダムに作り, 開き方を表示することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え
    capsys: pytest.CaptureFixture[str]
        表示の取り込み

    Returns
    ----------
    None
    """
    monkeypatch.delenv("ML_PROVIDE_TOKEN", raising=False)
    standalone = create_app(
        data_dir=tmp_path, token="", allowed_hosts=["testserver"],
        procedures=[], units=[]
    )
    token = standalone.state.token
    assert token
    assert f"/api/auth?token={token}" in capsys.readouterr().out

    # 空のトークンでは呼べず, 作ったトークンで呼べる
    client = TestClient(standalone)
    assert client.get("/api/bundles",
                      headers={"x-provide-token": ""}).status_code == 401
    assert client.get("/api/bundles",
                      headers={"x-provide-token": token}).json() == []


def test_create_api_mounted(tmp_path: Path) -> None:
    """
    API だけのアプリを別の頭の下に mount して, 情報, 見本の推論パッケージの登録,
    一覧, 消すが動き, 確認を持たないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ML-Studio の代わりのアプリ (確認は ML-Studio が持つので, ここでは
    # 付けない)
    shell = FastAPI()
    shell.mount(
        "/api/infer",
        create_api(tmp_path / "home", procedures=[], units=[])
    )
    client = TestClient(shell)

    # トークン無しで, 別の Origin からも呼べる (確認は ML-Studio の役目)
    info = client.get("/api/infer/info").json()
    assert info["version"] == ml_inference.__version__
    added = client.post(
        "/api/infer/samples", headers={"origin": "http://other.example"}
    )
    assert added.status_code == 200, added.text
    bundle_id = added.json()[0]["id"]
    listed = client.get("/api/infer/bundles").json()
    assert bundle_id in [item["id"] for item in listed]
    assert (tmp_path / "home" / "bundles.json").is_file()
    removed = client.delete(
        f"/api/infer/bundles/{bundle_id}",
        headers={"origin": "http://other.example"}
    )
    assert removed.status_code == 204, removed.text

    # /auth も仕様の画面も持たない
    for path in ["/auth", "/openapi.json", "/docs", "/redoc"]:
        assert client.get(f"/api/infer{path}").status_code == 404, path

    # 2 度呼んでもエラーにならず, 別の保存場所の別のアプリ
    again = TestClient(
        create_api(tmp_path / "other", procedures=[], units=[])
    )
    assert again.get("/bundles").json() == []


def test_create_api_problems_dir(tmp_path: Path) -> None:
    """
    実験の一覧が, create_api に渡した問題の設定の保存場所か, 渡さなければ
    ML_PATHFINDER_HOME の下を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 渡した問題の設定の保存場所に, 推論パッケージのある実験を記録した問題の設定
    # (環境変数の保存場所とは別)
    problems_dir = tmp_path / "shared" / "problems"
    shell = FastAPI()
    shell.mount(
        "/api/infer",
        create_api(
            tmp_path / "home", problems_dir=problems_dir, procedures=[],
            units=[]
        )
    )
    client = TestClient(shell)
    added = client.post("/api/infer/samples").json()
    project = tmp_path / "project"
    run = project / "outputs" / "sales" / "2026-01-01" / "10-00-00"
    shutil.copytree(added[0]["path"], run / "inference")
    problem = ml_quest.example_problem(next(iter(ml_quest.EXAMPLES)))
    problem["project"] = {"path": str(project.resolve())}
    ml_quest.save_problem(problem, problems_dir / "churn")
    listing = client.get("/api/infer/experiments").json()
    assert listing["problems"] == str(problems_dir)
    assert listing["projects"] == 1
    assert [row["experiment"] for row in listing["experiments"]] == [
        "sales/2026-01-01/10-00-00"
    ]
    policies = client.get("/api/infer/experiments/policies").json()
    assert policies["problems"] == str(problems_dir)

    # problems_dir を渡さなければ ML_PATHFINDER_HOME の下の problems
    default = TestClient(
        create_api(tmp_path / "home", procedures=[], units=[])
    )
    expected = (tmp_path / "pathfinder").resolve() / "problems"
    assert default.get("/experiments").json()["problems"] == str(expected)


@pytest.mark.usefixtures("legacy_rivals")
def test_create_predict_conclude(tmp_path: Path, client: TestClient) -> None:
    """
    推論パッケージを作り, ファイルを推論し, 結論を出し直す流れを確かめる関数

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
    # 推論パッケージの作成と一覧
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    assert bundle["ok"] and bundle["managed"]
    assert bundle["description"]["classes"] == ["悪", "良"]
    assert [b["id"] for b in client.get("/api/bundles").json()] == [
        bundle["id"]
    ]

    # 推論と結果
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["fresh"]), "rules": {"group_by": "shop"}},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["summary"]["rows"] == 40
    assert result["rules"] == {"min_confidence": 0.55, "group_by": "shop"}
    assert "decision" in result["columns"]
    # 測った数には何件のどのデータかを添える. データセットが学習に使った
    # 行の指紋を持つので, 学習に使っていない件と言い, 見分けられないとは
    # 添えない
    points = result["brief"]["points"]
    assert points[0].startswith(
        "渡した表の、学習に使っていない 33 件で測った accuracy は "
    )
    assert not any("見分けられない" in point for point in points)
    assert result["brief"]["measures"][0]["role"] == "basis"
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [r["id"] for r in listed] == [result["id"]]
    # 推論パッケージの目的の列も残す (画面が既定の名前かを見分けるため)
    target = bundle["description"]["target"]
    assert result["bundle"]["target"] == target
    assert listed[0]["bundle"]["target"] == target

    # 表の一部と絞り込み
    rows = client.get(
        f"/api/results/{result['id']}/rows?offset=5&limit=10"
    ).json()
    assert rows["total"] == 40 and len(rows["rows"]) == 10
    assert rows["rows"][0]["index"] == 5
    held = client.get(
        f"/api/results/{result['id']}/rows?decision=保留"
    ).json()
    assert all(r["decision"] == "保留" for r in held["rows"])

    # 決め方を変えて出し直す (保留が無くなる)
    again = client.post(
        f"/api/results/{result['id']}/conclude", json={"rules": {}}
    ).json()
    assert again["rules"] == {}
    assert all(d["decision"] != "保留" for d in again["summary"]["decisions"])
    assert client.post(
        f"/api/results/{result['id']}/conclude",
        json={"rules": {"min_confidence": 3}},
    ).status_code == 400

    # CSV と削除
    csv = client.get(f"/api/results/{result['id']}/download")
    assert csv.status_code == 200 and "decision" in csv.text
    assert client.delete(f"/api/results/{result['id']}").status_code == 204
    gone = client.get(f"/api/results/{result['id']}")
    assert gone.status_code == 404
    assert gone.json()["detail"] == f"結果 {result['id']} が見つかりません。"



@pytest.mark.usefixtures("legacy_rivals")
def test_learned_checked_saved(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    予測の表に学習に使った件の列 (learned) があれば, 見分けられたことを
    結果に残し, 測った数を「学習に使っていない」件の数と言うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        推論に学習に使った件の列を足す差し替え

    Returns
    ----------
    None
    """
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    infer = ml_inference.infer

    # 推論の後に学習に使った件の列を空にする (全ての件を学習に使って
    # いない件にする)
    def learned_infer(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result: dict[str, Any] = infer(*args, **kwargs)
        result["frame"]["learned"] = ""
        return result

    monkeypatch.setattr(ml_inference, "infer", learned_infer)
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["csv"])},
    )
    assert response.status_code == 201, response.text
    made = response.json()
    # 読み直した結果 (保存した result.yaml から作る要約) でも同じ
    result = client.get(f"/api/results/{made['id']}").json()
    points = result["brief"]["points"]
    assert points[0].startswith(
        "渡した表の、学習に使っていない 33 件で測った accuracy は "
    )
    assert not any("見分けられない" in point for point in points)
    assert result["brief"]["measures"][0] == {
        "text": points[0], "role": "basis"
    }


def measured_points(
    client: TestClient, bundle_id: str, source: Path
) -> list[str]:
    """
    表を推論して, 結果の要約の箇条 (points) を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle_id: str
        推論パッケージの id
    source: Path
        推論する表

    Returns
    ----------
    points: list[str]
        結果の要約の箇条
    """
    response = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(source)}
    )
    assert response.status_code == 201, response.text
    points: list[str] = response.json()["brief"]["points"]

    return points


@pytest.mark.usefixtures("legacy_rivals")
def test_learned_rows_left_out(tmp_path: Path, client: TestClient) -> None:
    """
    学習に使った表をそのまま推論すると, データセットの指紋で学習に使った
    行を見分け, 答え合わせから外すことを確かめる関数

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
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)

    # 学習に使った表だけなら, 比べられる件は全て学習に使った件
    points = measured_points(client, bundle["id"], paths["csv"])
    assert points[0] == "正解と比べられる件は、全て学習に使った件でした。"

    # 学習に使っていない 20 行だけで測った件数
    fresh = tmp_path / "fresh20.csv"
    pd.read_csv(paths["fresh"]).head(20).to_csv(fresh, index=False)
    alone = measured_points(client, bundle["id"], fresh)[0]
    counted = alone.removeprefix("渡した表の、学習に使っていない ")
    assert counted != alone
    measured = int(counted.split(" 件で測った")[0])
    assert measured > 0

    # 学習に使った 20 行を混ぜても, 測った件数は学習に使っていない行の分だけ
    mixed = tmp_path / "mixed.csv"
    pd.concat([
        pd.read_csv(paths["csv"]).tail(20), pd.read_csv(fresh)
    ]).to_csv(mixed, index=False)
    points = measured_points(client, bundle["id"], mixed)
    assert points[0].startswith(
        f"渡した表の、学習に使っていない {measured} 件で測った accuracy は "
    )
    assert not any("見分けられない" in point for point in points)


@pytest.mark.usefixtures("legacy_rivals")
def test_learned_rows_not_distinguishable(
    tmp_path: Path, client: TestClient
) -> None:
    """
    ID の列が無く値の種類が少ない表は, 指紋で学習に使った行を見分けられ
    ないので, 学習に使った件の列を足さず, 見分けられないと添えることを
    確かめる関数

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
    # 値が 2 種類ずつの列だけの表 (40 行で, 違う行は 8 通りしか無い)
    paths = write_project(tmp_path / "project")
    rng = np.random.default_rng(1)
    coarse = pd.DataFrame({
        "shop": rng.choice(["東", "西"], size=40),
        "a": rng.choice([0.0, 1.0], size=40),
        "b": rng.choice([0.0, 1.0], size=40),
        "label": rng.choice(["良", "悪"], size=40),
    })
    coarse.to_csv(paths["csv"], index=False)
    shutil.rmtree(paths["dataset"])
    export_dataset(load_data(paths["csv"]), {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["shop"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, paths["dataset"])
    bundle = create(client, paths)

    # 学習に使った表をそのまま推論しても, 学習に使った件の列は足さず,
    # 全ての件で測って, 見分けられないと添える
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["csv"])},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert "learned" not in result["columns"]
    points = result["brief"]["points"]
    assert points[0].startswith("渡した表の ")
    assert "学習に使っていない" not in points[0]
    assert points[-1].startswith(
        "この推論パッケージは、学習に使った件を見分けられません。"
    )


def test_input_columns(tmp_path: Path, client: TestClient) -> None:
    """
    アプリが足す列と同じ名前の入力の列を, 入力の列として返すかを確認する
    関数 (画面が見出しと値を書き換えないため)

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
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    # ユーザーの CSV に status, level, step の列がある
    frame = pd.read_csv(paths["csv"])
    frame["status"] = "ok"
    frame["level"] = 3
    frame["step"] = 1
    csv = tmp_path / "with-status.csv"
    frame.to_csv(csv, index=False)
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict", json={"source": str(csv)}
    )
    assert response.status_code == 201, response.text
    result = response.json()
    inputs = result["input_columns"]
    # 足す列と同じ名前の status は「(入力)」付きで残り, アプリの status は
    # 入力の列に入れない. アプリが足さない level と step はそのまま入力の列
    assert "status (入力)" in inputs and "status" not in inputs
    assert {"level", "step", "a", "b", "shop", "label"} <= set(inputs)
    assert "prediction" not in inputs and "reason" not in inputs

def test_register_and_delete(tmp_path: Path, client: TestClient) -> None:
    """
    場所で登録した推論パッケージは, 登録を消してもパッケージを消さないことを確かめる関数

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
    # ライブラリで作った推論パッケージを場所で登録
    paths = write_project(tmp_path / "project")
    place = tmp_path / "bundle"
    ml_inference.make_bundle(
        place, paths["spec"], paths["dataset"], paths["run"]
    )
    response = client.post("/api/bundles", json={"path": str(place)})
    assert response.status_code == 201, response.text
    entry = response.json()
    assert entry["name"] == "bundle" and not entry["managed"]
    again = client.post("/api/bundles", json={"path": str(place)})
    assert again.status_code == 400

    # 消しても推論パッケージは残る. 保存場所で作ったパッケージは消える
    assert client.delete(f"/api/bundles/{entry['id']}").status_code == 204
    assert (place / "inference.yaml").is_file()
    made = create(client, paths)
    made_dir = Path(made["path"])
    assert made_dir.is_dir()
    assert client.delete(f"/api/bundles/{made['id']}").status_code == 204
    assert not made_dir.exists()


def test_errors_are_explained(tmp_path: Path, client: TestClient) -> None:
    """
    作れない推論パッケージ, 推論できない入力の理由を返すことを確かめる関数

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
    # 出力の幅がクラスの数と合わない定義
    paths = write_project(tmp_path / "project")
    paths["spec"].write_text(
        yaml.safe_dump(linear_spec(2, 3)), encoding="utf-8"
    )
    response = client.post("/api/bundles/create", json={
        "name": "bad", "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert response.status_code == 400
    assert "見本の推論" in response.json()["detail"] or (
        "クラスの数" in response.json()["detail"]
    )
    assert client.get("/api/bundles").json() == []

    # 推論パッケージでない場所, 無い入力, 表のパッケージへの文
    assert client.post(
        "/api/bundles", json={"path": str(tmp_path)}
    ).status_code == 400
    paths["spec"].write_text(
        yaml.safe_dump(linear_spec(2, 2)), encoding="utf-8"
    )
    bundle = create(client, paths)
    url = f"/api/bundles/{bundle['id']}/predict"
    assert client.post(url, json={}).status_code == 400
    assert client.post(
        url, json={"source": str(tmp_path / "none.csv")}
    ).status_code == 400
    response = client.post(url, json={"texts": ["良い"]})
    assert response.status_code == 400
    assert "文の推論パッケージ" in response.json()["detail"]
    frame = pd.read_csv(paths["csv"]).drop(columns=["a"])
    frame.to_csv(tmp_path / "lack.csv", index=False)
    response = client.post(url, json={"source": str(tmp_path / "lack.csv")})
    assert response.status_code == 400 and "a" in response.json()["detail"]
    assert client.get("/api/results/..%2Fx").status_code == 404


def test_index_column_and_stable_groups(
    tmp_path: Path, client: TestClient
) -> None:
    """
    index の列を持つ入力と, 出し直しでまとめの名前が変わらないことを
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
    # index と日付の列を足した入力
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    frame = pd.read_csv(paths["csv"])
    frame["index"] = range(100, 100 + len(frame))
    frame["day"] = ["2024-01-01", "2024-01-02"] * (len(frame) // 2)
    source = tmp_path / "new.csv"
    frame.to_csv(source, index=False)
    result = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(source), "rules": {"group_by": "day"}},
    ).json()
    rows = client.get(f"/api/results/{result['id']}/rows?limit=2").json()
    assert rows["rows"][1]["index"] == 1
    assert rows["rows"][1]["index (入力)"] == 101

    # 推論の直後と出し直しで, まとめの名前が同じ
    groups = [g["group"] for g in result["summary"]["groups"]]
    again = client.post(
        f"/api/results/{result['id']}/conclude",
        json={"rules": {"group_by": "day"}},
    ).json()
    assert [g["group"] for g in again["summary"]["groups"]] == groups


def test_number_like_inputs(tmp_path: Path, client: TestClient) -> None:
    """
    バージョン 3 の結果で, 数に見える文字の入力の列 ("001") と NA, None, null
    の値が表とまとめの名前に文字のまま出ることを確かめる関数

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
    # 文字のまま持つ表 (parquet) の, 数に見える番号の列
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    frame = pd.read_csv(paths["csv"])
    frame["code"] = [f"{n % 3:03d}" for n in range(len(frame))]
    frame["area"] = [("NA", "None", "null")[n % 3] for n in range(len(frame))]
    source = tmp_path / "new.parquet"
    frame.to_parquet(source)
    result = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(source), "rules": {"group_by": "code"}},
    ).json()

    # 結果は列の型を残すバージョン 3
    place = tmp_path / "home" / "results" / result["id"]
    meta = yaml.safe_load((place / "result.yaml").read_text(encoding="utf-8"))
    assert result["format_version"] == 3
    assert meta["column_types"]["code"] == "text"

    # 表とまとめの名前は文字のまま (出し直しても同じ)
    rows = client.get(f"/api/results/{result['id']}/rows?limit=3").json()
    assert [row["code"] for row in rows["rows"]] == ["000", "001", "002"]
    groups = sorted(g["group"] for g in result["summary"]["groups"])
    assert groups == ["000", "001", "002"]
    again = client.post(
        f"/api/results/{result['id']}/conclude",
        json={"rules": {"group_by": "code"}},
    ).json()
    assert sorted(g["group"] for g in again["summary"]["groups"]) == groups

    # NA, None, null の値は欠損にせず, 1 つの値として数える
    rows = client.get(f"/api/results/{result['id']}/rows?limit=3").json()
    assert [row["area"] for row in rows["rows"]] == ["NA", "None", "null"]
    areas = client.post(
        f"/api/results/{result['id']}/conclude",
        json={"rules": {"group_by": "area"}},
    ).json()["summary"]["groups"]
    assert sorted(g["group"] for g in areas) == ["NA", "None", "null"]
    assert sum(g["rows"] for g in areas) == 40


def test_samples(client: TestClient) -> None:
    """
    見本の推論パッケージを作り, 見本の新しいデータを推論できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 5 つの見本 (2 回目は登録し直さない)
    added = client.post("/api/samples").json()
    assert [b["name"] for b in added][0] == (
        "見本: 図形の領域 (画像の領域の分割)"
    )
    assert len(added) == 5 and all(b["ok"] for b in added)
    assert client.post("/api/samples").json() == []

    # 見本の新しいデータの推論 (日々の売上は先の 7 日を 2 店)
    tables = [b for b in added if "図形の領域" not in b["name"]]
    for bundle in tables:
        daily = "日々の売上" in bundle["name"]
        response = client.post(
            f"/api/bundles/{bundle['id']}/predict",
            json={"source": bundle["sample_input"], "forecast": daily},
        )
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["summary"]["predicted"] == (14 if daily else 50)
        assert result["forecast"] is daily

    # 図形の領域の見本は, 新しい画像のディレクトリを推論し, 1 件の領域を
    # 値ごとの名前で見せる (過去のデータは無い)
    masks = added[0]
    assert "sample_past" not in masks
    description = masks["description"]
    assert description["kind"] == "items"
    assert description["output"] == {
        "form": "mask", "classes": ["背景", "円", "四角"]
    }
    assert description["items"]["values"] == [0, 1, 2]
    response = client.post(
        f"/api/bundles/{masks['id']}/predict",
        json={"source": masks["sample_input"]},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["summary"] == {"rows": 6, "predicted": 6, "skipped": 0}
    assert result["output_form"] == "mask"
    preview = client.get(
        f"/api/results/{result['id']}/artifacts/0"
    ).json()
    assert preview["view"] == "grid" and preview["shape"] == [16, 16]
    assert {item["label"] for item in preview["labels"]} <= {0, 1, 2}


def test_explain(tmp_path: Path, client: TestClient) -> None:
    """
    結果の入力の列の重要度を求めて, 結果に残すことを確かめる関数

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
    # ファイルを推論した結果の列の重要度 (前処理で落とす shop は 0)
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    result = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["csv"])},
    ).json()
    response = client.post(f"/api/results/{result['id']}/explain")
    assert response.status_code == 200, response.text
    explanation = response.json()["explanation"]
    effects = {c["column"]: c["effect"] for c in explanation["columns"]}
    assert explanation["measure"] == "probability"
    assert effects["shop"] == 0 and set(effects) == {"shop", "a", "b"}

    # 出し直しても残る
    again = client.post(
        f"/api/results/{result['id']}/conclude", json={"rules": {}}
    ).json()
    assert again["explanation"] == explanation


def test_row_reason(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果の 1 行の理由を, 選んだ行と比べる行だけで求めることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        比べる行の数を小さくする

    Returns
    ----------
    None
    """
    # 選んだ行と比べる 5 行だけを渡す (前処理で落とす shop は効かない)
    monkeypatch.setattr(reasons, "COMPARE_ROWS", 5)
    passed: list[int] = []
    explain_rows = ml_inference.explain_rows

    def counted(bundle: Any, source: Any, **options: Any) -> dict:
        passed.append(len(source))
        return explain_rows(bundle, source, **options)

    monkeypatch.setattr(ml_inference, "explain_rows", counted)
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    result = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(paths["csv"])},
    ).json()
    response = client.post(f"/api/results/{result['id']}/rows/3/reason")
    assert response.status_code == 200, response.text
    reason = response.json()
    assert passed == [6] and reason["rows"] == 6
    assert reason["row"] == 3 and reason["measure"] == "probability"
    assert reason["status"] == "ok" and reason["prediction"] in {"良", "悪"}
    effects = {e["column"]: e["effect"] for e in reason["effects"]}
    assert set(effects) == {"shop", "a", "b"} and effects["shop"] == 0
    assert reason["effects"][-1]["column"] == "shop"
    assert reason["reason"] is None or "shop" not in reason["reason"]

    # 比べる行の上限より行が少なければ, 全ての行を渡す (40 行)
    monkeypatch.setattr(reasons, "COMPARE_ROWS", 200)
    whole = client.post(f"/api/results/{result['id']}/rows/0/reason").json()
    assert whole["rows"] == 40 and passed[-1] == 40

    # 負の行は 422, 無い行は 404, 入力のファイルの無い結果は 400
    negative = client.post(f"/api/results/{result['id']}/rows/-1/reason")
    assert negative.status_code == 422
    missing = client.post(f"/api/results/{result['id']}/rows/40/reason")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "行 40 が見つかりません。"
    paths["csv"].unlink()
    gone = client.post(f"/api/results/{result['id']}/rows/3/reason")
    assert gone.status_code == 400 and "入力のファイル" in gone.text


def test_rows_for() -> None:
    """
    1 行の理由に渡す行の選び方 (比べる行の上限, 前の続いた行の上限,
    先頭に近い行) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 過去の値を使わない推論パッケージ: 選んだ行と, 等しい間隔の 200 行
    rows = reasons.rows_for(0, 1000, False)
    assert len(rows) == reasons.COMPARE_ROWS + 1 and rows[0] == 0
    assert rows == sorted(set(rows)) and rows[-1] == 999
    assert reasons.rows_for(7, 40, False) == list(range(40))
    middle = reasons.rows_for(500, 1000, False)
    assert 500 in middle and len(middle) == reasons.COMPARE_ROWS + 1

    # 過去の値を使う推論パッケージ: 選んだ行までの続いた行 (上限 1000 行. 先頭に
    # 近い行は先頭から)
    assert reasons.rows_for(3, 5000, True) == [0, 1, 2, 3]
    tail = reasons.rows_for(2000, 5000, True)
    assert len(tail) == reasons.LAG_ROWS and tail[-1] == 2000
    assert tail == list(range(2000 - reasons.LAG_ROWS + 1, 2001))



def test_read_input_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果の入力を読めない文は, 読み込みの書いた日本語の文ならそのまま出し,
    英語の例外の文なら出さずに確認の方法を添え, 無い場所とディレクトリの文は
    そのまま出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Inference の読み込みの差し替え

    Returns
    ----------
    None
    """
    path = tmp_path / "input.csv"

    def fail(message: str) -> None:
        def read_source(*args: Any) -> None:
            raise ValueError(message)

        monkeypatch.setattr(ml_inference, "read_source", read_source)

    # 読めない場合: 括弧の中の英語の例外は出さない
    fail("input.csv を読めません (Error tokenizing data。C error)")
    with pytest.raises(ValueError) as caught:
        reasons.read_input(None, path, None)  # type: ignore[arg-type]
    assert str(caught.value) == (
        "input.csv を読めません。学習のときと同じ読み方で読める"
        "ファイルかを確認してください。"
    )

    # 中の例外が読み込みの書いた日本語の文なら, その文をそのまま出す
    def fail_with(cause: Exception) -> None:
        def read_source(*args: Any) -> None:
            raise ValueError(f"input.csv を読めません ({cause})。") from cause

        monkeypatch.setattr(ml_inference, "read_source", read_source)

    reason = "列の名前の行が読み方を決めたときと違います。"
    fail_with(ValueError(reason))
    with pytest.raises(ValueError) as caught:
        reasons.read_input(None, path, None)  # type: ignore[arg-type]
    assert str(caught.value) == reason

    # 末尾の空白と改行は除いて出す
    fail_with(ValueError(f"{reason}\n "))
    with pytest.raises(ValueError) as caught:
        reasons.read_input(None, path, None)  # type: ignore[arg-type]
    assert str(caught.value) == reason

    # 英語の文 (列の名前の漢字を含んでも) と, 値の例外でないものは出さない
    # 「。」で閉じない日本語の文 (ユーザー向けの文の形でない) も出さない
    for cause in (ValueError("Usecols do not match columns: ['気温']"),
                  ValueError("列の名前が違います"),
                  KeyError("列の名前が違います。")):
        fail_with(cause)
        with pytest.raises(ValueError) as caught:
            reasons.read_input(None, path, None)  # type: ignore[arg-type]
        assert str(caught.value).startswith("input.csv を読めません。学習のとき")

    # 無い場所とディレクトリの文はそのまま
    for message in (f"{path} がありません",
                    f"{tmp_path} はディレクトリです。table の推論パッケージには"
                    "ファイルを選んでください"):
        fail(message)
        with pytest.raises(ValueError) as caught:
            reasons.read_input(None, path, None)  # type: ignore[arg-type]
        assert str(caught.value) == message

def test_row_reason_lag(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    過去の値の列を作る推論パッケージでは, 選んだ行までの続いた行を渡して理由を
    求め, 何期も先の予測の結果は断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        前の続いた行の上限を小さくする

    Returns
    ----------
    None
    """
    # 日々の売上の過去のデータの 1 つ先の予測
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    result = client.post(
        f"/api/bundles/{daily['id']}/predict",
        json={"source": daily["sample_past"], "decision": {}},
    ).json()
    rows = client.get(
        f"/api/results/{result['id']}/rows?status=ok&limit=500"
    ).json()["rows"]
    row = int(rows[-1]["index"])
    response = client.post(f"/api/results/{result['id']}/rows/{row}/reason")
    assert response.status_code == 200, response.text
    reason = response.json()
    assert reason["measure"] == "value" and reason["rows"] == row + 1
    names = {e["column"] for e in reason["effects"]}
    assert "sales (過去の値)" in names
    assert reason["reason"]

    # 前の続いた行の上限 (小さくして, 選んだ行までの 60 行だけ)
    monkeypatch.setattr(reasons, "LAG_ROWS", 60)
    capped = client.post(f"/api/results/{result['id']}/rows/{row}/reason")
    assert capped.status_code == 200, capped.text
    assert capped.json()["rows"] == 60

    # 何期も先の予測の結果は求めない
    ahead = client.post(
        f"/api/bundles/{daily['id']}/predict",
        json={"source": daily["sample_input"], "forecast": True},
    ).json()
    refused = client.post(f"/api/results/{ahead['id']}/rows/0/reason")
    assert refused.status_code == 400 and "何期も先" in refused.text


def test_decision_flow(client: TestClient) -> None:
    """
    見本の既定の意思決定で推論し, 決め直しと過去のデータのたどり直しが
    できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 解約の見本は対象を選ぶ既定値を持つ
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    assert churn["description"]["decision"]["type"] == "select"

    # 過去のデータ (目的の列あり) を既定の意思決定で推論
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"],
              "decision": churn["description"]["decision"]},
    ).json()
    assert result["decision"]["summary"]["acting"] == 10
    assert result["has_target"] is True
    # まとめて振り分ける課題は, 結論が推論した全ての行の集計のまま (最新の
    # 答えを足さない). 価値を列の名前で書いたので, 境目は行ごとに変わり
    # 決まらない (ML-Quest の decision_threshold が None)
    assert result["conclusion_scope"] is None
    assert "latest" not in result["brief"]
    assert result["decision_threshold"] is None
    rows = client.get(f"/api/results/{result['id']}/rows?limit=5").json()
    assert "action" in rows["columns"] and "gain_if_acted" in rows["columns"]

    # たどり直しと, 決め直し (振り分けに変える. たどり直しは古くなる)
    replayed = client.post(f"/api/results/{result['id']}/backtest").json()
    assert "この方針" in replayed["backtest"]["policies"]
    triage = {"type": "triage", "positive": "解約", "miss_cost": 9,
              "false_alarm_cost": 1}
    again = client.post(f"/api/results/{result['id']}/decide",
                        json={"decision": triage}).json()
    assert again["decision"]["decision"]["type"] == "triage"
    # 振り分けの境目は 1 / (9 + 1) 以上
    assert again["decision_threshold"]["value"] == pytest.approx(0.1)
    assert again["decision_threshold"]["inclusive"] is True
    assert again["backtest"] is None
    # 振り分けの列だけが残り, 選ぶ型の列は消える
    columns = client.get(
        f"/api/results/{result['id']}/rows?limit=5"
    ).json()["columns"]
    assert "expected_cost" in columns and "gain_if_acted" not in columns
    bad = client.post(f"/api/results/{result['id']}/decide",
                      json={"decision": {"type": "quantity"}})
    assert bad.status_code == 400

    # 意思決定を外す
    off = client.post(f"/api/results/{result['id']}/decide",
                      json={"decision": None}).json()
    assert off["decision"] is None


@pytest.mark.usefixtures("legacy_rivals")
def test_decide_trial(client: TestClient) -> None:
    """
    決め方を試しても結果が書き換わらず, 試した値で決め直した結論が返る
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    decision = churn["description"]["decision"]
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": decision},
    ).json()
    before = result["decision"]["summary"]["acting"]

    # 件数の上限を 3 件に絞ると, 行動する行が減る
    trial = client.post(
        f"/api/results/{result['id']}/decide-trial",
        json={"decision": {**decision, "budget": 3}},
    ).json()
    assert trial["decision"]["summary"]["acting"] == 3 < before
    assert "frame" not in trial["decision"]
    # 正解の列のある見本なので, 行動を正解と比べた数も試した前提で数え直す
    counted = result["check"]["actions"]
    tried = trial["actions"]
    assert counted["caught"] + counted["false_alarms"] == before
    assert tried["caught"] + tried["false_alarms"] == 3
    assert tried["positives"] == counted["positives"]
    assert tried["caught"] + tried["missed"] == tried["positives"]

    # 結果は書き換わらず, 表の列も変わらない
    after = client.get(f"/api/results/{result['id']}").json()
    assert after["decision"]["summary"]["acting"] == before
    assert after["decision"]["decision"] == result["decision"]["decision"]
    rows = client.get(f"/api/results/{result['id']}/rows?limit=5").json()
    assert "gain_if_acted" in rows["columns"]
    assert after["check"]["actions"] == counted

    # 決め直すと結果の数も数え直し, 意思決定を外すと数も外す
    decided = client.post(
        f"/api/results/{result['id']}/decide",
        json={"decision": {**decision, "budget": 3}},
    ).json()
    assert decided["check"]["actions"] == tried
    assert decided["brief"]["answer_check"].startswith("正解と比べた ")
    # 結論を出し直しても, 決め直した行動の数のまま数え直す
    concluded = client.post(
        f"/api/results/{result['id']}/conclude", json={"rules": {}}
    ).json()
    assert concluded["check"]["actions"] == tried
    off = client.post(
        f"/api/results/{result['id']}/decide", json={"decision": None}
    ).json()
    assert "actions" not in off["check"]

    # 決め方が空か, 決められない値は 400
    empty = client.post(
        f"/api/results/{result['id']}/decide-trial", json={"decision": None}
    )
    assert empty.status_code == 400
    bad = client.post(
        f"/api/results/{result['id']}/decide-trial",
        json={"decision": {"type": "quantity"}},
    )
    assert bad.status_code == 400


# 元の実験を損の差の表で判定した緑 (問題の設定で答えた損得で数えた判定)
DECISION_GOOD: dict[str, Any] = {
    "level": "good", "title": "比べる相手を上回りました",
    "text": "問題の設定で決めた損得で数えると、テスト用の 300 行の損は 120 "
            "でした。",
    "chance": None, "reason": None, "split": "test", "rows": 300,
    "p_value": 0.001, "columns": [], "measure": "decision",
    "metric_verdict": None,
}


@pytest.fixture
def decision_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    結果の元の実験の判定を, 損の差の表で判定した緑に差し替える関数

    見本の推論パッケージは元の実験をたどれないので, 結論の判定の順の
    2 (決め直した損得) を API を通して確かめるために使う

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    import ml_provide.api

    monkeypatch.setattr(
        ml_provide.api, "result_origin",
        lambda *_args, **_kwargs: (dict(DECISION_GOOD), None),
    )


@pytest.mark.usefixtures("legacy_rivals", "decision_origin")
def test_trained_decision_kept(client: TestClient) -> None:
    """
    推論パッケージの決め方のまま推論した結果は, 決め直した損得として
    灰にならないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"],
              "decision": churn["description"]["decision"]},
    ).json()

    # 結論は元の実験の緑 (決め直していないので, 灰の理由は出ない)
    brief = result["brief"]
    assert (brief["verdict"], brief["level"]) == ("reliable", "good")
    assert brief["basis"] == "experiment"
    assert "決め直した損得" not in brief["reason"]
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["level"] == "good"


@pytest.mark.usefixtures("legacy_rivals", "decision_origin")
def test_changed_decision_gray(client: TestClient) -> None:
    """
    損得を決め直すと結論が灰になり, 推論パッケージの決め方に戻すと元の
    実験の判定に戻ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    decision = churn["description"]["decision"]
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": decision},
    ).json()
    url = f"/api/results/{result['id']}/decide"

    # 振り分けに決め直すと, 決め直した損得ではまだ判定していないので灰
    triage = {"type": "triage", "positive": "解約", "miss_cost": 9,
              "false_alarm_cost": 1}
    changed = client.post(url, json={"decision": triage}).json()["brief"]
    assert (changed["verdict"], changed["level"]) == ("unknown", "unknown")
    assert "決め直した損得では、まだ判定していません。" in changed["reason"]
    assert "basis" not in changed

    # 件数の上限だけの違いは境目を変えないので, 灰にしない
    budget = client.post(
        url, json={"decision": {**decision, "budget": 3}}
    ).json()["brief"]
    assert budget["level"] == "good"

    # 推論パッケージの決め方に戻すと, 元の実験の判定に戻る
    back = client.post(url, json={"decision": decision}).json()["brief"]
    assert (back["verdict"], back["level"]) == ("reliable", "good")
    assert client.get(
        f"/api/results/{result['id']}"
    ).json()["brief"]["level"] == "good"


@pytest.mark.usefixtures("legacy_rivals", "decision_origin")
def test_old_result_changed_gray(
    tmp_path: Path, client: TestClient
) -> None:
    """
    推論パッケージの決め方を持たない前の結果でも, 決め直した損得なら灰に
    なり, 決め直していなければ元の実験の判定のままなことを確かめる関数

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
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    decision = churn["description"]["decision"]
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": decision},
    ).json()
    # (trained_decision をコピーする前に推論した結果の形)
    file = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(file.read_text(encoding="utf-8"))
    del meta["trained_decision"]
    file.write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )

    # 決め直していない前の結果は, 元の実験の緑のまま
    one = client.get(f"/api/results/{result['id']}").json()["brief"]
    assert (one["verdict"], one["level"]) == ("reliable", "good")
    assert client.get("/api/results").json()[0]["brief"]["level"] == "good"

    # 振り分けに決め直すと, 推論パッケージの決め方と比べて灰
    url = f"/api/results/{result['id']}/decide"
    triage = {"type": "triage", "positive": "解約", "miss_cost": 9,
              "false_alarm_cost": 1}
    changed = client.post(url, json={"decision": triage}).json()["brief"]
    assert (changed["verdict"], changed["level"]) == ("unknown", "unknown")
    assert "決め直した損得では、まだ判定していません。" in changed["reason"]
    listed = client.get("/api/results").json()[0]["brief"]
    assert listed["level"] == "unknown"
    # (読んだ決め方は result.yaml に書き戻さない)
    stored = yaml.safe_load(file.read_text(encoding="utf-8"))
    assert "trained_decision" not in stored

    # 推論パッケージの決め方に戻すと, 元の実験の判定に戻る
    back = client.post(url, json={"decision": decision}).json()["brief"]
    assert (back["verdict"], back["level"]) == ("reliable", "good")


@pytest.mark.usefixtures("legacy_rivals", "decision_origin")
def test_trial_keeps_verdict(client: TestClient) -> None:
    """
    「前提を変えて試す」の間は, 結果の結論の判定が変わらないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"],
              "decision": churn["description"]["decision"]},
    ).json()

    # 違う型の損得で試しても, 結果の要約は試す前のまま
    triage = {"type": "triage", "positive": "解約", "miss_cost": 9,
              "false_alarm_cost": 1}
    tried = client.post(
        f"/api/results/{result['id']}/decide-trial",
        json={"decision": triage},
    )
    assert tried.status_code == 200, tried.text
    after = client.get(f"/api/results/{result['id']}").json()
    assert after["brief"] == result["brief"]
    assert after["brief"]["level"] == "good"

    # 試した前提の要約は, 同じ前提で決め直した後の要約と同じ (判定の印と
    # 理由の箇条に, 動かす前の前提の数を混ぜない)
    trial = tried.json()["brief"]
    assert (trial["verdict"], trial["level"]) == ("unknown", "unknown")
    decided = client.post(
        f"/api/results/{result['id']}/decide", json={"decision": triage}
    ).json()
    assert trial == decided["brief"]


@pytest.mark.parametrize(
    "update",
    [
        {"value": -1},
        {"cost": -5},
        {"effect": 1.5},
        {"effect": -0.1},
        {"budget": -1},
        {"budget": 2.5},
        {"budget": "多い"},
        {"budget": True},
        {"value": "高い"},
        {"value": True},
        {"value": 1e308},
        {"budget": 10**30},
    ],
)
def test_decide_trial_refuses_bad_values(
    client: TestClient, update: dict[str, Any]
) -> None:
    """
    決め直せない値 (負の数, 範囲の外の数, 文字, 真偽値, 整数でない件数,
    大きすぎる値) で試すと 400 になり, 結果は書き換わらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    update: dict[str, Any]
        決め方に重ねる値

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    decision = churn["description"]["decision"]
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": decision},
    ).json()
    trial = client.post(
        f"/api/results/{result['id']}/decide-trial",
        json={"decision": {**decision, **update}},
    )
    assert trial.status_code == 400, trial.text
    after = client.get(f"/api/results/{result['id']}").json()
    assert after["decision"]["decision"] == result["decision"]["decision"]


def test_decide_trial_refuses_large_body(client: TestClient) -> None:
    """
    大きすぎる本文は 413 で断り, 形の違う本文は 400 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    decision = churn["description"]["decision"]
    result = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": decision},
    ).json()
    url = f"/api/results/{result['id']}/decide-trial"
    big = client.post(url, json={"decision": {**decision, "note": "あ" * 20000}})
    assert big.status_code == 413
    wrong = client.post(url, content=b"[1, 2]")
    assert wrong.status_code == 400


def test_remeasure(client: TestClient) -> None:
    """
    過去のデータの結果で予測誤差を確かめ, 推論パッケージに反映できることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 来店数の見本の過去のデータ (目的の列あり) を推論
    added = client.post("/api/samples").json()
    shop = next(b for b in added if "来店数" in b["name"])
    result = client.post(
        f"/api/bundles/{shop['id']}/predict",
        json={"source": shop["sample_past"], "decision": {}},
    ).json()

    # 確かめるだけでは推論パッケージは変わらない
    checked = client.post(f"/api/results/{result['id']}/remeasure",
                          json={"write": False}).json()
    assert checked["written"] is False and checked["rows"] > 0
    assert "80" in checked["before"]["coverage"]
    described = client.get(f"/api/bundles/{shop['id']}").json()
    assert described["description"]["uncertainty"]["split"] != "recent"

    # 反映すると, 推論パッケージの説明の予測誤差が実績の分割になる
    saved = client.post(f"/api/results/{result['id']}/remeasure",
                        json={"write": True}).json()
    assert saved["written"] is True
    described = client.get(f"/api/bundles/{shop['id']}").json()
    assert described["description"]["uncertainty"]["split"] == "recent"
    assert described["description"]["uncertainty"]["restorable"] is True

    # 店ごとに分けて測り, 反映すると推論パッケージの説明に分けた列と種類の数
    grouped = client.post(f"/api/results/{result['id']}/remeasure",
                          json={"write": True, "groups": "shop"})
    assert grouped.status_code == 200, grouped.text
    assert any("shop ごと" in s for s in grouped.json()["sentences"])
    described = client.get(f"/api/bundles/{shop['id']}").json()
    groups = described["description"]["uncertainty"]["groups"]
    assert groups["column"] == "shop" and groups["count"] >= 2

    # 無い列と目的の列では分けられない (空は分けない)
    for column in ("nothing", "visitors", "prediction", "p:x", "status"):
        bad = client.post(f"/api/results/{result['id']}/remeasure",
                          json={"write": False, "groups": column})
        assert bad.status_code == 400
        assert "groups" in bad.json()["detail"]
    plain = client.post(f"/api/results/{result['id']}/remeasure",
                        json={"write": False, "groups": ""}).json()
    assert not any("ごとの予測誤差" in s for s in plain["sentences"])

    # 作ったときの記録に戻すと, もう戻せない
    back = client.post(
        f"/api/bundles/{shop['id']}/restore-uncertainty"
    ).json()
    assert back["description"]["uncertainty"]["split"] != "recent"
    again = client.post(f"/api/bundles/{shop['id']}/restore-uncertainty")
    assert again.status_code == 400

    # 日々の売上の見本の過去のデータで, 7 期先までの予測誤差
    daily = next(b for b in added if "日々の売上" in b["name"])
    past = client.post(
        f"/api/bundles/{daily['id']}/predict",
        json={"source": daily["sample_past"], "decision": {}},
    ).json()
    steps = client.post(f"/api/results/{past['id']}/remeasure",
                        json={"write": False, "horizon": 7,
                              "time": "date"}).json()
    # 文は ML-Inference が決めるのでコピーせず, 段を渡さないときより 1 文多い
    # ことだけを見る
    plain = client.post(f"/api/results/{past['id']}/remeasure",
                        json={"write": False}).json()
    added_sentences = set(steps["sentences"]) - set(plain["sentences"])
    assert len(added_sentences) == 1
    no_time = client.post(f"/api/results/{past['id']}/remeasure",
                          json={"write": False, "horizon": 7})
    assert no_time.status_code == 400

    # 目的の列の無い入力の結果は測り直せない
    fresh = client.post(
        f"/api/bundles/{shop['id']}/predict",
        json={"source": shop["sample_input"], "decision": {}},
    ).json()
    bad = client.post(f"/api/results/{fresh['id']}/remeasure",
                      json={"write": False})
    assert bad.status_code == 400


def test_remeasure_keeps_experiment(
    client: TestClient, tmp_path: Path
) -> None:
    """
    学習の実験の中の推論パッケージに反映するときは, 実験を書き換えずに保存場所へコピーする
    ことを確かめる関数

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
    # 見本の推論パッケージを, 実験のディレクトリの中の inference にコピーして登録
    added = client.post("/api/samples").json()
    shop = next(b for b in added if "来店数" in b["name"])
    run = tmp_path / "outputs" / "shop" / "2026-11-17" / "22-00-00"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    shutil.copytree(shop["path"], run / "inference")
    original = (run / "inference" / "inference.yaml").read_text("utf-8")
    entry = client.post("/api/bundles",
                        json={"path": str(run / "inference")}).json()
    result = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"source": shop["sample_past"], "decision": {}},
    ).json()

    # 確かめるだけならコピーせず, 反映するとコピーした方への書き込み
    checked = client.post(f"/api/results/{result['id']}/remeasure",
                          json={"write": False}).json()
    assert checked["copied_to"] is None
    saved = client.post(f"/api/results/{result['id']}/remeasure",
                        json={"write": True}).json()
    assert saved["written"] is True and saved["copied_to"]
    assert "書き換えず" in saved["sentences"][0]
    assert (run / "inference" / "inference.yaml").read_text("utf-8") == (
        original
    )
    moved = client.get(f"/api/bundles/{entry['id']}").json()
    assert moved["path"] == saved["copied_to"]
    assert moved["description"]["uncertainty"]["split"] == "recent"
    assert moved["copied_from"] == str((run / "inference").resolve())

    # 2 回目はコピーした方に書き, 戻すのもコピーした方. 実験のファイルは変わらない
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    again = client.post(f"/api/results/{result['id']}/remeasure",
                        json={"write": True}).json()
    assert again["copied_to"] is None
    back = client.post(f"/api/bundles/{entry['id']}/restore-uncertainty")
    assert back.status_code == 200
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == (
        before
    )

    # コピー元の場所はもう一度登録できない. 消すとコピーだけが消える
    twice = client.post("/api/bundles", json={"path": str(run / "inference")})
    assert twice.status_code == 400
    assert client.delete(f"/api/bundles/{entry['id']}").status_code == 204
    assert not Path(saved["copied_to"]).exists()
    assert (run / "inference" / "inference.yaml").is_file()


def test_compare_results(tmp_path: Path, client: TestClient) -> None:
    """
    同じ推論パッケージか同じ入力の結果を並べ, 比べられない組は理由を返すことを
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
    # 同じ推論パッケージと入力で決め方だけ違う 2 つ
    paths = write_project(tmp_path / "project")
    first = create(client, paths)
    second = create(client, paths)
    other = tmp_path / "other.csv"
    shutil.copy(paths["csv"], other)

    def predict(bundle: dict[str, Any], source: Path, rules: Any) -> str:
        response = client.post(
            f"/api/bundles/{bundle['id']}/predict",
            json={"source": str(source), "rules": rules},
        )
        assert response.status_code == 201, response.text
        result_id: str = response.json()["id"]
        return result_id

    held = predict(first, paths["csv"], {"min_confidence": 0.55})
    free = predict(first, paths["csv"], {})
    shared = predict(second, paths["csv"], {})
    apart = predict(second, other, {})

    both = client.get(f"/api/results/compare?ids={held},{free}").json()
    assert both["comparable"] and both["basis"] == ["bundle", "source"]
    assert [r["id"] for r in both["results"]] == [held, free]
    assert both["results"][0]["rules"] == {"min_confidence": 0.55}
    assert both["results"][1]["summary"]["rows"] == 40

    # 推論パッケージが違っても入力が同じなら比べる. パッケージも入力も違えば理由
    same_source = client.get(
        f"/api/results/compare?ids={free},{shared}"
    ).json()
    assert same_source["comparable"] and same_source["basis"] == ["source"]
    same_bundle = client.get(
        f"/api/results/compare?ids={shared},{apart}"
    ).json()
    assert same_bundle["basis"] == ["bundle"]
    neither = client.get(f"/api/results/compare?ids={free},{apart}").json()
    assert not neither["comparable"] and neither["basis"] == []
    assert "推論パッケージも入力も違う" in neither["reasons"][0]
    assert len(neither["results"]) == 2

    # 空の区切りと前後の空白は除く
    spaced = client.get(
        f"/api/results/compare?ids= {held},, {free} ,"
    ).json()
    assert [r["id"] for r in spaced["results"]] == [held, free]

    # 選び方のエラー (長すぎる ids も 400)
    for ids, status in (
        (held, 400), (f"{held},{held}", 400),
        (",".join([held] * 7), 400), (f"{held},missing", 404),
        ("a" * 1001, 400),
    ):
        response = client.get(f"/api/results/compare?ids={ids}")
        assert response.status_code == status, ids


def test_comparison_reasons() -> None:
    """
    種類の違う結果と列の出力でない結果を比べない理由を確かめる関数

    Returns
    ----------
    None
    """
    from ml_provide.api import comparison

    table = {"bundle_id": "a", "task": "classification",
             "source_path": "/data.csv"}
    found = comparison([table, {**table, "task": "regression"}])
    assert found["basis"] == ["bundle", "source"]
    assert ["タスク" in r for r in found["reasons"]] == [True]
    found = comparison([table, {**table, "column_output": False}])
    assert ["列の出力でない" in r for r in found["reasons"]] == [True]
    # 推論パッケージの id が無い古い結果はパッケージの場所で見る
    old = {"bundle": {"path": "/bundles/a"}, "task": "classification"}
    found = comparison([old, {**old, "bundle_id": None}])
    assert found["basis"] == ["bundle"] and found["reasons"] == []
    found = comparison([old, {**old, "bundle": {"path": "/bundles/b"}}])
    assert found["basis"] == []
    # 書いた文 (読んだファイルの無い入力) は同じ入力としない
    texts = {"bundle_id": "a", "task": "classification"}
    found = comparison([texts, {**texts, "bundle_id": "b"}])
    assert found["basis"] == [] and len(found["reasons"]) == 1
    assert not found["grouping"]

    # 群分けの結果は同じ推論パッケージで, 残した群が同じ組だけ (同じ入力でも違う
    # 推論パッケージなら比べない)
    learned = [{"group": 0, "rows": 3, "share": 1.0}]
    cluster = {
        "bundle_id": "a", "task": "classification",
        "source_path": "/data.csv", "column_output": False,
        "output_form": "cluster",
        "grouping": {"k": 1, "columns": ["x"], "learned": learned,
                     "texts": []},
    }
    found = comparison([
        cluster, {**cluster, "source_path": "/later.csv",
                  "grouping": {**cluster["grouping"], "texts": ["x"]}}
    ])
    assert found["grouping"] and found["reasons"] == []
    assert found["basis"] == ["bundle"]
    found = comparison([cluster, {**cluster, "bundle_id": "b"}])
    assert found["basis"] == ["source"]
    assert ["違うグループ分けの推論パッケージ" in r for r in found["reasons"]] == [True]
    # 群の数, 学習のときの群の要約, 群を作る列のどれか 1 つが違っても
    # 違う推論パッケージとする
    for change in ({"k": 2},
                   {"learned": [{"group": 0, "rows": 4, "share": 1.0}]},
                   {"columns": ["y"]}):
        moved = {**cluster["grouping"], **change}
        found = comparison([cluster, {**cluster, "grouping": moved}])
        assert found["basis"] == ["bundle", "source"], change
        assert ["違うグループ分けの推論パッケージ" in r for r in found["reasons"]] == [
            True
        ], change
    # 3 つのうち 1 つだけ推論パッケージが違う組 (A, A, B) も比べない
    found = comparison([
        cluster, {**cluster, "source_path": "/later.csv"},
        {**cluster, "bundle_id": "b", "source_path": "/later.csv"},
    ])
    assert found["basis"] == []
    assert ["違うグループ分けの推論パッケージ" in r for r in found["reasons"]] == [True]
    # 群の情報を持たない古い結果は, 同じ推論パッケージでも古い結果の理由だけ
    old_cluster = {k: v for k, v in cluster.items() if k != "grouping"}
    for pair in ([old_cluster, old_cluster], [cluster, old_cluster]):
        found = comparison(pair)
        assert found["grouping"] and found["basis"] == ["bundle", "source"]
        assert ["グループの情報が無い古い" in r for r in found["reasons"]] == [
            True
        ]
    # 群分けと他の結果の混ざった組は, 形の違う理由 (列の出力でない理由は
    # 出さない)
    found = comparison([cluster, table])
    assert not found["grouping"]
    assert ["グループ分けの結果と他の結果" in r for r in found["reasons"]] == [
        True
    ]


def test_browse_missing(client: TestClient, tmp_path: Path) -> None:
    """
    開く場所が無いときとディレクトリでないときの 404 の文を確かめる関数

    Parameters
    ----------
    client: TestClient
        トークン付きのクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    """
    missing = tmp_path / "none"
    response = client.get("/api/browse", params={"path": str(missing)})
    assert response.status_code == 404
    assert response.json()["detail"] == (
        f"フォルダ {missing.resolve()} が見つかりません。"
    )
    file = tmp_path / "a.txt"
    file.write_text("a", encoding="utf-8")
    response = client.get("/api/browse", params={"path": str(file)})
    assert response.status_code == 404
    assert response.json()["detail"] == (
        f"{file.resolve()} はフォルダではありません。"
    )
