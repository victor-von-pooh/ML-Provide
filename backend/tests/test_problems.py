import shutil
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import TARGET_KINDS, example_problem
from samples import CLASSIFICATION_SAMPLE, FORECAST_SAMPLE
from test_api import write_project

from ml_provide.app import create_app
from ml_provide.problems import issues_of, training_columns, with_baseline
from ml_provide.samples import SAMPLES, write_sample

# テストで使うトークン
TOKEN = "test-token"

# バージョン 1 の問題の設定のファイル (総菜の見本を日々の売上の見本の列に
# 合わせたもの. バージョン 2 の shop_problem と同じ答え)
SHOP_V1 = """
format_version: 1
name: 総菜を作る量
created_at: "2026-11-17T21:30:00+09:00"
updated_at: "2026-11-17T21:45:00+09:00"
issue:
  owner: 店長
  pain: 総菜の廃棄が多く, 夕方には品切れも出る
  current: 前の週の同じ曜日と同じ数を作る
  kpi: {name: 廃棄と欠品の損, unit: 円 / 月, current: 1200000,
        target: 960000, better: lower}
decomposition:
  - {cause: 作る量が勘で決まる, lever: 作る量を予測から決める, ml: true}
  - {cause: 値引きが遅い, lever: 値引きの時刻を決める, ml: false}
action:
  who: 店長
  when: 前の日の 17 時
  what: 品ごとの作る量
  decision: {type: quantity, under_cost: 200, over_cost: 150}
  basis: 欠品は粗利 200 円, 廃棄は原価 150 円
ml:
  use: true
  reason: 品と日による売れ方の違いが大きい
  predict: 翌日の品ごとの売れる数
  row: 店, 日ごとの 1 行
  target: sales
  task: forecasting
  time_column: date
  series_by: [shop]
  available_lag: 2
  horizon: 1
  baseline: 前の週の同じ曜日と同じ数
  consumer: rule
information:
  columns: [date, shop, sales]
  known: [shop]
evaluation:
  metric: mae
  link: 誤差が小さいほど損が減る
verification:
  method: both
  backtest: 過去 3 か月
  trial: 1 店で 4 週間
  success: 損が 2 割少ない
operation:
  review: 月に 1 回
  approver: 本部
  stop: 損が悪い月が 2 回続いたら止める
  remeasure: 月に 1 回, 前の月の実績で予測誤差を確かめる
"""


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


def shop_problem() -> dict[str, Any]:
    """
    総菜の見本の問題の設定を, 日々の売上の見本の列 (日付, 店, 売上) に
    合わせる関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict[str, Any]
        店ごとに売上を予測し, 量を決める問題の設定
    """
    # 品と客数の無い表. 系列は店だけ
    problem = example_problem(FORECAST_SAMPLE)
    for key, value in (
        ("information.columns", ["date", "shop", "sales"]),
        ("ml.parts.0.series_by", ["shop"]),
        ("information.known", ["shop"]),
        ("information.unknown", None),
    ):
        problem = ml_quest.answer(problem, key, value)

    return problem


def project_bundle(
    client: TestClient, tmp_path: Path, source: str
) -> tuple[Path, dict[str, Any]]:
    """
    骨組みのプロジェクトのように, 問題の設定を持つディレクトリの実験の
    中に推論パッケージをコピーして登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    source: str
        コピーする推論パッケージの場所

    Returns
    ----------
    made: tuple[Path, dict[str, Any]]
        プロジェクトのディレクトリと, 登録した推論パッケージ
    """
    # プロジェクト/problem.yaml と プロジェクト/experiments/run/bundle
    project = tmp_path / "project"
    ml_quest.save_problem(shop_problem(), project)
    place = project / "experiments" / "run" / "bundle"
    shutil.copytree(source, place)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    made = (project, bundle)

    return made


def test_link_and_predict(client: TestClient, tmp_path: Path) -> None:
    """
    推論パッケージの場所から問題の設定の候補を見つけ, つないで読んだ損得と結論の
    決め方で推論できることを確かめる関数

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
    # 見本の推論パッケージ (保存場所の中) には候補が無い. プロジェクトの中なら候補
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    state = client.get(f"/api/bundles/{daily['id']}/problem").json()
    assert state == {"path": None, "problem_id": None, "linked": None,
                     "error": None, "hint": None, "hint_note": None,
                     "hint_project": False}
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    url = f"/api/bundles/{bundle['id']}/problem"
    state = client.get(url).json()
    assert state["hint"] == str((project / "problem.yaml").resolve())

    # つなぐと, 問題の設定の損得と, 推論パッケージの既定値に重ねた結論の決め方
    state = client.put(url, json={"path": state["hint"]}).json()
    linked = state["linked"]
    assert linked["decision"] == {"type": "quantity", "under_cost": 200,
                                  "over_cost": 150}
    assert linked["conclusion"] == {"group_by": "shop"}
    assert linked["basis"] == "欠品は粗利 200 円、廃棄は原価 150 円"
    assert "量を決める" in linked["text"] and linked["issues"] == []
    assert client.get("/api/bundles").json()[0]["problem"] == str(
        (project / "problem.yaml").resolve()
    )

    # 読んだ値で推論できる
    result = client.post(f"/api/bundles/{bundle['id']}/predict", json={
        "source": daily["sample_past"], "decision": linked["decision"],
        "rules": linked["conclusion"],
    })
    assert result.status_code == 201, result.text
    assert result.json()["decision"]["decision"]["under_cost"] == 200

    # 問題の設定を直すと, 次に読むときから使う (中身のハッシュ値も変わる)
    problem = ml_quest.answer(
        ml_quest.load_problem(project), "action.decision",
        {"type": "quantity", "under_cost": 300, "over_cost": 150},
    )
    ml_quest.save_problem(problem, project)
    again = client.get(url).json()["linked"]
    assert again["decision"]["under_cost"] == 300
    assert again["version"] != linked["version"]

    # 外す
    state = client.put(url, json={"path": None}).json()
    assert state["path"] is None and state["hint"] is not None
    assert "problem" not in client.get("/api/bundles").json()[0]


@pytest.mark.parametrize(("kind", "reading"), [
    ("decide", "予測を見て人が決める"),
    ("build", "予測をそのまま使う"),
    ("learn", "予測をそのまま使う"),
])
def test_link_without_decision(
    client: TestClient, tmp_path: Path, kind: str, reading: str
) -> None:
    """
    意思決定しないと答えた問題と, 損得を聞かない種類の課題をつなぐと, 推論の
    意思決定が空になり, その理由の文が課題の種類に合うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: str
        課題の種類
    reading: str
        意思決定が空の理由の文に入る, 予測の使い方

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    problem = ml_quest.answer(
        ml_quest.load_problem(project), "issue.kind", kind
    )
    # 作る課題と知る課題は, 前に答えた損得が残っていても使わない
    if kind == "decide":
        problem = ml_quest.answer(
            problem, "action.decision", {"type": "none"}
        )
    else:
        assert ml_quest.get_value(problem, "action.decision.under_cost")
    ml_quest.save_problem(problem, project)
    linked = client.put(
        f"/api/bundles/{bundle['id']}/problem",
        json={"path": str(project / "problem.yaml")},
    ).json()["linked"]
    assert linked["handled"] and linked["decision"] is None
    assert linked["text"] == f"意思決定しない ({reading})"


def test_guard_from_problem(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    つないだ問題の設定の守る指標を, たどり直しでこの方針の行動で数える
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        守る指標のエラーを起こすための差し替え

    Returns
    ----------
    None
    """
    # つないでいなければ守る指標は無い
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    decision = {"type": "quantity", "under_cost": 200, "over_cost": 150}
    made = client.post(f"/api/bundles/{bundle['id']}/predict", json={
        "source": daily["sample_past"], "decision": decision,
    })
    assert made.status_code == 201, made.text
    replay_url = f"/api/results/{made.json()['id']}/backtest"
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    assert replay.json()["backtest"]["guard"] is None

    # 欠品の割合を 1 割以下に守る. 数えた割合と守れたかと文
    problem = ml_quest.load_problem(project)
    for key, value in (("issue.guard.name", "欠品の率"),
                       ("issue.guard.better", "lower"),
                       ("issue.guard.line", 0.1),
                       ("issue.guard.counted", "shortage_rate")):
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, project)
    url = f"/api/bundles/{bundle['id']}/problem"
    linked = client.put(url, json={"path": str(project / "problem.yaml")})
    assert linked.status_code == 200, linked.text
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    backtest = replay.json()["backtest"]
    guard = backtest["guard"]
    assert guard["name"] == "欠品の率"
    assert guard["counted"] == "shortage_rate"
    assert guard["line"] == 0.1 and guard["better"] == "lower"
    assert 0 <= guard["value"] <= 1
    assert guard["kept"] == (guard["value"] <= 0.1)
    assert any("ガードレール指標「欠品の率」" in s and " %" in s
               for s in backtest["sentences"])

    # 指していない守る指標は数えず, 課題の場で数えると添える
    ml_quest.save_problem(
        ml_quest.answer(problem, "issue.guard.counted", "none"), project
    )
    guard = client.post(replay_url).json()["backtest"]["guard"]
    assert guard["value"] is None and guard["kept"] is None
    assert guard["note"] == ml_inference.GUARD_UNCOUNTED

    # 結果の型で数えられない量 (型を変えて決め直した結果) は, 量の説明で
    # 通知する (名前は出さない)
    monkeypatch.setattr(
        "ml_provide.api.linked_guard",
        lambda entry: ({"name": "選ぶ数", "counted": "selected"}, None),
    )
    refused = client.post(replay_url)
    assert refused.status_code == 400
    detail = refused.json()["detail"]
    assert "選んだ件数" in detail and "selected" not in detail

    # ML-Inference の守る指標のエラーはユーザーへのエラー (400)
    monkeypatch.setattr(
        "ml_provide.api.linked_guard",
        lambda entry: ({"name": "欠品の率", "better": "up"}, None),
    )
    refused = client.post(replay_url)
    assert refused.status_code == 400
    # エラーメッセージは ML-Inference が返すのでコピーせず, エラーがあることを
    # 確かめる
    assert refused.json()["detail"]

    # 守る指標があって推論に渡せない問題の設定 (機械学習を使わない) は,
    # 理由を添えて断る
    monkeypatch.undo()
    ml_quest.save_problem(
        ml_quest.answer(problem, "ml.use", False), project
    )
    refused = client.post(replay_url)
    assert refused.status_code == 400
    assert "ガードレール指標「欠品の率」" in refused.json()["detail"]


def test_backtest_without_guard_of_broken_problem(
    client: TestClient, tmp_path: Path
) -> None:
    """
    つないだ後に崩れた問題の設定でも, 守る指標が無いか有無を見られなければ
    たどり直せることを確かめる関数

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
    # 守る指標の無い問題の設定をつないで推論する
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    url = f"/api/bundles/{bundle['id']}/problem"
    linked = client.put(url, json={"path": str(project / "problem.yaml")})
    assert linked.status_code == 200, linked.text
    made = client.post(f"/api/bundles/{bundle['id']}/predict", json={
        "source": daily["sample_past"],
        "decision": {"type": "quantity", "under_cost": 200, "over_cost": 150},
    })
    assert made.status_code == 201, made.text
    replay_url = f"/api/results/{made.json()['id']}/backtest"
    problem = ml_quest.load_problem(project)

    # 機械学習を使わない (推論に渡せない) が, 守る指標が無いので通る
    ml_quest.save_problem(
        ml_quest.answer(problem, "ml.use", False), project
    )
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    backtest = replay.json()["backtest"]
    assert backtest["guard"] is None
    assert not any("ガードレール指標" in s for s in backtest["sentences"])

    # 別の問題の設定に置き換わった場合は, 数えずに通知する
    other = {**problem, "created_at": "2026-01-01T00:00:00+09:00"}
    ml_quest.save_problem(other, project)
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    assert any("上書きされているので、ガードレール指標は数えていません" in s
               for s in replay.json()["backtest"]["sentences"])

    # 読めない, 消えた場合も, 数えずに通知する
    (project / "problem.yaml").write_text("- 壊れた", encoding="utf-8")
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    assert any("読めないので、ガードレール指標は数えていません" in s
               for s in replay.json()["backtest"]["sentences"])
    (project / "problem.yaml").unlink()
    replay = client.post(replay_url)
    assert replay.status_code == 200, replay.text
    assert replay.json()["backtest"]["guard"] is None
    assert any("読めないので、ガードレール指標は数えていません" in s
               for s in replay.json()["backtest"]["sentences"])


def test_current_from_problem(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定の今のやり方 (k 期前) を意思決定の current に入れ, 列を足さずに
    たどり直しで比べられることを確かめる関数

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
    # 前の週の同じ曜日と同じ量 (7 期前). 時刻の列と店の系列を足した決まり
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    problem = ml_quest.answer(
        ml_quest.load_problem(project), "action.current",
        {"type": "lag", "periods": 7},
    )
    problem["data"] = {**(problem.get("data") or {}),
                       "interval_seconds": 86400.0}
    ml_quest.save_problem(problem, project)
    url = f"/api/bundles/{bundle['id']}/problem"
    linked = client.put(
        url, json={"path": str(project / "problem.yaml")}
    ).json()["linked"]
    assert linked["decision"]["current"] == {
        "type": "lag", "periods": 7, "time": "date", "by": ["shop"],
        "freq": "86400s",
    }
    assert linked["issues"] == []

    # 過去のデータ (今のやり方の列は無い) で推論してたどり直す
    result = client.post(f"/api/bundles/{bundle['id']}/predict", json={
        "source": daily["sample_past"], "decision": linked["decision"],
        "rules": linked["conclusion"],
    })
    assert result.status_code == 201, result.text
    replay = client.post(f"/api/results/{result.json()['id']}/backtest")
    assert replay.status_code == 200, replay.text
    backtest = replay.json()["backtest"]
    assert "今のやり方" in backtest["policies"]
    assert any("7 期前の値と同じ量" in s for s in backtest["sentences"])

    # 列の今のやり方は列の決まり (置いた後の量)
    column = ml_quest.answer(problem, "action.current",
                             {"type": "column", "column": "sales"})
    ml_quest.save_problem(column, project)
    linked = client.get(url).json()["linked"]
    assert linked["decision"]["current"] == {"type": "column",
                                             "column": "sales"}

    # 学習のデータに無い列の決まりは, つなぐときに通知する
    missing = ml_quest.answer(problem, "information.columns",
                              ["date", "shop", "sales", "planned"])
    missing = ml_quest.answer(missing, "action.current",
                              {"type": "column", "column": "planned"})
    ml_quest.save_problem(missing, project)
    linked = client.get(url).json()["linked"]
    assert any("今のやり方" in i and "planned" in i
               for i in linked["issues"])


def test_baseline_needs_time() -> None:
    """
    時刻の列の無い問題の設定の k 期前は入れずに通知し, 選ぶと振り分けは
    受け渡しのままにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 時刻の列を消した問題の設定と, 量の意思決定
    problem = ml_quest.answer(shop_problem(), "action.current",
                              {"type": "mean", "periods": 3})
    problem = ml_quest.answer(problem, "ml.parts.0.time_column", None)
    quantity = {"type": "quantity", "under_cost": 2, "over_cost": 1}
    decision, notes = with_baseline(problem, quantity)
    assert decision == quantity
    assert any("時刻の列" in note for note in notes)

    # 推論パッケージが使う, 過去の値を作る手順の時刻の列で補う (系列は ML-Inference が補う)
    decision, notes = with_baseline(problem, quantity, "date")
    assert decision == {**quantity, "current": {
        "type": "mean", "periods": 3, "time": "date",
    }}
    assert notes == []
    triage = {"type": "triage", "positive": "a", "current": "done"}
    assert with_baseline(problem, triage) == (triage, [])
    assert with_baseline(problem, None) == (None, [])


def test_link_problems(client: TestClient, tmp_path: Path) -> None:
    """
    推論パッケージと食い違う問題の設定, 推論に渡せない問題の設定, 置き換わった
    問題の設定の扱いを確かめる関数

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
    # 来店数の回帰の推論パッケージに, 売上の量の問題の設定をつなぐと目的の列が違う
    added = client.post("/api/samples").json()
    visitors = next(b for b in added if "来店数" in b["name"])
    churn = next(b for b in added if "解約" in b["name"])
    path = tmp_path / "shop"
    ml_quest.save_problem(shop_problem(), path)
    url = f"/api/bundles/{visitors['id']}/problem"
    linked = client.put(url, json={"path": str(path)}).json()["linked"]
    assert any("目的変数の列" in text for text in linked["issues"])

    # まとめる列 (総菜の店の列 store) が学習のデータに無い
    daily = next(b for b in added if "日々の売上" in b["name"])
    sozai = tmp_path / "sozai"
    ml_quest.save_problem(example_problem(FORECAST_SAMPLE), sozai)
    linked = client.put(f"/api/bundles/{daily['id']}/problem", json={
        "path": str(sozai)
    }).json()["linked"]
    assert any("まとめる列 store" in text for text in linked["issues"])

    # 場所として読めない文字は 422
    assert client.put(url, json={"path": "/tmp/a\x00b"}).status_code == 422

    # 分類の推論パッケージに量の意思決定は合わない
    other = f"/api/bundles/{churn['id']}/problem"
    linked = client.put(other, json={"path": str(path)}).json()["linked"]
    assert any(text.startswith("意思決定:") for text in linked["issues"])

    # 機械学習を使わない問題の設定と, 無い場所は断る
    plain = tmp_path / "plain"
    ml_quest.save_problem(
        ml_quest.answer(example_problem(FORECAST_SAMPLE), "ml.use", False),
        plain,
    )
    refused = client.put(url, json={"path": str(plain)})
    assert refused.status_code == 422
    assert "推論に渡せません" in refused.json()["detail"]
    assert client.put(url, json={
        "path": str(tmp_path / "none")
    }).status_code == 404

    # 別の問題の設定に置き換わると理由を出し, つなぎは残す (作った時刻
    # で見分ける)
    replaced = dict(shop_problem(), created_at="2020-01-01T00:00:00+09:00")
    ml_quest.save_problem(replaced, path)
    state = client.get(url).json()
    assert state["linked"] is None and "上書きされて" in state["error"]
    assert state["path"] == str((path / "problem.yaml").resolve())


def linked_values(linked: dict[str, Any]) -> dict[str, Any]:
    """
    つないだ問題の設定から読んだ値のうち, ファイルに依らない値を返す関数

    Parameters
    ----------
    linked: dict[str, Any]
        つないだ問題の設定から読んだ値

    Returns
    ----------
    values: dict[str, Any]
        場所, 中身のハッシュ値, 作った時刻を除いた値
    """
    # ファイルごとに違う値の除外
    values = {
        key: value for key, value in linked.items()
        if key not in ("path", "version", "created_at")
    }

    return values


def test_version1_and_version3(client: TestClient, tmp_path: Path) -> None:
    """
    バージョン 1 の問題の設定のファイルと, 今のバージョン (3) に移したファイルが,
    列の予測で同じ推論の値と意思決定を返し, バージョン 1 のファイルを
    書き換えないことを確かめる関数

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
    # バージョン 1 は YAML のまま, 今のバージョンは ML-Quest で移して保存
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    old = tmp_path / "v1" / "problem.yaml"
    old.parent.mkdir()
    old.write_text(SHOP_V1, encoding="utf-8")
    new = tmp_path / "v2"
    ml_quest.save_problem(
        ml_quest.upgrade_problem(yaml.safe_load(SHOP_V1)), new
    )
    assert ml_quest.load_problem(new)  # 保存できた今のバージョン
    assert yaml.safe_load(
        (new / "problem.yaml").read_text(encoding="utf-8")
    )["format_version"] == ml_quest.FORMAT_VERSION == 3

    # どちらも列の予測として読める値の一致
    url = f"/api/bundles/{daily['id']}/problem"
    views = []
    decisions = []
    for place in (old, new):
        linked = client.put(url, json={"path": str(place)}).json()["linked"]
        assert linked["handled"] is True
        views.append(linked_values(linked))
        result = client.post(f"/api/bundles/{daily['id']}/predict", json={
            "source": daily["sample_past"], "decision": linked["decision"],
            "rules": linked["conclusion"],
        })
        assert result.status_code == 201, result.text
        decisions.append(result.json()["decision"])
    assert views[0] == views[1]
    assert views[0]["decision"] == {"type": "quantity", "under_cost": 200,
                                    "over_cost": 150}
    assert views[0]["conclusion"] == {"group_by": "shop"}
    assert views[0]["horizon"] == 1 and views[0]["issues"] == []
    column = next(item["label"] for item in TARGET_KINDS
                  if item["value"] == "column")
    assert views[0]["role"] == f"予測する、正解の種類は{column}"
    assert decisions[0] == decisions[1]

    # バージョン 1 のファイルはそのまま (読んだ後の移行だけ)
    assert old.read_text(encoding="utf-8") == SHOP_V1

    # 知っているバージョンより新しいファイルは, 読めない理由での停止
    newer = dict(yaml.safe_load(SHOP_V1), format_version=99)
    future = tmp_path / "future" / "problem.yaml"
    future.parent.mkdir()
    future.write_text(yaml.safe_dump(newer, allow_unicode=True),
                      encoding="utf-8")
    refused = client.put(url, json={"path": str(future)})
    assert refused.status_code == 422
    assert "問題を読めません" in refused.json()["detail"]


def generate_problem() -> dict[str, Any]:
    """
    総菜の見本の課題で, 役割を「作る」にした問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict[str, Any]
        役割が作る (画像) の問題の設定
    """
    # 課題は見本のまま, 役割は作り直し (意思決定は問わない)
    problem = example_problem(FORECAST_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    for key, value in (
        ("role", "generate"), ("what", "品の見本の画像"),
        ("baseline", "手で撮る"), ("unit", "pair"), ("output", "image"),
        ("target.source", "files"), ("method", "finetune"),
        ("target.kind", "image"), ("evaluation.metric", "fid"),
    ):
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)

    return problem


def test_other_role(client: TestClient, tmp_path: Path) -> None:
    """
    列の予測でない役割の問題の設定は, つなげるが推論の値を持たず,
    まだ扱わないことを文で出し, 候補には出さないことを確かめる関数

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
    # つなぐと, 意思決定は無く結論の決め方は推論パッケージの既定値のまま
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    place = tmp_path / "generate"
    ml_quest.save_problem(generate_problem(), place)
    url = f"/api/bundles/{daily['id']}/problem"
    state = client.put(url, json={"path": str(place)})
    assert state.status_code == 200, state.text
    linked = state.json()["linked"]
    assert linked["handled"] is False
    assert linked["role"] == "生成する、正解の種類は画像"
    assert linked["decision"] is None and linked["horizon"] is None
    assert linked["basis"] is None and linked["issues"] == []
    assert "推論の結論はまだ扱いません" in linked["text"]
    assert linked["conclusion"] == {"group_by": "shop"}  # 見本の既定値

    # 読み直しても同じ値. 推論パッケージの上にあっても候補には無し
    assert client.get(url).json()["linked"] == linked
    project = tmp_path / "project"
    ml_quest.save_problem(generate_problem(), project)
    copy = project / "experiments" / "run" / "bundle"
    shutil.copytree(daily["path"], copy)
    other = client.post("/api/bundles", json={"path": str(copy)}).json()
    assert client.get(
        f"/api/bundles/{other['id']}/problem"
    ).json()["hint"] is None


def test_origin_hint(client: TestClient, tmp_path: Path) -> None:
    """
    実験にコピーした問題の設定が元の場所を持てば元を候補にし, 元が無ければ
    コピーを文付きで候補にすることを確かめる関数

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
    # 元 (保存場所) と, 骨組みのように元の場所を持つプロジェクトのコピー
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    original = tmp_path / "pathfinder" / "problems" / "one"
    ml_quest.save_problem(shop_problem(), original)
    project = tmp_path / "project"
    ml_quest.save_problem(
        {**shop_problem(), "origin": str(original / "problem.yaml")},
        project
    )
    place = project / "outputs" / "run" / "inference"
    shutil.copytree(daily["path"], place)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    url = f"/api/bundles/{bundle['id']}/problem"
    state = client.get(url).json()
    assert state["hint"] == str((original / "problem.yaml").resolve())
    assert "元の問題です" in state["hint_note"]

    # つないだ元を直すと, 次に読むときから使う
    client.put(url, json={"path": state["hint"]})
    problem = ml_quest.answer(
        ml_quest.load_problem(original), "action.decision",
        {"type": "quantity", "under_cost": 300, "over_cost": 150},
    )
    ml_quest.save_problem(problem, original)
    linked = client.get(url).json()["linked"]
    assert linked["decision"]["under_cost"] == 300
    assert linked["path"] == state["hint"]

    # 元が消えればコピーを候補にし, 届かないと伝える
    client.put(url, json={"path": None})
    shutil.rmtree(original)
    state = client.get(url).json()
    assert state["hint"] == str((project / "problem.yaml").resolve())
    assert "届きません" in state["hint_note"]

    # 元の場所を持たないコピーも, 届かないと伝える
    ml_quest.save_problem(shop_problem(), project)
    state = client.get(url).json()
    assert state["hint"] == str((project / "problem.yaml").resolve())
    assert "元の場所がありません" in state["hint_note"]


def test_shell_project_hint(client: TestClient, tmp_path: Path) -> None:
    """
    ML-Studio で選んだプロジェクト (問題の設定の識別子) を, 推論パッケージの上に候補が
    無い推論パッケージの候補にし, つないだ問題の設定が保存場所のものなら識別子を
    返すことを確かめる関数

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
    # 保存場所の問題の設定と, 保存場所の中の見本の推論パッケージ (上に候補が無い)
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    stored = tmp_path / "pathfinder" / "problems" / "one"
    ml_quest.save_problem(shop_problem(), stored)
    url = f"/api/bundles/{daily['id']}/problem"
    assert client.get(url).json()["hint"] is None

    # 選んだプロジェクトの問題の設定の候補
    state = client.get(url, params={"project": "one"}).json()
    assert state["hint"] == str((stored / "problem.yaml").resolve())
    assert state["hint_project"] is True and state["hint_note"] is None

    # 保存場所に無い識別子と, 保存場所の外を指す識別子は候補の外
    for project in ["missing", "..", "../one", "one/problem.yaml"]:
        state = client.get(url, params={"project": project}).json()
        assert state["hint"] is None, project

    # 推論に渡せない問題の設定 (役割が列の予測でない) も候補の外
    ml_quest.save_problem(generate_problem(), tmp_path / "pathfinder"
                          / "problems" / "gen")
    assert client.get(url, params={"project": "gen"}).json()["hint"] is None

    # 保存場所の問題の設定をつないだときの識別子 (保存場所の外なら無し)
    state = client.put(url, json={"path": str(stored)}).json()
    assert state["problem_id"] == "one"
    # 外すときに渡した選びの, 外した後の候補での使用
    state = client.put(
        url, params={"project": "one"}, json={"path": None}
    ).json()
    assert state["path"] is None and state["hint_project"] is True
    state = client.put(url, json={"path": str(stored)}).json()
    assert client.get(url).json()["problem_id"] == "one"
    outside = tmp_path / "elsewhere" / "one"
    ml_quest.save_problem(shop_problem(), outside)
    state = client.put(url, json={"path": str(outside)}).json()
    assert state["path"] == str((outside / "problem.yaml").resolve())
    assert state["problem_id"] is None

    # 保存場所の <識別子> がリンクの場合の, その識別子
    target = tmp_path / "linked-target"
    ml_quest.save_problem(shop_problem(), target)
    (tmp_path / "pathfinder" / "problems" / "two").symlink_to(target)
    client.put(url, json={"path": None})
    state = client.get(url, params={"project": "two"}).json()
    assert state["hint_project"] is True
    state = client.put(url, json={"path": state["hint"]}).json()
    assert state["problem_id"] == "two"

    # 上に候補がある推論パッケージは, 選んだプロジェクトより上の候補の表示
    project = tmp_path / "project"
    ml_quest.save_problem(shop_problem(), project)
    place = project / "outputs" / "run" / "inference"
    shutil.copytree(daily["path"], place)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    state = client.get(
        f"/api/bundles/{bundle['id']}/problem", params={"project": "one"}
    ).json()
    assert state["hint"] == str((project / "problem.yaml").resolve())
    assert state["hint_project"] is False


def test_create_links_project(client: TestClient, tmp_path: Path) -> None:
    """
    学習の結果から作るときに渡した問題の識別子 (ML-Studio で選んだ問題) を
    作った推論パッケージにつなぎ, パッケージの一覧が, 問題の識別子を保存場所から返すことを
    確かめる関数 (つなげない問題はつながずに作る)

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
    # 保存場所の推論に渡せる問題と, 渡せない問題
    problems = tmp_path / "pathfinder" / "problems"
    ml_quest.save_problem(shop_problem(), problems / "one")
    ml_quest.save_problem(generate_problem(), problems / "gen")
    paths = write_project(tmp_path / "project")

    def create(
        name: str, problem: Optional[str], run: Optional[Path] = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": name, "spec": str(paths["spec"]),
            "dataset": str(paths["dataset"]),
            "weights": str(run or paths["run"]),
        }
        if problem is not None:
            body["problem"] = problem
        response = client.post("/api/bundles/create", json=body)
        assert response.status_code == 201, response.text
        bundle: dict[str, Any] = response.json()
        return bundle

    # 識別子の問題のつなぎ (つないだ問題の画面の値も読める)
    linked = create("linked", "one")
    assert linked["problem"] == str((problems / "one" / "problem.yaml")
                                    .resolve())
    assert linked["problem_note"] is None
    state = client.get(f"/api/bundles/{linked['id']}/problem").json()
    assert state["problem_id"] == "one" and state["linked"] is not None

    # 渡さない, 保存場所に無い, 保存場所の外を指す, 推論に渡せない識別子は
    # つながずに作る
    # (つなげなかった識別子には理由を添える)
    for name, problem, note in [
        ("plain", None, None), ("missing", "missing", "ありません"),
        ("outside", "../one", "ありません"), ("gen", "gen", "推論に渡せません"),
    ]:
        made = create(name, problem)
        assert "problem" not in made, name
        assert note is None or note in made["problem_note"], name
        # 出どころも問題の実験でないので, 絞った一覧に出ないと添える
        assert note is None or "絞った推論パッケージの一覧には出ません" in (
            made["problem_note"]
        ), name
        # 句点は 2 つ並べない
        assert note is None or not any(
            mark in made["problem_note"]
            for mark in (".。出どころ", "。。出どころ")
        ), name
        assert made["made_from"] == str(paths["run"].resolve())

    # 推論に渡せない問題でも, その問題が記録したプロジェクトの実験から
    # 作れば, 出どころで絞った一覧に合う (出ないとは添えない)
    gen_project = tmp_path / "gen-project"
    gen_run = gen_project / "outputs" / "run" / "1"
    shutil.copytree(paths["run"], gen_run)
    ml_quest.save_problem(
        {**generate_problem(),
         "project": {"path": str(gen_project.resolve())}},
        problems / "gen"
    )
    made = create("gen-run", "gen", gen_run)
    assert "推論に渡せません" in made["problem_note"]
    assert "絞った" not in made["problem_note"]
    origins = {b["name"]: b["problem_ids"]
               for b in client.get("/api/bundles").json()}
    assert origins["gen-run"] == ["gen"] and origins["gen"] == []

    # 作る前の確認 (作る推論パッケージは列の予測として, 候補と同じ確認)
    for problem, usable in [("one", True), ("gen", False),
                            ("missing", False), ("..", False)]:
        state = client.get(
            "/api/project-problem", params={"project": problem}
        ).json()
        assert state["usable"] is usable, problem
        assert (state["reason"] is None) is usable, problem

    # 一覧の識別子 (つないでいない推論パッケージと保存場所の外の問題は無し)
    outside = tmp_path / "elsewhere" / "one"
    ml_quest.save_problem(shop_problem(), outside)
    plain = next(b for b in client.get("/api/bundles").json()
                 if b["name"] == "plain")
    client.put(f"/api/bundles/{plain['id']}/problem",
               json={"path": str(outside)})
    ids = {b["name"]: b["problem_id"]
           for b in client.get("/api/bundles").json()}
    assert ids == {"linked": "one", "plain": None, "missing": None,
                   "outside": None, "gen": None, "gen-run": None}


def set_source(
    bundle: Path, path: Optional[Path] = None,
    columns: Optional[list[str]] = None
) -> None:
    """
    推論パッケージのデータセットの説明の source の元の場所と入力の列を書き換える関数
    (古い ML-EDA の書き出しは手元の場所 path を残し, 今の書き出しは名前と
    入力の列 columns だけ)

    Parameters
    ----------
    bundle: Path
        推論パッケージのディレクトリ
    path: Optional[Path]
        残す元のデータの場所 (None なら除いて名前だけにする)
    columns: Optional[list[str]]
        残す入力の列 (None なら除く)

    Returns
    ----------
    None
    """
    # path と columns を書くか除く
    described = bundle / "dataset" / "dataset.yaml"
    info = yaml.safe_load(described.read_text(encoding="utf-8"))
    info["source"].pop("path", None)
    info["source"].pop("columns", None)
    if path is None:
        info["source"]["name"] = "train.csv"
        info["source"]["paths"] = "name_only"
    else:
        info["source"]["path"] = str(path)
    if columns is not None:
        info["source"]["columns"] = columns
    described.write_text(yaml.safe_dump(info, allow_unicode=True),
                         encoding="utf-8")


def test_columns_without_path(tmp_path: Path) -> None:
    """
    元のデータの場所の無いデータセットの推論パッケージでも, 学習のデータの列を
    説明の入力の列か, 説明とレシピから取ることを確かめる関数 (説明と
    レシピから集めた列では, データに無い列を通知しない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 場所の残る古いデータセットは, そのファイルの列 (入力の列より先)
    names = list(SAMPLES)
    daily = names.index("見本: 日々の売上の予測 (時系列、先の予測)")
    place, _, _ = write_sample(tmp_path, names[daily], daily, 0)
    set_source(place, place.parent / "train.csv", ["other"])
    assert training_columns(ml_inference.load_bundle(place)) == (
        ["date", "shop", "sales"], True
    )

    # 場所が無いか読めなければ, 説明に残る入力の列
    set_source(place, tmp_path / "none.csv", ["date", "shop", "sales"])
    assert training_columns(ml_inference.load_bundle(place)) == (
        ["date", "shop", "sales"], True
    )
    set_source(place, None, ["date", "shop", "sales"])
    bundle = ml_inference.load_bundle(place)
    assert "path" not in bundle.dataset.info["source"]
    assert training_columns(bundle) == (["date", "shop", "sales"], True)

    # 入力の列ではデータに無い列 (まとめる列と今のやり方の列) を通知する
    quantity = {"type": "quantity", "under_cost": 2, "over_cost": 1}
    missing = {**quantity, "current": {"type": "column", "column": "planned"}}
    issues = issues_of(bundle, "sales", missing, {"group_by": "store"})
    assert any("まとめる列 store" in text for text in issues)
    assert any("今のやり方" in text and "planned" in text for text in issues)
    assert issues_of(bundle, "sales", {
        **quantity, "current": {"type": "lag", "periods": 7, "time": "date",
                                "by": ["shop"]},
    }, {"group_by": "shop"}) == []

    # どちらも無ければ説明とレシピから集めた列 (手順で作った列も入る).
    # 全てとは限らないので, データに無い列は通知しない
    set_source(place, None)
    bundle = ml_inference.load_bundle(place)
    columns, complete = training_columns(bundle)
    assert columns is not None and not complete
    assert {"date", "shop", "sales"} <= set(columns)
    assert issues_of(bundle, "sales", missing, {"group_by": "store"}) == []

    # 落とした列 (意思決定の値の列) も集めた列に入る
    churn = names.index("見本: 解約の予測 (表の分類)")
    place, _, _ = write_sample(tmp_path, names[churn], churn, 0)
    set_source(place, None)
    columns, complete = training_columns(ml_inference.load_bundle(place))
    assert columns is not None and not complete
    assert {"id", "yearly", "plan", "months", "label"} <= set(columns)

    # 文の推論パッケージは表の列が説明に残らないので分からない
    review = names.index("見本: レビューの分類 (文)")
    place, _, _ = write_sample(tmp_path, names[review], review, 0)
    set_source(place, None)
    assert training_columns(ml_inference.load_bundle(place)) == (None, False)


def test_guard_of_undecided_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    意思決定の無い結果は, つないだ問題のガードレール指標を problem_guard
    に残し, 意思決定のある結果は残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        つないだ問題の守る指標の差し替え

    Returns
    ----------
    None
    """
    # 値付けのやり直しを 1 日 3 枚以下に守る問題とつないだとする
    monkeypatch.setattr(
        "ml_provide.api.linked_guard",
        lambda entry: ({"name": "値付けのやり直し", "unit": "枚",
                        "better": "lower", "line": 3,
                        "counted": None}, None),
    )
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    made = client.post(f"/api/bundles/{churn['id']}/predict", json={
        "source": churn["sample_input"], "decision": {},
    })
    assert made.status_code == 201, made.text
    assert made.json()["problem_guard"] == {
        "name": "値付けのやり直し", "unit": "枚", "better": "lower",
        "line": 3,
    }
    result_id = made.json()["id"]
    assert client.get(f"/api/results/{result_id}").json()[
        "problem_guard"
    ]["name"] == "値付けのやり直し"

    # 意思決定のある結果は, たどり直しで数えるので残さない
    decision = {"type": "triage", "positive": "解約", "miss_cost": 5,
                "false_alarm_cost": 1}
    decided = client.post(f"/api/bundles/{churn['id']}/predict", json={
        "source": churn["sample_input"], "decision": decision,
    })
    assert decided.status_code == 201, decided.text
    assert decided.json()["problem_guard"] is None


def test_terms_from_problem(client: TestClient, tmp_path: Path) -> None:
    """
    つないだ問題の設定の行動の言い方と数え方を, 推論の結果に残すことを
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
    # つないでいなければ言葉は無い
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    decision = {"type": "quantity", "under_cost": 200, "over_cost": 150}
    url = f"/api/bundles/{bundle['id']}/predict"
    body = {"source": daily["sample_past"], "decision": decision}
    made = client.post(url, json=body)
    assert made.status_code == 201, made.text
    assert made.json()["problem_terms"] is None
    assert made.json()["problem_info"] is None

    # つなぐと, 次の推論の結果が言葉を持ち, 読み直しても同じ
    problem = ml_quest.load_problem(project)
    problem = ml_quest.answer(problem, "action.terms.action", "を発注する")
    problem = ml_quest.answer(problem, "action.terms.unit", "品")
    ml_quest.save_problem(problem, project)
    linked = client.put(f"/api/bundles/{bundle['id']}/problem",
                        json={"path": str(project / "problem.yaml")})
    assert linked.status_code == 200, linked.text
    made = client.post(url, json=body)
    assert made.status_code == 201, made.text
    expected = {"action": "を発注する", "unit": "品", "loss_unit": None,
                "verb": "発注する", "negative": "発注しない"}
    assert made.json()["problem_terms"] == expected
    reread = client.get(f"/api/results/{made.json()['id']}").json()
    assert reread["problem_terms"] == expected
    # 問題の名前と課題の 1 文の保存 (保存場所の外の問題は識別子が無い)
    info = made.json()["problem_info"]
    assert info["name"] == problem["name"]
    assert info["pain"] == problem["issue"]["pain"]
    assert info["id"] is None
    # 成功の基準と比べる相手は, 書いたままの文 (理由のカードで結論と並べる)
    assert info["success"] == ml_quest.active_value(
        problem, "verification.success"
    ) and info["success"]
    assert info["baseline"] == ml_quest.active_value(
        problem, "ml.parts.0.baseline"
    ) and info["baseline"]
    # 意思決定の型は, 問題の意思決定の答えの type
    assert info["decision"] == ml_quest.active_value(
        problem, "action.decision"
    )["type"]
    assert reread["problem_info"] == info
    # 店ごとに先を予測する問題は最新の答えの型で, 結論の頭は店ごとの最も
    # 新しい日の答え (推論した全体の集計は理由の箇条の先頭に回す)
    scope = made.json()["conclusion_scope"]
    assert scope["scope"] == "latest" and scope["series_by"] == ["shop"]
    latest = made.json()["brief"]["latest"]
    assert {row["series"]["shop"] for row in latest["rows"]} == {
        "駅前店", "郊外店"
    }
    assert all(row["answer"].endswith("足す") for row in latest["rows"])
    assert made.json()["brief"]["headline"] == (
        f"{latest['time']} は 2 品のうち 2 品を発注する"
    )
    assert latest["note"] == (
        "推論した行のうち、shop ごとに最も新しい行の答え (2 件)。"
    )
    # (前の日の値が足りず答えが出なかった行があるので, 頭は「答えが出た」)
    assert latest["unanswered"] > 0
    assert made.json()["brief"]["points"][0].startswith("答えが出た ")


def test_batch_scope(client: TestClient, tmp_path: Path) -> None:
    """
    まとめて振り分ける課題 (解約の引き止め) では, 結論の型が batch で, 結論の
    頭が推論した全ての行の集計のままであることを確かめる関数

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
    # 解約の見本の推論パッケージを, 引き止めの問題の設定を持つプロジェクトにコピーしてつなぐ
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    project = tmp_path / "churn"
    ml_quest.save_problem(example_problem(CLASSIFICATION_SAMPLE), project)
    place = project / "experiments" / "run" / "bundle"
    shutil.copytree(churn["path"], place)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    linked = client.put(f"/api/bundles/{bundle['id']}/problem",
                        json={"path": str(project / "problem.yaml")})
    assert linked.status_code == 200, linked.text
    made = client.post(f"/api/bundles/{bundle['id']}/predict", json={
        "source": churn["sample_past"],
        "decision": churn["description"]["decision"],
    })
    assert made.status_code == 201, made.text
    view = made.json()
    assert view["conclusion_scope"]["scope"] == "batch"
    assert "latest" not in view["brief"]
    listed = client.get("/api/results").json()
    assert [item["brief"] for item in listed] == [view["brief"]]
    # 決めたことは予測のクラスの内訳でなく, 意思決定の後の答え (結果の一覧から
    # ML-Studio の問題のページが出す)
    counts = view["decision"]["summary"]
    assert listed[0]["decision_counts"] == {
        "rows": counts["rows"], "acting": counts["acting"]
    }
    assert "判断しました" not in view["brief"]["decided"]
    assert f"のうち {counts['acting']} " in view["brief"]["decided"]


def test_problem_info_unreadable(client: TestClient, tmp_path: Path) -> None:
    """
    つないだ問題の設定が壊れた場合と, つないだ後に別の問題で上書きされた
    場合に, 推論は止まらず problem_info が null になることと, problem_info の
    無い前の結果も読めることを確かめる関数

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
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project, bundle = project_bundle(client, tmp_path, daily["path"])
    decision = {"type": "quantity", "under_cost": 200, "over_cost": 150}
    url = f"/api/bundles/{bundle['id']}/predict"
    body = {"source": daily["sample_past"], "decision": decision}
    linked = client.put(f"/api/bundles/{bundle['id']}/problem",
                        json={"path": str(project / "problem.yaml")})
    assert linked.status_code == 200, linked.text
    made = client.post(url, json=body)
    assert made.status_code == 201, made.text
    assert made.json()["problem_info"]["name"] == shop_problem()["name"]

    # 別の問題で上書きされた後は, 推論は通り, 問題の名前は残さない
    ml_quest.save_problem(
        {**shop_problem(), "name": "別の問題",
         "created_at": "2000-01-01T00:00:00+00:00"}, project
    )
    made = client.post(url, json=body)
    assert made.status_code == 201, made.text
    assert made.json()["problem_info"] is None
    assert made.json()["problem_terms"] is None

    # 壊れた問題の設定でも同じ
    (project / "problem.yaml").write_text("name: [壊れた\n", encoding="utf-8")
    made = client.post(url, json=body)
    assert made.status_code == 201, made.text
    assert made.json()["problem_info"] is None

    # problem_info の無い前の結果は, 読み直しても null
    meta_file = tmp_path / "home" / "results" / made.json()["id"] / (
        "result.yaml"
    )
    meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
    meta.pop("problem_info", None)
    meta_file.write_text(yaml.safe_dump(meta), encoding="utf-8")
    reread = client.get(f"/api/results/{made.json()['id']}")
    assert reread.status_code == 200, reread.text
    assert reread.json()["problem_info"] is None
