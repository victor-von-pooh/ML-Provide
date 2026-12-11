from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_provide.app import create_app
from ml_provide.chosen_rows import (
    acting_flags,
    score_column,
    title_column,
    title_text,
)

TOKEN = "test-token"

# 予測と判断の列 (api.OWN_COLUMNS と同じ)
OWN = {"index", "status", "reason", "prediction", "decision", "action"}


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


def predicted(client: TestClient, word: str) -> dict[str, Any]:
    """
    見本の推論パッケージを既定の意思決定で推論した結果を返す関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    word: str
        見本の名前に含まれる言葉

    Returns
    ----------
    result: dict[str, Any]
        推論の結果
    """
    # 見本は 1 回目だけ足すので, 2 回目からは登録の一覧から探す
    added = client.post("/api/samples").json() or client.get(
        "/api/bundles"
    ).json()
    bundle = next(item for item in added if word in item["name"])
    source = bundle.get("sample_past") or bundle["sample_input"]
    result: dict[str, Any] = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": source,
              "decision": bundle["description"].get("decision") or {}},
    ).json()

    return result


def test_acting_flags() -> None:
    """
    行動の列を, 真か 0 より大きい量の行だけ行動する行と読むことを確認する
    関数

    Returns
    ----------
    None
    """
    # 選ぶ意思決定の真偽値と, 量を決める意思決定の量 (欠けた値は行動しない)
    chosen = pd.Series([True, False, None], dtype=object)
    assert acting_flags(chosen).tolist() == [True, False, False]
    amounts = pd.Series([3.0, 0.0, float("nan")])
    assert acting_flags(amounts).tolist() == [True, False, False]
    # object 型の列に入った NumPy の値も読む
    mixed = pd.Series([np.int64(2), np.bool_(True), np.float64(0.0), None],
                      dtype=object)
    assert acting_flags(mixed).tolist() == [True, True, False, False]


def test_score_column() -> None:
    """
    結論の判断に使った値の列を, 意思決定の型ごとに選ぶことを確認する関数

    Returns
    ----------
    None
    """
    # 選ぶのは見込みの得, 振り分けるのは当たりの確率, 量は決めた量
    def meta(kind: str) -> dict[str, Any]:
        return {"decision": {"decision": {"type": kind, "positive": "当たり"}}}

    columns = ["gain_if_acted", "p:当たり", "action"]
    assert score_column(meta("select"), columns) == "gain_if_acted"
    assert score_column(meta("select"), ["p:当たり"]) == "p:当たり"
    assert score_column(meta("triage"), columns) == "p:当たり"
    assert score_column(meta("quantity"), columns) == "action"
    assert score_column({"decision": None}, columns) is None


def test_title_column() -> None:
    """
    行の題の列を, 値が行ごとに違う文字の列のうち一番短い列にし, 無ければ
    ID の列にすることを確認する関数

    Returns
    ----------
    None
    """
    # 論文の表は, 要旨や分野 (値が重なる) でなく題
    papers = pd.DataFrame({
        "index": [0, 1, 2],
        "abstract": ["深い学習の要旨の長い文", "木のモデルの要旨の長い文です",
                     "強化学習の要旨の長い文ですね"],
        "title": ["深い学習", "木のモデル", "強化学習の話"],
        "field": ["機械学習", "機械学習", "機械学習"],
        "prediction": ["読む", "読まない", "読む"],
    })
    assert title_column(papers, {}, OWN) == "title"

    # 行の数が多く日付が 30 種類ほどある表は, 日付の列でなく題. 文字の数が
    # 全て同じ符号の列も題にしない
    days = pd.date_range("2026-11-01", periods=30).strftime("%Y-%m-%d")
    many = pd.DataFrame({
        "published": [days[number % 30] for number in range(1500)],
        "code": [f"P{number:05d}" for number in range(1500)],
        "title": [f"論文 {'あ' * (number % 7)}{number}"
                  for number in range(1500)],
    })
    assert title_column(many, {}, OWN) == "title"
    # 先頭の 200 行だけを見ても, 日付の列は形で外す
    assert title_column(many[["published", "code"]], {}, OWN) is None

    # 種類の列は全ての行で数える (5,000 行で国名が 40 種類. 先頭の 200 行
    # だけなら 40 種類で種類の列に見えない)
    countries = [f"国{'あ' * (number % 3)}{number}" for number in range(40)]
    world = pd.DataFrame({
        "country": [countries[number % 40] for number in range(5000)],
        "title": [f"論文の題 {'い' * (number % 5)}{number}"
                  for number in range(5000)],
    })
    assert title_column(world, {}, OWN) == "title"

    # 10 行の小さい表で題が 1 つ重なっても (9 種類), 題の列のまま
    small = pd.DataFrame({
        "title": [f"論文 {'う' * number}" for number in range(9)] + ["論文 "],
    })
    assert title_column(small, {}, OWN) == "title"

    # 文字の列が無ければ, 戻した ID の列, 次に名前が id で終わる列
    numbers = pd.DataFrame({"index": [0, 1], "width": [5, 6],
                            "user_id": [7, 8], "months": [3, 4]})
    assert title_column(numbers, {}, OWN) == "user_id"
    assert title_column(numbers, {"ids": {"columns": ["months"]}},
                        OWN) == "months"
    assert title_column(numbers[["index", "months"]], {}, OWN) is None


def test_title_text() -> None:
    """
    題の値を, 整数で表せる数は整数の形で, 欠けた値は None にすることを確認
    する関数

    Returns
    ----------
    None
    """
    # 欠けた値のある ID の整数の列は小数の型になる
    assert title_text(184.0) == "184"
    assert title_text(np.float64(7.0)) == "7"
    assert title_text(1.5) == "1.5"
    assert title_text(float("nan")) is None and title_text(None) is None
    assert title_text("論文 A") == "論文 A"


def test_rows_chosen_by_decision(client: TestClient) -> None:
    """
    選ぶ意思決定の結果で, 行動する行だけを判断に使った値の高い順に返し,
    行の題を添えることを確認する関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント

    Returns
    ----------
    None
    """
    # 解約の見本は 10 件を選ぶ. 既定は見込みの得の高い順
    result = predicted(client, "解約")
    url = f"/api/results/{result['id']}/rows"
    acting = result["decision"]["summary"]["acting"]
    chosen = client.get(url, params={"action": True, "limit": 50}).json()
    assert chosen["total"] == acting == len(chosen["rows"])
    assert all(row["action"] is True for row in chosen["rows"])
    assert chosen["sort"] == "gain_if_acted" and chosen["descending"] is True
    gains = [row["gain_if_acted"] for row in chosen["rows"]]
    assert gains == sorted(gains, reverse=True)
    # 文字の列は値が重なる (プランと正解) ので, 題は id の列
    assert chosen["title_column"] == "id"
    assert chosen["titles"] == [str(row["id"]) for row in chosen["rows"]]

    # 選ばなかった行と, 列を選んだ並べ替え (小さい順)
    every = client.get(url, params={"status": "ok"}).json()["total"]
    left = client.get(url, params={"action": False}).json()
    assert left["total"] == every - acting
    ordered = client.get(url, params={
        "action": True, "sort": "months", "descending": False
    }).json()
    months = [row["months"] for row in ordered["rows"]]
    assert ordered["sort"] == "months" and months == sorted(months)

    # 絞らなければ, 今までどおり行の位置の順
    plain = client.get(url, params={"limit": 5}).json()
    assert plain["sort"] is None and plain["descending"] is None
    assert [row["index"] for row in plain["rows"]] == [0, 1, 2, 3, 4]

    # 結果に無い列では並べ替えない
    missing = client.get(url, params={"sort": "nothing"})
    assert missing.status_code == 400
    assert missing.json()["detail"] == "並べ替える列「nothing」が結果にありません。"


def test_rows_triage_and_without_decision(client: TestClient) -> None:
    """
    振り分ける意思決定の結果は当たりの確率の高い順に並べ, 文の列を題にし,
    意思決定の無い結果は行動で絞れないことを確認する関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント

    Returns
    ----------
    None
    """
    # レビューの見本は回す行を当たりの確率の高い順に
    result = predicted(client, "レビュー")
    positive = result["decision"]["decision"]["positive"]
    chosen = client.get(f"/api/results/{result['id']}/rows",
                        params={"action": True}).json()
    assert chosen["total"] == result["decision"]["summary"]["acting"]
    assert chosen["sort"] == f"p:{positive}"
    scores = [row[f"p:{positive}"] for row in chosen["rows"]]
    assert scores == sorted(scores, reverse=True)
    title = chosen["title_column"]
    assert title is not None and title not in OWN
    assert chosen["titles"] == [row[title] for row in chosen["rows"]]

    # 日々の売上の見本は量を決める. 量を足す行の数が結論の数と合い, 量の
    # 大きい順
    amount = predicted(client, "日々の売上")
    added = client.get(f"/api/results/{amount['id']}/rows",
                       params={"action": True, "limit": 500}).json()
    assert added["total"] == amount["decision"]["summary"]["acting"]
    assert added["sort"] == "action"
    levels = [row["action"] for row in added["rows"]]
    assert levels == sorted(levels, reverse=True) and min(levels) > 0

    # 来店数の見本は何をするかを決めないので, 行動では絞れない
    plain = predicted(client, "来店数")
    refused = client.get(f"/api/results/{plain['id']}/rows",
                         params={"action": True})
    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "行動で絞れるのは、何をするかを決めた結果だけです。"
    )


def test_rows_rest_count_with_undecided_rows(
    client: TestClient, tmp_path: Path
) -> None:
    """
    判断できなかった行がある結果でも, 選ばなかった側の一覧の数が
    切り替えのボタンの数 (判断した行の数から選んだ行の数を引いた数) と
    同じになることを確認する関数

    Parameters
    ----------
    client: TestClient
        テスト用のクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 解約の見本の入力で, 損得の値の列 (yearly) を 3 行だけ空にする
    # (その 3 行は判断できない)
    added = client.post("/api/samples").json()
    bundle = next(item for item in added if "解約" in item["name"])
    frame = pd.read_csv(bundle["sample_past"])
    frame.loc[[0, 5, 9], "yearly"] = np.nan
    source = tmp_path / "past.csv"
    frame.to_csv(source, index=False)
    result = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(source),
              "decision": bundle["description"]["decision"]},
    ).json()
    summary = result["decision"]["summary"]
    assert summary["missing"] == 3
    assert summary["rows"] == len(frame) - 3

    # 選んだ行と選ばなかった行の数を足すと, 判断した行の数になる.
    # 判断できなかった 3 行は, どちらの一覧にも入らない
    url = f"/api/results/{result['id']}/rows"
    chosen = client.get(url, params={"action": True}).json()
    left = client.get(url, params={"action": False}).json()
    assert chosen["total"] == summary["acting"]
    assert left["total"] == summary["rows"] - summary["acting"]
    places = {
        row["index"]
        for side in (True, False)
        for row in client.get(
            url, params={"action": side, "limit": 500}
        ).json()["rows"]
    }
    assert places.isdisjoint({0, 5, 9})
