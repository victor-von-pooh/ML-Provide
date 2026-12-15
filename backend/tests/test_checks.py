from pathlib import Path
from typing import Optional

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from ml_provide.app import create_app
from ml_provide.checks import (
    action_check,
    label_text,
    learned_count,
    result_check,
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

    return TestClient(app, headers={"x-provide-token": TOKEN})


def frame_of(
    truth: list, guess: list, status: Optional[list] = None,
    decision: Optional[list] = None,
) -> pd.DataFrame:
    """
    正解と予測の表を作る関数

    Parameters
    ----------
    truth: list
        正解の列 (label)
    guess: list
        予測の列 (prediction)
    status: Optional[list] = None
        status の列 (省くと全て ok)
    decision: Optional[list] = None
        decision の列 (省くと列を作らない)

    Returns
    ----------
    frame: pd.DataFrame
        予測の表
    """
    frame = pd.DataFrame({
        "label": truth, "prediction": guess,
        "status": status or ["ok"] * len(truth),
    })
    if decision is not None:
        frame["decision"] = decision

    return frame


def test_label_text() -> None:
    """
    数の正解と文字の予測を同じ文字にして比べられることを確かめる関数

    文字で読んだ表の 1.0 も, 数の 1 と同じ文字にする

    Returns
    ----------
    None
    """
    assert label_text(1.0) == label_text(1) == label_text("1") == "1"
    assert label_text(0.5) == "0.5"
    # 文字で読んだ表の "1.0" も同じ文字にし, 整数でない文字は変えない
    assert label_text("1.0") == label_text(" 1.00 ") == "1"
    assert label_text("-0.0") == label_text(-0.0) == "0"
    assert label_text("1.5") == "1.5"
    assert label_text("要る") == "要る"


def test_accuracy_check() -> None:
    """
    分類の accuracy と, いつも最も多い答えにした accuracy を数えることを確かめる
    関数

    Returns
    ----------
    None
    """
    # 当たらない例 (10 件のうち 3 件当たり. いつも「四」なら 6 割)
    truth = ["四"] * 6 + ["円"] * 4
    guess = ["円", "円", "円", "円", "四", "四", "円", "四", "四", "四"]
    found = result_check(frame_of(truth, guess), "label", "classification")
    assert found == {
        "metric": "accuracy", "value": 0.3, "baseline": 0.6,
        "baseline_label": "四", "rows": 10,
    }

    # 予測しなかった行と正解の欠けた行は数えない
    status = ["ok"] * 8 + ["skipped"] * 2
    partial = frame_of(truth, guess, status)
    partial.loc[0, "label"] = None
    counted = result_check(partial, "label", "classification")
    assert counted is not None and counted["rows"] == 7

    # 数の正解と文字の予測は同じ文字で比べる
    mixed = result_check(
        frame_of([1, 0, 1, 1], ["1", "0", "0", "1"]), "label",
        "classification",
    )
    assert mixed is not None and mixed["value"] == 0.75

    # 正解の列が無いか空, 予測した行が無い, 他のタスクは None
    assert result_check(frame_of(truth, guess), "nothing",
                        "classification") is None
    empty = frame_of([None] * 10, guess)
    assert result_check(empty, "label", "classification") is None
    skipped = frame_of(truth, guess, ["skipped"] * 10)
    assert result_check(skipped, "label", "classification") is None
    assert result_check(frame_of(truth, guess), "label", "retrieval") is None


def test_undecided_rows_are_not_counted() -> None:
    """
    保留の行を accuracy に数えないことを確かめる関数

    Returns
    ----------
    None
    """
    # 4 件のうち 2 件が保留 (保留の行は外れていても数えない)
    truth = ["a", "a", "b", "b"]
    guess = ["a", "b", "b", "a"]
    decision = ["a", "保留", "b", "保留"]
    found = result_check(
        frame_of(truth, guess, decision=decision), "label", "classification"
    )
    assert found is not None
    assert found["value"] == 1.0 and found["rows"] == 2
    assert found["baseline"] == 0.5

    # 全ての行が保留なら比べられない
    held = frame_of(truth, guess, decision=["保留"] * 4)
    assert result_check(held, "label", "classification") is None


def test_learned_rows_are_not_counted() -> None:
    """
    学習に使った件の行を accuracy に数えず, その数を返すことを確かめる関数

    Returns
    ----------
    None
    """
    # 4 件のうち 3 件が学習に使った件 (学習に使った件は全て当たる)
    frame = frame_of(["a", "a", "b", "b"], ["a", "a", "b", "a"])
    frame["learned"] = ["train", "valid", "train", ""]
    found = result_check(frame, "label", "classification")
    assert found is not None
    assert found["value"] == 0.0 and found["rows"] == 1
    assert learned_count(frame, "label", "classification") == 3

    # 全てが学習に使った件なら比べられない
    frame["learned"] = ["train"] * 4
    assert result_check(frame, "label", "classification") is None
    assert learned_count(frame, "label", "classification") == 4

    # learned の列が無い表は 0
    plain = frame_of(["a"], ["a"])
    assert learned_count(plain, "label", "classification") == 0


def test_mae_check() -> None:
    """
    量の MAE と, いつも平均を答えた MAE を数えることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 正解 1, 3, 5 (平均 3) に 2, 3, 7 と予測 (誤差の平均 1, いつも平均なら 4/3)
    found = result_check(
        frame_of([1, 3, 5], [2, 3, 7]), "label", "regression"
    )
    assert found is not None
    assert found["metric"] == "mae"
    assert found["value"] == pytest.approx(1.0)
    assert found["baseline"] == pytest.approx(4 / 3)
    assert found["baseline_label"] is None and found["rows"] == 3

    # 時系列の 1 期先の予測も同じ
    ahead = result_check(
        frame_of([1, 3, 5], [2, 3, 7]), "label", "forecasting"
    )
    assert ahead is not None and ahead["metric"] == "mae"

    # 数にできない行は数えない. 数にできる行が無ければ None
    text = result_check(frame_of(["a", 3, 5], [2, 3, 7]), "label",
                        "regression")
    assert text is not None and text["rows"] == 2
    assert result_check(frame_of(["a", "b"], [1, 2]), "label",
                        "regression") is None


@pytest.mark.usefixtures("legacy_rivals")
def test_check_in_result(client: TestClient) -> None:
    """
    過去のデータの結果は check を持ち, 正解の列の無い入力と何期も先の予測の
    結果は持たないことを確かめる関数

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
    shop = next(b for b in added if "来店数" in b["name"])
    daily = next(b for b in added if "日々の売上" in b["name"])

    # 分類 (表の分類) は accuracy と基準の accuracy と件数
    past = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": {}},
    ).json()
    check = past["check"]
    assert check["metric"] == "accuracy" and check["rows"] > 0
    assert 0 <= check["value"] <= 1 and 0 < check["baseline"] <= 1
    assert check["baseline_label"] in {"継続", "解約"}
    # 出し直しても残り, 結果を開き直しても同じ
    again = client.post(
        f"/api/results/{past['id']}/conclude", json={"rules": {}}
    ).json()
    assert again["check"] == check
    assert client.get(f"/api/results/{past['id']}").json()["check"] == check

    # 量は MAE と基準の誤差
    amount = client.post(
        f"/api/bundles/{shop['id']}/predict",
        json={"source": shop["sample_past"], "decision": {}},
    ).json()
    assert amount["check"]["metric"] == "mae"
    assert amount["check"]["value"] >= 0 and amount["check"]["baseline"] > 0

    # 正解の列の無い入力は check が無い
    fresh = client.post(
        f"/api/bundles/{shop['id']}/predict",
        json={"source": shop["sample_input"], "decision": {}},
    ).json()
    assert fresh["has_target"] is False
    assert fresh["check"] is None

    # 何期も先まで予測した結果は一行ずつ正解と比べないので check が無い
    ahead = client.post(
        f"/api/bundles/{daily['id']}/predict",
        json={"source": daily["sample_input"], "forecast": True},
    )
    assert ahead.status_code == 201, ahead.text
    assert ahead.json()["check"] is None


@pytest.mark.usefixtures("legacy_rivals")
def test_check_counted_and_conclude(
    tmp_path: Path, client: TestClient
) -> None:
    """
    確認を数えた結果かを返し, 決め方を変えて出し直すと数え直すことを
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
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    shop = next(b for b in added if "来店数" in b["name"])

    # 数えた結果は, 正解の列が無い入力でも「数えた」と返す
    fresh = client.post(
        f"/api/bundles/{shop['id']}/predict",
        json={"source": shop["sample_input"], "decision": {}},
    ).json()
    assert fresh["check"] is None and fresh["check_counted"] is True

    # 保留を増やすと比べる行が減り, 全て保留なら比べられない
    past = client.post(
        f"/api/bundles/{churn['id']}/predict",
        json={"source": churn["sample_past"], "decision": {}},
    ).json()
    before = past["check"]["rows"]
    held = client.post(
        f"/api/results/{past['id']}/conclude",
        json={"rules": {"min_confidence": 0.99}},
    ).json()
    assert held["check"] is None or held["check"]["rows"] < before
    all_held = client.post(
        f"/api/results/{past['id']}/conclude",
        json={"rules": {"min_confidence": 1.0}},
    ).json()
    assert all_held["check"] is None and all_held["check_counted"] is True
    loose = client.post(
        f"/api/results/{past['id']}/conclude", json={"rules": {}}
    ).json()
    assert loose["check"]["rows"] == before

    # 確認を数える前に作られた結果 (result.yaml に check が無い) は
    # 数えていないと返す
    path = next(tmp_path.glob(f"home/**/{past['id']}/result.yaml"))
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name in ("check", "check_target"):
        meta.pop(name, None)
    path.write_text(
        yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8"
    )
    old = client.get(f"/api/results/{past['id']}").json()
    assert old["has_target"] is True
    assert old["check"] is None and old["check_counted"] is False


def test_action_check() -> None:
    """
    振り分けの行動を正解の列と比べて, 当たり, 見逃し, 空振りを数える
    ことを確かめる関数

    保留の行も行動は決まっているので数え, 予測できなかった行と学習に
    使った件と, 行動の無い行は数えない

    Returns
    ----------
    None
    """
    frame = frame_of(
        ["yes", "yes", "yes", "no", "no", "yes", "yes", "no"],
        ["yes", "no", "yes", "yes", "no", "yes", "yes", "no"],
        status=["ok"] * 6 + ["error", "ok"],
        decision=["yes", "保留", "yes", "yes", "no", "yes", None, "no"],
    )
    # 表を読み直すと行動の列は文字になる (行動の無い行は空)
    frame["action"] = [
        True, "False", "True", True, False, None, True, False
    ]
    frame["learned"] = [""] * 7 + ["train"]
    decision = {"decision": {"type": "triage", "positive": "yes"}}
    found = result_check(frame, "label", "classification", decision)
    assert found is not None
    assert found["actions"] == {
        "rows": 5, "positives": 3, "caught": 2, "missed": 1,
        "false_alarms": 1,
    }
    assert action_check(frame, "label", "no") == {
        "rows": 5, "positives": 2, "caught": 1, "missed": 1,
        "false_alarms": 2,
    }

    # 量を決める意思決定と, 意思決定の無い結果は行動を数えない
    quantity = {"decision": {"type": "quantity"}}
    for other in (quantity, None):
        checked = result_check(frame, "label", "classification", other)
        assert checked is not None and "actions" not in checked
    # 行動の列が無ければ数えない
    plain = frame.drop(columns=["action"])
    checked = result_check(plain, "label", "classification", decision)
    assert checked is not None and "actions" not in checked


def test_action_check_missing_and_numbers() -> None:
    """
    正解が欠けた行を数えず, 数の正解と陽性 (1 と 1.0) を同じに比べる
    ことと, 効果を確率の差で渡した選ぶ型は数えないことを確かめる関数

    Returns
    ----------
    None
    """
    # 正解の 2 行が欠けている (比べるのは 4 行). 正解は数, 陽性は 1.0
    frame = frame_of(
        [1.0, 1.0, None, 0.0, None, 1.0], [1, 0, 1, 1, 0, 1]
    )
    frame["action"] = [True, False, True, True, False, "True"]
    triage = {"decision": {"type": "triage", "positive": 1.0}}
    found = result_check(frame, "label", "classification", triage)
    assert found is not None
    assert found["actions"] == {
        "rows": 4, "positives": 3, "caught": 2, "missed": 1,
        "false_alarms": 1,
    }
    # 陽性を文字の "1" で渡しても同じ
    text = {"decision": {"type": "triage", "positive": "1"}}
    again = result_check(frame, "label", "classification", text)
    assert again is not None and again["actions"] == found["actions"]

    # 効果を確率の差で渡した選ぶ型は, 正解が陽性かで行動の良し悪しが
    # 決まらないので数えない
    uplift = {"decision": {
        "type": "select", "positive": 1, "effect": 0.1,
        "effect_kind": "uplift",
    }}
    checked = result_check(frame, "label", "classification", uplift)
    assert checked is not None and "actions" not in checked
