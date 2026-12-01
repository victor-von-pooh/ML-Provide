import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_api import client, create, write_project  # noqa: F401
from test_verdicts import BAD_ROW, write_evaluation

from ml_provide import result_verdicts
from ml_provide.briefs import RETRAIN_NEXT, TARGET_NEXT, aligned_brief
from ml_provide.result_verdicts import NOT_TRACED, experiment_of
from ml_provide.verdicts import UNREADABLE

# 黄の評価 (12 行で 9 行が当たり, いつも一番多い答えも 9 行)
UNCLEAR_ROW = {"rows": 12, "correct": 9, "trivial_correct": 9,
               "trivial_answer": "no"}

# 赤の判定の数を入れた 1 文 (BAD_ROW)
BAD_TEXT = (
    "テスト用の 12 行で正解率 41.7% (5/12). いつも「no」と答えるだけで "
    "75.0% 当たります."
)


def brief(verdict: str) -> dict[str, str]:
    """
    結果の要約を返す関数

    Parameters
    ----------
    verdict: str
        確かさ (reliable, unreliable, unknown)

    Returns
    ----------
    found: dict[str, str]
        要約
    """
    found = {"decided": "40 行のうち 34 行を「四角」と判断しました.",
             "verdict": verdict, "reason": "元の理由", "next": "元の次にすること"}

    return found


def level(name: str) -> dict[str, Any]:
    """
    判定を返す関数

    Parameters
    ----------
    name: str
        判定 (bad, unclear, good, unknown)

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (見出しと数を入れた 1 文だけ)
    """
    titles = {"bad": "比べる相手を明らかに下回りました",
              "unclear": "比べる相手と差があるとは言えません",
              "good": "比べる相手を上回りました", "unknown": "判定できません"}
    verdict = {"level": name, "title": titles[name],
               "text": None if name == "unknown" else "数の文."}

    return verdict


@pytest.mark.parametrize("before", ["reliable", "unknown"])
def test_aligned_bad(before: str) -> None:
    """
    赤の実験の結果は, 要約を「当てになりません」にそろえることを確かめる関数

    Parameters
    ----------
    before: str
        そろえる前の確かさ

    Returns
    ----------
    None
    """
    aligned = aligned_brief(brief(before), level("bad"))
    assert aligned == {
        "decided": "40 行のうち 34 行を「四角」と判断しました.",
        "verdict": "unreliable",
        "reason": (
            "当てになりません. 学習の評価で比べる相手を明らかに"
            "下回りました. 数の文."
        ),
        "next": RETRAIN_NEXT,
    }


def test_aligned_unclear() -> None:
    """
    黄の実験の「当てになります」は「確認できません」にそろえ, 他は変えない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    aligned = aligned_brief(brief("reliable"), level("unclear"))
    assert aligned is not None
    assert aligned["verdict"] == "unknown"
    assert aligned["reason"] == (
        "確認できません. 学習の評価で比べる相手と差があるとは言えません. "
        "数の文."
    )
    assert aligned["next"] == TARGET_NEXT
    for before in ("unreliable", "unknown"):
        assert aligned_brief(brief(before), level("unclear")) == (
            brief(before)
        )


def test_aligned_unchanged() -> None:
    """
    赤の「当てになりません」, 緑, 判定できない実験, 要約の無い結果は変えない
    ことを確かめる関数 (確かさを上げる向きにはそろえない)

    Returns
    ----------
    None
    """
    assert aligned_brief(brief("unreliable"), level("bad")) == (
        brief("unreliable")
    )
    for before in ("reliable", "unreliable", "unknown"):
        for name in ("good", "unknown"):
            assert aligned_brief(brief(before), level(name)) == brief(before)
    assert aligned_brief(None, level("bad")) is None


def test_experiment_of(tmp_path: Path) -> None:
    """
    一式の場所から元の実験をたどる規則を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 実験の中の inference はその親 (run.json が無くても)
    run = tmp_path / "outputs" / "sales" / "09-00-00"
    (run / "inference").mkdir(parents=True)
    (run / "inference" / "inference.yaml").write_text("", encoding="utf-8")
    assert experiment_of(run / "inference") == run.resolve()

    # 重みのファイルと実験のディレクトリは run.json を持つ最も近い実験
    other = tmp_path / "other"
    (other / "checkpoints").mkdir(parents=True)
    assert experiment_of(other / "checkpoints" / "best.pt") is None
    (other / "run.json").write_text("{}", encoding="utf-8")
    assert experiment_of(other / "checkpoints" / "best.pt") == (
        other.resolve()
    )
    assert experiment_of(other) == other.resolve()

    # inference.yaml の無い inference と, 実験の外はたどれない
    (tmp_path / "loose" / "inference").mkdir(parents=True)
    assert experiment_of(tmp_path / "loose" / "inference") is None


def predict(api: TestClient, bundle_id: str, csv: Path) -> dict[str, Any]:
    """
    一式で推論した結果を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle_id: str
        一式の id
    csv: Path
        推論する表

    Returns
    ----------
    result: dict[str, Any]
        推論の応答
    """
    response = api.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(csv)}
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()

    return result


def test_result_verdict_made(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習の結果から作った一式の結果が, 重みの実験の判定と, それにそろえた
    要約を持つことを確かめる関数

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
    # 判定の数を書いていない実験は灰 (要約は今のまま)
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    plain = predict(client, bundle["id"], paths["csv"])
    assert plain["experiment_verdict"]["level"] == "unknown"
    assert plain["brief"]["reason"].startswith("当てにな")

    # 赤の評価を書くと, 推論の応答, 結果のまとめ, 一覧が赤と「当てに
    # なりません」の要約を持つ (前に作った結果も)
    write_evaluation(paths["run"], "trivial_test", [BAD_ROW])
    result = predict(client, bundle["id"], paths["csv"])
    verdict = result["experiment_verdict"]
    assert verdict["level"] == "bad"
    assert verdict["text"] == BAD_TEXT
    # (この表の正解と比べて既に「当てになりません」の要約は, 理由を変えない)
    assert result["brief"]["verdict"] == "unreliable"
    assert result["brief"]["reason"] == plain["brief"]["reason"]
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"] == verdict
    assert one["brief"] == result["brief"]
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["experiment_verdict"] for item in listed] == [verdict] * 2
    assert {item["brief"]["verdict"] for item in listed} == {"unreliable"}

    # 黄の評価は「当てになりません」の要約を変えない
    write_evaluation(paths["run"], "trivial_test", [UNCLEAR_ROW])
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"]["level"] == "unclear"
    assert one["brief"] == plain["brief"]


def test_result_verdict_registered(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    実験の中の一式を場所で登録した結果が実験の判定を持ち, 一式を消しても
    推論したときの一式の場所でたどることを確かめる関数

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
    # 置き場で作った一式 (実験の外) の結果は, たどれない灰
    paths = write_project(tmp_path / "project")
    made = create(client, paths)
    loose = predict(client, made["id"], paths["csv"])
    assert loose["experiment_verdict"]["reason"] == NOT_TRACED

    # 赤の実験の中に写した一式を場所で登録する
    run = tmp_path / "outputs" / "sales" / "2026-01-01" / "09-00-00"
    shutil.copytree(made["path"], run / "inference")
    write_evaluation(run, "trivial_test", [BAD_ROW])
    response = client.post(
        "/api/bundles", json={"path": str(run / "inference")}
    )
    assert response.status_code == 201, response.text
    entry = response.json()
    result = predict(client, entry["id"], paths["csv"])
    assert result["experiment_verdict"]["level"] == "bad"

    # 一式を消しても, 結果は推論したときの一式の場所で赤のまま
    assert client.delete(f"/api/bundles/{entry['id']}").status_code == 204
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"]["level"] == "bad"
    assert one["brief"]["verdict"] == "unreliable"


def test_result_verdict_error(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    判定を読む途中の思わない誤りは, 結果の応答を止めずに灰にすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        判定を読む関数の差し替え

    Returns
    ----------
    None
    """
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    result = predict(client, bundle["id"], paths["csv"])

    def broken(*_: Any) -> None:
        raise RuntimeError("壊れた")

    monkeypatch.setattr(result_verdicts, "read_verdict", broken)
    response = client.get(f"/api/results/{result['id']}")
    assert response.status_code == 200
    assert response.json()["experiment_verdict"]["reason"] == UNREADABLE
    response = client.get("/api/results")
    assert response.status_code == 200
    assert response.json()[0]["experiment_verdict"]["reason"] == UNREADABLE


def test_place_verdict(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    場所で登録する一式と, 学習の結果から作るときの実験か重みの場所から,
    元の実験の判定を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        判定を読む関数の差し替え

    Returns
    ----------
    None
    """
    def verdict_of(place: Path | str) -> dict[str, Any]:
        response = client.get(
            "/api/experiments/verdict", params={"path": str(place)}
        )
        assert response.status_code == 200, response.text
        found: dict[str, Any] = response.json()
        return found

    # 実験の中の inference (場所で登録) はその親の判定
    run = tmp_path / "outputs" / "sales" / "09-00-00"
    (run / "inference").mkdir(parents=True)
    (run / "inference" / "inference.yaml").write_text("", encoding="utf-8")
    write_evaluation(run, "trivial_test", [BAD_ROW])
    found = verdict_of(run / "inference")
    assert found["experiment"] == str(run.resolve())
    assert found["verdict"]["level"] == "bad"
    assert found["verdict"]["text"] == BAD_TEXT

    # 実験のフォルダと重みのファイル (学習の結果から作る) は run.json を
    # 持つ最も近い実験の判定
    (run / "run.json").write_text("{}", encoding="utf-8")
    for place in (run, run / "final_model.pt"):
        found = verdict_of(place)
        assert found["experiment"] == str(run.resolve())
        assert found["verdict"]["level"] == "bad"
    write_evaluation(run, "trivial_test", [UNCLEAR_ROW])
    assert verdict_of(run)["verdict"]["level"] == "unclear"

    # 実験の外, 空の場所, 開けない名前の場所はたどれない灰
    for place in (tmp_path / "loose", "", "a\0b", "x" * 5000):
        found = verdict_of(place)
        assert found["experiment"] is None
        assert found["verdict"]["reason"] == NOT_TRACED

    # 判定を読む途中の思わない誤りは, 応答を止めずに灰
    def broken(*_: Any) -> None:
        raise RuntimeError("壊れた")

    monkeypatch.setattr(result_verdicts, "read_verdict", broken)
    found = verdict_of(run)
    assert found["experiment"] == str(run.resolve())
    assert found["verdict"]["reason"] == UNREADABLE
