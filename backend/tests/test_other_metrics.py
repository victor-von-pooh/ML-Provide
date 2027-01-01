import shutil
from pathlib import Path
from typing import Any

import ml_quest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.problem import set_value
from samples import CLASSIFICATION_SAMPLE
from test_briefs import SORTING, accuracy
from test_chains import COMMON, UMBRELLA, WEATHER
from test_problems import client  # noqa: F401

from ml_provide.briefs import aligned_brief, brief_of, trimmed_points
from ml_provide.problem_files import problem_info

# その他の指標の名前 (問題の設定で書ける英数字と _ . @ -)
NAME = "f1_churn"


def with_other(
    problem: dict[str, Any], part: int = 0, name: str = NAME
) -> dict[str, Any]:
    """
    段の最良を選ぶ指標をその他にし, 名前と向き (大きいほど良い) を答える
    関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    part: int = 0
        段の番号
    name: str = NAME
        その他の指標の名前

    Returns
    ----------
    problem: dict[str, Any]
        答えた問題の設定
    """
    # 指標, 名前, 向きの順
    for key, value in (("metric", "other"), ("name", name),
                       ("better", "higher")):
        problem = ml_quest.answer(
            problem, f"ml.parts.{part}.evaluation.{key}", value
        )

    return problem


def test_others_single() -> None:
    """
    段の無い問題でその他の指標を選ぶと, problem_info が名前, 向き, 代わりの
    指標の言葉を持ち, 選ばなければ空の並びを持つことを確かめる関数

    Returns
    ----------
    None
    """
    problem = example_problem(CLASSIFICATION_SAMPLE)
    assert problem_info(problem, None)["others"] == []
    info = problem_info(with_other(problem), None)
    assert info["others"] == [{
        "part": None, "name": NAME, "listed": False, "better": "higher",
        "stand_in": "accuracy",
    }]


def test_others_chained() -> None:
    """
    段をつないだ問題では, その他の指標を選んだ段だけを段の呼び方を添えて
    返すことを確かめる関数

    Returns
    ----------
    None
    """
    # 天気 (回帰) と傘 (分類) の 2 段. 傘の段だけその他にする
    problem = ml_quest.new_problem("傘を持っていくか")
    for key, value in {**COMMON, **WEATHER}.items():
        problem = ml_quest.answer(problem, key, value)
    problem = ml_quest.add_part(problem, "傘")
    problem = ml_quest.answer(problem, "ml.parts.0.id", "天気")
    for key, value in UMBRELLA.items():
        problem = ml_quest.answer(problem, key, value)
    assert problem_info(problem, None)["others"] == []
    info = problem_info(with_other(problem, 1, "recall_rain"), None)
    assert info["others"] == [{
        "part": "2 段目「傘」", "name": "recall_rain", "listed": False,
        "better": "higher", "stand_in": "accuracy",
    }]


def test_others_listed() -> None:
    """
    テンプレートが記録しない表の指標 (mIoU など) を選ぶと, problem_info がその他と
    分けた目印と表の名前を持ち, 断りの文でその他の指標と呼ばないことを
    確かめる関数

    Returns
    ----------
    None
    """
    # 表でテンプレートが記録しない組の先頭 (役割と正解の種類を直に書いた問題)
    metric, role, kind = next(
        (item["value"], fit["role"], fit["kinds"][0])
        for item in ml_quest.METRICS for fit in item["fits"]
        if fit.get("recorded") is False and fit.get("kinds")
    )
    problem = example_problem(CLASSIFICATION_SAMPLE)
    for key, value in (("role", role), ("target.kind", kind),
                       ("evaluation.metric", metric)):
        set_value(problem, f"ml.parts.0.{key}", value)
    better = next(item["better"] for item in ml_quest.METRICS
                  if item["value"] == metric)
    info = problem_info(problem, None)
    assert info["others"] == [{
        "part": None, "name": ml_quest.METRIC_NAMES[metric], "listed": True,
        "better": better, "stand_in": "loss",
    }]

    # 断りは表の名前で書き, その他の指標と呼ばない
    meta = {**META, "problem_info": {**info_of(None), "others": info["others"]}}
    found = aligned_brief(brief_of(meta), {}, meta)
    assert found is not None
    assert found["points"][-1] == (
        f"書き出した学習のスクリプトは {ml_quest.METRIC_NAMES[metric]} を"
        "記録しません。最良のモデルは代わりに「loss」で選んでいます。"
    )


# 理由の箇条を持つ分類の結果 (正解と比べた確認)
META: dict[str, Any] = {**SORTING, "check": accuracy(0.8, 0.35)}

# その他の指標の断り (成功の基準を書いた問題)
POINT = (
    f"書き出した学習のスクリプトはその他の指標 {NAME} を記録しません。"
    "最良のモデルは代わりに「accuracy」で選んでいます。"
    f"成功の基準を {NAME} で書いているなら、この結果からはその基準を"
    "満たしたかを判定できません。"
)


def info_of(success: Any, part: Any = None) -> dict[str, Any]:
    """
    その他の指標を 1 つ持つ problem_info を作る関数

    Parameters
    ----------
    success: Any
        成功の基準 (無ければ None)
    part: Any = None
        段の呼び方 (段をつないだ結果だけ)

    Returns
    ----------
    info: dict[str, Any]
        problem_info
    """
    info = {
        "id": None, "name": "解約", "kind": None, "pain": None,
        "what": None,
        "success": success, "baseline": None, "decision": None,
        "others": [{"part": part, "name": NAME, "better": "higher",
                    "stand_in": "accuracy"}],
    }

    return info


def test_other_point() -> None:
    """
    その他の指標を選んだ問題の結果は, どの判定でも理由の箇条の最後に断りを
    持ち, 判定の色は変えないことを確かめる関数

    Returns
    ----------
    None
    """
    plain = aligned_brief(brief_of(META), {}, META)
    assert plain is not None
    meta = {**META, "problem_info": info_of("F1 が 0.8 以上")}
    found = aligned_brief(brief_of(meta), {}, meta)
    assert found is not None
    assert found["points"] == [*plain["points"], POINT]
    assert found["level"] == plain["level"]
    # 元の実験の判定を結論にする道でも落ちない
    verdict = {"level": "good", "title": "比べる相手を上回りました",
               "text": "テスト用の数の文。", "split": "test", "rows": 225,
               "measure": "metric"}
    judged = aligned_brief(brief_of(meta), verdict, meta)
    assert judged is not None and judged["points"][-1] == POINT

    # 成功の基準が無ければ, 判定できないことの文は添えない
    meta = {**META, "problem_info": info_of(None)}
    found = aligned_brief(brief_of(meta), {}, meta)
    assert found is not None
    assert found["points"][-1] == POINT.split("成功の基準")[0]
    # 段をつないだ結果は段の呼び方を頭に付ける
    meta = {**META, "problem_info": info_of(" ", "2 段目「傘」")}
    found = aligned_brief(brief_of(meta), {}, meta)
    assert found is not None
    assert found["points"][-1] == (
        "2 段目「傘」の学習のスクリプト"
        + POINT.split("成功の基準")[0].removeprefix("書き出した学習のスクリプト")
    )
    # 前に保存した結果 (others が無い) と, 崩れた others では足さない
    info = info_of("F1")
    info.pop("others")
    for others in (None, "f1", [None], [{"name": NAME}]):
        meta = {**META, "problem_info": {**info, "others": others}}
        found = aligned_brief(brief_of(meta), {}, meta)
        assert found is not None and found["points"] == plain["points"]


def test_other_point_kept() -> None:
    """
    箇条を上限まで減らすときも, その他の指標の断りは残すことを確かめる関数

    Returns
    ----------
    None
    """
    points = [f"箇条 {index}。" for index in range(8)] + [POINT]
    kept = trimmed_points(points)
    assert len(kept) == 6 and kept[-1] == POINT


def test_other_metric_result(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    その他の指標を選んだ問題につないだ推論パッケージで推論すると, 結果の
    problem_info と理由の箇条にその他の指標の断りが入り, 読み直しても同じ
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
    # 解約の見本の推論パッケージを, その他の指標を選んだ問題の設定を持つ
    # プロジェクトにコピーしてつなぐ
    added = client.post("/api/samples").json()
    churn = next(b for b in added if "解約" in b["name"])
    project = tmp_path / "churn"
    problem = with_other(example_problem(CLASSIFICATION_SAMPLE))
    ml_quest.save_problem(problem, project)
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
    assert view["problem_info"]["others"] == [{
        "part": None, "name": NAME, "listed": False, "better": "higher",
        "stand_in": "accuracy",
    }]
    # (見本の問題は成功の基準を書いているので, 判定できないことも添える)
    assert view["problem_info"]["success"]
    assert view["brief"]["points"][-1] == POINT
    reread = client.get(f"/api/results/{view['id']}").json()
    assert reread["brief"]["points"] == view["brief"]["points"]
    listed = client.get("/api/results").json()
    assert listed[0]["brief"]["points"][-1] == POINT
