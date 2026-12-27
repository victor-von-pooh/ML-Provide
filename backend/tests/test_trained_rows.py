"""
学習に使った表に今のやり方の値を後から入れて渡しても, 学習に使った行を
見分けて比べないことのテスト
"""

import shutil
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_inference.truth import INPUT_MARK
from test_api import client  # noqa: F401
from test_current_method import (
    GUESS,
    METHOD,
    STRONG,
    UNCLEAR,
    UNTESTED,
    amount_meta,
    in_experiment,
    predicted,
    rows_of,
)
from test_measurements import (
    PROBLEM,
    amount_problem,
    amount_rows,
    class_problem,
    class_rows,
)
from test_progress import problems_dir, save
from verdict_helpers import write_evaluation

from ml_provide import trained_rows as module
from ml_provide.briefs import (
    DOUBT_REASON,
    DOUBT_STEPS,
    UNCHECKED_HEAD,
    UNJUDGED,
    aligned_brief,
    brief_of,
    settles_current,
)
from ml_provide.store import Store
from ml_provide.trained_rows import (
    DOUBT_ROWS,
    DOUBT_SOURCE,
    mark_trained_rows,
)


def learned_model(
    api: TestClient, root: Path, train: pd.DataFrame,
    used: tuple[str, ...] = ("x",)
) -> str:
    """
    今のやり方と比べずに学習した, x をそのまま答える量のモデルを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    train: pd.DataFrame
        学習に使う表
    used: tuple[str, ...] = ("x",)
        モデルの入力の列 (x の他の重みは 0)

    Returns
    ----------
    bundle: str
        登録の識別子
    """
    problem = amount_problem(root, GUESS, baseline=METHOD)
    dropped = [name for name in train if name not in (*used, "y")]
    bundle = in_experiment(api, root, train, {
        "target": "y", "task": "regression",
        "steps": [{"op": "drop_columns", "columns": dropped}],
    }, [[1.0, *[0.0 for _ in used[1:]]]], [0.0], problem, STRONG)
    write_evaluation(root / "元" / "run", "current_untested", [UNTESTED])

    return bundle


def filled(
    api: TestClient, bundle: str, train: pd.DataFrame
) -> pd.DataFrame:
    """
    学習に使った表に, 今のやり方の値を入れた表を返す関数

    学習に使った行ではモデルが勝ち, 使っていない行ではモデルが負ける値を
    入れる

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        登録の識別子
    train: pd.DataFrame
        学習に使った表

    Returns
    ----------
    frame: pd.DataFrame
        今のやり方の値を入れた表
    """
    tested = rows_of(api, predicted(api, bundle))["x"].astype(float)
    frame = train.copy()
    frame["guess"] = frame["y"] + np.where(frame["x"].isin(tested), 0.0, 9.0)

    return frame


def given(
    api: TestClient, root: Path, bundle: str, frame: pd.DataFrame
) -> dict[str, Any]:
    """
    表を渡して推論した結果を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    bundle: str
        登録の識別子
    frame: pd.DataFrame
        渡す表

    Returns
    ----------
    view: dict[str, Any]
        結果
    """
    csv = root / "given.csv"
    frame.to_csv(csv, index=False)
    view = predicted(api, bundle, csv)

    return view


@pytest.mark.parametrize(("before", "used"), [
    (None, ("x",)), (3.0, ("x",)), (3.0, ("x", "guess")),
], ids=["empty", "changed", "input"])
def test_filled_rows_are_learned(
    client: TestClient, tmp_path: Path,  # noqa: F811
    before: Optional[float], used: tuple[str, ...]
) -> None:
    """
    学習に使った表の今のやり方の列を埋めるか直して渡しても, 学習に使った行を
    除いて比べ, モデルが負けていることを伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    before: Optional[float]
        学習のときの今のやり方の値の, 正解からのずれ (None は空の列)
    used: tuple[str, ...]
        モデルの入力の列 (今のやり方の列も入力に使うか)

    Returns
    ----------
    None
    """
    train = amount_rows(60)
    train["guess"] = np.nan if before is None else train["y"] + before
    bundle = learned_model(client, tmp_path, train, used)
    frame = filled(client, bundle, train)
    fresh = amount_rows(70).iloc[60:]
    view = given(client, tmp_path, bundle, pd.concat([frame, fresh]))
    # 学習に使っていない 24 行と, 新しい 10 行だけで比べる
    assert (view["check"]["rows"], view["learned_rows"]) == (34, 36)
    names = rows_of(client, view)["learned"].fillna("").tolist()
    assert names[60:] == [""] * 10
    assert {name: names.count(name) for name in set(names)} == {
        "": 34, "train": 24, "valid": 12
    }

    view = given(client, tmp_path, bundle, frame)
    assert (view["check"]["rows"], view["learned_rows"]) == (24, 36)
    assert view["brief"]["level"] == "bad", view["brief"]
    assert UNCHECKED_HEAD not in "".join(view["brief"]["points"])
    # 評価の表が無い実験でも同じ
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    view = given(client, tmp_path, bundle, frame)
    assert (view["check"]["rows"], view["learned_rows"]) == (24, 36)
    assert view["brief"]["level"] == "bad", view["brief"]


def test_filled_classes_are_learned(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    行動したかの列を埋めた分類の表でも, 学習に使った行を除くことを確かめる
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
    train = class_rows().assign(called=None)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    bundle = in_experiment(client, tmp_path, train, {
        "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["called"]}],
    }, [[-1.0], [1.0]], [29.5, -29.5], problem, STRONG)
    view = given(client, tmp_path, bundle, class_rows())
    assert (view["check"]["rows"], view["learned_rows"]) == (24, 36)
    assert view["check"]["current_name"]


def test_renamed_and_lost_columns(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    予測の列と名前の重なる列は, 名前を変えて残した値で見分け, 残りの列が表に
    無いか, 全ての列で分かった行と食い違えば, 混ざっているかもしれないものと
    することを確かめる関数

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
    train = amount_rows(60).assign(guess=np.nan, status="会員")
    bundle = learned_model(client, tmp_path, train)
    frame = filled(client, bundle, train)
    view = given(client, tmp_path, bundle, frame)
    assert (view["check"]["rows"], view["learned_rows"]) == (24, 36)

    store = Store(tmp_path / "home")
    model = ml_inference.load_bundle(store.find(bundle)["path"])
    table = pd.read_csv(
        store.results_dir / view["id"] / "predictions.csv",
        parse_dates=["day"]
    )
    assert f"status{INPUT_MARK}" in table
    sure = table.assign(learned="")
    assert mark_trained_rows(store, bundle, model, {}, sure) is None
    assert (sure["learned"] != "").sum() == 36
    lost = table.drop(columns="member")
    assert mark_trained_rows(store, bundle, model, {}, lost) == DOUBT_ROWS
    other = table.assign(member="m999")
    assert mark_trained_rows(store, bundle, model, {}, other) == DOUBT_ROWS


@pytest.mark.parametrize("copied", [False, True], ids=["none", "copied"])
def test_changed_source_is_doubted(
    client: TestClient, tmp_path: Path, copied: bool  # noqa: F811
) -> None:
    """
    元のデータそのものを埋めて学習に使った行を探せなければ, 混ざっている
    かもしれないものとして良い結論にせず, 学習のときの元のデータが実験に
    コピーした問題から読めれば, 見分けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    copied: bool
        実験にコピーした問題の元のデータが残っているか

    Returns
    ----------
    None
    """
    train = amount_rows(60).assign(guess=np.nan)
    bundle = learned_model(client, tmp_path, train)
    frame = filled(client, bundle, train).assign(
        guess=lambda rows: rows["y"] + 9.0
    )
    source, run = tmp_path / "元" / "train.csv", tmp_path / "元" / "run"
    if copied:
        kept = shutil.copy2(source, tmp_path / "kept.csv")
        problem = ml_quest.load_problem(
            problems_dir(tmp_path) / PROBLEM / "problem.yaml"
        )
        problem["data"]["source"] = str(kept)
        ml_quest.save_problem(problem, run)
    frame.to_csv(source, index=False)
    view = given(client, tmp_path, bundle, frame)
    told = UNCHECKED_HEAD in "".join(view["brief"]["points"])
    assert told is not copied
    assert view["check"]["rows"] == (24 if copied else 60)
    assert view["brief"]["check_level"] == "good"
    assert view["brief"]["level"] == ("good" if copied else "unclear")
    assert ("渡した表の、学習に使っていない" in str(view["brief"])) is copied

    # 学習のときの判定も無ければ, 元のデータを戻すように伝える
    shutil.rmtree(run / "evaluations")
    brief = given(client, tmp_path, bundle, frame)["brief"]
    assert brief["level"] == ("good" if copied else "unknown")
    if not copied:
        assert brief["reason"] == UNJUDGED + DOUBT_REASON
        assert brief["next"] == DOUBT_STEPS[DOUBT_SOURCE]


def test_same_rows_are_doubted(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    今のやり方の列を除くと同じ値の行が多く, 学習に使った行を見分けられない
    表では, 良い結論にしないことを確かめる関数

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
    # (x は 10 種類だけで, 今のやり方の値で行が分かれる)
    train = amount_rows(60).assign(day="2026-01-01", member="m000")
    train["x"] = train["x"] % 10
    train["y"] = train["x"] + train["y"] % 0.5
    bundle = learned_model(client, tmp_path, train)
    frame = train.assign(guess=lambda rows: rows["guess"] + 100.0)
    view = given(client, tmp_path, bundle, frame)
    assert (view["check"]["rows"], view["learned_rows"]) == (60, 0)
    assert view["brief"]["check_level"] == "good"
    assert view["brief"]["level"] == "unclear"
    assert UNCHECKED_HEAD in "".join(view["brief"]["points"])
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    brief = given(client, tmp_path, bundle, frame)["brief"]
    assert (brief["level"], brief["next"]) == (
        "unknown", DOUBT_STEPS[DOUBT_ROWS]
    )


def test_source_read_once(
    client: TestClient, tmp_path: Path, monkeypatch: Any  # noqa: F811
) -> None:
    """
    同じ元のデータは 1 回だけ読み, 書き換われば読み直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        関数を差し替える道具

    Returns
    ----------
    None
    """
    train = amount_rows(60).assign(guess=np.nan)
    bundle = learned_model(client, tmp_path, train)
    frame = filled(client, bundle, train)
    module.CACHE.clear()
    compute = Mock(wraps=module.compute_rows)
    monkeypatch.setattr(module, "compute_rows", compute)
    for _ in range(2):
        assert given(client, tmp_path, bundle, frame)["learned_rows"] == 36
    assert compute.call_count == 1
    # (行を足して書き換えても, 学習に使った行が全て残っていれば見分ける)
    source = tmp_path / "元" / "train.csv"
    pd.concat([train, amount_rows(70).iloc[60:]]).to_csv(source, index=False)
    assert given(client, tmp_path, bundle, frame)["learned_rows"] == 36
    assert compute.call_count == 2
    monkeypatch.setattr(module, "CACHE_LIMIT", 0)
    given(client, tmp_path, bundle, frame)
    assert not module.CACHE


def test_no_current_column(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    今のやり方を前の期の値で答えた問題では, 元のデータが無くても, 今までどおり
    全ての列で見分けることを確かめる関数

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
    train = amount_rows(60)
    bundle = learned_model(client, tmp_path, train)
    amount_problem(tmp_path, {"type": "lag", "periods": 1})
    view = given(client, tmp_path, bundle, train)
    assert view["learned_rows"] == 36
    points = "".join(view["brief"]["points"])
    assert UNCHECKED_HEAD not in points
    # 問題をつないでいなくても同じ
    save(tmp_path, PROBLEM, {"broken": True})
    assert given(client, tmp_path, bundle, train)["learned_rows"] == 36


def test_doubt_only_stops_good() -> None:
    """
    学習に使った件が混ざっているかもしれない表でも, 負けていれば結論を下げ,
    段をつないだ結果は良いと言わないことと, 見分けたか分からない前の結果で
    結論を良くしないことを確かめる関数

    Returns
    ----------
    None
    """
    lost = {"level": "unknown"}
    for chain in ({}, {"chain": {"parts": []}}):
        for value, level in ((5.0, "unknown"), (9.9, "unclear"),
                             (15.0, "bad")):
            meta = {**amount_meta(value), **chain, "ids": None,
                    "learned_checked": False, "learned_doubt": DOUBT_ROWS}
            found = aligned_brief(brief_of(meta), lost, meta)
            assert found is not None and found["level"] == level
    meta = {**amount_meta(5.0), "ids": None, "learned_checked": True}
    assert not settles_current(UNCLEAR, meta, "good")
    assert settles_current(UNCLEAR, {**meta, "learned_doubt": None}, "good")
