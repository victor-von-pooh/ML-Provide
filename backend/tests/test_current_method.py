"""
推論の段階で今のやり方と比べることと, 比べていなければ「当てになる」と
言い切らないことのテスト
"""

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import ml_quest
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest.verdict import (
    MISSING_EVALUATION,
    PARTIAL_BEFORE,
    UNTESTED_UNCLEAR,
)
from test_api import client  # noqa: F401
from test_measure_rivals import constant_table
from test_measurements import (
    CLASS_TABLE,
    PROBLEM,
    add_model,
    amount_problem,
    amount_rows,
    class_problem,
    class_rows,
)
from test_progress import problems_dir, save
from verdict_helpers import write_evaluation

from ml_provide.aheads import ahead_tally
from ml_provide.api import OWN_COLUMNS
from ml_provide.briefs import (
    FRESH_WHY,
    REFERENCE_POINT,
    SPLIT_AGAIN,
    UNCHANGED,
    aligned_brief,
    brief_of,
    measured_where,
    rival_points,
    untested_next,
)
from ml_provide.checks import current_notes
from ml_provide.latest import result_brief
from ml_provide.member_ids import same_truth
from ml_provide.rivals import (
    ABSENT_BROKEN,
    ABSENT_CHANGED,
    ABSENT_CLASSES,
    ABSENT_LOSS,
    ABSENT_MISSING,
    ABSENT_ROWS,
    ABSENT_SOURCE,
    ABSENT_TIME,
    ABSENT_TRUTH,
    ABSENT_VALUES,
    CURRENT_COLUMN,
    GIVE_COLUMN,
    GIVE_PAST,
    LEARN_AGAIN,
    RESTORE_SOURCE,
    absence,
    linked_rule,
    other_metric,
    trained_current,
    unruled,
    usable_rule,
)
from ml_provide.splits import SPLIT_SAME, SPLIT_UNKNOWN

# 量と分類の今のやり方と, 画面に出る名前
GUESS = {"type": "column", "column": "guess"}
CALLED = {"type": "column", "column": "called"}
METHOD = "いつもの勘"
GUESS_NAME = f"今のやり方 ({METHOD})"

# 分け方 (60 行のうち 24 行がテスト用)
SPLIT = {"method": "random", "valid": 0.2, "test": 0.4, "seed": 0}

# はっきり上回った実験の評価の表の行
STRONG = [{
    "rows": 40, "better_rows": 38, "worse_rows": 2, "trivial_answer": 25.0,
    "trivial_name": "常に中央値 (25) を返すモデル",
}]

# 学習が今のやり方と比べられなかったことの評価 (前処理で列を落とした実験)
UNTESTED = {
    "name": "", "question": "",
    "reason": "データに今のやり方の列がありません。",
    "next": "比べるには、学習のプロジェクトを書き出し直してください。",
}

# 学習のときに今のやり方と比べていないので黄になった実験の判定
UNCLEAR = {
    "level": "unclear", "title": "比べる相手と差があるとは言えません",
    "text": "テスト用の 40 行で比べました。今のやり方とは比べていません。"
            + UNTESTED["next"] + UNTESTED_UNCLEAR,
    "split": "test", "rows": 40, "measure": "metric",
}

# 今のやり方と比べていないことの他に, 判定を黄にする評価 (名前と行) と, その
# 次にすること
REASONS = [
    ("decision_test", {
        "rows": 24, "reason": "まとめる行の中で値が違います。",
        "next": "集計する列に「loss」を足してください。",
    }, "集計する列に「loss」を足してください。"),
    (MISSING_EVALUATION, {
        "name": "テスト用の分割の指標", "reason": "エラー",
        "next": "エラーの内容を train.log で確かめてください。",
    }, "エラーの内容を train.log で確かめてください。"),
]


def in_experiment(
    api: TestClient, root: Path, frame: pd.DataFrame, recipe: dict[str, Any],
    weight: list[list[float]], bias: list[float], problem: str,
    table: list[dict[str, Any]]
) -> str:
    """
    テスト用の分割を選べるように, 学習の結果の中に置いた推論パッケージを
    登録し, 問題の設定に元のデータを書く関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    frame: pd.DataFrame
        元のデータ
    recipe: dict[str, Any]
        データセットのレシピ
    weight: list[list[float]]
        層の重み
    bias: list[float]
        層の切片
    problem: str
        つなぐ問題の識別子
    table: list[dict[str, Any]]
        実験の評価の表の行

    Returns
    ----------
    bundle: str
        登録の識別子
    """
    name = "元"
    made = add_model(api, root, name, frame, {**recipe, "split": SPLIT},
                     weight, bias, table)
    place = root / name
    written = problems_dir(root) / PROBLEM / "problem.yaml"
    save(root, PROBLEM, ml_quest.attach_data(
        ml_quest.load_problem(written), place / "train.csv"
    ))
    marker = place / "configs" / "default" / "train.yaml"
    marker.parent.mkdir(parents=True)
    marker.write_text("data: {}\n", encoding="utf-8")
    (place / "run" / "config.yaml").write_text(
        yaml.safe_dump({"data": {"dataset": "dataset"}}), encoding="utf-8"
    )
    path = api.get(f"/api/bundles/{made}").json()["path"]
    shutil.copytree(path, place / "run" / "inference")
    response = api.post("/api/bundles", json={
        "path": str(place / "run" / "inference"), "problem": problem,
    })
    assert response.status_code == 201, response.text
    assert response.json().get("problem_note") is None, response.text
    bundle: str = response.json()["id"]

    return bundle


def split_amount(
    api: TestClient, root: Path, current: dict[str, Any],
    steps: Optional[list[dict[str, Any]]] = None, gap: float = 0.0
) -> str:
    """
    前処理で x の他の列を落とした, 量のモデルの推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    current: dict[str, Any]
        問題に書いた今のやり方
    steps: Optional[list[dict[str, Any]]] = None
        列を落とす前の前処理
    gap: float = 0.0
        モデルの答えを x からずらす量

    Returns
    ----------
    bundle: str
        登録の識別子
    """
    problem = amount_problem(root, current, baseline=METHOD)
    bundle = in_experiment(api, root, amount_rows(60), {
        "target": "y", "task": "regression", "steps": [
            *(steps or []),
            {"op": "drop_columns", "columns": ["day", "member", "guess"]},
        ],
    }, [[1.0]], [gap], problem, constant_table({"中央値": 25.0}))

    return bundle


def add_center(place: Path, center: float) -> None:
    """
    推論パッケージの説明に, 学習用の目的の値の平均を書く関数 (学習の評価の表が
    無いときの相手になり, モデルの答えにも足される)

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ
    center: float
        平均

    Returns
    ----------
    None
    """
    info = yaml.safe_load((place / "inference.yaml").read_text("utf-8"))
    info["model"]["target_scale"] = {"center": center, "scale": 1.0}
    (place / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True), encoding="utf-8"
    )


def predicted(
    api: TestClient, bundle: str, source: Optional[Path] = None
) -> dict[str, Any]:
    """
    テスト用の分割か, 渡した表を推論した結果を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        登録の識別子
    source: Optional[Path] = None
        渡す表 (省くとテスト用の分割)

    Returns
    ----------
    view: dict[str, Any]
        結果
    """
    response = api.post(
        f"/api/bundles/{bundle}/predict",
        json={"split": "test"} if source is None else {"source": str(source)}
    )
    assert response.status_code == 201, response.text
    view: dict[str, Any] = response.json()

    return view


def rows_of(api: TestClient, view: dict[str, Any]) -> pd.DataFrame:
    """
    結果の予測の表を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    view: dict[str, Any]
        結果

    Returns
    ----------
    frame: pd.DataFrame
        予測の表
    """
    rows = api.get(f"/api/results/{view['id']}/rows", params={"limit": 200})
    frame = pd.DataFrame(rows.json()["rows"])

    return frame


@pytest.mark.parametrize("current", [
    GUESS, {"type": "lag", "periods": 1}, {"type": "mean", "periods": 3},
], ids=["column", "lag", "mean"])
def test_split_uses_source_rows(
    client: TestClient, tmp_path: Path,  # noqa: F811
    current: dict[str, Any]
) -> None:
    """
    前処理で落とした今のやり方の列も, 前の行の値も, 元のデータから分割の行に
    合わせて読み, 今のやり方と比べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    current: dict[str, Any]
        問題に書いた今のやり方

    Returns
    ----------
    None
    """
    source = amount_rows(60)
    expected = {
        "column": source["guess"], "lag": source["y"].shift(1),
        "mean": source["y"].shift(1).rolling(3, min_periods=1).mean(),
    }[current["type"]]
    view = predicted(client, split_amount(client, tmp_path, current))
    frame = rows_of(client, view)
    assert len(frame) == 24
    wanted = expected.loc[frame["x"].astype(int)].reset_index(drop=True)
    found = pd.to_numeric(frame[CURRENT_COLUMN])
    pd.testing.assert_series_equal(found, wanted, check_names=False)

    # 分割の中の前の行でなく, 元の表の前の行の値で数えた誤差
    check = view["check"]
    assert check["current_name"] in check["rival_names"]
    assert len(check["rival_names"]) == 2
    assert (check["absent"], check["named"]) == (None, None)
    assert CURRENT_COLUMN in OWN_COLUMNS
    if current == GUESS:
        assert check["current_name"] == GUESS_NAME


def test_split_reads_chosen_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    行動したかの列が今のやり方なら, 元のデータの値を選んだクラスに読み替えて
    分割の行に足し, そのまま正解と比べることを確かめる関数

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
    source = class_rows()
    bundle = in_experiment(
        client, tmp_path, source, {
            "target": "label", "task": "classification",
            "steps": [{"op": "drop_columns", "columns": ["called"]}],
        }, [[0.0], [1.0]], [0.0, -29.5], class_problem(tmp_path, CALLED),
        CLASS_TABLE
    )
    view = predicted(client, bundle)
    frame = rows_of(client, view)
    called = source["called"].loc[frame["x"].astype(int)]
    assert frame[CURRENT_COLUMN].tolist() == [
        "yes" if value == "済" else "no" for value in called
    ]
    check = view["check"]
    assert check["current_name"] in check["rival_names"]
    assert check["absent"] is None


@pytest.mark.parametrize(("change", "reason"), [
    ("source", ABSENT_CHANGED), ("shape", ABSENT_SOURCE),
    ("clip", ABSENT_TRUTH),
])
def test_split_tells_why_not_compared(
    client: TestClient, tmp_path: Path,  # noqa: F811
    change: str, reason: str
) -> None:
    """
    元のデータが変わったか, 行をまとめて学習したか, 目的の値を丸めて学習して
    いて, 分割の行の今のやり方の値を決められなければ, 比べずに理由を伝える
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    change: str
        変えること
    reason: str
        今のやり方と比べない理由

    Returns
    ----------
    None
    """
    steps = {
        "shape": [{"op": "fill_dates", "time": "day", "columns": ["y"]}],
        "clip": [{"op": "clip", "columns": ["y"], "factor": 0.1}],
    }.get(change)
    bundle = split_amount(client, tmp_path, GUESS, steps)
    if change == "source":
        amount_rows(61).to_csv(tmp_path / "元" / "train.csv", index=False)
    view = predicted(client, bundle)
    check = view["check"]
    assert CURRENT_COLUMN not in view["columns"]
    assert check["current_name"] is None
    assert check["absent"] == {"name": GUESS_NAME, **absence(reason, GUESS)}
    assert len(check["rival_names"]) == 1
    # (元のデータが変わったときは, 値を渡すのでなく, 元に戻してもらう)
    assert (check["absent"]["next"] == RESTORE_SOURCE) == (change == "source")


@pytest.mark.parametrize("steps", [
    [], [{"op": "standardize", "columns": ["guess"]}],
], ids=["kept", "changed"])
def test_split_without_source(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]]
) -> None:
    """
    元のデータを読めなくても, 分割に残った今のやり方の列は, 前処理で値を
    変えていなければ使い, 変えていれば使わないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        今のやり方の列の値を変える手順

    Returns
    ----------
    None
    """
    problem = amount_problem(tmp_path, GUESS, baseline=METHOD)
    bundle = in_experiment(client, tmp_path, amount_rows(60), {
        "target": "y", "task": "regression", "steps": [
            *steps, {"op": "drop_columns", "columns": ["day", "member"]},
        ],
    }, [[1.0, 0.0]], [0.0], problem, STRONG)
    (tmp_path / "元" / "train.csv").unlink()
    check = predicted(client, bundle)["check"]
    if steps:
        assert check["absent"] == {
            "name": GUESS_NAME, "reason": ABSENT_MISSING,
            "next": RESTORE_SOURCE,
        }
    else:
        assert check["current_name"] == GUESS_NAME


@pytest.mark.parametrize(("table", "level"), [
    (None, "unknown"), (STRONG, "good"),
], ids=["lost", "learned"])
def test_table_without_current_column(
    client: TestClient, tmp_path: Path,  # noqa: F811
    table: Optional[list[dict[str, Any]]], level: str
) -> None:
    """
    渡した表に今のやり方の列が無ければ比べていないことを伝え, 学習のときの
    判定も無ければ, 常に同じ値を返すモデルに勝っても「当てになる」と言わない
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    table: Optional[list[dict[str, Any]]]
        実験の評価の表 (無ければ元の実験の判定が無い)
    level: str
        結論の色

    Returns
    ----------
    None
    """
    problem = amount_problem(tmp_path, GUESS, baseline=METHOD)
    train = amount_rows()[["x", "y"]].assign(x=lambda rows: rows["x"] + 500.0)
    bundle = add_model(client, tmp_path, "量", train, {
        "target": "y", "task": "regression", "steps": [],
    }, [[1.0]], [0.0], table, problem)
    # (元の実験が無くても, 推論パッケージが持つ学習用の平均が相手になる)
    add_center(Path(client.get(f"/api/bundles/{bundle}").json()["path"]), 0.0)
    csv = tmp_path / "rows.csv"
    amount_rows()[["x", "y"]].to_csv(csv, index=False)
    view = predicted(client, bundle, csv)
    reason = "渡した表に「guess」の列が無い"
    told = f"{GUESS_NAME} とは、{reason}ので比べていません。"
    assert view["check"]["absent"] == {
        "name": GUESS_NAME, "reason": reason, "next": GIVE_COLUMN
    }
    brief = view["brief"]
    assert (brief["check_level"], brief["level"]) == ("good", level)
    # (理由に出した文は, 箇条に重ねない)
    if table is None:
        assert told in brief["reason"]
        assert brief["next"] == GIVE_COLUMN
        assert "当てになる" not in brief["reason"]
    assert (told in brief["points"]) == (table is not None)

    # 列のある表を渡せば比べて, 判定も出る
    amount_rows()[["x", "guess", "y"]].to_csv(csv, index=False)
    view = predicted(client, bundle, csv)
    assert view["check"]["current_name"] == GUESS_NAME
    assert view["check"]["absent"] is None
    assert view["brief"]["level"] == "good"


@pytest.mark.parametrize(("rule", "frame", "split", "expected"), [
    (None, pd.DataFrame({"y": [1.0]}), None, (None, None)),
    # (先の期の答えは同じ行の正解と比べないので, 決まりをそのまま残す)
    (GUESS, None, None, (GUESS, None)),
    (GUESS, pd.DataFrame({"y": [1.0], "guess": [2.0]}), None, (GUESS, None)),
    (GUESS, pd.DataFrame({"y": [1.0]}), None,
     (None, absence("渡した表に「guess」の列が無い"))),
    (GUESS, pd.DataFrame({"y": [1.0], "guess": [None]}), None,
     (None, absence(ABSENT_VALUES))),
    ({"type": "lag", "periods": 1, "time": "day"},
     pd.DataFrame({"y": [1.0]}), None,
     (None, {"reason": ABSENT_VALUES, "next": GIVE_PAST})),
    (GUESS, pd.DataFrame({"y": [1.0]}), {"rule": None, "reason": None},
     (None, absence(ABSENT_SOURCE))),
    (GUESS, pd.DataFrame({"y": [1.0]}),
     {"rule": None, "reason": ABSENT_TRUTH}, (None, absence(ABSENT_TRUTH))),
], ids=["none", "ahead", "column", "no-column", "empty", "no-time", "split",
        "truth"])
def test_usable_rule(
    rule: Optional[dict[str, Any]], frame: Optional[pd.DataFrame],
    split: Optional[dict[str, Any]],
    expected: tuple[Optional[dict[str, Any]], Optional[dict[str, str]]]
) -> None:
    """
    値を作れる今のやり方だけを相手にし, 作れなければ理由を返すことを確かめる
    関数

    Parameters
    ----------
    rule: Optional[dict[str, Any]]
        今のやり方の決まり
    frame: Optional[pd.DataFrame]
        予測の表
    split: Optional[dict[str, Any]]
        元のデータから作った値を読む決まり
    expected: tuple[Optional[dict[str, Any]], Optional[dict[str, str]]]
        残す決まりと, 比べない理由

    Returns
    ----------
    None
    """
    assert usable_rule(rule, frame, "y", split) == expected


def test_same_truth() -> None:
    """
    丸めの範囲の差は同じ行と見なし, 違う行の値か, クラスが 1 対 1 に決まら
    なければ違う行と見なすことを確かめる関数

    Returns
    ----------
    None
    """
    source = pd.Series([1.0, 200.0, 3.0])
    assert same_truth(source + 1e-4, source, False)
    assert not same_truth(source + 1.0, source, False)
    assert not same_truth(pd.Series([1.0, None, 3.0]), source, False)
    codes = pd.Series([0, 1, 1, 0])
    assert same_truth(pd.Series(["続く", "解約", "解約", "続く"]), codes, True)
    assert not same_truth(pd.Series(["続く", "解約", "続く", "続く"]), codes,
                          True)
    assert not same_truth(pd.Series(["続く"] * 4), codes, True)


@pytest.mark.parametrize(("trained", "names", "spec", "expected"), [
    # 学習でもここでも比べた
    (True, [GUESS_NAME], {}, (GUESS_NAME, None, True)),
    # 学習でだけ比べた
    (True, ["平均"], {"absent": absence("列が無い")}, (None, "列が無い", False)),
    # 学習で比べておらず, ここで比べた
    (False, [GUESS_NAME], {}, (GUESS_NAME, None, False)),
    # 元の実験をたどれない
    (None, ["平均"], {"absent": absence("列が無い")}, (None, "列が無い", False)),
    (None, [GUESS_NAME], {}, (GUESS_NAME, None, False)),
    # 正解と比べる行にだけ値が無い
    (True, ["平均"], {"current": GUESS}, (None, ABSENT_ROWS, False)),
])
def test_current_notes(
    trained: Optional[bool], names: list[str], spec: dict[str, Any],
    expected: tuple[Optional[str], Optional[str], bool]
) -> None:
    """
    今のやり方と比べたか, 比べていない理由と, 学習・評価と同じ相手かを残す
    ことを確かめる関数

    Parameters
    ----------
    trained: Optional[bool]
        元の実験が今のやり方と比べたか
    names: list[str]
        比べた相手の名前
    spec: dict[str, Any]
        比べる相手の他の値
    expected: tuple[Optional[str], Optional[str], bool]
        比べた今のやり方の名前, 比べていない理由, 同じ相手か

    Returns
    ----------
    None
    """
    notes = current_notes({
        "current_name": GUESS_NAME, "trained_current": trained, **spec
    }, names)
    absent = notes["absent"]
    assert (
        notes["current_name"], absent and absent["reason"],
        notes["same_rivals"]
    ) == expected
    assert absent is None or absent["name"] == GUESS_NAME
    assert notes["named"] is None


def test_trained_current(tmp_path: Path) -> None:
    """
    元の実験の判定の表に今のやり方の行があるかを読み, 表が無ければ分からない
    と答えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert trained_current(tmp_path) is None
    rows = constant_table({"中央値": 0.4})
    write_evaluation(tmp_path, "trivial_test", rows)
    assert trained_current(tmp_path) is False
    current = {**rows[0], "trivial_answer": None, "trivial_name": GUESS_NAME}
    write_evaluation(tmp_path, "trivial_test", [*rows, current])
    assert trained_current(tmp_path) is True


def test_other_metric() -> None:
    """
    元の実験が推論の段階と違う指標で比べたかを, 比べる列の行だけで見ることを
    確かめる関数

    Returns
    ----------
    None
    """
    rows = [{"metric": None, "column": "y"}, {"metric": "mae", "column": "y"},
            {"metric": "rmse", "column": "z"}]
    assert not other_metric(rows, "y", True)
    assert other_metric(rows, "z", True)
    assert other_metric(rows, "y", False)
    assert not other_metric([{"metric": "accuracy", "column": "y"}], "y",
                            False)


def amount_meta(value: float, **more: Any) -> dict[str, Any]:
    """
    今のやり方とも比べた回帰の結果を返す関数

    Parameters
    ----------
    value: float
        モデルの MAE (今のやり方は 10)
    **more: Any
        確認に足す項目

    Returns
    ----------
    meta: dict[str, Any]
        学習のときのままのデータセットの, テスト用の分割の result.yaml の中身
    """
    meta = {
        "task": "regression", "summary": {"predicted": 100},
        "split_state": SPLIT_SAME,
        "has_target": True, "ids": {"columns": [], "note": None}, "check": {
            "metric": "mae", "value": value, "baseline": 10.0,
            "baseline_name": GUESS_NAME, "baseline_label": None, "rows": 100,
            "diff_mean": value - 10.0, "diff_sd": 5.0, "rivals": 2,
            "rival_names": ["中央値", GUESS_NAME], "same_rivals": False,
            "current_name": GUESS_NAME, "absent": None, **more,
        },
    }

    return meta


@pytest.mark.parametrize(("value", "level"), [
    (5.0, "good"), (9.9, "unclear"), (15.0, "bad"),
])
@pytest.mark.parametrize("partial", [False, True])
def test_split_does_not_settle(value: float, level: str, partial: bool) -> None:
    """
    学習のときに今のやり方と比べていないので黄の実験は, 分割で今のやり方に
    勝っても黄のまま比べた数と訳を伝え, 負けていれば下げることを確かめる関数

    Parameters
    ----------
    value: float
        モデルの MAE
    level: str
        比べた数だけの判定の色
    partial: bool
        学習のときに一部の行とだけ比べたか

    Returns
    ----------
    None
    """
    meta = amount_meta(value)
    text = PARTIAL_BEFORE.format(rest=3, unit="行")
    verdict = {**UNCLEAR, "text": text} if partial else UNCLEAR
    brief = brief_of(meta)
    found = aligned_brief(brief, verdict, meta)
    assert brief is not None and found is not None
    assert brief["check_level"] == level
    assert found["level"] == ("bad" if level == "bad" else "unclear")
    told = f"{GUESS_NAME} の MAE は 10、モデルは 5 ですが、{FRESH_WHY}{UNCHANGED}"
    assert (told in found["points"]) == (level == "good")
    if level == "good":
        assert found["next"] == untested_next(verdict)


@pytest.mark.parametrize("verdict", [
    {"title": "損得で数えていません", "text": "差がありました。"},
    {"title": "まだ知らない見出し", "text": ""},
    {"title": "", "text": UNCLEAR["text"]},
    {"measure": "decision"},
], ids=["uncounted", "unknown", "untitled", "decision"])
@pytest.mark.parametrize("metric", ["mae", "loss"])
def test_unclear_stays_for_any_reason(
    verdict: dict[str, Any], metric: str
) -> None:
    """
    学習のときの判定が黄なら, 理由が何でも, 分割の結果だけで「当てになる」と
    言わず, 分割の推論も勧めないことを確かめる関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定の変える項目
    metric: str
        確認で比べた数

    Returns
    ----------
    None
    """
    meta = {**amount_meta(5.0, metric=metric), "split_compares": True}
    found = aligned_brief(brief_of(meta), {**UNCLEAR, **verdict}, meta)
    assert found is not None and found["level"] == "unclear"
    assert found["next"] != SPLIT_AGAIN


def test_next_step_compares_current() -> None:
    """
    今のやり方と比べていないので黄のままの結果は, データを増やすことでなく,
    比べるためにすることを次にすることに出すことを確かめる関数

    Returns
    ----------
    None
    """
    told = "今のやり方と比べるには、学習のプロジェクトを書き出し直してください。"
    assert untested_next(UNCLEAR) == told
    # 比べる方法を書いていない判定の文と, 一部の行とだけ比べた実験
    silent = f"テスト用の 40 行で比べました。{UNTESTED_UNCLEAR}"
    partial = PARTIAL_BEFORE.format(rest=3, unit="行")
    for text in (silent, partial):
        assert untested_next({**UNCLEAR, "text": text}) == LEARN_AGAIN
    # 答えてもらう問いがあれば, その文のまま
    ask = "「今のやり方」に答えてください。"
    assert untested_next(
        {**UNCLEAR, "text": f"比べました。{ask}{UNTESTED_UNCLEAR}"}
    ) == ask
    assert untested_next({**UNCLEAR, "text": "差が小さい。"}) is None
    # 差が偶然の範囲なだけなら, 足りない評価は無い
    assert untested_next({**UNCLEAR, "text": f"差が小さい。{ask}"}) is None
    assert untested_next({**UNCLEAR, "level": "good"}) is None
    # 他にも足りない所があれば, その直し方も並べる. 同じことは 1 回だけ言う
    count = "列「loss」を足して、学習し直してください。"
    assert untested_next({**UNCLEAR, "text": UNCLEAR["text"] + count}) == (
        told + count
    )
    again = "損得で数えるには、学習のプロジェクトを書き出し直してください。"
    found = untested_next({**UNCLEAR, "text": UNCLEAR["text"] + again})
    assert found is not None and found.count("書き出し直して") == 1

    meta = amount_meta(5.0, current_name=None)
    found = aligned_brief(brief_of(meta), UNCLEAR, meta)
    assert found is not None
    assert (found["level"], found["next"]) == ("unclear", told)


def test_untested_experiment(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習のときに今のやり方と比べていない実験は, 分割で今のやり方と比べられても
    比べられなくても黄のままで, 学習し直して比べるためにすることを出すことを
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
    bundle = split_amount(client, tmp_path, GUESS)
    run = tmp_path / "元" / "run"
    write_evaluation(run, "trivial_test", STRONG)
    write_evaluation(run, "current_untested", [UNTESTED])
    for compared in (True, False):
        view = predicted(client, bundle)
        assert view["experiment_verdict"]["level"] == "unclear"
        assert (view["check"]["current_name"] is not None) == compared
        assert view["brief"]["level"] == "unclear"
        assert view["brief"]["next"] == (
            "今のやり方と比べるには、学習のプロジェクトを書き出し直して"
            "ください。"
        )
        assert any(point.endswith(UNCHANGED)
                   for point in view["brief"]["points"]) == compared
        (tmp_path / "元" / "train.csv").unlink(missing_ok=True)


def test_second_target_stays_unclear(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    正解の列が 2 つある実験は, 分割の推論では最初の列でしか今のやり方と比べ
    ないので, 勝っても「当てになる」と言わないことを確かめる関数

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
    frame = amount_rows(60).assign(z=lambda rows: rows["y"] * 3.0)
    bundle = in_experiment(client, tmp_path, frame, {
        "targets": ["y", "z"], "task": "regression",
        "steps": [{"op": "drop_columns", "columns": ["guess", "day",
                                                     "member"]}],
    }, [[1.0], [0.0]], [0.0, 0.0], amount_problem(
        tmp_path, GUESS, baseline=METHOD
    ), STRONG)
    write_evaluation(tmp_path / "元" / "run", "current_untested", [UNTESTED])
    view = predicted(client, bundle)
    assert view["check"]["current_name"] == GUESS_NAME
    assert (view["brief"]["check_level"], view["brief"]["level"]) == (
        "good", "unclear"
    )


@pytest.mark.parametrize("untested", [True, False])
@pytest.mark.parametrize(("name", "row", "following"), REASONS,
                         ids=["uncounted", "missing"])
def test_other_reasons_stay_unclear(
    client: TestClient, tmp_path: Path, name: str,  # noqa: F811
    row: dict[str, Any], following: str, untested: bool
) -> None:
    """
    損得で数えていないか評価が欠けた実験は, 分割や渡した表で今のやり方に
    勝っても黄のままにし, 足りない所を埋めるためにすることを全て出すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    name: str
        黄の理由の評価の名前
    row: dict[str, Any]
        その評価の行
    following: str
        今のやり方と比べた実験の, 次にすること
    untested: bool
        学習のときに今のやり方とも比べていないか

    Returns
    ----------
    None
    """
    bundle = split_amount(client, tmp_path, GUESS)
    run = tmp_path / "元" / "run"
    write_evaluation(run, "trivial_test", STRONG)
    if untested:
        write_evaluation(run, "current_untested", [UNTESTED])
    write_evaluation(run, name, [row])
    csv = tmp_path / "rows.csv"
    amount_rows(100).iloc[60:].to_csv(csv, index=False)
    for view in (predicted(client, bundle), predicted(client, bundle, csv)):
        assert view["experiment_verdict"]["level"] == "unclear"
        brief = view["brief"]
        assert (brief["check_level"], brief["level"]) == ("good", "unclear")
        assert following in brief["next"]
        assert ("今のやり方と比べるには、" in brief["next"]) == untested


@pytest.mark.parametrize("change", [
    "compared", "source", "truth", "table", "time"
])
def test_experiment_without_evaluation(
    client: TestClient, tmp_path: Path, change: str  # noqa: F811
) -> None:
    """
    評価が途中で止まって判定の表の無い実験は, 今のやり方と比べられれば
    負けていることを言い, 比べられなければ, 常に平均を返すモデルに勝っても
    「当てになる」と言わず, 理由と次にすることを出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    change: str
        今のやり方と比べられなくすること (compared は比べられる)

    Returns
    ----------
    None
    """
    # (答えは正解から 5 ずれるので, 平均より良く, 今のやり方より悪い)
    center = 29.5
    steps = [{"op": "clip", "columns": ["y"], "factor": 0.1}]
    current = {"type": "lag", "periods": 1} if change == "time" else GUESS
    bundle = split_amount(client, tmp_path, current,
                          steps if change == "truth" else None, 5.0 - center)
    place = tmp_path / "元"
    (place / "run" / "evaluations" / "trivial_test.json").unlink()
    add_center(place / "run" / "inference", center)
    csv = None
    if change == "source":
        (place / "train.csv").unlink()
    elif change == "time":
        # (推論につないだ後に, 時刻の列の答えを消した)
        written = problems_dir(tmp_path) / PROBLEM / "problem.yaml"
        problem = ml_quest.load_problem(written)
        problem["ml"]["parts"][0]["time_column"] = None
        save(tmp_path, PROBLEM, problem)
    elif change == "table":
        csv = tmp_path / "rows.csv"
        amount_rows()[["x", "y"]].assign(x=lambda rows: rows["x"] + 100.0,
                                         y=lambda rows: rows["y"] + 100.0
                                         ).to_csv(csv, index=False)
    view = predicted(client, bundle, csv)
    brief = view["brief"]
    assert view["experiment_verdict"]["level"] == "unknown"
    if change == "compared":
        assert view["check"]["current_name"] == GUESS_NAME
        assert view["check"]["baseline_name"] == GUESS_NAME
        assert (brief["check_level"], brief["level"]) == ("bad", "bad")
        assert GUESS_NAME in brief["reason"]
        return
    absent = view["check"]["absent"]
    assert (brief["check_level"], brief["level"]) == ("good", "unknown")
    assert brief["reason"] == (
        f"学習のときの判定がありません。{GUESS_NAME} とは、{absent['reason']}"
        "ので比べていません。この表だけでは判定しません。"
    )
    # (渡した表に値が無くても, テスト用の分割なら比べられる)
    assert brief["next"] == {
        "source": RESTORE_SOURCE, "table": SPLIT_AGAIN,
        "truth": absence(ABSENT_TRUTH)["next"],
        "time": absence(ABSENT_TIME)["next"],
    }[change]
    assert absent["next"] == (
        GIVE_COLUMN if change == "table" else brief["next"]
    )


def test_lead_keeps_current(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    何期先を当てる結果では, 同じ行の今のやり方の値が無くても決まりを残し,
    答え合わせで, 決める日までに分かる値から作った今のやり方と比べることを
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
    current = {"type": "lag", "periods": 1}
    bundle = split_amount(client, tmp_path, current, [
        {"op": "lead", "horizon": 3, "time": "day", "freq": "1D"},
        {"op": "drop_missing"},
    ])
    # (3 日おきの行なので, 前の日の値はどの行にも無い)
    csv = tmp_path / "rows.csv"
    days = pd.date_range("2027-01-01", periods=60, freq="3D")
    rows = amount_rows(60).assign(day=days.strftime("%Y-%m-%d"))
    rows.to_csv(csv, index=False)
    view = predicted(client, bundle, csv)
    check = view["check"]
    assert (check["rows"], check["current_name"]) == (59, GUESS_NAME)
    assert check["absent"] is None


@pytest.mark.parametrize(("current", "change", "reason"), [
    # (時刻の列を答えていない問題と, 推論パッケージの過去の値の手順)
    ({"type": "lag", "periods": 1}, {"time_column": None}, ABSENT_TIME),
    (CALLED, {"positive": None}, ABSENT_CLASSES),
    ({"type": "lag", "periods": 1}, {}, ABSENT_CLASSES),
    (None, {}, None),
], ids=["time", "positive", "lag", "unanswered"])
def test_unruled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    current: Optional[dict[str, Any]], change: dict[str, Any],
    reason: Optional[str]
) -> None:
    """
    今のやり方をデータで答えているのに比べる決まりにできなければ, 理由と次に
    することを残し, 答えていなければ残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論パッケージのクラスの名前を差し替えるもの
    current: Optional[dict[str, Any]]
        問題に書いた今のやり方
    change: dict[str, Any]
        段の変える答え
    reason: Optional[str]
        今のやり方と比べない理由

    Returns
    ----------
    None
    """
    amount = reason == ABSENT_TIME
    make = amount_problem if amount else class_problem
    make(tmp_path, current)
    problem = ml_quest.load_problem(
        problems_dir(tmp_path) / PROBLEM / "problem.yaml"
    )
    problem["ml"]["parts"][0].update(change)
    classes = ["no", "yes"]
    monkeypatch.setattr("ml_provide.class_words.class_names",
                        lambda _: classes)
    bundle: Any = SimpleNamespace(
        task="regression" if amount else "classification",
        form="value" if amount else "class", classes=classes,
        dataset=SimpleNamespace(recipe={"steps": []}),
    )
    assert linked_rule(problem, bundle, "y") is None
    found = unruled(problem, bundle, "y", False)
    assert found == (None if reason is None else absence(reason))
    if reason is not None:
        assert found is not None and found["next"].endswith("ください。")
        assert unruled(problem, bundle, "y", True) == absence(ABSENT_BROKEN)
    assert unruled(None, bundle, "y", False) is None


def test_saved_result_without_notes() -> None:
    """
    今のやり方と比べたかを残す前に保存した結果も, 比べた相手の名前から見分け,
    比べていなければ「当てになる」と言わないことを確かめる関数

    Returns
    ----------
    None
    """
    meta = amount_meta(5.0)
    for name in ("current_name", "absent", "same_rivals"):
        del meta["check"][name]
    meta["rivals"] = {"current": GUESS, "current_name": GUESS_NAME}
    lost = {"level": "unknown"}
    found = aligned_brief(brief_of(meta), lost, meta)
    assert found is not None and found["level"] == "good"

    # テスト用の分割は推論し直すだけで比べられ, 渡した表は値が要る
    meta["check"]["rival_names"] = ["中央値"]
    table = {key: value for key, value in meta.items() if key != "ids"}
    for saved, after in ((meta, SPLIT_AGAIN), (table, GIVE_COLUMN)):
        found = aligned_brief(brief_of(saved), lost, saved)
        assert found is not None
        assert (found["level"], found["next"]) == ("unknown", after)
        assert f"{ABSENT_ROWS}ので比べていません。" in found["reason"]
        found = aligned_brief(brief_of(saved), UNCLEAR, saved)
        assert found is not None
        assert (found["level"], found["next"]) == (
            "unclear", untested_next(UNCLEAR)
        )
    # 書き出し直したか分からない分割は, もう一度の推論を勧めない
    unsure = {**meta, "split_state": SPLIT_UNKNOWN}
    found = aligned_brief(brief_of(unsure), lost, unsure)
    assert found is not None
    assert (found["level"], found["next"]) == ("unknown", GIVE_COLUMN)
    # 今のやり方をデータで答えていなければ, 今までどおり
    meta["rivals"] = {"current": None, "current_name": GUESS_NAME}
    found = aligned_brief(brief_of(meta), lost, meta)
    assert found is not None and found["level"] == "good"


@pytest.mark.parametrize(("verdict", "rivals", "level"), [
    # 最後の段の学習でも比べていない
    ({"level": "unknown"}, {"current": CALLED}, "unknown"),
    (UNCLEAR, {"current": CALLED}, "unknown"),
    ({"level": "unknown"}, {"absent": absence(ABSENT_CLASSES)}, "unknown"),
    # 最後の段の学習で比べたか, 今のやり方をデータで答えていない
    ({"level": "good", "text": "上回りました。"}, {"current": CALLED}, "good"),
    ({"level": "unknown"}, {}, "good"),
    ({"level": "unknown"}, None, "good"),
], ids=["lost", "untested", "unruled", "learned", "unanswered", "no-rivals"])
def test_chain_needs_current(
    verdict: dict[str, Any], rivals: Optional[dict[str, Any]], level: str
) -> None:
    """
    段をつないだ結果の答え合わせは, 常に行動するかしない場合とだけ損を比べる
    ので, 最後の段の学習でも今のやり方と比べていなければ「当てになる」と
    言わないことを確かめる関数

    Parameters
    ----------
    verdict: dict[str, Any]
        最後の段の実験の判定
    rivals: Optional[dict[str, Any]]
        比べる相手
    level: str
        結論の色

    Returns
    ----------
    None
    """
    # (次の日の答えを全て当て, その日だけ行動する 60 日の予測の表)
    days = pd.date_range("2026-01-01", periods=61).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "day": days[:60], "target_time": days[1:], "status": "ok",
        "label": [str(place % 2) for place in range(60)],
        "prediction": [str((place + 1) % 2) for place in range(60)],
        "action": [str(place % 2 == 0) for place in range(60)],
    })
    decision = {"type": "triage", "positive": 1, "miss_cost": 5,
                "false_alarm_cost": 1}
    meta: dict[str, Any] = {
        "task": "classification", "summary": {"predicted": 60},
        "chain": {"parts": []}, "check_target": "label", "check_counted": True,
        "ahead": {"horizon": 1, "time": "day", "freq": "D", "target": "label",
                  "part": 2},
        "decision": {"decision": decision, "summary": {}}, "rivals": rivals,
    }
    counted = ahead_tally(frame, meta)
    assert counted is not None and counted[1] is not None
    meta["ahead_tally"], meta["check"] = counted
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == "good"
    found = aligned_brief(brief, verdict, meta)
    assert found is not None and found["level"] == level
    if level == "unknown":
        absent = (rivals or {}).get("absent") or absence(ABSENT_LOSS)
        assert f"{absent['reason']}ので比べていません。" in found["reason"]
        assert found["next"] == absent["next"]
        assert ("学習のときの判定がありません" in found["reason"]) == (
            verdict["level"] == "unknown"
        )


def test_split_is_not_called_given_table(tmp_path: Path) -> None:
    """
    テスト用の分割の結果では, 渡した表とは言わず, 学習に使った件を見分け
    られないとも言わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    meta = {**amount_meta(5.0), "learned_checked": False}
    assert measured_where(meta, "100") == (
        "学習に使っていないテスト用の 100 件で測った"
    )
    brief = brief_of(meta)
    assert brief is not None
    assert "見分けられません" not in "".join(brief["points"])
    table = brief_of({**meta, "ids": None})
    assert table is not None
    assert "見分けられません" in "".join(table["points"])
    # 理由, 次にすること, 数の文でも言わない (渡した表の結果では言う)
    said = {**brief, "reason": "渡した表では比べていません。",
            "next": "渡した表を見直してください。",
            "points": [REFERENCE_POINT],
            "measures": [{"text": "渡した表の 3 件", "role": "other"}]}
    del said["reference_points"]
    found = result_brief(tmp_path, meta, said)
    assert found is not None and "渡した表" not in str(found)
    assert found["points"][0].startswith("テスト用の分割の数は参考です。")
    assert found["measures"] == [
        {"text": "テスト用の分割の 3 件", "role": "other"}
    ]
    kept = result_brief(tmp_path, {**meta, "ids": None}, said)
    assert kept is not None and kept["points"] == [REFERENCE_POINT]


def test_different_rivals_are_told() -> None:
    """
    学習のときと相手がそろっていなければ「同じ相手」と言わず, 比べていない
    今のやり方と理由を箇条にすることを確かめる関数

    Returns
    ----------
    None
    """
    check = amount_meta(5.0)["check"]
    assert "同じ" not in "".join(rival_points(check))
    assert "同じ" in "".join(rival_points({**check, "same_rivals": True}))
    absent = {"name": GUESS_NAME, "reason": ABSENT_VALUES}
    assert (
        f"{GUESS_NAME} とは、渡した表から今のやり方の値を作れないので比べて"
        "いません。"
    ) in rival_points({**check, "absent": absent})
