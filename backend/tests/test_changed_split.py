"""
学習の後にデータセットを書き出し直していれば, テスト用の分割に学習に使った行が
混ざるかもしれないので, 結論を良い方へ変えず, 分割の推論も勧めないことのテスト
"""

import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data, load_recipe
from test_api import client  # noqa: F401
from test_current_method import (
    CALLED,
    CLASS_TABLE,
    UNTESTED,
    add_center,
    amount_meta,
    in_experiment,
    predicted,
)
from test_measurements import amount_rows, class_problem, class_rows
from test_split_advice import RELEARN
from test_trained_rows import given, learned_model
from verdict_helpers import write_evaluation

from ml_provide.briefs import (
    CHANGED_HEAD,
    CHANGED_REASON,
    DOUBT_STEPS,
    LEARN_NOW,
    SPLIT_AGAIN,
    UNCHANGED,
    UNCHECKED_HEAD,
    UNJUDGED,
    aligned_brief,
    brief_of,
    lowered_brief,
    trimmed_points,
)
from ml_provide.rivals import GIVE_COLUMN
from ml_provide.splits import (
    LEARNED_FILE,
    SPLIT_CHANGED,
    SPLIT_SAME,
    SPLIT_UNKNOWN,
    split_state,
)
from ml_provide.trained_rows import (
    DOUBT_NO_SPLIT,
    DOUBT_ROWS,
    DOUBT_SPLIT,
)

# 元の順と違う行を選ばせる並べ替えの乱数の種
ORDER = 3


def same_day_rows(count: int = 60) -> pd.DataFrame:
    """
    全て同じ日の, 量の評価の表を返す関数 (日付が違うと, 読むときにその順に並ぶ
    ので, 並べ替えて書き出し直しても分割が替わらない)

    Parameters
    ----------
    count: int = 60
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        amount_rows と同じ列の表
    """
    frame = amount_rows(count).assign(day="2026-01-01")

    return frame


def export_again(root: Path, frame: pd.DataFrame) -> None:
    """
    元のデータを書き換え, 学習のときと同じ手順で, 同じ場所にデータセットを
    書き出し直す関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    frame: pd.DataFrame
        新しい元のデータ

    Returns
    ----------
    None
    """
    place = root / "元"
    csv = place / "train.csv"
    frame.to_csv(csv, index=False)
    recipe = load_recipe(place / "dataset" / "recipe.yaml")
    export_dataset(load_data(csv), recipe, place / "dataset", overwrite=True)


def said_text(view: dict[str, Any]) -> str:
    """
    結果の要約の, 画面に出す文を全てつないで返す関数

    Parameters
    ----------
    view: dict[str, Any]
        結果

    Returns
    ----------
    text: str
        理由, 次にすること, 箇条, 数の文 (学習のときの評価の文は除く)
    """
    brief = view["brief"]
    said = [
        brief["reason"], brief["next"], *brief["points"],
        *(item["text"] for item in brief.get("measures") or [])
    ]
    text = "".join(part for part in said if "学習のときの評価 (" not in part)

    return text


@pytest.mark.parametrize(("change", "state"), [
    ("none", SPLIT_SAME), ("again", SPLIT_SAME), ("truth", SPLIT_SAME),
    ("order", SPLIT_CHANGED), ("add", SPLIT_CHANGED),
    ("value", SPLIT_CHANGED), ("few_values", SPLIT_CHANGED),
    ("few_values_kept", SPLIT_SAME),
    ("more_arrays", SPLIT_SAME), ("more_arrays_order", SPLIT_CHANGED),
    ("no_record", SPLIT_UNKNOWN), ("no_copy", SPLIT_UNKNOWN),
    ("broken", SPLIT_UNKNOWN),
])
def test_split_state(tmp_path: Path, change: str, state: str) -> None:
    """
    学習用と検証用の行が替わったかを見分け, 行の記録で確かめられなければ,
    そのままとは言わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: str
        学習の後に変えたこと
    state: str
        見分けた結果

    Returns
    ----------
    None
    """
    train = same_day_rows()
    if change.startswith("few_values"):
        # (同じ値の行が多く, 行を並べ替えても記録が同じになる)
        train = pd.DataFrame({"x": [0.0, 1.0] * 30, "y": range(60)})
    place = tmp_path / "元"
    place.mkdir()
    csv = place / "train.csv"
    train.to_csv(csv, index=False)
    export_dataset(load_data(csv), {
        "format_version": 1, "target": "y", "task": "regression",
        "steps": [], "split": {"method": "random", "valid": 0.2, "test": 0.4,
                               "seed": 0},
    }, place / "dataset")
    dataset, copied = place / "dataset", tmp_path / "copied"
    shutil.copytree(dataset, copied)
    if change == "again":
        export_again(tmp_path, train)
    elif change == "truth":
        export_again(tmp_path, train.assign(y=train["y"] + 1.0))
    elif change in ("order", "few_values", "more_arrays_order"):
        export_again(tmp_path, train.sample(frac=1, random_state=ORDER))
    elif change == "add":
        export_again(tmp_path, same_day_rows(62))
    elif change == "value":
        export_again(tmp_path, train.assign(guess=train["guess"] + 1.0))
    elif change == "no_record":
        (dataset / LEARNED_FILE).unlink()
    elif change == "no_copy":
        (copied / LEARNED_FILE).unlink()
    elif change == "broken":
        export_again(tmp_path, same_day_rows(62))
        (copied / LEARNED_FILE).write_bytes(b"broken")
    if change.startswith("more_arrays"):
        # 新しい版の ML-EDA が, 行を決めない配列を足して書き出し直した
        with np.load(dataset / LEARNED_FILE) as stored:
            arrays = {name: stored[name] for name in stored.files}
        np.savez(dataset / LEARNED_FILE, **arrays, more=np.arange(3))
        info = dataset / "dataset.yaml"
        info.write_text(re.sub(
            "created_at: .*", "created_at: '2030-01-01T00:00:00+09:00'",
            info.read_text(encoding="utf-8")
        ), encoding="utf-8")
    assert split_state(dataset, copied) == state


@pytest.mark.parametrize("judged", [True, False])
@pytest.mark.parametrize("change", ["order", "add", "value"])
def test_changed_split_never_improves(
    client: TestClient, tmp_path: Path,  # noqa: F811
    change: str, judged: bool
) -> None:
    """
    書き出し直した分割で今のやり方に勝っても結論を良い方へ変えず, 学習に
    使っていないとも言わず, 書き出し直されていることと次にすることを伝える
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    change: str
        書き出し直す前に変えたこと
    judged: bool
        学習のときの判定があるか

    Returns
    ----------
    None
    """
    train = same_day_rows()
    bundle = learned_model(client, tmp_path, train)
    if not judged:
        shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
        add_center(tmp_path / "元" / "run" / "inference", 0.0)
    before = predicted(client, bundle)
    assert before["brief"]["check_level"] == "good"
    assert before["brief"]["level"] == ("unclear" if judged else "good")
    assert "学習に使っていないテスト用の" in said_text(before)
    export_again(tmp_path, {
        "order": train.sample(frac=1, random_state=ORDER),
        "add": same_day_rows(66),
        "value": train.assign(guess=train["guess"] + 0.5),
    }[change])
    view = predicted(client, bundle)
    brief, said = view["brief"], said_text(view)
    assert brief["check_level"] == "good"
    assert brief["level"] == ("unclear" if judged else "unknown")
    assert "学習に使っていないテスト用の" not in said
    assert any(CHANGED_HEAD in point for point in brief["points"])
    assert "見分けられません" not in said and "渡した表" not in said
    if judged:
        assert brief["next"] == RELEARN
        assert brief["points"][-1].endswith(UNCHANGED)
    else:
        assert brief["reason"] == UNJUDGED + CHANGED_REASON
        assert brief["next"] == LEARN_NOW

    # 今のやり方の値が無い表を渡した結果でも, 書き出し直した分割は勧めない
    split = client.get(f"/api/bundles/{bundle}/test-split").json()
    assert (split["split"], split["state"]) == ("test", SPLIT_CHANGED)
    fresh = given(client, tmp_path, bundle,
                  same_day_rows(100).iloc[70:].drop(columns="guess"))["brief"]
    assert fresh["level"] == ("unclear" if judged else "unknown")
    assert fresh["next"] == (RELEARN if judged else GIVE_COLUMN)


def test_changed_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    分類の実験でも, 書き出し直した分割で勝った結果で結論を良い方へ変えず, 学習に
    使っていないと言わないことを確かめる関数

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
    bundle = in_experiment(client, tmp_path, class_rows(), {
        "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["called"]}],
    }, [[0.0], [1.0]], [0.0, -29.5], class_problem(tmp_path, CALLED),
        CLASS_TABLE)
    evaluations = tmp_path / "元" / "run" / "evaluations"
    write_evaluation(evaluations.parent, "current_untested", [UNTESTED])
    export_again(tmp_path, class_rows().sample(frac=1, random_state=ORDER))
    for level in ("unclear", "unknown"):
        view = predicted(client, bundle)
        assert view["experiment_verdict"]["level"] == level
        assert (view["brief"]["check_level"], view["brief"]["level"]) == (
            "good", level
        )
        assert any(CHANGED_HEAD in point for point in view["brief"]["points"])
        assert "学習に使っていないテスト用の" not in said_text(view)
        shutil.rmtree(evaluations, ignore_errors=True)


def test_changed_time_split(
    client: TestClient, tmp_path: Path, monkeypatch: Any  # noqa: F811
) -> None:
    """
    時刻の順に分けた実験でも, 新しい日の行を足して書き出し直した分割では,
    学習のときのままと言わず, 結論を良い方へ変えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        分け方を差し替える道具

    Returns
    ----------
    None
    """
    monkeypatch.setattr("test_current_method.SPLIT", {
        "method": "time", "column": "day", "valid": 0.2, "test": 0.4,
    })
    bundle = learned_model(client, tmp_path, amount_rows(60))
    # (同じ表を書き出し直しただけなら, 学習のときのまま)
    export_again(tmp_path, amount_rows(60))
    split = client.get(f"/api/bundles/{bundle}/test-split").json()
    assert split["state"] == SPLIT_SAME
    export_again(tmp_path, amount_rows(80))
    view = predicted(client, bundle)
    assert view["check"]["rows"] == 32
    assert (view["brief"]["check_level"], view["brief"]["level"]) == (
        "good", "unclear"
    )
    assert any(CHANGED_HEAD in point for point in view["brief"]["points"])
    assert "学習に使っていないテスト用の" not in said_text(view)


@pytest.mark.parametrize("judged", [True, False])
def test_split_without_record(
    client: TestClient, tmp_path: Path, judged: bool  # noqa: F811
) -> None:
    """
    学習に使った行の記録が無い前の推論パッケージでは, 分割を確かめられない
    ものとして扱い, 学習のときの判定を良い方へ変えず, 分割も勧めないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    judged: bool
        学習のときの判定があるか

    Returns
    ----------
    None
    """
    bundle = learned_model(client, tmp_path, same_day_rows())
    path = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    (path / "dataset" / LEARNED_FILE).unlink()
    if not judged:
        shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
        add_center(tmp_path / "元" / "run" / "inference", 0.0)
    view = predicted(client, bundle)
    brief, said = view["brief"], said_text(view)
    # (判定が無ければ, 渡した表と同じように, 見分けられないことを添える)
    assert brief["level"] == ("unclear" if judged else "good")
    assert UNCHECKED_HEAD in said and "書き出し直されて" not in said
    assert "学習に使っていないテスト用の" not in said
    fresh = given(client, tmp_path, bundle,
                  same_day_rows(100).iloc[70:].drop(columns="guess"))["brief"]
    assert fresh["next"] == (RELEARN if judged else GIVE_COLUMN)
    if judged:
        assert brief["next"] == RELEARN


def test_doubted_table_does_not_lead_to_changed_split(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    渡した表の行を見分けられないときも, 書き出し直した分割は勧めず, 学習し直す
    ことを伝えることを確かめる関数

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
    # (今のやり方の列を除くと, 同じ値の行が多い)
    train = amount_rows(60).assign(day="2026-01-01", member="m000")
    train["x"] = train["x"] % 10
    train["y"] = train["x"] + train["y"] % 0.5
    bundle = learned_model(client, tmp_path, train)
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    frame = train.assign(guess=train["guess"] + 100.0)
    same = given(client, tmp_path, bundle, frame)["brief"]
    assert same["next"] == DOUBT_STEPS[DOUBT_ROWS]
    export_again(tmp_path, pd.concat([train, train.head(3)]))
    changed = given(client, tmp_path, bundle, frame)["brief"]
    assert (changed["level"], changed["next"]) == (
        "unknown", DOUBT_STEPS[DOUBT_NO_SPLIT]
    )


def test_saved_split_is_checked_when_opened(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    前の版が保存した分割の結果は, 開くときに今のデータセットを確かめ, 書き出し
    直していれば分割の推論を勧めないことを確かめる関数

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
    train = same_day_rows()
    bundle = learned_model(client, tmp_path, train)
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    add_center(tmp_path / "元" / "run" / "inference", 0.0)
    saved = predicted(client, bundle)["id"]
    file = next((tmp_path / "home").rglob(f"{saved}/result.yaml"))
    meta = yaml.safe_load(file.read_text(encoding="utf-8"))
    for name in ("current_name", "absent", "same_rivals"):
        del meta["check"][name]
    meta["check"]["rival_names"] = ["中央値"]
    for name in ("split_state", "split_compares", "learned_doubt"):
        del meta[name]
    file.write_text(yaml.safe_dump(meta, allow_unicode=True),
                    encoding="utf-8")

    def opened() -> list[dict[str, Any]]:
        """
        結果の画面と一覧の要約を返す関数

        Returns
        ----------
        briefs: list[dict[str, Any]]
            要約の並び
        """
        listed = client.get("/api/results").json()
        found = [client.get(f"/api/results/{saved}").json(),
                 next(item for item in listed if item["id"] == saved)]

        return [view["brief"] for view in found]

    for brief in opened():
        assert (brief["level"], brief["next"]) == ("unknown", SPLIT_AGAIN)
    export_again(tmp_path, train.sample(frac=1, random_state=ORDER))
    for brief in opened():
        assert (brief["level"], brief["next"]) == ("unknown", GIVE_COLUMN)


def test_changed_split_keeps_good_and_bad() -> None:
    """
    書き出し直した分割でも, 学習のときに今のやり方とも比べて「当てになる」に
    なった実験はそのままにし, 判定の無い実験が負けていれば「当てになら
    ない」にすることを確かめる関数

    Returns
    ----------
    None
    """
    good = {"level": "good", "title": "比べる相手を上回りました",
            "text": "上回りました。", "split": "test", "rows": 40}
    for verdict, value, level in (
        (good, 5.0, "good"), (good, 15.0, "bad"),
        ({"level": "unknown"}, 5.0, "unknown"),
        ({"level": "unknown"}, 9.9, "unclear"),
        ({"level": "unknown"}, 15.0, "bad"),
    ):
        meta = {**amount_meta(value), "learned_checked": False,
                "split_state": SPLIT_CHANGED, "learned_doubt": DOUBT_SPLIT}
        found = aligned_brief(brief_of(meta), verdict, meta)
        assert found is not None and found["level"] == level
        assert any(CHANGED_HEAD in point for point in found["points"])
    # 他の箇条が上限を超えても, 書き出し直されていることは残す
    told = CHANGED_HEAD + "。"
    assert told in trimmed_points([*(str(place) for place in range(9)), told])
    lowered = lowered_brief(
        {"verdict": "reliable", "points": ["1", "2", "3", told]},
        {"level": "unclear", "title": "差がはっきりしません", "text": ""}
    )
    assert lowered is not None and lowered["points"][1:] == ["1", "2", told]


