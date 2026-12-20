from collections.abc import Iterator
from typing import Any

import ml_quest
import pandas as pd
import pytest
from test_briefs import (
    ANOMALY,
    PRICE,
    SEARCH,
    SORTING,
    UPLIFT,
    VISITORS,
    accuracy,
    error,
)

from ml_provide.briefs import brief_of
from ml_provide.metric_table import (
    AMOUNT_METRIC,
    CLASS_METRIC,
    beats,
    inflated_word,
    metric_better,
    metric_directions,
    metric_name,
    metric_notes,
    spaced_name,
    table_directions,
)
from ml_provide.rivals import amount_entries, class_entries


@pytest.fixture(autouse=True)
def fresh_directions() -> Iterator[None]:
    """
    向きの辞書のキャッシュを, テストの前後で消す関数 (表を差し替えるテスト
    の向きを, 他のテストに残さないため)

    Returns
    ----------
    None
    """
    table_directions.cache_clear()
    yield
    table_directions.cache_clear()


def flipped(metric: str) -> list[dict[str, Any]]:
    """
    指標の表のうち, 1 つの指標の向きを逆にした写しを返す関数

    Parameters
    ----------
    metric: str
        向きを逆にする指標

    Returns
    ----------
    rows: list[dict[str, Any]]
        表の行の写し
    """
    swap = {"higher": "lower", "lower": "higher"}
    rows = [
        {**item, "better": swap[item["better"]]}
        if item["value"] == metric else item
        for item in ml_quest.METRICS
    ]

    return rows


def test_metric_name() -> None:
    """
    指標の名前を表から引き, 別名と分割の前置きを読み替え, 表に無い名前は
    そのまま返すことを確かめる関数

    Returns
    ----------
    None
    """
    assert metric_name("mae") == ml_quest.METRIC_NAMES["mae"]
    assert metric_name("acc") == ml_quest.METRIC_NAMES["accuracy"]
    assert metric_name("valid/mae") == ml_quest.METRIC_NAMES["mae"]
    assert metric_name("recall_at_k") == "Recall@K"
    assert metric_name("f1") == "f1"


def test_spaced_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    英数字で始まる名前は前に, 終わる名前は後ろに空白を置き, 前に空白を
    置かない場所では前を空けないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        表の名前を差し替える

    Returns
    ----------
    None
    """
    assert spaced_name("mae") == " MAE "
    assert spaced_name("mae", lead=False) == "MAE "
    assert spaced_name("qini") == " Qini 係数"
    monkeypatch.setitem(ml_quest.METRIC_NAMES, "mae", "平均絶対誤差")
    assert spaced_name("mae") == "平均絶対誤差"


def test_metric_better() -> None:
    """
    指標の向きを表から引き, 1 つに決まらない指標は引かないことを
    確かめる関数

    Returns
    ----------
    None
    """
    assert metric_better("accuracy") == "higher"
    assert metric_better("acc") == "higher"
    assert metric_better("test/mae") == "lower"
    # loss は 3 つの行があるが, どれも小さいほど良い
    assert metric_better("loss") == "lower"
    assert metric_better("other") is None
    assert metric_better("f1") is None
    assert inflated_word(CLASS_METRIC) == "高く"
    assert inflated_word(AMOUNT_METRIC) == "小さく"


def test_beats() -> None:
    """
    上回るかを表の向きで決め, 同じ値は上回らず, 向きの無い指標は
    エラーにすることを確かめる関数

    Returns
    ----------
    None
    """
    assert beats("accuracy", 0.9, 0.8)
    assert not beats("accuracy", 0.8, 0.8)
    assert beats("mae", 1.0, 2.0)
    assert not beats("mae", 2.0, 1.0)
    with pytest.raises(ValueError):
        beats("f1", 0.9, 0.8)


def test_brief_names_from_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    結論の文の指標の名前が, 表の名前に付いて変わることを確かめる関数
    (表の名前を変えれば結論にも届く)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        表の名前を差し替える

    Returns
    ----------
    None
    """
    monkeypatch.setitem(ml_quest.METRIC_NAMES, "accuracy", "正解率")
    monkeypatch.setitem(ml_quest.METRIC_NAMES, "mae", "平均絶対誤差")

    brief = brief_of({**SORTING, "check": accuracy(0.8, 0.35)})
    assert brief is not None
    assert "正解の列と比べた正解率は 80 % (32 / 40) です。" in brief["reason"]
    assert brief["next"] == (
        "新しい表でも同じ正解率になるか確認してから使ってください。"
    )
    assert brief["points"][0] == (
        "渡した表の 40 件で測った正解率は 80% (32 件が正解) です。"
    )
    assert "accuracy" not in "".join(brief["points"])

    brief = brief_of({**VISITORS, "check": error(24.54, 165.18)})
    assert brief is not None
    assert "正解の列と比べた平均絶対誤差は 24.54" in brief["reason"]
    assert "常に正解の平均を答えると、平均絶対誤差は 165.18 " in (
        "".join(brief["points"])
    )
    assert "MAE" not in brief["reason"] + "".join(brief["points"])

    brief = brief_of(PRICE)
    assert brief is not None
    assert "渡した表の売れた数との平均絶対誤差は 2.25 です。" in (
        brief["points"]
    )


def test_rival_names_from_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    正解と比べた行の指標の名前が, 表の名前になることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        表の名前を差し替える

    Returns
    ----------
    None
    """
    monkeypatch.setitem(ml_quest.METRIC_NAMES, "mae", "平均絶対誤差")
    monkeypatch.setitem(ml_quest.METRIC_NAMES, "accuracy", "正解率")
    rivals = {"answers": [{"name": "常に平均値 (2) を返すモデル",
                           "answer": 2.0}]}
    truth = pd.Series([1.0, 2.0, 3.0])
    rows = amount_entries(truth, truth + 0.5, "y", rivals, None)
    assert [(row.metric, row.metric_name) for row in rows] == [
        ("mae", "平均絶対誤差")
    ]
    labels = pd.Series(["a", "b", "a"])
    rows = class_entries(
        labels, labels, "y", {"answers": [{"name": "常に「a」", "answer": "a"}]}
    )
    assert [(row.metric, row.metric_name) for row in rows] == [
        ("accuracy", "正解率")
    ]


@pytest.mark.parametrize(
    ("meta", "metric"),
    [(ANOMALY, "precision_at_k"), (SEARCH, "recall_at_k"),
     (UPLIFT, "qini")],
)
def test_brief_direction_from_table(
    monkeypatch: pytest.MonkeyPatch, meta: dict[str, Any], metric: str
) -> None:
    """
    異常, 検索, 効果の結論で, 当てになるかを表の向きで決めることを
    確かめる関数 (表の向きを逆にすると判定も逆になる)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        表の向きを差し替える
    meta: dict[str, Any]
        当てになる結果
    metric: str
        判定に使う指標

    Returns
    ----------
    None
    """
    brief = brief_of(meta)
    assert brief is not None and brief["verdict"] == "reliable"

    monkeypatch.setattr(ml_quest, "METRICS", flipped(metric))
    table_directions.cache_clear()
    brief = brief_of(meta)
    assert brief is not None and brief["verdict"] == "unreliable"


def test_notes_come_from_the_table() -> None:
    """
    画面に出す意味の文が, ML-Quest の metric_note のどの役割にも当てはまる
    文のままであることを確かめる関数 (画面の 5 つの結果の指標と, 別名と,
    表に行の無い指標)

    Returns
    ----------
    None
    """
    notes = metric_notes()

    for key in [
        "precision_at_k", "average_precision", "recall_at_k", "ndcg",
        "ndcg_at_k", "ari", "ari_min", "silhouette", "qini", "acc",
        "loss",
    ]:
        assert notes[key] == ml_quest.metric_note(key)
    # ari と ari_min は同じ文 (平均か最も低い値かは名前が言う)
    assert notes["ari"] == notes["ari_min"]
    assert ml_quest.METRIC_NAMES["ari"] != ml_quest.METRIC_NAMES["ari_min"]
    # 文の無い other は入れない
    assert "other" not in notes
    assert all(isinstance(note, str) and note for note in notes.values())


def test_directions_for_the_screen() -> None:
    """
    画面に渡す向きが表の better のままで, 別名を含み, 向きの無い指標を
    入れないことを確かめる関数

    Returns
    ----------
    None
    """
    directions = metric_directions()

    assert directions["average_precision"] == "higher"
    assert directions["silhouette"] == "higher"
    assert directions["mae"] == "lower"
    # 別名は読み替えた先の向き
    assert directions["acc"] == directions["accuracy"]
    # 表に行の無い指標と, 向きの無い other は入れない
    assert "ari" not in directions
    assert "other" not in directions
