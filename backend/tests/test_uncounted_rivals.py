"""
推論の段階で数え直せない比べる相手 (頭だけ学習したモデルなど) を含む判定の
表のテスト (数え直せない相手を黙って外して比べず, 学習のときの判定を結論にする)
"""
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_api import client, create, write_project  # noqa: F401
from test_result_verdicts import predict
from verdict_helpers import write_evaluation

from ml_provide.briefs import (
    REFERENCE_POINT,
    UNCOUNTED_REASON,
    UNRESTORED_REASON,
    aligned_brief,
    brief_of,
    rival_points,
    same_measure,
)
from ml_provide.rivals import uncounted_names

# 頭だけ学習したモデルの名前 (ML-Quest の学習のスクリプトが判定の表に書く名前)
HEAD = "学習済みの特徴の上に頭だけ学習したモデル (backbone: openai/whisper-tiny)"

# 数え直せないことを言う箇条
UNCOUNTED_POINT = (
    f"学習・評価の判定の相手のうち、「{HEAD}」は渡した表で数え直せないので"
    "比べていません。"
)


def table(correct: int, constant: int, head: int) -> list[dict[str, Any]]:
    """
    常に「no」を返すモデルと頭だけ学習したモデルを相手にした, 12 行の
    判定の表の行を返す関数 (ML-Quest の分類のテンプレートが書く形. 指標の無い行と,
    accuracy の列ごとの行)

    Parameters
    ----------
    correct: int
        モデルが当てた行の数
    constant: int
        常に「no」を返すモデルが当てた行の数
    head: int
        頭だけ学習したモデルが当てた行の数

    Returns
    ----------
    rows: list[dict[str, Any]]
        判定の表の行
    """
    rows: list[dict[str, Any]] = [
        {"rows": 12, "correct": correct, "trivial_correct": constant,
         "trivial_answer": "no"},
        {"rows": 12, "correct": correct, "trivial_correct": head,
         "trivial_answer": None, "trivial_name": HEAD},
    ]
    for name, hits in (("常に「no」を返すモデル", constant), (HEAD, head)):
        rows.append({
            "rows": 12, "correct": correct, "metric": "accuracy",
            "metric_name": "accuracy", "column": "label",
            "value": correct / 12, "trivial_value": hits / 12,
            "diff_mean": (correct - hits) / 12, "diff_sd": 0.5,
            "trivial_name": name,
        })
    # (評価のファイルの列は全ての行にそろえる. 学習のスクリプトが書く表も,
    # 他の行にだけある列を None で埋める)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    rows = [{key: row.get(key) for key in keys} for row in rows]

    return rows


def test_uncounted_names() -> None:
    """
    判定の表の相手のうち, 常に同じ答えを返すモデルと作り直せる今のやり方を
    除いた相手を, 数え直せない相手として集めることを確かめる関数

    Returns
    ----------
    None
    """
    rows = [
        *table(9, 9, 9),
        {"rows": 12, "correct": 9, "trivial_correct": 8,
         "trivial_answer": None, "trivial_name": "今のやり方 (前の日と同じ)"},
        {"rows": 12, "correct": 9, "trivial_rate": 0.7,
         "trivial_answer": None, "trivial_name": "今のやり方"},
    ]
    assert uncounted_names(rows, "label", True) == [HEAD]
    # 今のやり方を作り直せなければ, その相手も数え直せない
    assert uncounted_names(rows, "label", False) == [
        HEAD, "今のやり方 (前の日と同じ)"
    ]
    # 常に同じ答えを返す相手だけなら空
    assert uncounted_names(table(9, 9, 9)[:1], "label", True) == []



def test_uncounted_names_by_kind() -> None:
    """
    相手の行に種類 (trivial_kind) があれば, 名前でなく種類で数え直せる
    かを見分けることを確かめる関数

    Returns
    ----------
    None
    """
    rows = [
        {"rows": 12, "correct": 9, "trivial_correct": 8, "trivial_answer": None,
         "trivial_name": name, "trivial_kind": kind}
        for name, kind in (
            ("ある学習済みのモデル", "before"), ("別の名前の相手", "head"),
            ("常に「no」を返すモデル", "constant"), ("決まりの相手", "current"),
            # 種類が constant なら, 名前が決まりの形でなくても数え直せる
            ("学習用の最頻値の相手", "constant"),
        )
    ]
    assert uncounted_names(rows, "label", True) == [
        "ある学習済みのモデル", "別の名前の相手"
    ]
    assert uncounted_names(rows, "label", False) == [
        "ある学習済みのモデル", "別の名前の相手", "決まりの相手"
    ]


@pytest.mark.parametrize(
    ("correct", "constant", "head", "level"),
    [(5, 3, 11, "bad"), (12, 3, 3, "good"), (9, 9, 9, "unclear")],
)
def test_predict_with_head_rival(
    tmp_path: Path, client: TestClient,  # noqa: F811
    correct: int, constant: int, head: int, level: str,
) -> None:
    """
    頭だけ学習したモデルを含む判定の表で学習した実験の推論の結果が, 学習の
    ときの判定 (赤, 緑, 黄) を結論にし, 数え直せた相手との数を参考として
    出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    correct: int
        モデルが当てた行の数
    constant: int
        常に「no」を返すモデルが当てた行の数
    head: int
        頭だけ学習したモデルが当てた行の数
    level: str
        学習・評価の判定の色

    Returns
    ----------
    None
    """
    paths = write_project(tmp_path / "project")
    write_evaluation(paths["run"], "trivial_test", table(
        correct, constant, head
    ))
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    result = predict(client, bundle["id"], paths["fresh"])
    assert result["experiment_verdict"]["level"] == level
    check = result["check"]
    # 数え直せない相手を外したことは, 黙らずに確認に残す
    assert check["uncounted"] == [HEAD]
    assert check["rivals"] == 1
    found = result["brief"]
    assert found["level"] == level
    assert found["basis"] == "experiment"
    points = found["points"]
    assert UNCOUNTED_POINT in points
    assert REFERENCE_POINT in points
    # 渡した表の判定の言葉と, 相手の数の決め打ちは出さない
    joined = "".join(points[1:])
    for word in ("偶然の範囲", "よく当たります", "上回りません", "同じ 2 つ"):
        assert word not in joined


def uncounted_meta(own: tuple[float, float]) -> dict[str, Any]:
    """
    数え直せない相手を持つ, 正解の列と比べた分類の結果を返す関数

    Parameters
    ----------
    own: tuple[float, float]
        渡した表のモデルの accuracy と, 数え直せた相手の accuracy

    Returns
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    """
    value, baseline = own
    check = {
        "metric": "accuracy", "value": value, "baseline": baseline,
        "baseline_name": "常に「no」を返すモデル", "baseline_label": "no",
        "rows": 60, "rivals": 1, "rival_names": ["常に「no」を返すモデル"],
        "uncounted": [HEAD],
    }
    meta = {
        "task": "classification", "summary": {"predicted": 60},
        "has_target": True, "check": check,
    }

    return meta


@pytest.mark.parametrize("learned", ["good", "unclear", "unknown"])
def test_uncounted_check_lowers(learned: str) -> None:
    """
    数え直せない相手が残っていても, 渡した表で数え直せた相手に明らかに
    負ければ結論を下げ, 負けていなければ学習のときの判定のままにすることを
    確かめる関数 (1 つの相手に負けたことは, 他の相手によらないため)

    Parameters
    ----------
    learned: str
        学習のときの判定

    Returns
    ----------
    None
    """
    verdict = {
        "level": learned, "title": "学習のときの見出し",
        "text": "テスト用の数の文。", "split": "test", "rows": 45,
        "measure": "metric",
    }
    meta = uncounted_meta((0.1, 0.5))
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == "bad"
    found = aligned_brief(brief, verdict, meta)
    assert found is not None and found["level"] == "bad"
    assert found["reason"].startswith("当てにならない。")
    assert "常に「no」を返すモデルを上回りません。" in found["points"]
    assert UNCOUNTED_POINT in found["points"]
    assert REFERENCE_POINT not in found["points"]

    for own in ((0.9, 0.5), (0.5, 0.5)):
        meta = uncounted_meta(own)
        found = aligned_brief(brief_of(meta), verdict, meta)
        assert found is not None and found["level"] == learned


def test_uncounted_without_experiment() -> None:
    """
    数え直せない相手があり, 学習のときの判定も無ければ, 渡した表の判定に
    せず灰にすることを確かめる関数

    Returns
    ----------
    None
    """
    meta = uncounted_meta((0.9, 0.5))
    found = aligned_brief(brief_of(meta), {"level": "unknown"}, meta)
    assert found is not None
    assert (found["level"], found["verdict"]) == ("unknown", "unknown")
    assert found["reason"] == UNCOUNTED_REASON
    # 理由と同じ文を箇条に重ねず, 学習のときの評価で出したと言う参考の文も
    # 出さない (判定が無いことと食い違うため)
    assert UNCOUNTED_REASON not in found["points"]
    assert REFERENCE_POINT not in found["points"]
    assert UNCOUNTED_POINT in found["points"]
    assert "よく当たります" not in "".join(found["points"])


# 目的の値を対数にして学習したので外した相手と, 残った相手の名前
LOST = "常に平均値 (2.475) を返すモデル"
KEPT = "常に中央値 (11.7) を返すモデル"
LOST_POINT = (
    f"目的の値を対数などに変えて学習しているので、「{LOST}」は元の単位に戻せず、"
    "渡した表では比べていません。"
)


def unrestored_meta(value: float, **more: Any) -> dict[str, Any]:
    """
    元の単位に戻せずに外した相手を持つ, 正解の列と比べた回帰の結果を返す関数

    Parameters
    ----------
    value: float
        渡した表のモデルの MAE (残った相手は 10)
    **more: Any
        確認に足す項目

    Returns
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    """
    check = {
        "metric": "mae", "value": value, "baseline": 10.0,
        "baseline_name": KEPT, "baseline_label": None, "rows": 100,
        "diff_mean": value - 10.0, "diff_sd": 5.0, "rivals": 1,
        "rival_names": [KEPT], "unrestored": [LOST], **more,
    }
    meta = {
        "task": "regression", "summary": {"predicted": 100},
        "has_target": True, "check": check,
    }

    return meta


@pytest.mark.parametrize(
    ("value", "learned", "level"),
    [
        # 負けたら, 学習のときの判定があっても無くても下げる
        (20.0, "good", "bad"), (20.0, "unclear", "bad"), (20.0, "bad", "bad"),
        (20.0, "unknown", "bad"),
        # 勝つか, 差がはっきりしなければ, 学習のときの判定のまま
        (2.0, "good", "good"), (2.0, "unclear", "unclear"),
        (2.0, "bad", "bad"), (10.1, "good", "good"),
        # 外した相手の方が手強いことがあるので, 判定が無ければ言い切らない
        (2.0, "unknown", "unknown"), (10.1, "unknown", "unknown"),
    ],
)
def test_unrestored_check_lowers(
    value: float, learned: str, level: str
) -> None:
    """
    元の単位に戻せずに外した相手があっても, 残った相手に負けたら結論を下げる
    ことを確かめる関数 (数え直せない相手とは違い, 結論の決め方は変えない)

    Parameters
    ----------
    value: float
        渡した表のモデルの MAE (残った相手は 10)
    learned: str
        学習のときの判定
    level: str
        結論の色

    Returns
    ----------
    None
    """
    meta = unrestored_meta(value)
    verdict = {
        "level": learned, "title": "学習のときの見出し",
        "text": "テスト用の数の文。", "split": "test", "rows": 60,
        "measure": "metric",
    }
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None and found["level"] == level
    assert LOST_POINT in found["points"]
    assert (found["reason"] == UNRESTORED_REASON) == (level == "unknown")
    if level == "unknown":
        assert REFERENCE_POINT not in found["points"]


@pytest.mark.parametrize(("learned", "value", "level"), [
    ("good", 20.0, "bad"), ("unknown", 20.0, "bad"),
    ("good", 5.0, "good"), ("unknown", 5.0, "unknown"),
])
def test_uncounted_and_unrestored(
    learned: str, value: float, level: str
) -> None:
    """
    数え直せない相手と, 元の単位に戻せずに外した相手の両方があっても, 残った
    相手に負ければ結論を下げ, 負けていなければ, 学習のときの判定が無い結果を
    灰にすることを確かめる関数

    Parameters
    ----------
    learned: str
        学習のときの判定
    value: float
        渡した表のモデルの MAE
    level: str
        結論の色

    Returns
    ----------
    None
    """
    meta = unrestored_meta(value, uncounted=[HEAD])
    verdict = {
        "level": learned, "title": "学習のときの見出し",
        "text": "テスト用の数の文。", "split": "test", "rows": 60,
        "measure": "metric",
    }
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None and found["level"] == level
    assert (found["reason"] == UNCOUNTED_REASON) == (level == "unknown")
    assert {UNCOUNTED_POINT, LOST_POINT} <= set(found["points"])


def test_rival_points_with_unrestored() -> None:
    """
    元の単位に戻せずに外した相手があるとき, 外した理由と比べた相手を書き,
    学習・評価の判定と同じ相手とも, 数え直せないとも言わないことを確かめる
    関数

    Returns
    ----------
    None
    """
    check = unrestored_meta(20.0)["check"]
    assert rival_points(check) == [
        LOST_POINT, f"比べた相手は「{KEPT}」だけです。"
    ]
    more = {**check, "rivals": 2, "rival_names": [KEPT, "今のやり方"]}
    listed = (
        f"比べた相手 (「{KEPT}」、「今のやり方」) のうち、最も手強いのは"
        f"「{KEPT}」です。"
    )
    assert rival_points(more) == [LOST_POINT, listed]
    assert rival_points({**more, "uncounted": [HEAD]}) == [
        UNCOUNTED_POINT, LOST_POINT, listed
    ]


def test_same_measure_drops_counted_point() -> None:
    """
    渡した表の数が学習のときの評価と同じで数を外すときは, 数え直せた相手
    の箇条も外し, 数え直せない相手の箇条は残すことを確かめる関数
    (数を出していないのに, 数え直しの話だけが残らないように)

    Returns
    ----------
    None
    """
    meta = uncounted_meta((0.9, 0.5))
    good = {
        "level": "good", "title": "比べる相手を上回りました",
        "text": (
            "テスト用の 60 行で、accuracy は 90.0% (54/60) でした。"
            "同じ 60 行で、常に「no」を返すモデル (50.0%) を上回りました。"
        ),
        "split": "test", "rows": 60, "measure": "metric",
    }
    assert same_measure(good, meta)
    found = aligned_brief(brief_of(meta), good, meta)
    assert found is not None and found["level"] == "good"
    points = found["points"]
    assert UNCOUNTED_POINT in points
    assert not any(point.startswith("数え直せた相手") for point in points)
    assert REFERENCE_POINT not in points


def test_same_measure_reads_rival_sentence() -> None:
    """
    同じ数かを, モデルの数より後で最初に出る割合で見ることを確かめる関数
    (別の相手の数を, 数え直した相手の数と取り違えないため. 名前に「。」
    が入っても, 名前の書き方が違っても, 同じ数を見落とさないため)

    Returns
    ----------
    None
    """
    meta = uncounted_meta((0.9, 0.5))
    head = (
        "テスト用の 60 行で、accuracy は 90.0% (54/60) でした。"
        f"同じ 60 行で、{HEAD} (50.0%) を上回りました。"
    )
    verdict = {"text": head, "rows": 60}
    # 相手の文は頭だけ学習したモデルの数なので, 数がたまたま同じでも
    # 数え直した常に「no」を返すモデルの数とは見なさない
    assert not same_measure(verdict, meta)
    later = {
        "text": (
            "テスト用の 60 行で、accuracy は 90.0% (54/60) でした。"
            f"同じ 60 行で、{HEAD} (70.0%) を上回りました。"
            "常に「no」を返すモデルは 50.0% です。"
        ),
        "rows": 60,
    }
    assert not same_measure(later, meta)
    # 名前に「。」が入っても, 名前の書き方が違っても (「1」と「1.0」),
    # 同じ数と読む. bad と unclear の文の形も同じ
    for rival in (
        "同じ 60 行で、今のやり方 (担当者が判断。月末に見直し) (50.0%) を"
        "上回りました。",
        "同じ 60 行で、常に「1」を返すモデル (50.0%) を上回りました。",
        "同じ 60 行で、常に「no」を返すモデルでも 50.0% 当たります。",
        "常に「no」を返すモデルは 50.0% です。（別のデータの数です。）",
        "同じ 60 行で、今のやり方 (上位 50% を選ぶ) (50.0%) を上回りました。",
        "同じ 60 行で、割引 1.5% のときの今のやり方でも 50.0% 当たります。",
        "同じ 60 行で、常に「50%」を返すモデル (50.0%) を上回りました。",
    ):
        verdict = {
            "text": "テスト用の 60 行で、accuracy は 90.0% (54/60) でした。"
            + rival,
            "rows": 60,
        }
        assert same_measure(verdict, meta), rival
    # 名前の中の割合が相手の数と同じ形でも, 本当の相手の数で比べる
    mixed = {
        "text": "テスト用の 60 行で、accuracy は 90.0% (54/60) でした。"
        "同じ 60 行で、今のやり方 (上位 50.0%) (70.0%) を上回りました。",
        "rows": 60,
    }
    assert not same_measure(mixed, meta)


def test_rival_points_without_count() -> None:
    """
    数え直せない相手があるとき, 何と比べたかの箇条が相手の数を言わない
    ことを確かめる関数 (数を決め打ちすると事実と合わず, 10 以上で
    「10つ」と読めるため. ML-Quest の判定の文と同じ)

    Returns
    ----------
    None
    """
    names = [f"常に「{label}」を返すモデル" for label in "abcdefghijk"]
    check = {
        "baseline_name": names[0], "rivals": len(names), "rival_names": names,
        "uncounted": [HEAD],
    }
    points = rival_points(check)
    listed = "、".join(f"「{name}」" for name in names)
    assert points == [
        UNCOUNTED_POINT,
        f"数え直せた相手 ({listed}) のうち、最も手強い「{names[0]}」と"
        "比べました。",
    ]
    assert not any("つの相手" in point for point in points)
    # 1 つなら, その相手だけと言う
    single = {**check, "rivals": 1, "rival_names": names[:1]}
    assert rival_points(single)[1] == f"数え直せた相手は「{names[0]}」だけです。"


def test_column_mean_rival_is_counted() -> None:
    """
    正解の列が複数ある回帰の, 常に列ごとの平均値を返すモデルを, 数え直せ
    ない相手と取り違えないことを確かめる関数

    答えが「1.2, 3.4」の文字で名前から読めなくても, 数え直せないと確かに
    分かる行ではないので挙げない. 挙げると, 渡した表が赤でも結論を下げ
    なくなるため

    Returns
    ----------
    None
    """
    name = "常に列ごとの平均値 (1.2, 3.4) を返すモデル"
    rows: list[dict[str, Any]] = [
        {"rows": 20, "better_rows": 12, "worse_rows": 8,
         "trivial_answer": "1.2, 3.4", "trivial_name": name},
        {"rows": 20, "metric": "mae", "column": "y1", "value": 1.0,
         "trivial_value": 1.5, "diff_mean": -0.5, "diff_sd": 1.0,
         "trivial_name": name},
    ]
    assert uncounted_names(rows, "y1", True) == []
    assert uncounted_names(rows, "y1", False) == []
    # 種類が constant なら, 答えの形によらず数え直せる
    kinds = [{**row, "trivial_kind": "constant"} for row in rows]
    assert uncounted_names(kinds, "y1", False) == []
    # 名前で確かに分かる, 微調整の前のモデルは挙げる
    before = {**rows[0], "trivial_name": "微調整の前の学習済みのモデル (base)",
              "trivial_answer": None}
    assert uncounted_names([*rows, before], "y1", True) == [
        "微調整の前の学習済みのモデル (base)"
    ]
