import shutil
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest.verdict import (
    LEVEL_BADGES,
    PLAIN_ADVICE,
    PLAIN_REASON,
    PLAIN_TITLE,
    PLAIN_UNCLEAR,
    UNREADABLE,
    UNTESTED_UNCLEAR,
)
from test_api import client, create, write_project  # noqa: F401
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide import api, result_verdicts
from ml_provide.briefs import (
    REFERENCE_POINT,
    RETRAIN_NEXT,
    TARGET_NEXT,
    UNCLEAR_NEXT,
    aligned_brief,
    with_level,
)
from ml_provide.result_verdicts import (
    INFO_LIMIT,
    NOT_TRACED,
    SOURCE_LIMIT,
    experiment_of,
    read_decision,
    read_job,
    with_bundle_decision,
)
from ml_provide.store import Store
from ml_provide.verdict_names import REASON_HEADINGS, REASON_HEADS

# 黄の評価 (12 行で 9 行が当たり, いつも一番多い答えも 9 行)
UNCLEAR_ROW = {"rows": 12, "correct": 9, "trivial_correct": 9,
               "trivial_answer": "no"}

# 赤の判定の数を入れた 1 文 (BAD_ROW)
BAD_TEXT = (
    "テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、"
    "常に「no」を返すモデルでも 75.0% 当たります。"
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
    # 理由の文は, 色の決まった緑と赤だけが判定の言葉から始まる (黄か灰かが
    # 決まらない unknown は頭を持たない)
    head = {"reliable": "当てになる。", "unreliable": "当てにならない。"}
    found = {"decided": "40 行のうち 34 行を「四角」と判断しました。",
             "verdict": verdict, "reason": f"{head.get(verdict, '')}元の理由",
             "next": "元の次にすること"}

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
               "text": None if name == "unknown" else "数の文。"}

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
        "decided": "40 行のうち 34 行を「四角」と判断しました。",
        "verdict": "unreliable",
        "reason": (
            "当てにならない。学習の評価で比べる相手を明らかに"
            "下回りました。数の文。"
        ),
        "next": RETRAIN_NEXT,
        "points": ["学習の評価の判定は「比べる相手を明らかに下回りました」です。"],
        "level": "bad",
    }

    # 元の箇条は学習の評価の判定の後に 2 つまで続ける
    found = aligned_brief(
        {**brief(before), "points": ["一。", "二。", "三。"]}, level("bad")
    )
    assert found is not None
    assert found["points"] == [
        "学習の評価の判定は「比べる相手を明らかに下回りました」です。", "一。", "二。"
    ]


def test_aligned_measures() -> None:
    """
    学習のときの評価の数を, どのデータで測ったかを添えて並べ, 確かさを
    下げたときは判定に使った数にすることを確認する関数

    Returns
    ----------
    None
    """
    table = {"text": "渡した表の 40 件で測った accuracy は 80% (32 件が正解) です。",
             "role": "basis"}
    before = {**brief("reliable"), "measures": [table]}
    test = {**level("good"), "split": "test", "text": "テスト用の数の文。"}
    trained = (
        "学習のときの評価 (学習に使っていない行): テスト用の数の文。"
    )
    aligned = aligned_brief(before, test)
    assert aligned is not None
    assert aligned["verdict"] == "reliable"
    assert aligned["measures"] == [table, {"text": trained, "role": "other"}]
    # 検証用は, 学習を止める時点を選ぶのに使った行と言う
    valid = {**test, "split": "valid"}
    found = aligned_brief(before, valid)
    assert found is not None
    assert found["measures"][1]["text"].startswith(
        "学習のときの評価 (学習を止める時点を選ぶのに使った行): "
    )
    # 黄にそろえて確かさを下げたら, 学習のときの評価の数が判定に使った数
    lowered = aligned_brief(before, {**test, "level": "unclear"})
    assert lowered is not None
    assert lowered["verdict"] == "unknown"
    assert lowered["measures"] == [
        {"text": trained, "role": "basis"}, {**table, "role": "other"}
    ]
    # 理由の箇条も判定に使った数を先頭にする (スマホは箇条をそのまま出す).
    # 続きは渡した表の数と同じ件の相手の数で, 「よく当たる」は外す
    rival = "同じ 40 件で、常に「四角」と答えるだけでも 35% になります。"
    listed = {**before, "points": [
        table["text"], rival, "常に同じ答えを選ぶより、よく当たります。"
    ]}
    lowered = aligned_brief(listed, {**test, "level": "unclear"})
    assert lowered is not None
    assert lowered["points"] == [trained, table["text"], rival]
    # 学習に使った件を見分けられない注意は, 下げても残す
    unchecked = (
        "この推論パッケージは、学習に使った件を見分けられません。学習に使った"
        "件が混ざっていると、accuracy は高く出ます。"
    )
    warned = {**listed, "points": [*listed["points"], unchecked]}
    lowered = aligned_brief(warned, {**test, "level": "bad"})
    assert lowered is not None
    assert lowered["points"] == [trained, table["text"], rival, unchecked]
    # 判定できない結果は, 判定に使った数が無く, 学習のときの評価だけ
    plain = aligned_brief(brief("unknown"), test)
    assert plain is not None
    assert plain["measures"] == [{"text": trained, "role": "other"}]


@pytest.mark.parametrize(("before", "after", "following"), [
    ("", "", ""),
    # 今のやり方の問いに答える勧めは, 黄の理由ではないので並べない
    ("その相手とも比べるには、「今のやり方をデータでどう書きますか」に答えて学習し"
     "直してください。", "", ""),
    # 今のやり方とも比べていなければ, 同じことをする文を 2 つ並べない
    (PLAIN_ADVICE + UNTESTED_UNCLEAR, "", ""),
    # 評価も欠けていれば, 確かめることも並べる
    ("", "学習し直す前に、エラーの内容を確かめてください。",
     "学習し直す前に、エラーの内容を確かめてください。"),
], ids=["plain", "question", "current", "missing"])
def test_aligned_without_plain_rival(
    before: str, after: str, following: str
) -> None:
    """
    予測を使わずに決める場合と比べていないので黄になった実験の結果は, データを
    増やすことではなく, 何と比べるために学習し直すのかを次にすることに出す
    ことを確かめる関数

    Parameters
    ----------
    before: str
        判定の文の, 予測を使わずに決める場合の前の文
    after: str
        その後の文
    following: str
        次にすることの, 学習し直すことの後の文

    Returns
    ----------
    None
    """
    # (正解の列と比べた, 渡した表の要約)
    given = {**brief("reliable"), "check_level": "good"}
    text = f"数の文。{before}{PLAIN_REASON}{PLAIN_ADVICE}{PLAIN_UNCLEAR}{after}"
    verdict = {**level("unclear"), "title": PLAIN_TITLE, "text": text}
    found = aligned_brief(given, verdict)
    assert found is not None
    assert (found["level"], found["next"]) == ("unclear", (
        "予測を使わずに決める場合と比べるには、学習のプロジェクトを書き出し"
        "直してから、学習し直してください。" + following
    ))
    # 差がはっきりしない黄は, 今までどおり
    found = aligned_brief(given, level("unclear"))
    assert found is not None
    assert found["next"] == UNCLEAR_NEXT


def test_aligned_same_measure() -> None:
    """
    渡した表の数が学習のときの評価と同じ数なら, 理由の箇条に同じ説明を
    2 回出さないことを確認する関数

    Returns
    ----------
    None
    """
    text = (
        "テスト用の 12 行で、accuracy は 91.7% (11/12) でした。同じ 12 行で、"
        "常に「no」を返すモデルは 75.0% です。"
    )
    unclear = {**level("unclear"), "split": "test", "rows": 12, "text": text}
    before = {**brief("reliable"), "points": [
        "渡した表の、学習に使っていない 12 件で測った accuracy は 91.7% "
        "(11 件が正解) です。",
        "同じ 12 件で、常に「no」を返すモデルの accuracy は 75% です。",
        "常に「no」を返すモデルより、よく当たります。",
    ]}
    check = {"metric": "accuracy", "value": 11 / 12, "baseline": 0.75,
             "rows": 12}
    found = aligned_brief(before, unclear, {"check": check})
    assert found is not None
    assert found["points"] == [
        f"学習のときの評価 (学習に使っていない行): {text}"
    ]
    # 数が違えば, 渡した表の数も並べる
    other = aligned_brief(
        before, unclear, {"check": {**check, "value": 10 / 12}}
    )
    assert other is not None
    assert other["points"][1:] == before["points"][:2]
    # 件数が違っても並べる
    rows = aligned_brief(before, {**unclear, "rows": 24}, {"check": check})
    assert rows is not None
    assert len(rows["points"]) == 3


def mae_column(name: str, level: str, value: float, skill: float,
           small: bool = False) -> dict[str, Any]:
    """
    列ごとの判定を返す関数

    Parameters
    ----------
    name: str
        列
    level: str
        判定
    value: float
        モデルの値
    skill: float
        差の割合
    small: bool = False
        差が小さいか

    Returns
    ----------
    found: dict[str, Any]
        列ごとの判定
    """
    found = {"column": name, "metric": "mae", "metric_name": "MAE",
             "value": value, "trivial_name": "いつも平均を返す場合",
             "trivial_value": 5.352, "skill": skill, "level": level,
             "small": small, "p_value": 0.01, "rows": 547}

    return found


def test_aligned_columns() -> None:
    """
    予測する列が 2 つ以上の判定では, 学習のときの評価の文の後ろに列ごとの
    結果を 1 列 1 つずつ並べ, 確かさを下げても順を保つことを確認する関数

    Returns
    ----------
    None
    """
    columns = [
        mae_column("temp_mean", "unclear", 2.514, -0.029),
        mae_column("humidity", "good", 9.474, 0.222),
        mae_column("pressure", "good", 4.865, 0.091, small=True),
        mae_column("wind", "good", 1.5, 0.35, small=True),
    ]
    test = {**level("unclear"), "split": "test",
            "text": "列ごとの結果は次のとおりです。", "columns": columns}
    aligned = aligned_brief(brief("reliable"), test)
    assert aligned is not None
    texts = [item["text"] for item in aligned["measures"]]
    assert texts == [
        "学習のときの評価 (学習に使っていない行): 列ごとの結果は次のとおりです。",
        "temp_mean の MAE は 2.514 です。比べる相手の「いつも平均を返す場合」の MAE は "
        "5.352 です。判定: 差がはっきりしない。",
        "humidity の MAE は 9.474 です。比べる相手の「いつも平均を返す場合」の MAE は "
        "5.352 です。判定: 上回る。",
        "pressure の MAE は 4.865 です。比べる相手の「いつも平均を返す場合」の MAE は "
        "5.352 です。判定: 差が小さい (9%)。",
        # 今のやり方との差の割合で小さいとした列は, 割合を出さない
        "wind の MAE は 1.5 です。比べる相手の「いつも平均を返す場合」の MAE は 5.352 です。"
        "判定: 差が小さい。",
    ]
    # 確かさを下げたときは, 学習のときの評価の文が判定に使った数で, 列の
    # 結果はその後ろに続く
    assert [item["role"] for item in aligned["measures"]] == [
        "basis", "other", "other", "other", "other",
    ]

    # 列が 1 つなら, 文に値が入っているので並べない. accuracy は % で出す
    one = {**test, "columns": columns[:1]}
    found = aligned_brief(brief("reliable"), one)
    assert found is not None and len(found["measures"]) == 1
    rate = {**mae_column("rain", "good", 0.87, 0.47), "metric": "accuracy",
            "metric_name": "accuracy", "trivial_value": 0.755}
    two = aligned_brief(brief("reliable"), {
        **test, "level": "good", "columns": [rate, rate],
    })
    assert two is not None
    assert two["measures"][1]["text"] == (
        "rain の accuracy は 87.0% です。比べる相手の「いつも平均を返す場合」の accuracy "
        "は 75.5% です。判定: 上回る。"
    )


def test_aligned_unclear() -> None:
    """
    黄の実験の「当てになる」は「差がはっきりしない」にそろえ, 他は変えない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    aligned = aligned_brief(brief("reliable"), level("unclear"))
    assert aligned is not None
    assert aligned["verdict"] == "unknown"
    assert aligned["reason"] == (
        "差がはっきりしない。学習の評価で比べる相手と差があるとは言えません。"
        "数の文。"
    )
    assert aligned["next"] == TARGET_NEXT
    for before in ("unreliable", "unknown"):
        assert aligned_brief(brief(before), level("unclear")) == (
            with_level(brief(before))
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
        with_level(brief("unreliable"))
    )
    for before in ("reliable", "unreliable", "unknown"):
        for name in ("good", "unknown"):
            assert aligned_brief(brief(before), level(name)) == (
                with_level(brief(before))
            )
    assert aligned_brief(None, level("bad")) is None


def test_experiment_of(tmp_path: Path) -> None:
    """
    推論パッケージの場所から元の実験をたどる規則を確かめる関数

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
    推論パッケージで推論した結果を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle_id: str
        推論パッケージの id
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


@pytest.mark.usefixtures("legacy_rivals")
def test_result_verdict_made(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習の結果から作った推論パッケージの結果が, 重みの実験の判定と, それにそろえた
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
    # (学習に使っていない行の表で, 答え合わせの要約を出す)
    plain = predict(client, bundle["id"], paths["fresh"])
    assert plain["experiment_verdict"]["level"] == "unknown"
    # (16 / 33 と 17 / 33 は偶然の範囲の差なので, 渡した表の判定は黄)
    assert plain["brief"]["reason"].startswith(
        "差がはっきりしない。正解の列と比べた accuracy"
    )
    assert plain["brief"]["level"] == "unclear"

    # 赤の評価を書くと, 推論の応答, 結果のまとめ, 一覧が赤と「当てに
    # なりません」の要約を持つ (前に作った結果も)
    write_evaluation(paths["run"], "trivial_test", [BAD_ROW])
    result = predict(client, bundle["id"], paths["fresh"])
    verdict = result["experiment_verdict"]
    assert verdict["level"] == "bad"
    assert verdict["text"] == BAD_TEXT
    # (結論の判定は元の実験の判定の色で, 理由は学習の評価の文)
    assert result["brief"]["verdict"] == "unreliable"
    assert result["brief"]["level"] == "bad"
    assert result["brief"]["reason"] == (
        f"当てにならない。学習の評価で{verdict['title']}。{BAD_TEXT}"
    )
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"] == verdict
    assert one["brief"] == result["brief"]
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["experiment_verdict"] for item in listed] == [verdict] * 2
    assert {item["brief"]["verdict"] for item in listed} == {"unreliable"}

    # 黄の評価は「差がはっきりしない」にし, 学習のときの評価の数を判定に使った
    # 数として先に並べる (渡した表の数は根拠として後ろに)
    write_evaluation(paths["run"], "trivial_test", [UNCLEAR_ROW])
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"]["level"] == "unclear"
    learned = (
        "学習のときの評価 (学習に使っていない行): "
        + one["experiment_verdict"]["text"]
    )
    assert one["brief"]["verdict"] == "unknown"
    assert one["brief"]["level"] == "unclear"
    assert one["brief"]["points"][0] == learned
    # (渡した表の数は参考として残し, 渡した表の判定の文の代わりに参考で
    # あることを添える)
    assert one["brief"]["points"][1:] == [
        *plain["brief"]["points"][:2], REFERENCE_POINT
    ]
    assert one["brief"]["measures"] == [
        {"text": learned, "role": "basis"},
        *({**item, "role": "other"} for item in plain["brief"]["measures"]),
    ]


def test_result_verdict_column_labels(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    前に作った結果を開いても, 元の実験の判定の列ごとの結果が, 画面に出す
    列の語 (ML-Quest の column_label) を持つことを確かめる関数

    判定は結果に保存せず, 開くたびに元の実験から読み直すので, 列の語が
    無かった頃に作った結果でも語が付く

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
    # 評価を書く前に作った結果 (列ごとの判定も列の語も無い)
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    old = predict(client, bundle["id"], paths["fresh"])
    assert old["experiment_verdict"].get("columns", []) == []

    # 2 つの列の MAE を, いつも平均を返す場合と比べた評価を後から書く
    rows = [
        {"metric": "mae", "metric_name": "MAE", "column": column,
         "value": value, "trivial_value": rival,
         "diff_mean": value - rival, "diff_sd": 2.0, "rows": 547,
         "trivial_name": "いつも平均を返す場合"}
        for column, value, rival in (
            ("humidity", 9.474, 12.28), ("pressure", 4.865, 5.352)
        )
    ]
    write_evaluation(paths["run"], "trivial_test", rows)
    one = client.get(f"/api/results/{old['id']}").json()
    columns = one["experiment_verdict"]["columns"]
    assert [column["label"] for column in columns] == [
        "上回る", "差が小さい (9%)"
    ]
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [
        column["label"] for column in listed[0]["experiment_verdict"]["columns"]
    ] == ["上回る", "差が小さい (9%)"]


def test_result_verdict_registered(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    実験の中の推論パッケージを場所で登録した結果が実験の判定を持ち, パッケージを消しても
    推論したときの推論パッケージの場所でたどることを確かめる関数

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
    # 保存場所で作った推論パッケージ (実験の外) の結果は, たどれない灰
    paths = write_project(tmp_path / "project")
    made = create(client, paths)
    loose = predict(client, made["id"], paths["csv"])
    assert loose["experiment_verdict"]["reason"] == NOT_TRACED

    # 赤の実験の中にコピーした推論パッケージを場所で登録する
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

    # 推論パッケージを消しても, 結果は推論したときのパッケージの場所で赤のまま
    assert client.delete(f"/api/bundles/{entry['id']}").status_code == 204
    one = client.get(f"/api/results/{result['id']}").json()
    assert one["experiment_verdict"]["level"] == "bad"
    assert one["brief"]["verdict"] == "unreliable"


def test_result_verdict_error(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    判定を読む途中の思わないエラーは, 結果の応答を止めずに灰にすることを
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
    場所で登録する推論パッケージと, 学習の結果から作るときの実験か重みの場所から,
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

    # 判定を読む途中の思わないエラーは, 応答を止めずに灰
    def broken(*_: Any) -> None:
        raise RuntimeError("壊れた")

    monkeypatch.setattr(result_verdicts, "read_verdict", broken)
    found = verdict_of(run)
    assert found["experiment"] == str(run.resolve())
    assert found["verdict"]["reason"] == UNREADABLE


def test_read_job(tmp_path: Path) -> None:
    """
    実験の source.yaml からジョブの識別子を読む規則を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "source.yaml"
    # ファイルが無ければ None
    assert read_job(tmp_path) is None

    # 識別子の形に合う値だけを返す
    source.write_text("format_version: 1\njob: abc123def456\n", "utf-8")
    assert read_job(tmp_path) == "abc123def456"
    # 数字だけの 12 桁は, 引用符付きの文字なら読む
    source.write_text("job: '123456789012'\n", "utf-8")
    assert read_job(tmp_path) == "123456789012"
    for text in (
        "format_version: 1\n", "job: null\n", "job: 123\n",
        "job: ../etc\n", "job: a b\n", "job: ABC123DEF456\n",
        "job: abc123def4567\n", "job: abc123def45\n", "job: my-job_1\n",
        "job: ghp_" + "a1" * 18 + "\n",
        "- job\n", "job: [\n", "",
    ):
        source.write_text(text, "utf-8")
        assert read_job(tmp_path) is None, text

    # 大きすぎるファイルと, UTF-8 として読めないファイルは読まない
    source.write_text(
        "job: abc\n" + "#" * SOURCE_LIMIT + "\n", "utf-8"
    )
    assert read_job(tmp_path) is None
    source.write_bytes(b"job: \xff\xfe\n")
    assert read_job(tmp_path) is None


def test_result_job(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    実験から作った推論パッケージで推論した結果が, 推論の応答, 結果の詳細,
    一覧のそれぞれで, 実験の source.yaml にあるジョブの識別子を持つことを
    確認する関数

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
    # 保存場所で作った推論パッケージ (実験の外) の結果は, たどれないので None
    paths = write_project(tmp_path / "project")
    loose_bundle = create(client, paths)
    loose = predict(client, loose_bundle["id"], paths["csv"])
    assert loose["job"] is None

    # source.yaml の無い実験は None
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    plain = predict(client, bundle["id"], paths["csv"])
    assert plain["job"] is None

    # job を持つ source.yaml を書くと, 前に作った結果も識別子を持つ
    (paths["run"] / "source.yaml").write_text(
        "format_version: 1\njob: abc123def456\n", encoding="utf-8"
    )
    result = predict(client, bundle["id"], paths["csv"])
    assert result["job"] == "abc123def456"
    one = client.get(f"/api/results/{plain['id']}").json()
    assert one["job"] == "abc123def456"
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["job"] for item in listed] == ["abc123def456"] * 2

    # job の無い source.yaml と, 形の合わない値は None
    for text in ("format_version: 1\n", "job: ../x\n"):
        (paths["run"] / "source.yaml").write_text(text, encoding="utf-8")
        one = client.get(f"/api/results/{result['id']}").json()
        assert one["job"] is None
        listed = client.get(f"/api/results?bundle={bundle['id']}").json()
        assert [item["job"] for item in listed] == [None, None]


def test_result_job_error(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    識別子を読む途中の想定外の例外は, 結果の応答を止めずに None にする
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        識別子を読む関数の差し替え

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

    monkeypatch.setattr(result_verdicts, "read_job", broken)
    response = client.get(f"/api/results/{result['id']}")
    assert response.status_code == 200
    assert response.json()["job"] is None
    response = client.get("/api/results")
    assert response.status_code == 200
    assert response.json()[0]["job"] is None


def test_result_origin_once(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果の一覧が, 同じ実験の判定と識別子を 1 度ずつだけ読むことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        判定と識別子を読む関数の差し替え

    Returns
    ----------
    None
    """
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    (paths["run"] / "source.yaml").write_text(
        "format_version: 1\njob: abc123def456\n", encoding="utf-8"
    )
    bundle = create(client, paths)
    for _ in range(3):
        predict(client, bundle["id"], paths["csv"])

    # 一覧の 3 件は同じ実験なので, 読むのは 1 度ずつ
    calls = {"verdict": 0, "job": 0}
    read_verdict = result_verdicts.read_verdict
    read_job = result_verdicts.read_job

    def counted_verdict(run: Path) -> Any:
        calls["verdict"] += 1
        return read_verdict(run)

    def counted_job(run: Path) -> Optional[str]:
        calls["job"] += 1
        return read_job(run)

    monkeypatch.setattr(result_verdicts, "read_verdict", counted_verdict)
    monkeypatch.setattr(result_verdicts, "read_job", counted_job)
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["job"] for item in listed] == ["abc123def456"] * 3
    assert calls == {"verdict": 1, "job": 1}


# 緑の分類の数 (40 行で 38 回, いつも no で 20 回)
GOOD_ROW = {"rows": 40, "correct": 38, "trivial_correct": 20,
            "trivial_answer": "no"}


def test_chain_verdict_traces_made(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    段をつないだ結果にコピーした判定が, 学習の結果から作った推論パッケージでも,
    登録から元の実験をたどって画面の要約と同じ判定になることを確かめる
    関数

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
    # 学習の結果から作った推論パッケージの場所は, 実験の外 (保存場所の中)
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    result = predict(client, bundle["id"], paths["fresh"])
    place = tmp_path / "home" / "results" / result["id"]
    meta = yaml.safe_load((place / "result.yaml").read_text(encoding="utf-8"))
    # (答え合わせの無い, 段をつないだ結果の形)
    meta["chain"] = {"problem_id": "abcdef012345", "parts": []}
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    store = Store(tmp_path / "home")
    # (赤は画面もコピーも「当てにならない」. 緑は下げないので, 画面と同じ
    # 渡した表の判定のまま)
    for row, expected in ((BAD_ROW, "unreliable"), (GOOD_ROW, None)):
        write_evaluation(paths["run"], "trivial_test", [row])
        brief = client.get(f"/api/results/{result['id']}").json()["brief"]
        verdict, level = brief["verdict"], brief["level"]
        if expected is not None:
            assert verdict == expected
        # (書いた時刻を除いた今の判定)
        stored = api.current_chain_verdict(meta, store)
        assert stored == {
            "level": level, "verdict": verdict,
            "label": REASON_HEADS.get(level, LEVEL_BADGES[level]),
            "heading": REASON_HEADINGS[level],
            "reason": brief["reason"],
        }
    # 登録を見ないと元の実験をたどれず, 赤でも画面と違う判定になる
    write_evaluation(paths["run"], "trivial_test", [BAD_ROW])
    untraced = api.with_chain_verdict(meta)["chain_verdict"]
    assert untraced["verdict"] != "unreliable"
    # API で出し直したときも, 登録からたどった赤の判定のコピー
    concluded = client.post(
        f"/api/results/{result['id']}/conclude", json={"rules": {}}
    )
    assert concluded.status_code == 200, concluded.text
    written = yaml.safe_load(
        (place / "result.yaml").read_text(encoding="utf-8")
    )["chain_verdict"]
    assert (written["verdict"], written["level"]) == ("unreliable", "bad")


def test_chain_verdict_removed() -> None:
    """
    要約を決められなくなった段をつないだ結果では, 前のコピーを消すことを
    確かめる関数

    Returns
    ----------
    None
    """
    meta = {
        "chain": {"problem_id": "abcdef012345", "parts": []},
        "chain_verdict": {"level": "good", "verdict": "reliable"},
    }
    assert "chain_verdict" not in api.with_chain_verdict(meta)
    # 段をつないでいない結果はそのまま
    plain = {"chain_verdict": {"level": "good"}}
    assert api.with_chain_verdict(plain) == plain


# 推論パッケージの決め方 (振り分け)
TRAINED = {"type": "triage", "positive": "yes", "miss_cost": 5,
           "false_alarm_cost": 1}


def write_info(place: Path, info: Any) -> None:
    """
    推論パッケージの inference.yaml を書く関数

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ
    info: Any
        inference.yaml の中身

    Returns
    ----------
    None
    """
    place.mkdir(parents=True, exist_ok=True)
    (place / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True), encoding="utf-8"
    )


def test_read_decision(tmp_path: Path) -> None:
    """
    inference.yaml から決め方を読み, 読めないときは None を返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    place = tmp_path / "bundle"
    assert read_decision(place) is None
    write_info(place, {"decision": TRAINED})
    assert read_decision(place) == TRAINED
    # 決め方の無い推論パッケージ, 辞書でない中身, 壊れたファイル
    for info in ({"format_version": 1}, ["decision"]):
        write_info(place, info)
        assert read_decision(place) is None
    (place / "inference.yaml").write_text("a: [", encoding="utf-8")
    assert read_decision(place) is None
    # 上限を超えるファイルは読まない
    (place / "inference.yaml").write_text(
        "#" * (INFO_LIMIT + 1), encoding="utf-8"
    )
    assert read_decision(place) is None


def test_with_bundle_decision(tmp_path: Path) -> None:
    """
    決め方を持たない結果に, 推論パッケージの決め方を登録の場所, 推論した
    ときの場所, 元の実験の順で足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    store = Store(tmp_path / "home")
    decided = {"decision": {**TRAINED, "miss_cost": 9}}
    run = tmp_path / "outputs" / "rain" / "2026-01-01" / "09-00-00"
    (run / "run.json").parent.mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    inferred = tmp_path / "inferred"
    meta = {"bundle_id": "abc", "decision": decided,
            "bundle": {"path": str(inferred)}}

    # どこからも読めなければ元のまま (決め直したかを言えない)
    assert with_bundle_decision(meta, store) == meta

    # 元の実験の inference から読む
    write_info(run / "inference", {"decision": {**TRAINED, "x": 0}})
    traced = {**meta, "bundle": {"path": str(run / "inference")}}
    found = with_bundle_decision(traced, store)
    assert found["trained_decision"] == {**TRAINED, "x": 0}

    # 推論したときの推論パッケージの場所が, 元の実験より先
    write_info(inferred, {"decision": {**TRAINED, "x": 1}})
    found = with_bundle_decision(meta, store)
    assert found["trained_decision"] == {**TRAINED, "x": 1}
    assert "trained_decision" not in meta

    # 既に決め方を持つ結果と, 意思決定の無い結果は元のまま
    kept = {**meta, "trained_decision": TRAINED}
    assert with_bundle_decision(kept, store) is kept
    plain = {**meta, "decision": None}
    assert with_bundle_decision(plain, store) is plain


def test_with_bundle_decision_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ推論パッケージの決め方を 1 度だけ読み, 読むときのエラーでは
    元のままにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        決め方を読む関数の差し替え

    Returns
    ----------
    None
    """
    place = tmp_path / "bundle"
    write_info(place, {"decision": TRAINED})
    meta = {"bundle_id": "abc", "decision": {"decision": TRAINED},
            "bundle": {"path": str(place)}}
    calls = []
    read = result_verdicts.read_decision

    def counted(found: Path) -> Optional[dict[str, Any]]:
        calls.append(found)
        return read(found)

    monkeypatch.setattr(result_verdicts, "read_decision", counted)
    cache: dict[str, Optional[dict[str, Any]]] = {}
    for _ in range(3):
        found = with_bundle_decision(meta, None, cache)
        assert found["trained_decision"] == TRAINED
    assert len(calls) == 1

    def broken(*_args: Any) -> None:
        raise RuntimeError("壊れた登録")

    monkeypatch.setattr(result_verdicts, "bundle_decision", broken)
    assert with_bundle_decision(meta, None) == meta
