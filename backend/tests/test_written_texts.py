"""
文を書いた結果を, 渡した文と並べて読めるようにする処理のテスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_noise_bundle import client, create_noise  # noqa: F401
from test_side_by_side_texts import (
    SECRET,
    text_bundle,
    words,
    write_table,
)

from ml_provide.briefs import output_brief
from ml_provide.written_texts import given_talks, written_meta


def language_model(chat: bool = True) -> Any:
    """
    問い合わせの列 question で学習した, 言語モデルの推論パッケージの代わりを作る
    関数

    Parameters
    ----------
    chat: bool = True
        対話の返事を書くか (False なら文の続き)

    Returns
    ----------
    bundle: Any
        written_meta が読む所だけを持つ値
    """
    bundle = SimpleNamespace(
        form="text", kind="text", from_noise=False,
        info={"language": {"chat": chat, "new_tokens": 128}},
        dataset=SimpleNamespace(info={"text_column": "question"}),
    )

    return bundle


@pytest.mark.parametrize("columns, options, given", [
    (["question"], None, "question"),
    # 列の名前が違うファイルで, 使う列を選んだとき
    (["question", "お客様の文"], {"text_column": "お客様の文"}, "お客様の文"),
    # 1 行に 1 つの文を書いたファイル
    (["text"], {}, "text"),
    # 結果の列と同じ名前の列は, 名前を変えて残した方が渡した文
    (["prediction (入力)"], {"text_column": "prediction"},
     "prediction (入力)"),
    (["本文"], None, None),
])
def test_given_column(
    columns: list[str], options: Optional[dict[str, Any]],
    given: Optional[str]
) -> None:
    """
    渡した文の列を, 渡し方に合わせて選ぶことを確かめる関数

    Parameters
    ----------
    columns: list[str]
        表の, 入力の列
    options: Optional[dict[str, Any]]
        読み込みの設定
    given: Optional[str]
        渡した文の列

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        **{name: ["a", "b", "c"] for name in columns},
        "status": ["ok", "ok", "skipped"], "prediction": ["x", "y", None],
        "cut": [True, False, None], "reason": ["", "", "文が空です。"],
    })
    written = written_meta(language_model(), {"frame": frame}, options, {
        "device": "mps", "switched": None, "seconds": 1.5004,
    })
    assert written == {
        "given": given, "parts": None, "file": False, "truth": None,
        "way": "reply", "limit": 128, "cut": 1, "device": "mps", "switched": None,
        "seconds": 1.5, "first": None, "total": None, "stopped": None,
    }


@pytest.mark.parametrize("chat, cut, total, headline, note", [
    (True, 0, 3, "2 件に返事を書いた",
     "推論しなかったのは 1 件。理由: 文が空です。"),
    # 先頭の 3 件だけを渡したとき
    (True, 0, 1200, "2 件に返事を書いた",
     "先頭の 3 件だけに書かせました。ファイルには 1,200 件あります。推論しな"
     "かったのは 1 件。理由: 文が空です。"),
    (True, 1, 3, "2 件に返事を書いた",
     "学習のときに決めた長さの上限 (128 トークン) に届いて、途中で切れた返事"
     "は 1 件。推論しなかったのは 1 件。理由: 文が空です。"),
    (False, 2, 3, "2 件の続きを書いた",
     "学習のときに決めた長さの上限 (128 トークン) に届いて、途中で切れた文は "
     "2 件。推論しなかったのは 1 件。理由: 文が空です。"),
])
def test_language_conclusion(
    chat: bool, cut: int, total: int, headline: str, note: str
) -> None:
    """
    言語モデルの結論が, 返事か続きを書いたことと, 途中で切れた件の数を言うこと
    を確かめる関数

    Parameters
    ----------
    chat: bool
        対話の返事を書くか
    cut: int
        途中で切れた件の数
    total: int
        ファイルにある件の数 (渡したのは先頭の 3 件)
    headline: str
        結論の見出し
    note: str
        見出しに添える文

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "question": ["a", "b", ""], "cut": [cut > 0, cut > 1, None],
        "prediction": ["x", "y", None], "status": ["ok", "ok", "skipped"],
        "reason": ["", "", "文が空です。"],
    })
    written = written_meta(language_model(chat), {"frame": frame}, None, {
        "device": "cpu", "switched": None, "seconds": 1.5, "first": 3,
        "total": total,
    })
    brief = output_brief({
        "kind": "text", "output_form": "text", "column_output": False,
        "summary": {"rows": 3, "predicted": 2, "skipped": 1},
        "skip_reasons": [{"reason": "文が空です。", "count": 1}],
        "written": written,
    })
    assert brief is not None
    assert (brief["headline"], brief["headline_note"]) == (headline, note)
    assert brief["points"] == [
        "良い文は 1 つとは限らないので、正解の文とは比べていません。"
    ]
    assert brief["next"].startswith(
        f"渡した文と{'返事' if chat else '続き'}を並べて読み"
    )


def test_given_talks() -> None:
    """
    会話を渡した行を, モデルに渡した発言の並びに分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    asked = [{"role": "user", "content": "Can I return it?"}]
    frame = pd.DataFrame({"question": [
        "Do you ship to Canada?", str(asked),
        # 最後の返事は, これから書くものなのでモデルに渡さない
        str([*asked, {"role": "assistant", "content": "Yes."}]), None,
    ]})
    meta = {"written": {"way": "reply", "given": "question"}}
    assert given_talks(meta, frame) == [None, asked, asked, None]

    # 言語モデルでない結果と, 渡した文の分からない結果
    for written in (None, {"way": None, "given": "question"},
                    {"way": "reply", "given": None}):
        assert given_talks({"written": written}, frame) is None


def test_text_result(
    client: TestClient,  # noqa: F811
    tmp_path: Path
) -> None:
    """
    言語モデルでない, 文を書くモデルの結果が, 渡した文と正解の文の列を残し,
    正解と比べた数を今までどおり言うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = text_bundle(client, tmp_path / "model", 1, "writer")
    source = write_table(tmp_path / "given.csv", words(40, 4))
    reply = client.post(
        f"/api/bundles/{bundle}/predict", json={"source": str(source)}
    )
    assert reply.status_code == 201, reply.text
    view = reply.json()
    assert view["written"]["given"] == "text"
    assert (view["written"]["file"], view["written"]["way"]) == (False, None)
    assert view["brief"]["headline"] == "4 件を推論した"

    # 正解の文の列があれば, 比べる数を出せないときも並べて読める
    assert view["written"]["truth"] == "answer"
    assert view["brief"]["points"] == [
        "学習のデータセットに正解の文の手順が無いので、学習のときと同じ比べ方"
        "ができません。"
    ]
    rows = client.get(f"/api/results/{view['id']}/rows").json()
    assert rows["talks"] is None
    assert [row["text"] for row in rows["rows"]] == words(40, 4)
    assert all(row["answer"].startswith(SECRET) for row in rows["rows"])

    # 書いた文には正解が無いので, 渡した文だけ
    reply = client.post(
        f"/api/bundles/{bundle}/predict", json={"texts": ["あいうえ"]}
    )
    assert reply.json()["written"] == {
        "given": "text", "parts": None, "file": False, "truth": None,
        "way": None, "limit": None, "cut": None, "device": None, "switched": None,
        "seconds": None, "first": None, "total": None, "stopped": None,
    }
