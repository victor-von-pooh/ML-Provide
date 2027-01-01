"""
言語モデルに渡すファイルの, 文として読む列を決める処理のテスト. ネットワークは使
わず, 重みが乱数の小さな言語モデルを保存場所に置く
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Union

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_inference import make_language_bundle
from ml_modelcontrol import build_model
from test_bundle_v3 import register
from test_noise_bundle import client  # noqa: F401

import ml_provide.asked_texts as asked_module
import ml_provide.devices as devices_module
from ml_provide.asked_texts import (
    asked_source,
    missing_library,
    read_asked,
    written_rows,
)

# 公開のモデルの名前とコミットの例
NAME, COMMIT = "lab/words", "0123456789abcdef0123456789abcdef01234567"

# 語彙 (番号は並びの順)
WORDS = ("<s>", "</s>", "<unk>", "<user>", "<assistant>", "a", "bag", "can",
         "good", "i", "is", "it", "lamp", "return", "the")

# 対話の書き方
TALK = (
    "{% for m in messages %}<{{ m.role }}> {{ m.content }} {% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)

# 問い合わせの例 (2 件目はカンマを含み, 4 件目は空)
TEXTS = ["can i return the bag", "hello, is it good", "return the lamp", "",
         "is the lamp good"]


# つないで学習した列と, つないだ文の列の名前
JOINED, WHOLE = ["資料", "question"], "資料, question"


def reader(columns: Optional[list[str]] = None) -> Any:
    """
    問い合わせの列 question で学習した, 言語モデルの推論パッケージの代わりを作る
    関数

    Parameters
    ----------
    columns: Optional[list[str]] = None
        つないで学習した列 (無ければ, question だけ)

    Returns
    ----------
    bundle: Any
        read_asked が読む所だけを持つ値
    """
    bundle = SimpleNamespace(info={"language": {
        "column": ", ".join(columns or ["question"]),
        **({"columns": columns} if columns else {}),
    }})

    return bundle


@pytest.mark.parametrize("name, columns, given, chosen", [
    # 学習と同じ名前の列
    ("a.csv", {"番号": ["001"] * 5, "question": TEXTS}, None, "question"),
    # 名前が違っても, 列が 1 つだけならその列 (英語の文の空白で分けない)
    ("a.csv", {"問い合わせ": TEXTS}, None, "問い合わせ"),
    ("a.csv", {"customer question": TEXTS}, None, "customer question"),
    ("a.tsv", {"問い合わせ": TEXTS}, None, "問い合わせ"),
    ("a.parquet", {"問い合わせ": TEXTS}, None, "問い合わせ"),
    # どれか分からなければ, 選んでもらう
    ("a.csv", {"番号": ["001"] * 5, "問い合わせ": TEXTS}, None, None),
    ("a.csv", {"番号": ["001"] * 5, "問い合わせ": TEXTS}, "問い合わせ",
     "問い合わせ"),
    # 学習と同じ名前の列があっても, 選んだ列が先
    ("a.csv", {"question": ["x"] * 5, "続き": TEXTS}, "続き", "続き"),
])
def test_read_column(
    name: str, columns: dict[str, list[str]], given: Optional[str],
    chosen: Optional[str], tmp_path: Path
) -> None:
    """
    文として読む列を, 列の名前と選んだ列から決め, ほかの列も書いてあるまま残すこ
    とを確かめる関数

    Parameters
    ----------
    name: str
        ファイルの名前
    columns: dict[str, list[str]]
        ファイルの列
    given: Optional[str]
        選んだ列
    chosen: Optional[str]
        読む列 (決められなければ None)
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path, frame = tmp_path / name, pd.DataFrame(columns)
    if path.suffix == ".parquet":
        frame.to_parquet(path)
    else:
        frame.to_csv(path, index=False,
                     sep="\t" if path.suffix == ".tsv" else ",")
    asked = read_asked(reader(), path, given)
    assert (asked.columns, asked.column) == (list(columns), chosen)
    if chosen is None:
        assert asked.data is None
        return
    assert asked.data is not None
    assert asked.data.frame[chosen].fillna("").tolist() == TEXTS
    if "番号" in columns:
        assert asked.data.frame["番号"].tolist() == ["001"] * 5


@pytest.mark.parametrize("lines, texts", [
    # カンマが 1 つずつあると, 中身だけでは表と見分けられない
    (["hello, can i return it", "hi, is it good"],
     ["hello, can i return it", "hi, is it good"]),
    # 先頭の行に学習の列の名前があれば, 表
    (["id,question", "1,is it good"], ["is it good"]),
])
def test_read_lines(
    lines: list[str], texts: list[str], tmp_path: Path
) -> None:
    """
    1 行に 1 つの文を書いた .txt を, 文のカンマで分けずに読むことを確かめる関数

    Parameters
    ----------
    lines: list[str]
        ファイルの行
    texts: list[str]
        読む文
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "asks.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    data = read_asked(reader(), path).data
    assert data is not None
    assert data.frame[data.roles["text"]].tolist() == texts


@pytest.mark.parametrize("name, text, given, reason", [
    ("a.csv", "question\nhello, is it good\n", None, "\" で囲むか"),
    ("a.csv", "番号,問い合わせ\n1,is it good\n", "本文",
     "ファイルの列は 番号、問い合わせ です。"),
    ("a.csv", "", None, "空です"),
])
def test_told_reasons(
    name: str, text: str, given: Optional[str], reason: str, tmp_path: Path
) -> None:
    """
    読めないファイルと, 無い列の理由に, 直し方があることを確かめる関数

    Parameters
    ----------
    name: str
        ファイルの名前
    text: str
        ファイルの中身
    given: Optional[str]
        選んだ列
    reason: str
        理由の文の一部
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        read_asked(reader(), path, given)


def test_told_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    言語モデルを動かすライブラリが無いことを, 推論の前に伝えることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(asked_module, "LIBRARY", "no_such_library")
    assert missing_library({"language": {"chat": True}}) == "no_such_library"
    assert missing_library({"language": None}) is None
    monkeypatch.setattr(asked_module, "LIBRARY", "json")
    assert missing_library({"language": {"chat": True}}) is None


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    問い合わせの列 question で学習した, 言語モデルの推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    path = language_bundle(tmp_path, monkeypatch, "question")

    return path


@pytest.fixture
def joined_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    資料と質問の列をつないで学習した, 言語モデルの推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    path = language_bundle(tmp_path, monkeypatch, JOINED)

    return path


def language_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    column: Union[str, list[str]]
) -> Path:
    """
    重みが乱数の小さな言語モデルの, 推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    column: Union[str, list[str]]
        問いに使った列 (つなぐなら, つなぐ順の並び)

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")

    # 空白で区切った語を番号にする tokenizer
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {word: place for place, word in enumerate(WORDS)}, unk_token="<unk>"
    ))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=inner, bos_token="<s>", eos_token="</s>",
        unk_token="<unk>"
    )
    tokenizer.chat_template = TALK

    # 配布元から読んだ後と同じ形の保存場所
    root = tmp_path / f"cache/models--{NAME.replace('/', '--')}"
    folder = root / "snapshots" / COMMIT
    torch.manual_seed(3)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(WORDS), hidden_size=16, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, bos_token_id=0,
        eos_token_id=1, max_position_embeddings=40, initializer_range=1.0
    )).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(COMMIT, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE",
                        str(root.parent))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    names = ("input_ids", "attention_mask")
    spec = {
        "format_version": 1, "name": "words",
        "inputs": {
            "input_ids": {"shape": [2, 8], "dtype": "int64"},
            "attention_mask": {"shape": [2, 8], "dtype": "int64",
                               "fill": "ones"}
        },
        "nodes": {"lm": {
            "unit": "hf.AutoModelForCausalLM",
            "params": {"model_name": NAME, "local_files_only": True},
            "inputs": {name: name for name in names}
        }},
        "outputs": {"logits": "lm:logits"}
    }
    path = tmp_path / "language"
    make_language_bundle(
        path, spec, build_model(spec, seed=0).eval(), tokenizer=tokenizer,
        column=column, chat=True, max_tokens=20, new_tokens=4,
        pretrained={}
    )

    # (どの PC でも同じデバイスで確かめる)
    monkeypatch.setattr(devices_module, "best_device", lambda: "cpu")

    return path


def test_try_first_rows(
    client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path
) -> None:
    """
    渡すファイルを先に見て, 先頭の件だけに書かせると, 1 件の秒が分かることを確か
    める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    path = tmp_path / "asks.csv"
    pd.DataFrame({
        "番号": [f"00{index}" for index in range(5)], "問い合わせ": TEXTS
    }).to_csv(path, index=False)
    look = f"/api/bundles/{bundle}/asked"

    # 学習の列が無いので, 選んでもらう
    view = client.post(look, json={"source": str(path)}).json()
    assert view == {
        "columns": ["番号", "問い合わせ"], "column": None,
        "trained": "question", "joined": [], "lost": [], "count": None,
        "empty": None, "samples": [], "seconds": None,
    }
    send = f"/api/bundles/{bundle}/predict"
    reply = client.post(send, json={"source": str(path)})
    assert reply.status_code == 400
    assert "ファイルの列は 番号、問い合わせ です。" in reply.json()["detail"]

    # 選ぶと, 件数と先頭の文が分かる. 測る前は, 秒を言わない
    view = client.post(look, json={
        "source": str(path), "column": "問い合わせ"
    }).json()
    assert (view["count"], view["empty"], view["seconds"]) == (5, 1, None)
    assert view["samples"] == [
        {"text": text, "talk": None} for text in TEXTS[:3]
    ]

    # 先頭の 3 件だけに書かせる
    reply = client.post(send, json={
        "source": str(path), "first": 3,
        "options": {"text_column": "問い合わせ"},
    })
    assert reply.status_code == 201, reply.text
    result = reply.json()
    assert result["summary"]["rows"] == 3
    written = result["written"]
    assert (written["first"], written["total"]) == (3, 5)
    assert (written["given"], written["device"]) == ("問い合わせ", "cpu")
    rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
    assert [row["問い合わせ"] for row in rows] == TEXTS[:3]

    # 測った秒を, 次に見たときに言う
    view = client.post(look, json={
        "source": str(path), "column": "問い合わせ"
    }).json()
    assert view["seconds"] == written["seconds"] > 0

    # 全ての件に書かせると, 先頭だけとは言わない
    result = client.post(send, json={
        "source": str(path), "options": {"text_column": "問い合わせ"},
    }).json()
    assert result["summary"]["rows"] == 5
    assert (result["written"]["first"], result["written"]["total"]) == (
        None, None
    )


def test_look_at_talks(
    client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path
) -> None:
    """
    会話を並べたファイルは, 列を 1 つ選ぶと発言ごとに見せることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    talk = [{"role": "user", "content": "is it good"}]
    path = tmp_path / "talks.jsonl"
    path.write_text(json.dumps({"messages": talk}) + "\n", encoding="utf-8")
    view = client.post(
        f"/api/bundles/{bundle}/asked", json={"source": str(path)}
    ).json()
    assert (view["column"], view["count"]) == ("messages", 1)
    assert view["samples"][0]["talk"] == talk
    reply = client.post(
        f"/api/bundles/{bundle}/predict", json={"source": str(path)}
    )
    assert reply.status_code == 201, reply.text
    rows = client.get(f"/api/results/{reply.json()['id']}/rows").json()
    assert rows["talks"] == [talk]


@pytest.mark.parametrize("body", [
    {"texts": ["is it good"], "first": 1}, {"source": "asks", "first": 0},
])
def test_refuse_first(
    body: dict[str, Any], client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path
) -> None:
    """
    先頭の件数を, ファイルを渡すときの 1 以上の数だけ受け取ることを確かめる関数

    Parameters
    ----------
    body: dict[str, Any]
        依頼
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    path = tmp_path / "asks.txt"
    path.write_text("is it good\n", encoding="utf-8")
    if "source" in body:
        body = {**body, "source": str(path)}
    reply = client.post(f"/api/bundles/{bundle}/predict", json=body)
    assert reply.status_code == 400
    assert reply.json()["detail"].startswith("先頭の件数を決められるのは")


@pytest.mark.parametrize("columns, texts, lost", [
    # 列の並びは違ってよい. 空の列は飛ばし, 選んだ列は使わない
    ({"番号": ["001", "002"], "question": ["is it good", " can i return it "],
      "資料": ["the lamp", ""]},
     ["the lamp\n\nis it good", "can i return it"], ()),
    # 足りない列があれば, 似た名前の列を代わりに使わない
    ({"番号": ["001", "002"], "question": ["is it good", "a"],
      "書類": ["the lamp", "the bag"]}, None, ("資料",)),
    ({"番号": ["001", "002"], "文": ["is it good", "a"]}, None,
     ("資料", "question")),
    # 列が 1 つだけでも, つないだ文かが分からなければ読まない
    ({"文": ["is it good", "a"]}, None, ("資料", "question")),
])
def test_read_joined_columns(
    columns: dict[str, list[str]], texts: Optional[list[str]],
    lost: tuple[str, ...], tmp_path: Path
) -> None:
    """
    つないで学習した列は, 学習のときと同じ名前の列だけを読み, 学習のときと同じよう
    につなぐことを確かめる関数

    Parameters
    ----------
    columns: dict[str, list[str]]
        ファイルの列
    texts: Optional[list[str]]
        モデルに渡す文 (読めなければ None)
    lost: tuple[str, ...]
        足りない列
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path, bundle = tmp_path / "asks.csv", reader(JOINED)
    pd.DataFrame(columns).to_csv(path, index=False)
    asked = read_asked(bundle, path, "番号")
    assert (asked.columns, asked.lost) == (list(columns), lost)
    if texts is None:
        assert (asked.column, asked.data, asked.texts) == (None, None, None)
        with pytest.raises(ValueError, match=f"列「{'」「'.join(lost)}」があり"
                           "ません。学習のときと同じ名前の列 "):
            asked_source(bundle, path, None, None)
        return
    assert asked.column == WHOLE and asked.texts is not None
    assert asked.texts.tolist() == texts
    data, column, total = asked_source(bundle, path, None, 1)
    assert (len(data.frame), column, total) == (1, WHOLE, 2)
    if "番号" in columns:
        assert data.frame["番号"].tolist() == ["001"]


@pytest.mark.parametrize("name, text", [
    # 1 行に 1 つの文を書いたファイルでは, どこまでが資料かが分からない
    ("asks.txt", "the lamp is it good\ncan i return it\n"),
    ("asks", None),
])
def test_refuse_unnamed_texts(
    name: str, text: Optional[str], tmp_path: Path
) -> None:
    """
    つないで学習したモデルに, 列の無いファイルを渡すと, 要る列の名前を伝えることを
    確かめる関数

    Parameters
    ----------
    name: str
        ファイルかフォルダの名前
    text: Optional[str]
        ファイルの中身 (フォルダなら None)
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / name
    if text is None:
        path.mkdir()
        (path / "one.txt").write_text("the lamp", encoding="utf-8")
    else:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="列「資料」「question」を持つ表"):
        read_asked(reader(JOINED), path)


def test_written_rows() -> None:
    """
    画面に列ごとに書いた文は, 学習のときの列の順にそろえ, 空の件だけを除くことを確
    かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = written_rows(JOINED, [
        {"question": "is it good", "資料": "the lamp"},
        {"question": " ", "資料": "\n"}, {"question": "a", "資料": ""},
    ])
    assert [list(row.items()) for row in rows] == [
        [("資料", "the lamp"), ("question", "is it good")],
        [("資料", ""), ("question", "a")],
    ]
    for text in ("the lamp", {"question": "a"},
                 {"資料": "a", "question": "a", "番号": "a"}):
        with pytest.raises(ValueError, match="列「資料」「question」の文を"):
            written_rows(JOINED, [text])


def test_ask_by_columns(
    client: TestClient,  # noqa: F811
    joined_model: Path, tmp_path: Path
) -> None:
    """
    つないで学習したモデルに, 列ごとに書いた文と, 同じ中身の表を渡すと, 同じ返事を
    書き, 渡した列を全て結果に残すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    joined_model: Path
        資料と質問の列をつないで学習した推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = register(client, joined_model)["id"]
    send = f"/api/bundles/{bundle}/predict"
    texts = [{"資料": "the lamp is good", "question": "can i return it"},
             {"資料": "the bag", "question": "is it good"}]
    reply = client.post(send, json={"texts": texts})
    assert reply.status_code == 201, reply.text
    result = reply.json()
    assert result["written"]["given"] is None
    assert result["written"]["parts"] == [
        {"name": name, "column": name} for name in JOINED
    ]
    rows = client.get(f"/api/results/{result['id']}/rows").json()
    assert rows["talks"] is None
    assert [{name: row[name] for name in JOINED} for row in rows["rows"]] == (
        texts
    )
    written = [row["prediction"] for row in rows["rows"]]

    # 列の並びを替えた表でも, 選ばずに読む
    path = tmp_path / "asks.csv"
    pd.DataFrame(texts)[["question", "資料"]].assign(prediction="前").to_csv(
        path, index=False
    )
    view = client.post(f"/api/bundles/{bundle}/asked",
                       json={"source": str(path)}).json()
    assert (view["column"], view["joined"], view["lost"], view["count"]) == (
        WHOLE, JOINED, [], 2
    )
    assert view["samples"][0]["text"] == (
        "the lamp is good\n\ncan i return it"
    )
    result = client.post(send, json={
        "source": str(path), "options": {"text_column": view["column"]}
    }).json()
    rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
    assert [row["prediction"] for row in rows] == written

    # 列ごとに分けていない文と, 足りない列は, 書かせる前に伝える
    reply = client.post(send, json={"texts": ["the lamp"]})
    assert reply.status_code == 400
    assert "列「資料」「question」の文を、列ごとに" in reply.json()["detail"]
    pd.DataFrame({"question": ["a"]}).to_csv(path, index=False)
    view = client.post(f"/api/bundles/{bundle}/asked",
                       json={"source": str(path)}).json()
    assert (view["column"], view["lost"], view["count"]) == (
        None, ["資料"], None
    )
    reply = client.post(send, json={"source": str(path)})
    assert reply.status_code == 400
    assert "列「資料」がありません。" in reply.json()["detail"]


def test_refuse_columns_for_one_text(
    client: TestClient,  # noqa: F811
    model: Path
) -> None:
    """
    1 つの列だけを読むモデルに, 列ごとに分けた文を渡すと, 書かせる前に断ることを確
    かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    model: Path
        問い合わせの列で学習した推論パッケージ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    reply = client.post(f"/api/bundles/{bundle}/predict", json={
        "texts": [{"question": "is it good"}]
    })
    assert reply.status_code == 400
    assert "1 つの文だけを読む" in reply.json()["detail"]
