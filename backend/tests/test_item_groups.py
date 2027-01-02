"""
公開のモデルの特徴で音声, 画像, 文を分けたグループの結果が, 件の種類の目印を
持ち, 代表の音声と画像を配り, 渡したデータの外のファイルを配らないことのテスト.
リンクの先も読む推論パッケージでは, フォルダに並べたリンクの先も配る
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_eda import load_data
from PIL import Image
from test_audio_bundle import RATE, tone, write_wave
from test_bundle_v3 import register
from test_group_bundle import load_maker

from ml_provide.api import grouping_meta
from ml_provide.app import create_app
from ml_provide.linked_items import follows_links

# テストで使うトークン
TOKEN = "test-token"

# 表の件数 (test_group_bundle の表と同じ)
COUNT = 16


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きのクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def item_result(
    client: TestClient, tmp_path: Path, kind: Optional[str], folder: Path,
    **more: Any
) -> str:
    """
    行の表を分けた結果を, フォルダの中の件を分けた結果の形に書き換える関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: Optional[str]
        件の種類 (目印を足さないなら None)
    folder: Path
        推論したことにするフォルダ (名前の順のファイルが件になる)
    **more: Any
        結果の grouping に足す値

    Returns
    ----------
    result: str
        結果の id
    """
    load_maker().main(tmp_path / "project", tmp_path / "tables")
    bundle = register(client, next(
        (tmp_path / "project" / "outputs").glob("*/*/*/inference")
    ))
    result: str = client.post(
        f"/api/bundles/{bundle['id']}/predict",
        json={"source": str(tmp_path / "tables" / "customers.csv")}
    ).json()["id"]
    # 推論パッケージを消した後も聞けることを見るため, 推論したら消す
    assert client.delete(f"/api/bundles/{bundle['id']}").status_code < 300
    place = tmp_path / "home" / "results" / result
    meta = yaml.safe_load((place / "result.yaml").read_text("utf-8"))
    meta.update(source=str(folder), source_path=str(folder))
    if kind is not None:
        meta["grouping"].update(kind=kind, id="path")
    if kind == "image":
        meta["grouping"]["photos"] = True
    meta["grouping"].update(more)
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), "utf-8"
    )
    write_paths(tmp_path, result, sorted(
        str(path.relative_to(folder)) for path in folder.rglob("*.*")
    ))

    return result


def write_paths(tmp_path: Path, result: str, paths: list[str]) -> None:
    """
    結果の表の件の場所の列を書き換える関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    result: str
        結果の id
    paths: list[str]
        行の順の場所 (足りない行は空)

    Returns
    ----------
    None
    """
    table = tmp_path / "home" / "results" / result / "predictions.csv"
    frame = pd.read_csv(table, encoding="utf-8-sig")
    frame["path"] = [*paths, *[""] * (COUNT - len(paths))]
    frame.to_csv(table, index=False, encoding="utf-8-sig")


@pytest.mark.parametrize("kind, ready, photos", [
    ("audio", False, False), ("image", False, True), ("text", False, False),
    (None, True, True), (None, False, False),
])
def test_grouping_marks(
    kind: Optional[str], ready: bool, photos: bool
) -> None:
    """
    公開のモデルの特徴で分けた結果だけが件の種類の目印を持ち, 縮小画像の目印は
    画像を分けた結果だけが持つ

    Parameters
    ----------
    kind: Optional[str]
        件の種類 (公開のモデルの特徴で分けていなければ None)
    ready: bool
        学習済みの埋め込みで写真を分けた推論パッケージか
    photos: bool
        縮小画像の目印が付くか

    Returns
    ----------
    None
    """
    name = "body" if kind == "text" else "path"
    group: dict[str, Any] = {"k": 2, "columns": ["year"], "summary": [],
                             "id": name}
    if kind is not None:
        group["extract"] = {"kind": kind, "name": "model", "layer": 1}
    bundle = SimpleNamespace(from_group=True, from_ready=ready,
                             info={"group": group})
    grouping = grouping_meta(bundle, pd.DataFrame({name: ["a", "b"]}))
    assert grouping is not None
    assert (grouping.get("kind"), grouping.get("id")) == (
        (kind, name) if kind else (None, None)
    )
    assert grouping.get("photos", False) is photos
    assert "follow_links" not in grouping


@pytest.mark.parametrize("given, followed", [
    (True, True), ("true", True), (False, False), ("no", False), (None, False),
])
def test_followed_links_are_marked(given: Any, followed: bool) -> None:
    """
    リンクの先も読む設定を推論パッケージが持つときだけ, 結果に目印が残る. 推論のとき
    に止めたら使わない

    Parameters
    ----------
    given: Any
        推論パッケージの設定の値 (None なら設定なし)
    followed: bool
        目印が残るか

    Returns
    ----------
    None
    """
    bundle = SimpleNamespace(from_group=True, from_ready=False, info={"group": {
        "k": 2, "columns": [], "summary": [], "id": "path",
        "extract": {"kind": "audio"},
        "reading": {"options": {} if given is None else {
            "follow_links": given
        }},
    }})
    grouping = grouping_meta(bundle, pd.DataFrame({"path": ["a", "b"]}))
    assert grouping is not None
    assert grouping.get("follow_links", False) is followed
    assert follows_links({"grouping": grouping, "options": None}) is followed
    assert not follows_links({"grouping": grouping,
                              "options": {"follow_links": "false"}})


def test_group_sounds_are_played(client: TestClient, tmp_path: Path) -> None:
    """
    音声を分けた結果の件を聞ける. 途中からも読め, 渡したデータの外と, 音声でない
    ファイルと, 無い行は配らない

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
    sounds = tmp_path / "sounds"
    for index in range(3):
        write_wave(sounds / "pump" / f"{index}.wav", tone(index))
    result = item_result(client, tmp_path, "audio", sounds)
    url = f"/api/results/{result}/inputs"
    for row in range(3):
        played = client.get(f"{url}/{row}/file")
        assert played.status_code == 200, played.text
        assert played.content == (
            sounds / "pump" / f"{row}.wav"
        ).read_bytes()
        assert played.headers["content-type"].startswith("audio/")
    part = client.get(f"{url}/0/file", headers={"range": "bytes=0-9"})
    assert part.status_code == 206 and len(part.content) == 10

    # 渡したデータの外 (.., 絶対の場所, 外を指すリンク), 音声でないファイル,
    # 無いファイル, 場所の無い行
    outside = tmp_path / "外.wav"
    write_wave(outside, tone(0))
    (sounds / "link.wav").symlink_to(outside)
    (sounds / "memo.txt").write_text("メモ", "utf-8")
    for spot in ("../外.wav", str(outside), "link.wav", "memo.txt", "no.wav",
                 ""):
        write_paths(tmp_path, result, [spot])
        lost = client.get(f"{url}/0/file")
        assert lost.status_code == 404, spot
        assert (spot or "場所なし") in lost.json()["detail"]
    lost = client.get(f"{url}/{COUNT}/file")
    assert lost.status_code == 404 and "行 16" in lost.json()["detail"]


@pytest.mark.parametrize("linked", ["files", "folder"])
def test_linked_sounds_are_played(
    client: TestClient, tmp_path: Path, linked: str
) -> None:
    """
    リンクの先も読む推論パッケージの結果では, フォルダに並べた外の音声へのリンクと, 外
    のフォルダへのリンクの中の音声を聞ける. リンクでない外の場所, 音声でないもの, 切れ
    たリンクは配らない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    linked: str
        リンクにするもの (files なら音声ごと, folder ならサブフォルダ)

    Returns
    ----------
    None
    """
    storage, sounds = tmp_path / "storage", tmp_path / "sounds"
    sounds.mkdir()
    for index in range(2):
        write_wave(storage / f"{index}.wav", tone(index))
    if linked == "files":
        for index in range(2):
            (sounds / f"{index}.wav").symlink_to(storage / f"{index}.wav")
        paths = ["0.wav", "1.wav"]
    else:
        (sounds / "storage").symlink_to(storage)
        paths = ["storage/0.wav", "storage/1.wav"]
    result = item_result(client, tmp_path, "audio", sounds, follow_links=True)
    write_paths(tmp_path, result, paths)
    url = f"/api/results/{result}/inputs"
    for row in range(2):
        played = client.get(f"{url}/{row}/file")
        assert played.status_code == 200, played.text
        assert played.content == (storage / f"{row}.wav").read_bytes()
        assert played.headers["content-type"].startswith("audio/")

    # 音声の名前を付けた文のファイル, 音声でない名前の音声, 切れたリンク, 自分を指す
    # リンク, フォルダ
    (tmp_path / "secret.txt").write_text("秘密", "utf-8")
    (sounds / "fake.wav").symlink_to(tmp_path / "secret.txt")
    (sounds / "fake.mp3").symlink_to(tmp_path / "secret.txt")
    (sounds / "sound.txt").symlink_to(storage / "0.wav")
    (sounds / "gone.wav").symlink_to(tmp_path / "no.wav")
    (sounds / "loop.wav").symlink_to(sounds / "loop.wav")
    (sounds / "folder.wav").symlink_to(storage)
    for spot in ("../storage/0.wav", "x/../../storage/0.wav",
                 str(storage / "0.wav"), "fake.wav", "fake.mp3", "sound.txt",
                 "gone.wav", "loop.wav", "folder.wav", "a\x00.wav"):
        write_paths(tmp_path, result, [spot])
        assert client.get(f"{url}/0/file").status_code == 404, spot


@pytest.mark.parametrize("follow", [True, False])
def test_links_to_plain_names_are_played(
    client: TestClient, tmp_path: Path, follow: bool
) -> None:
    """
    フォルダの中にある, 名前に拡張子の無い実体を指すリンクの音声を聞ける. 中身が音声で
    ないものと, リンクの名前が音声でないものは配らない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    follow: bool
        リンクの先も読む推論パッケージか

    Returns
    ----------
    None
    """
    sounds = tmp_path / "sounds"
    (sounds / "store").mkdir(parents=True)
    write_wave(sounds / "made.wav", tone(0))
    blob = (sounds / "made.wav").rename(sounds / "store" / "3f2a")
    (sounds / "store" / "memo").write_text("メモ", "utf-8")
    (sounds / "pump.wav").symlink_to(blob)
    (sounds / "memo.wav").symlink_to(sounds / "store" / "memo")
    (sounds / "pump.txt").symlink_to(blob)
    result = item_result(client, tmp_path, "audio", sounds,
                         **({"follow_links": True} if follow else {}))
    url = f"/api/results/{result}/inputs/0/file"
    write_paths(tmp_path, result, ["pump.wav"])
    played = client.get(url)
    assert played.status_code == 200, played.text
    assert played.content == blob.read_bytes()
    assert played.headers["content-type"].startswith("audio/")
    for spot in ("memo.wav", "pump.txt", "store/3f2a", "store/memo"):
        write_paths(tmp_path, result, [spot])
        assert client.get(url).status_code == 404, spot


def test_asked_links_are_not_played(
    client: TestClient, tmp_path: Path
) -> None:
    """
    リンクの先も読む設定を, 推論を頼むときに足しただけの結果では, 外の音声を配らない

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
    outside, sounds = tmp_path / "外.wav", tmp_path / "sounds"
    write_wave(outside, tone(0))
    sounds.mkdir()
    (sounds / "link.wav").symlink_to(outside)
    result = item_result(client, tmp_path, "audio", sounds)
    place = tmp_path / "home" / "results" / result / "result.yaml"
    meta = yaml.safe_load(place.read_text("utf-8"))
    meta["options"] = {"follow_links": True}
    place.write_text(yaml.safe_dump(meta, allow_unicode=True), "utf-8")
    assert client.get(
        f"/api/results/{result}/inputs/0/file"
    ).status_code == 404


@pytest.mark.parametrize("follow", [True, False])
def test_linked_photos_are_shown(
    client: TestClient, tmp_path: Path, follow: bool
) -> None:
    """
    リンクの先も読む推論パッケージの結果では, 推論した外の写真の縮小画像を見られる. 推論
    していない写真, リンクでない外の場所, 画像でないものは見せない

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    follow: bool
        リンクの先も読む推論パッケージか

    Returns
    ----------
    None
    """
    storage, photos = tmp_path / "storage", tmp_path / "photos"
    storage.mkdir()
    photos.mkdir()
    for name in ("a", "b", "other"):
        Image.new("RGB", (20, 12)).save(storage / f"{name}.png")
    (tmp_path / "secret.txt").write_text("秘密", "utf-8")
    (photos / "a.png").symlink_to(storage / "a.png")
    (photos / "sub").symlink_to(storage)
    (photos / "fake.png").symlink_to(tmp_path / "secret.txt")
    outside = str(storage / "a.png")
    result = item_result(client, tmp_path, "image", photos,
                         **({"follow_links": True} if follow else {}))
    write_paths(tmp_path, result, ["a.png", "sub/b.png", "fake.png",
                                   "../storage/a.png", outside])
    url = f"/api/results/{result}/group-photo"
    for spot, shown in (("a.png", True), ("sub/b.png", True),
                        ("sub/other.png", False), ("fake.png", False),
                        ("../storage/a.png", False), (outside, False)):
        photo = client.get(url, params={"path": spot})
        assert photo.status_code == (200 if shown and follow else 400), spot


@pytest.mark.parametrize("kind", ["image", "text", None])
def test_only_sound_groups_are_played(
    client: TestClient, tmp_path: Path, kind: Optional[str]
) -> None:
    """
    音声を分けた結果でなければ, 渡したデータの中の音声でも配らない. 縮小画像は画像を
    分けた結果だけが, 渡したデータの中から配る

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    kind: Optional[str]
        件の種類 (行の表を分けた結果なら None)

    Returns
    ----------
    None
    """
    items = tmp_path / "items"
    write_wave(items / "0.wav", tone(0))
    Image.new("RGB", (20, 12)).save(items / "1.png")
    result = item_result(client, tmp_path, kind, items)
    lost = client.get(f"/api/results/{result}/inputs/0/file")
    assert lost.status_code == 404
    assert lost.json()["detail"] == "この結果には入力の音声がありません。"

    url = f"/api/results/{result}/group-photo"
    photo = client.get(url, params={"path": "1.png"})
    assert photo.status_code == (200 if kind == "image" else 400)
    Image.new("RGB", (4, 4)).save(tmp_path / "outside.png")
    photo = client.get(url, params={"path": "../outside.png"})
    assert photo.status_code == 400


@pytest.mark.skipif(
    not hasattr(ml_inference, "make_feature_group"),
    reason="公開のモデルの特徴で分けたグループを推論パッケージにできる "
           "ML-Inference が要る"
)
def test_sound_groups_from_bundle(client: TestClient, tmp_path: Path) -> None:
    """
    録音へのリンクを並べたフォルダを公開のモデルの特徴で分けた推論パッケージを登録し
    て推論し, 代表の録音を全て聞けて, 次にすることが代表の音声を聞くことになる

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
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sounds, model = tmp_path / "sounds", tmp_path / "model"
    times = np.arange(RATE) / RATE
    for index in range(8):
        pitch = (200 if index < 4 else 2500) + 20 * index
        write_wave(tmp_path / "storage" / f"{index}.wav",
                   0.5 * np.sin(2 * np.pi * pitch * times))
        sounds.mkdir(exist_ok=True)
        (sounds / f"{index}.wav").symlink_to(
            tmp_path / "storage" / f"{index}.wav"
        )
    torch.manual_seed(0)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, 16), conv_stride=(5, 4),
        conv_kernel=(10, 8), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(model)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=RATE, do_normalize=False
    ).save_pretrained(model)
    data = load_data(sounds, follow_links=True)
    features = ml_inference.extract_features(
        {"name": str(model)}, data, tmp_path / "features", seconds=0.5
    )
    ml_inference.make_feature_group(
        tmp_path / "bundle", features,
        ml_inference.split_clusters(features.values, [2]), data,
        pd.DataFrame({"year": [2012] * 4 + [2021] * 4})
    )

    bundle = register(client, tmp_path / "bundle")
    response = client.post(f"/api/bundles/{bundle['id']}/predict",
                           json={"source": str(sounds)})
    assert response.status_code == 201, response.text
    result = response.json()
    assert (result["grouping"]["kind"], result["grouping"]["id"]) == (
        "audio", "path"
    )
    assert "代表の音声を聞いて" in result["brief"]["next"]
    groups = result["summary"]["representatives"]
    assert [len(group["rows"]) for group in groups] == [3, 3]
    for line in (line for group in groups for line in group["rows"]):
        played = client.get(
            f"/api/results/{result['id']}/inputs/{line['row']}/file"
        )
        assert played.content == (
            sounds / line["values"]["path"]
        ).read_bytes()
