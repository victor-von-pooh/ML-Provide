"""
画像を塗り分けるモデルを取り分けて測り, 前のモデルと比べる API のテスト
"""

import os
import shutil
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_image_masks
from ml_modelcontrol import build_model
from PIL import Image
from test_api import client  # noqa: F401
from test_measurements import CHOOSE, USABLE, evaluation_of, post, refused
from test_set_aside_api import call

from ml_provide import mask_results, measure
from ml_provide import set_aside as set_aside_module

# 学習用, 検証用, テスト用に分ける割合
SPLIT = {"method": "random", "valid": 0.2, "test": 0.4, "seed": 0}

# 背景のほかの, 領域の値の名前
ONE, TWO = {1: "きず"}, {1: "きず", 2: "汚れ"}


def write_scenes(
    root: Path, count: int = 30, values: tuple[int, ...] = (1,),
    start: int = 0, masks: Optional[Path] = None, suffix: str = ""
) -> Path:
    """
    予測と正解が件ごとに少しずつずれる, 画像と領域の組を書く関数

    Parameters
    ----------
    root: Path
        images と masks を置くフォルダ
    count: int = 30
        件の数
    values: tuple[int, ...] = (1,)
        領域の値 (件ごとに順に 1 つずつ使う)
    start: int = 0
        件の番号の始まり (名前と画像の中身が変わる)
    masks: Optional[Path] = None
        領域のフォルダ (省くと root の中の masks)
    suffix: str = ""
        領域の名前の終わりに付ける文字

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    masks = masks or root / "masks"
    (root / "images").mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    for number in range(start, start + count):
        value = values[number % len(values)]
        image = np.random.default_rng(number).integers(0, 60, (16, 20, 3))
        # (モデルが領域と予測する四角. 値ごとに決めた色だけが明るい)
        image[2:8, 2:8, (value - 1) % 3] = 255
        truth = np.zeros((16, 20), dtype=np.uint8)
        left = 2 + number % 4
        truth[2:8, left:left + 6] = value
        Image.fromarray(image.astype(np.uint8)).save(
            root / "images" / f"写真{number:02}.png"
        )
        Image.fromarray(truth).save(masks / f"写真{number:02}{suffix}.png")

    return root


def add_masks(
    api: TestClient, root: Path, name: str, source: Path,
    classes: Optional[dict[int, str]] = None, works: bool = True,
    masks: Optional[Path] = None, named: bool = True, **settings: Any
) -> str:
    """
    画像と領域のフォルダで学習した推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        作業のディレクトリ
    name: str
        名前
    source: Path
        images と masks を並べたフォルダ
    classes: Optional[dict[int, str]] = None
        背景のほかの, 領域の値の名前 (省くと ONE)
    works: bool = True
        明るい四角を塗るモデルか (偽なら, 全て背景と答える)
    masks: Optional[Path] = None
        領域のフォルダ (省くと source の中の masks)
    named: bool = True
        データセットに, 領域の値の名前を書くか
    **settings: Any
        export_image_masks の設定

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    classes = classes or ONE
    place = root / name
    export_image_masks(
        source / "images", masks or source / "masks", place / "dataset",
        classes={0: "背景", **classes} if named else None,
        **{"split": SPLIT, **settings}
    )
    spec = {
        "format_version": 1, "name": "color",
        "inputs": {"image": {"shape": [2, 3, 16, 20]}},
        "nodes": {"head": {
            "unit": "nn.Conv2d", "inputs": "image",
            "params": {"in_channels": 3, "out_channels": len(classes) + 1,
                       "kernel_size": 1}
        }},
        "outputs": {"logits": "head"},
    }
    weight = torch.zeros(len(classes) + 1, 3, 1, 1)
    for index, value in enumerate(sorted(classes), start=1):
        weight[index, (value - 1) % 3] = 1.0
    bias = torch.tensor([0.5 if works else 2.0] + [0.0] * len(classes))
    keys = build_model(spec, seed=0).state_dict()
    torch.save(dict(zip(keys, (weight, bias), strict=True)), place / "w.pt")
    ml_inference.make_bundle(place / "bundle", spec, place / "dataset",
                             place / "w.pt")
    response = api.post("/api/bundles", json={
        "path": str(place / "bundle"), "name": name
    })
    assert response.status_code == 201, response.text
    bundle: str = response.json()["id"]

    return bundle


def iou_of(source: Path, metric: str = "iou", **data: Any) -> dict[str, Any]:
    """
    画像と領域のフォルダを IoU で測る評価を作る関数

    Parameters
    ----------
    source: Path
        画像と領域のフォルダ
    metric: str = "iou"
        主な項目
    **data: Any
        データの読み方 (loader, options)

    Returns
    ----------
    evaluation: dict[str, Any]
        評価
    """
    evaluation = evaluation_of(source, metric, "higher", **data)

    return evaluation


def expected_iou(numbers: list[int]) -> float:
    """
    正しく塗るモデルの IoU を, 四角のずれから求める関数

    Parameters
    ----------
    numbers: list[int]
        件の番号

    Returns
    ----------
    value: float
        重なりの画素の和を, どちらかが塗った画素の和で割った値
    """
    both = sum(6 * (6 - number % 4) for number in numbers)
    either = sum(6 * (6 + number % 4) for number in numbers)

    return both / either


@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_next_model_is_compared_on_same_images(
    client: TestClient, tmp_path: Path, apart: bool,  # noqa: F811
    grouped: bool
) -> None:
    """
    画像と領域を取り分け, 残りで学習した次のモデルを, 選んだクラスの IoU で
    前のモデルと同じ画像で比べた答えが返ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    apart: bool
        領域を別の場所に, 名前の終わりに文字を付けて置くか
    grouped: bool
        まとまりごとに分けて学習するか

    Returns
    ----------
    None
    """
    masks = tmp_path / "別の場所" if apart else None
    suffix = "_mask" if apart else ""
    source = write_scenes(tmp_path / "写真", 40, (1, 2), masks=masks,
                          suffix=suffix)
    groups = {f"写真{number:02}": f"人{number // 2}" for number in range(40)}
    settings: dict[str, Any] = {"mask_suffix": suffix}
    options: dict[str, Any] = {}
    if apart:
        options = {"masks": str(masks), "mask_suffix": suffix}
    if grouped:
        settings.update(groups=groups, split={**SPLIT, "method": "group"})
        options["groups"] = groups
    first = add_masks(client, tmp_path, "前", source, TWO, False, masks,
                      **settings)
    status, found = call(client, first, source, tmp_path / "評価",
                         options=options)
    assert status == 200 and found["reason"] is None, found
    assert found["unit"] == "件"
    evaluation, rest = found["evaluation"], found["rest"]
    assert evaluation["rows"] + rest["rows"] == 40

    # 返った場所と設定のままで, 学習と評価ができる
    settings.pop("mask_suffix")
    if grouped:
        settings["groups"] = rest["options"]["groups"]
    second = add_masks(client, tmp_path, "次", Path(rest["path"]), TWO,
                       **settings)
    view = post(
        client, second, iou_of(
            Path(evaluation["path"]), loader=evaluation["loader"],
            options=evaluation["options"]
        ), question=CHOOSE, other_bundle=first, set_aside=True,
        positive="汚れ"
    )
    numbers = [int(path.stem[-2:]) for path in
               Path(evaluation["path"], "images").iterdir()]
    chosen = [number for number in numbers if number % 2 == 1]
    for side in (view["measurement"], view["other"]["measurement"]):
        assert side["learned_checked"] is True
        assert not any(side["left_out"].values())
        assert side["unit"] == "件" and side["unknown_values"] == {}
        subject = side["subject"]
        assert subject["mask_classes"] == {"0": "背景", "1": "きず",
                                           "2": "汚れ"}
        assert subject["reading"]["positive"] == "2"
        assert subject["reading"]["targets"] == ["mask"]
        assert subject["reading"]["group_column"] == (
            "group" if grouped else None
        )
    assert view["measurement"]["metrics"][0]["value"] == pytest.approx(
        expected_iou(chosen)
    )
    assert view["other"]["measurement"]["metrics"][0]["value"] == 0
    assert view["answer"]["answer"] == "first"
    assert view["gap"]["value"] == pytest.approx(expected_iou(chosen))
    assert view["gap"]["notes"] == [] and view["gap_reason"] is None

    # 今のやり方と簡単なやり方は, 測れない理由を返す
    assert view["current"]["reason"] == mask_results.NO_CURRENT
    assert view["simple"]["reason"] == mask_results.NO_SIMPLE


def test_class_to_measure(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    測るクラスを名前でも領域の値でも選べて同じ結果になり, 選べなければ選べる
    クラスを並べて断ることを確かめる関数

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
    source = write_scenes(tmp_path / "写真", values=(1, 2))
    data = write_scenes(tmp_path / "新しい", 8, (1, 2), 100)
    two = add_masks(client, tmp_path, "2 つ", source, TWO)
    ids = [post(client, two, iou_of(data), positive=word)["measurement"]["id"]
           for word in ("きず", "1", "汚れ", "2")]
    assert ids[0] == ids[1] != ids[2] == ids[3]
    choices = "選べるのは きず (領域の値 1)、汚れ (領域の値 2) です。"
    for word in (None, "背景", "ひび"):
        assert choices in refused(client, two, iou_of(data), positive=word)

    # 測れない項目なら, クラスを選ぶようには言わない
    for metric in ("miou", "accuracy"):
        reason = refused(client, two, iou_of(data, metric))
        assert metric in reason and choices not in reason

    # クラスが 1 つなら省ける
    simple = write_scenes(tmp_path / "1 つの写真")
    one = add_masks(client, tmp_path, "1 つ", simple)
    alone = write_scenes(tmp_path / "1 つの新しい", 8, start=100)
    view = post(client, one, iou_of(alone), question=USABLE)
    assert view["measurement"]["subject"]["reading"]["positive"] == "1"
    assert view["measurement"]["metrics"][0]["value"] == pytest.approx(
        expected_iou(list(range(100, 108)))
    )
    assert view["answer"]["kind"] == "usable"

    # 数字の名前が別のクラスの値と同じでも, 選んだクラスを測る
    digits = add_masks(client, tmp_path, "数字", source, {1: "2", 2: "1"})
    view = post(client, digits, iou_of(data), positive="2",
                other_bundle=two)
    assert view["measurement"]["subject"]["reading"]["positive"] == "1"
    values = [side["metrics"][0]["value"] for side in (
        view["measurement"], view["other"]["measurement"]
    )]
    assert values[0] == values[1] == pytest.approx(
        expected_iou([100, 102, 104, 106])
    )


def test_groups_are_needed(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    まとまりごとに分けて学習したモデルは, 評価のデータにまとまりが無ければ
    断ることを確かめる関数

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
    source = write_scenes(tmp_path / "写真")
    bundle = add_masks(
        client, tmp_path, "前", source, split={**SPLIT, "method": "group"},
        groups={f"写真{number:02}": number // 3 for number in range(30)}
    )
    data = write_scenes(tmp_path / "新しい", 6, start=100)
    assert refused(client, bundle, iou_of(data)) == mask_results.NO_GROUPS
    groups = {f"写真{number}": number // 2 for number in range(100, 106)}
    view = post(client, bundle, iou_of(data, options={"groups": groups}))
    assert view["measurement"]["metrics"][0]["groups"] == 3


def data_in(root: Path, layout: str) -> tuple[Path, Path, dict[str, Any]]:
    """
    評価の画像と領域を, 置き方を変えて書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        inside (1 つのフォルダの中), images (画像のフォルダを渡し, 領域は隣),
        apart (別の場所の領域を設定で渡す), link (領域のフォルダがリンク)

    Returns
    ----------
    written: tuple[Path, Path, dict[str, Any]]
        渡す場所, 領域のフォルダ, 読み込みの設定
    """
    masks = root / "masks" if layout in ("inside", "images") else (
        root.with_name("別の場所")
    )
    write_scenes(root, 8, start=100, masks=masks)
    if layout == "link":
        os.symlink(masks, root / "masks")
    source = root / "images" if layout == "images" else root
    options = {"masks": str(masks)} if layout == "apart" else {}

    return source, masks, options


@pytest.mark.parametrize("layout", ["inside", "images", "apart", "link"])
def test_fixed_mask_is_measured_again(
    client: TestClient, tmp_path: Path, layout: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    領域だけを直したら, 前の結果を返さずに測り直すことと, 測っている間に領域
    が変わったら断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    layout: str
        画像と領域の置き方
    monkeypatch: pytest.MonkeyPatch
        測る関数の置き換え

    Returns
    ----------
    None
    """
    bundle = add_masks(client, tmp_path, "前",
                       write_scenes(tmp_path / "写真"))
    source, masks, options = data_in(tmp_path / "新しい", layout)
    evaluation = iou_of(source, options=options)
    before = post(client, bundle, evaluation)["measurement"]
    assert post(client, bundle, evaluation)["measurement"] == before

    def fix(number: int) -> None:
        truth = np.zeros((16, 20), dtype=np.uint8)
        truth[2:8, 2:8] = 1
        Image.fromarray(truth).save(masks / f"写真{number}.png")

    fix(101)
    after = post(client, bundle, evaluation)["measurement"]
    assert after["id"] != before["id"]
    assert after["metrics"][0]["value"] > before["metrics"][0]["value"]

    # 測っている間の変化 (前の番号に, 新しい領域の結果を残さない)
    original = ml_inference.measure_bundle

    def changing(*args: Any, **more: Any) -> dict[str, Any]:
        counted: dict[str, Any] = original(*args, **more)
        fix(103)

        return counted

    fix(102)
    monkeypatch.setattr(ml_inference, "measure_bundle", changing)
    assert refused(client, bundle, evaluation) == measure.CHANGED


def test_other_place_of_masks_is_read(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    行を外す前のデータが, 画像は同じで領域のフォルダだけ違っても, 別のデータ
    として測ることを確かめる関数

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
    source = write_scenes(tmp_path / "写真")
    first = add_masks(client, tmp_path, "前", source, works=False)
    second = add_masks(client, tmp_path, "次", source)
    data, masks, options = data_in(tmp_path / "新しい", "apart")
    whole = shutil.copytree(masks, tmp_path / "直す前")
    shutil.copy(whole / "写真100.png", whole / "写真101.png")
    view = post(
        client, second, iou_of(data, options=options), question=CHOOSE,
        other_bundle=first, whole_data={
            "source": str(data), "options": {"masks": str(whole)}
        }
    )
    assert view["whole"]["reason"] is None
    alone = post(client, first, iou_of(data, options={"masks": str(whole)}))
    assert view["whole"]["measurement"]["id"] == alone["measurement"]["id"]


@pytest.mark.parametrize("layout", ["inside", "images", "apart", "link"])
def test_notices_mask_changed_while_setting_aside(
    client: TestClient, tmp_path: Path, layout: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    取り分けている間に領域だけが変わっても, 書き出したものを消して断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    layout: str
        画像と領域の置き方
    monkeypatch: pytest.MonkeyPatch
        取り分ける関数の置き換え

    Returns
    ----------
    None
    """
    source, masks, options = data_in(tmp_path / "写真", layout)
    write_scenes(tmp_path / "写真", 30, masks=masks)
    bundle = add_masks(client, tmp_path, "前", tmp_path / "写真",
                       masks=masks)
    directory = tmp_path / "上" / "評価"
    status, found = call(client, bundle, source, directory, options=options)
    assert status == 200 and found["reason"] is None, found
    shutil.rmtree(directory.parent)
    original = ml_inference.set_aside_rows

    def changing(*args: Any) -> dict[str, Any]:
        result: dict[str, Any] = original(*args)
        shutil.copy(masks / "写真01.png", masks / "写真02.png")

        return result

    monkeypatch.setattr(ml_inference, "set_aside_rows", changing)
    status, found = call(client, bundle, source, directory, options=options)
    assert (status, found["detail"]) == (400, set_aside_module.CHANGED)
    assert not directory.parent.exists()


def test_undecided_folders_are_not_counted(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像と領域のフォルダが決まらないか, 知らない設定なら, 中のファイルを数え
    上げずに理由を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        フォルダの印を取る関数の置き換え

    Returns
    ----------
    None
    """
    source = write_scenes(tmp_path / "写真")
    bundle = add_masks(client, tmp_path, "前", source)
    (tmp_path / "空").mkdir()
    monkeypatch.setattr(set_aside_module, "folder_stamp", None)
    monkeypatch.setattr(measure, "folders_mark", None)
    for place, options, words in (
        (tmp_path / "空", {}, "画像と領域のフォルダが分かりません。"),
        (source, {"mask": "x"}, "使えない設定があります (mask)。"),
    ):
        status, found = call(client, bundle, place, tmp_path / "評価",
                             options=options)
        assert status == 400 and words in found["detail"]
        assert words in refused(client, bundle,
                                iou_of(place, options=options))


def compared(
    api: TestClient, first: str, second: str, data: Path,
    positive: Optional[str] = "きず"
) -> list[tuple[dict[str, Any], str, str]]:
    """
    2 つのモデルを, 相手を入れ替えても, 測ったときも, 後で番号からも比べる関数

    Parameters
    ----------
    api: TestClient
        クライアント
    first: str
        推論パッケージの id
    second: str
        もう 1 つの推論パッケージの id
    data: Path
        評価のデータ
    positive: Optional[str] = "きず"
        測るクラス

    Returns
    ----------
    views: list[tuple[dict[str, Any], str, str]]
        返ってきた中身と, 答えられない理由と, 差を求められない理由
    """
    views = []
    for bundle, other in ((first, second), (second, first)):
        view = post(api, bundle, iou_of(data), question=CHOOSE,
                    other_bundle=other, positive=positive)
        assert view["other"]["reason"] is None
        again = api.post("/api/measurements/answer", json={
            "question": CHOOSE, "measurement": view["measurement"]["id"],
            "other": view["other"]["measurement"]["id"]
        })
        assert again.status_code == 200, again.text
        views += [(one, one["answer_reason"], one["gap_reason"])
                  for one in (view, again.json())]

    return views


def test_uneven_classes_are_not_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    正解の領域に, 片方のモデルだけが学習したクラスがあるときは, 比べた値を
    出さずに理由を返し, 数える画素が同じなら比べることを確かめる関数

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
    one = add_masks(client, tmp_path, "前", write_scenes(tmp_path / "写真"))
    two = add_masks(client, tmp_path, "次",
                    write_scenes(tmp_path / "増やした写真", values=(1, 2)),
                    TWO)
    data = write_scenes(tmp_path / "混ざる", 8, (1, 2), 100)
    for view, *reasons in compared(client, one, two, data):
        assert view["answer"] is None and view["gap"] is None
        for reason in reasons:
            assert reason.startswith(
                "正解の領域に「汚れ」（領域の値 2）がありますが、「前」はこの"
                "クラスを学習していないので、"
            )
    old, new = (post(client, bundle, iou_of(data), positive="きず")
                ["measurement"] for bundle in (one, two))
    assert old["unknown_values"] == {"2": 4} and new["unknown_values"] == {}
    assert old["notes"] == [
        "正解の領域に、このモデルが学習していない値があります（値 2 が画像 4 "
        "件）。その画素は数えていません。"
    ]
    assert new["notes"] == []

    # 正解に増やしたクラスが無いか, どちらも学習していない値なら, 同じ画素を
    # 数えている
    for name, values in (("前からの", (1,)), ("無視", (1, 255))):
        data = write_scenes(tmp_path / name, 8, values, 100)
        for view, *reasons in compared(client, one, two, data):
            assert reasons == [None, None]
            assert view["answer"]["kind"] == "choose"
            assert view["gap"]["value"] == 0 and view["gap"]["notes"] == []
            for side in (view["measurement"], view["other"]["measurement"]):
                assert side["unknown_values"] == (
                    {} if values == (1,) else {"255": 4}
                )


def test_same_value_of_other_class_is_not_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    同じ領域の値が 2 つのモデルで別のクラスを指すなら比べずに理由を返し, 名前
    だけが違うなら知らせる文を添えて比べることを確かめる関数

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
    source = write_scenes(tmp_path / "写真")
    both = write_scenes(tmp_path / "増やした写真", values=(1, 2))
    data = write_scenes(tmp_path / "新しい", 8, start=100)
    one = add_masks(client, tmp_path, "前", source)
    moved = add_masks(client, tmp_path, "次", both, {1: "汚れ", 2: "きず"})
    for view, *reasons in compared(client, one, moved, data, "1"):
        assert view["answer"] is None and view["gap"] is None
        for reason in reasons:
            assert reason.startswith("領域の値 1 が、片方のモデルでは「")

    # 名前だけが違う. 名前を付けていなければ知らせない
    renamed = add_masks(client, tmp_path, "直した", source, {1: "傷"})
    for view, *_ in compared(client, one, renamed, data, "1"):
        assert view["gap"]["value"] == 0
        for notes in (view["gap"]["notes"], view["answer"]["limits"]):
            assert any("名前が、2 つのモデルで違います" in note
                       for note in notes)
    plain = add_masks(client, tmp_path, "名前なし", source, {1: "1"})
    for view, *_ in compared(client, one, plain, data, "1"):
        assert view["gap"]["value"] == 0 and view["gap"]["notes"] == []


def test_other_class_is_not_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べる相手が選んだクラスを答えないときと, 違うクラスを測った結果の番号を
    渡されたときに, 比べずに理由を返すことを確かめる関数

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
    one = add_masks(client, tmp_path, "前", write_scenes(tmp_path / "写真"))
    two = add_masks(client, tmp_path, "次",
                    write_scenes(tmp_path / "増やした写真", values=(1, 2)),
                    TWO)
    data = write_scenes(tmp_path / "新しい", 8, (1, 2), 100)
    view = post(client, two, iou_of(data), question=CHOOSE,
                other_bundle=one, positive="汚れ")
    assert view["other"] == {"measurement": None, "reason": (
        "比べる相手のモデルは「汚れ」（領域の値 2）を塗り分けないので、比べられ"
        "ません。相手が塗り分けるのは「きず」（領域の値 1）です。"
    )}
    assert view["answer"] is None and view["gap"] is None
    assert view["measurement"]["metrics"][0]["value"] is not None

    before = post(client, two, iou_of(data), positive="きず")
    view = post(client, two, iou_of(data), question=CHOOSE, positive="汚れ",
                other_measurement=before["measurement"]["id"])
    assert view["answer_reason"] == mask_results.OTHER_CLASS
    assert view["gap_reason"] == mask_results.OTHER_CLASS


def test_bundle_tells_its_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージの説明から, クラスの領域の値と名前が, 背景も入れて同じ順に
    分かることを確かめる関数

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
    source = write_scenes(tmp_path / "写真", values=(1, 2))
    named = add_masks(client, tmp_path, "前", source, TWO)
    # (名前を付けずに書き出したデータセット)
    plain = add_masks(client, tmp_path, "名前なし", source, TWO,
                      named=False)
    for bundle, names in ((named, ["背景", "きず", "汚れ"]),
                          (plain, ["0", "1", "2"])):
        view = client.get(f"/api/bundles/{bundle}").json()["description"]
        assert view["items"]["values"] == [0, 1, 2]
        assert view["output"]["classes"] == names
