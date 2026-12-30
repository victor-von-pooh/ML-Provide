"""
点群の 1 点ずつの値 (面の圧力や部位の番号など) を求めた結果を, 渡した点群の図の色分けで
見せるための API のテスト. 正解も渡した結果では, 正解と差も同じ図で見せる
"""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_eda import load_data
from test_formula_inputs import infer, map_spec
from test_formula_values import client, write_pictures

from ml_provide import point_views, previews
from ml_provide.point_views import number_counts, point_shape, point_view

# 1 件ずつの点の数 (2 件目の 3 点は, 位置が数でない) と, 学習でそろえる点の数
COUNTS, EVEN = [12, 40, 5, 97, 20, 31, 18, 25], 12
LOST = [6, 7, 30]

# 全ての点に答える部品のある版か
WHOLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("ml_eda.pointvalues", "ml_inference.point_answers")
)

# 点ごとの正解と比べる部品のある版か
COMPARED = importlib.util.find_spec("ml_inference.paired_scores") is not None

__all__ = ["client"]


def write_clouds(
    root: Path, shape: Optional[tuple[int, ...]] = None
) -> list[np.ndarray]:
    """
    点の数の違う点群と, 点と同じ順の値の配列を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    shape: Optional[tuple[int, ...]] = None
        1 点の値の形 (省くと, 値を書かない)

    Returns
    ----------
    clouds: list[np.ndarray]
        件ごとの点の位置
    """
    rng, clouds = np.random.default_rng(0), []
    (root / "shape").mkdir(parents=True)
    for index, count in enumerate(COUNTS):
        points = rng.uniform(-1, 1, (count, 3)).round(3)
        if index == 1:
            points[LOST] = np.nan
        np.savetxt(root / f"shape/{index:02}.xyz", points)
        clouds.append(points)
        if shape is not None:
            (root / "force").mkdir(exist_ok=True)
            np.save(root / f"force/{index:02}.npy",
                    rng.normal(size=(count, *shape)).astype("float32"))

    return clouds


def shown(
    monkeypatch: pytest.MonkeyPatch, root: Path, raw: np.ndarray,
    row: int = 1, part: Optional[int] = None, late: bool = False
) -> dict[str, Any]:
    """
    書いた点群を推論したデータとみなして, 1 件の点の位置と値を返す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え
    root: Path
        write_clouds の書いたディレクトリ
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測
    row: int = 1
        行の位置
    part: Optional[int] = None
        色分けに使う値の番号
    late: bool = False
        推論した後に, 点群を書き直したとみなすか

    Returns
    ----------
    view: dict[str, Any]
        point_view の値
    """
    data = load_data(root, loader="pointcloud")
    monkeypatch.setattr(point_views, "result_data", lambda *_: (data, None))
    meta = {"source_path": str(root), "point_shape": [*raw.shape[1:]],
            "created_at": f"{1999 if late else 2999}-01-01T00:00:00+00:00"}
    view = point_view(meta, data.frame, row, None, raw, part)

    return view


def read_target(
    dataset: Any, data: Any, row: int, truth: dict[str, Any], whole: bool
) -> np.ndarray:
    """
    ML-Inference の部品の代わりに, 書いた正解の値を読む関数

    Parameters
    ----------
    dataset: Any
        学習に使ったデータセット (使わない)
    data: Any
        推論したデータ
    row: int
        件の番号
    truth: dict[str, Any]
        正解の値の記録
    whole: bool
        渡した全ての点の値を読むか

    Returns
    ----------
    target: np.ndarray
        (点の数, 1 点の値の数) の値

    Raises
    ----------
    ValueError
        配列に数でない値がある場合
    """
    assert whole
    place = data.frame[truth["column"]].iloc[row]
    target: np.ndarray = np.load(Path(data.source["root"]) / place)
    if np.isnan(target).any():
        raise ValueError("数でない値があります。欠けた所を埋めてください。")

    return target


def compared(
    monkeypatch: pytest.MonkeyPatch, root: Path, raw: np.ndarray,
    side: str, part: Optional[int] = None, row: int = 1, **cells: Any
) -> dict[str, Any]:
    """
    正解も入ったデータを推論したとみなして, 1 件の点の位置と値を返す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え
    root: Path
        write_clouds の書いたディレクトリ
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測
    side: str
        色にするもの
    part: Optional[int] = None
        色分けに使う値の番号
    row: int = 1
        行の位置
    **cells: Any
        結果の表の, 全ての行に入れる値 (rmse や learned など)

    Returns
    ----------
    view: dict[str, Any]
        point_view の値
    """
    data = load_data(root, loader="pointcloud")
    # (点ごとの値の組を読まない版の ML-EDA でも確かめられるように, 列を足す)
    data.frame["force"] = [
        f"force/{index:02}.npy" for index in range(len(COUNTS))
    ]
    monkeypatch.setattr(point_views, "result_data", lambda *_: (data, None))
    monkeypatch.setattr(point_views, "TRUTH_READER", __name__)
    meta = {"source_path": str(root), "point_shape": [*raw.shape[1:]],
            "created_at": "2999-01-01T00:00:00+00:00",
            "formula": {"paired_truth": {"column": "force"}},
            "truth_metric": {"column": "force"}}
    bundle: Any = SimpleNamespace(dataset=None)
    view = point_view(meta, data.frame.assign(**cells), row, bundle, raw,
                      part, side)

    return view


def test_points_and_values_are_paired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    描く点の位置と値が同じ順に並び, 位置が数でない点は除いて数を伝える. 値の無い点は
    空で返し, 最小と最大に数えない. 点が多ければ, 位置と値を同じように間引く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    points = write_clouds(tmp_path)[1]
    values = np.arange(40, dtype="float32")[:, None] / 8
    values[[*LOST, 5]] = np.nan
    view = shown(monkeypatch, tmp_path, values)
    kept = np.setdiff1d(np.arange(40), LOST)
    assert np.allclose(view["points"], points[kept], atol=1e-4)
    assert view["values"] == [
        None if at == 5 else at / 8 for at in kept.tolist()
    ]
    assert (view["low"], view["high"]) == (0, 39 / 8)
    assert (view["total"], view["lost"], view["note"]) == (40, 3, None)
    assert view["labels"] is None

    monkeypatch.setattr(previews, "PREVIEW_POINTS", 10)
    thin = shown(monkeypatch, tmp_path, values)
    assert thin["values"] == [at / 8 for at in range(0, 40, 4)]
    assert np.allclose(thin["points"], points[::4], atol=1e-4)
    assert (thin["high"], thin["total"], thin["lost"]) == (39 / 8, 40, 3)


def test_one_of_many_values_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 点に 3 つの値があれば, 二乗の和の平方根か, 選んだ 1 つを返す. 複素数の値は大きさ
    で返し, そのことを伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_clouds(tmp_path)
    raw = np.tile([[3.0, 0.0, -4.0]], (COUNTS[0], 1))
    size = shown(monkeypatch, tmp_path, raw, row=0)
    assert {*size["values"]} == {5.0} and size["labels"] is None
    last = shown(monkeypatch, tmp_path, raw, row=0, part=2)
    assert {*last["values"]} == {-4.0}
    assert last["labels"] == [{"label": -4, "count": COUNTS[0]}]
    with pytest.raises(ValueError, match="1 点の値は 3 個なので"):
        shown(monkeypatch, tmp_path, raw, row=0, part=3)
    wave = shown(monkeypatch, tmp_path, raw[:, :1] * 1j + 4, row=0)
    assert {*wave["values"]} == {5.0}
    assert "大きさ (絶対値) で色分け" in wave["note"]


def test_changed_clouds_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論した後に点群が無くなるか, 点の数が変わると, 色分けせずに理由を返す. 書き直した
    だけなら, 同じ点群かを確かめられないことを伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_clouds(tmp_path)
    short = shown(monkeypatch, tmp_path, np.zeros((39, 1)))
    assert short["points"] is None and short["values"] == []
    assert "求めた値は 39 点分で、点群" in short["note"]
    late = shown(monkeypatch, tmp_path, np.zeros((40, 1)), late=True)
    assert len(late["points"]) == 37 and "書き換えられて" in late["note"]

    data = load_data(tmp_path, loader="pointcloud")
    os.remove(tmp_path / "shape/01.xyz")
    monkeypatch.setattr(point_views, "result_data", lambda *_: (data, None))
    gone = point_view({"source_path": str(tmp_path), "point_shape": []},
                      data.frame, 1, None, np.zeros((40, 1)), None)
    assert gone["points"] is None and "見つかりません" in gone["note"]


def test_truths_and_gaps_are_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正解は求めた値と同じ色の範囲で, 差は 0 が真ん中になる範囲で, 点の順に返す. 3 つの
    値をまとめると, 差の大きさになる. この件の誤差も, 選んだ値だけで数える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_clouds(tmp_path, (3,))
    truth = np.load(tmp_path / "force/01.npy")
    gap = np.random.default_rng(1).normal(size=truth.shape)
    raw = (truth + gap).astype("float32")
    raw[LOST] = np.nan
    kept = np.setdiff1d(np.arange(COUNTS[1]), LOST)
    views = {side: compared(monkeypatch, tmp_path, raw, side, 1)
             for side in ("prediction", "target", "diff")}
    for side, values in (("prediction", raw), ("target", truth),
                         ("diff", gap)):
        view = views[side]
        assert view["side"] == side and view["sides"] == [*views]
        assert np.allclose(view["values"], values[kept, 1], atol=1e-5)
        assert view["errors"]["rmse"] == pytest.approx(
            np.sqrt((gap[kept, 1] ** 2).mean()), rel=1e-4
        )
        assert (view["lost"], view["note"]) == (len(LOST), None)
    both = np.concatenate([raw[kept, 1], truth[kept, 1]])
    for side in ("prediction", "target"):
        assert views[side]["low"] == pytest.approx(both.min())
        assert views[side]["high"] == pytest.approx(both.max())
    largest = np.abs(gap[kept, 1]).max()
    assert views["diff"]["high"] == pytest.approx(largest, rel=1e-4)
    assert views["diff"]["low"] == -views["diff"]["high"]

    whole = compared(monkeypatch, tmp_path, raw, "diff", learned=True)
    sizes = np.linalg.norm(gap[kept], axis=1)
    assert np.allclose(whole["values"], sizes, atol=1e-5)
    assert (whole["low"], whole["high"]) == (0, pytest.approx(sizes.max()))
    assert whole["errors"]["mae"] == pytest.approx(
        np.abs(gap[kept]).mean(), rel=1e-4
    )
    assert "学習に使った件なので" in whole["note"]


def test_numbers_of_truths_share_the_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    求めた値も正解も種類の番号なら, 番号ごとの色にする. 片方だけなら, 同じ色の範囲で見
    比べられるように, 大きさのある値として扱う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_clouds(tmp_path, (1,))
    numbers = np.arange(COUNTS[0])[:, None] % 3.0
    np.save(tmp_path / "force/00.npy", numbers)
    same = compared(monkeypatch, tmp_path, numbers[::-1], "target", row=0)
    assert [item["label"] for item in same["labels"]] == [0, 1, 2]
    apart = compared(monkeypatch, tmp_path, numbers + 0.5, "target", row=0)
    assert apart["labels"] is None
    assert (apart["low"], apart["high"]) == (0, 2.5)


def test_truths_that_cannot_be_shown_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正解の無い件, 読めない正解, 推論した後に変わった正解は, 図の代わりに理由を返す. 求
    めた値はそのまま見せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_clouds(tmp_path, (1,))
    raw = np.zeros((COUNTS[0], 1), "float32")

    def told(**cells: Any) -> str:
        view = compared(monkeypatch, tmp_path, raw, "diff", row=0, **cells)
        assert view["points"] is None and view["values"] == []
        assert set(view["errors"].values()) == {None}
        plain = compared(monkeypatch, tmp_path, raw, "prediction", row=0,
                         **cells)
        assert plain["values"] == [0.0] * COUNTS[0]
        assert plain["note"] is None

        return str(view["note"])

    assert told(force=None) == "この件には正解がありません。"
    assert "誤差と合わないので" in told(rmse=99.0)
    assert "見つかりません" in told(force="force/09.npy")
    np.save(tmp_path / "force/00.npy", np.zeros((COUNTS[0], 2)))
    assert "形 12 x 2 が、求めた値の形 12 x 1 と違うので" in told()
    np.save(tmp_path / "force/00.npy", np.full((COUNTS[0], 1), np.nan))
    broken = told(rmse=0.5)
    assert "数でない値があります。" in broken and "欠けた所" not in broken
    assert "推論し直してください" in broken

    # 推論したときから読めない正解は, データを戻しても読めないので, 理由だけにする
    assert told().endswith("数でない値があります。")

    with pytest.raises(ValueError, match="見比べる正解がありません"):
        point_view({"point_shape": []}, None, 0, None, raw, None, "target")


def test_numbers_are_counted() -> None:
    """
    整数だけの値を種類の番号とみなして点の数を数え, 小数か, 番号の多い値は, 大きさのあ
    る値とする

    Returns
    ----------
    None
    """
    assert number_counts(np.array([2, 0, np.nan, 2])) == [
        {"label": 0, "count": 1}, {"label": 2, "count": 2}
    ]
    assert number_counts(np.array([1.0, 2.5])) is None
    assert number_counts(np.arange(51.0)) is None
    assert number_counts(np.array([np.nan])) is None


@pytest.mark.parametrize("parts, value, told", [
    (1, None, []), (3, None, [3]), (9, [3, 3], [3, 3]), (9, None, [9])
])
def test_shape_of_one_point(
    parts: int, value: Optional[list[int]], told: list[int]
) -> None:
    """
    点ごとの値で学習し, 学習の点と同じ数だけ並ぶ答えだけに, 1 点の値の形を返す

    Parameters
    ----------
    parts: int
        1 点に求める値の数
    value: Optional[list[int]]
        組の記録にある, 1 点の値の形
    told: list[int]
        返る形

    Returns
    ----------
    None
    """
    def made(**changes: Any) -> Any:
        record = {"column": "force", "along": "points", "value_shape": value}
        fields = {"kind": "pointcloud", "form": "array", "count": 512,
                  "align": True, **changes}
        return SimpleNamespace(
            kind=fields["kind"], form=fields["form"], dataset=SimpleNamespace(
                recipe={"materials": [{"kind": "array", "column": "force",
                                       "align": fields["align"]}]},
                info={"source": {"paired_arrays": [record]}, "splits": {
                    "train": {"rows": 9, "shape": [9, 512, 3]}
                }}
            ),
            info={"output": {"target_shape": [1, fields["count"], parts]}}
        )

    assert point_shape(made()) == told
    for changes in ({"kind": "array"}, {"form": "vector"}, {"count": 64},
                    {"align": False}):
        assert point_shape(made(**changes)) is None


def test_other_results_have_no_points(
    client: TestClient, tmp_path: Path
) -> None:
    """
    点群でないデータから配列を求めた結果には, 点の位置を返さない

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
    folder = write_pictures(tmp_path / "pictures", 6)
    result_id = infer(client, tmp_path, folder, map_spec((3, 8, 8)))
    place = f"/api/results/{result_id}"
    assert client.get(place).json()["point_shape"] is None
    refused = client.get(f"{place}/points/0")
    assert refused.status_code == 404
    assert "点群の点ごとの値の結果ではありません" in refused.text


@pytest.mark.skipif(not WHOLE, reason="点群の全ての点に答えられない版のため")
def test_answers_are_shown_on_the_given_cloud(
    client: TestClient, tmp_path: Path
) -> None:
    """
    点の数の違う点群を推論すると, 全ての点の位置と値が, 渡した点の順に返る. 行列の値で
    は, 選んだ行と列の値だけを返す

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
    clouds = write_clouds(tmp_path / "data", (3, 3))
    model = {
        "format_version": 1, "inputs": {"x": {"shape": [2, EVEN, 3]}},
        "nodes": {"line": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": 3, "out_features": 9}}},
        "outputs": {"out": "line"},
    }
    result_id = infer(client, tmp_path, tmp_path / "data", {
        "inputs": {"x": {"shape": [2, EVEN, 3], "dtype": "float32",
                         "source": "x"}},
        "models": {"g": {"spec": model, "inputs": ["x"]}},
        "outputs": {"value": {"shape": [2, EVEN, 9], "dtype": "float32"}},
    }, {"item_steps": [{"op": "sample_points", "points": EVEN}],
        "materials": [{"name": "force", "kind": "array", "column": "force"}]})
    place = f"/api/results/{result_id}"
    assert client.get(place).json()["point_shape"] == [3, 3]
    for row in (1, 3):
        path = tmp_path / "out.npy"
        path.write_bytes(client.get(f"{place}/artifacts/{row}/file").content)
        made, known = np.load(path), np.isfinite(clouds[row]).all(axis=1)
        view = client.get(f"{place}/points/{row}", params={"part": 5}).json()
        assert made.shape == (COUNTS[row], 9)
        assert np.allclose(view["points"], clouds[row][known], atol=1e-4)
        assert np.allclose(view["values"], made[known, 5], atol=1e-5)
        assert view["lost"] == (~known).sum() and view["shape"] == [3, 3]
        size = client.get(f"{place}/points/{row}").json()
        assert np.allclose(size["values"],
                           np.linalg.norm(made[known], axis=1), atol=1e-5)
    refused = client.get(f"{place}/points/1", params={"part": 9})
    assert refused.status_code == 400 and "1 点の値は 9 個" in refused.text


@pytest.mark.skipif(not (WHOLE and COMPARED),
                    reason="点ごとの正解と比べられない版のため")
def test_answers_are_compared_with_the_truths(
    client: TestClient, tmp_path: Path
) -> None:
    """
    学習で比べた値も入ったデータを推論すると, 正解と差も, 渡した点の順に返り, この件の誤
    差は結果の表と同じになる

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
    write_clouds(tmp_path / "data", (3,))
    model = {
        "format_version": 1, "inputs": {"x": {"shape": [2, EVEN, 3]}},
        "nodes": {"line": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": 3, "out_features": 3}}},
        "outputs": {"out": "line"},
    }
    result_id = infer(client, tmp_path, tmp_path / "data", {
        "inputs": {"x": {"shape": [2, EVEN, 3], "dtype": "float32",
                         "source": "x"}},
        "models": {"g": {"spec": model, "inputs": ["x"]}},
        "outputs": {"value": {"shape": [2, EVEN, 3], "dtype": "float32"}},
        "ui": {"paired_truth": {"data": "力", "compared": "差",
                                "source": "force"}},
    }, {"item_steps": [{"op": "sample_points", "points": EVEN}],
        "materials": [{"name": "force", "kind": "array", "column": "force"}]})
    learned = client.get(f"/api/results/{result_id}/points/0",
                         params={"side": "diff"}).json()
    assert "学習に使った件なので" in learned["note"]

    # 学習に使っていない, 値の違うデータ
    for path in (tmp_path / "data/force").iterdir():
        np.save(path, np.load(path) + 1)
    (tmp_path / "data").rename(tmp_path / "fresh")
    for path in (tmp_path / "fresh/shape").iterdir():
        np.savetxt(path, np.loadtxt(path) * 0.5)
    added = client.get(f"/api/results/{result_id}").json()["bundle_id"]
    done = client.post(f"/api/bundles/{added}/predict",
                       json={"source": str(tmp_path / "fresh")}).json()
    place = f"/api/results/{done['id']}"
    for row in client.get(f"{place}/rows").json()["rows"]:
        at = row["index"]
        truth = np.load(tmp_path / f"fresh/force/{at:02}.npy")
        made, target, diff = (client.get(
            f"{place}/points/{at}", params={"side": side, "part": 2}
        ).json() for side in ("prediction", "target", "diff"))
        kept = [index for index in range(COUNTS[at])
                if at != 1 or index not in LOST]
        assert np.allclose(target["values"], truth[kept, 2], atol=1e-5)
        assert np.allclose(diff["values"], np.subtract(
            made["values"], target["values"]
        ), atol=1e-5)
        whole = client.get(f"{place}/points/{at}").json()["errors"]["rmse"]
        assert whole == pytest.approx(row["rmse"], rel=1e-4)
        assert diff["note"] is None
