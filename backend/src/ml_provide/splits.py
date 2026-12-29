"""
学習の結果 (実験) から登録した推論パッケージの, 元のデータセットのテスト用の分割を
見つける

推論パッケージから実験 (run.json を持つディレクトリ), 実験の config.yaml の
data.dataset, その dataset.yaml の splits.test の順にたどる. 画面からは
場所を受け取らず, 推論でも同じ道で見つけ直す. 学習の後にデータセットを書き出し
直していると, テスト用の分割に学習に使った行が混ざるので, 学習のときのままかも
確かめる
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import yaml
from ml_inference.learned import LEARNED_FILE, read_learned_columns

from ml_provide.cache import read_bundle
from ml_provide.sentences import inner

LOGGER = logging.getLogger(__name__)

# 推論するデータに選べる分割の名前
TEST_SPLIT = "test"

# データセットが学習のときのままか. 順に, 学習のときのまま (テスト用の分割は
# 学習に使っていない行だけ), 学習の後に書き出し直した (学習に使った行が混ざって
# いるかもしれない), 学習に使った行の記録が無くて確かめられない
SPLIT_SAME = "same"
SPLIT_CHANGED = "changed"
SPLIT_UNKNOWN = "unknown"

# 行の記録 (LEARNED_FILE) の配列のうち, 学習用と検証用の行を決めるもの. ほかの
# 配列 (モデルが使う列だけの指紋など) は, 行が同じでも, 前処理や ML-EDA の版が
# 変わると変わるので比べない
ROW_ARRAYS = ("format_version", "columns", "train", "valid", "rows", "unique")

# 推論パッケージから実験までのディレクトリの数 (パッケージ自身, 親, その親. 学習の
# スクリプトは実験の中の inference に推論パッケージを作る)
RUN_LEVELS = 3

# 実験から上にプロジェクト (configs/default/train.yaml を持つ) を探す数
# の上限 (出力先からの名前/日付/時刻と少し深い置き方, 出力先の 1 つ)
PROJECT_LEVELS = 8

# 読む config.yaml, task.yaml, dataset.yaml の大きさの上限
MAX_YAML_BYTES = 1024 * 1024

# プロジェクトを見分けるファイル (ML-Found のプロジェクトの形)
PROJECT_MARKER = Path("configs") / "default" / "train.yaml"

# 推論できる推論パッケージの種類 (表と時系列のバージョン 1 のデータセットのパッケージ)
TABLE_KINDS = ("table", "timeseries")


def bundle_source(entry: dict[str, Any]) -> Path:
    """
    実験をたどる推論パッケージの場所を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    place: Path
        保存場所にコピーした推論パッケージはコピー元 (copied_from), 他は登録した場所
    """
    # コピーの元の実験の場所
    copied = entry.get("copied_from")
    place = Path(copied if isinstance(copied, str) else str(entry["path"]))

    return place


def find_run(bundle: Path) -> Optional[Path]:
    """
    推論パッケージを持つ実験のディレクトリを返す関数

    Parameters
    ----------
    bundle: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    run: Optional[Path]
        推論パッケージ自身か上の 2 つのうち, 普通のファイルの run.json を持つ最も
        近いディレクトリ (無ければ None)
    """
    # リンクの run.json の除外 (保存の保護の in_experiment は広く見る)
    resolved = bundle.resolve()
    for place in (resolved, *resolved.parents[:RUN_LEVELS - 1]):
        marker = place / "run.json"
        if marker.is_file() and not marker.is_symlink():
            return place

    return None


def find_project(run: Path) -> Optional[Path]:
    """
    実験を持つプロジェクトのディレクトリを返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    project: Optional[Path]
        上にたどって最初の, configs/default/train.yaml を持つディレクトリ
        (無ければ None)
    """
    # 上限の階層までの探索 (リンクの目印は除外)
    for place in run.parents[:PROJECT_LEVELS]:
        marker = place / PROJECT_MARKER
        if marker.is_file() and not marker.is_symlink():
            return place

    return None


def read_yaml(file: Path) -> Any:
    """
    大きさの上限の中の, 普通のファイルの YAML を読む関数

    Parameters
    ----------
    file: Path
        YAML のファイル

    Returns
    ----------
    data: Any
        読んだ中身 (無い, リンク, 普通でない, 大きすぎる, 読めない場合は
        None)
    """
    # リンクと大きなファイルの除外
    try:
        if file.is_symlink() or not file.is_file():
            return None
        if file.stat().st_size > MAX_YAML_BYTES:
            return None
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None

    return data


def recorded_dataset(run: Path) -> Optional[str]:
    """
    実験に記録した学習のデータセットの場所を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    place: Optional[str]
        config.yaml の data.dataset (無ければ task.yaml の dataset.path.
        書いた文字のまま. どちらも無ければ None)
    """
    # 学習に使った config の値の優先
    config = read_yaml(run / "config.yaml")
    data = config.get("data") if isinstance(config, dict) else None
    place = data.get("dataset") if isinstance(data, dict) else None
    if isinstance(place, str) and place.strip():
        return place
    task = read_yaml(run / "task.yaml")
    dataset = task.get("dataset") if isinstance(task, dict) else None
    place = dataset.get("path") if isinstance(dataset, dict) else None
    if isinstance(place, str) and place.strip():
        return place

    return None


def inside(place: Path, root: Path) -> bool:
    """
    リンクをたどった後の場所が, ディレクトリの中かを返す関数

    Parameters
    ----------
    place: Path
        確かめる場所
    root: Path
        ディレクトリ (たどった後の場所)

    Returns
    ----------
    result: bool
        中なら True
    """
    # たどった後の場所での比べ
    result = place.resolve().is_relative_to(root)

    return result


def dataset_root(run: Path) -> tuple[Optional[Path], Optional[str]]:
    """
    実験の学習に使ったデータセットの場所を, プロジェクトの中から見つける関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    found: tuple[Optional[Path], Optional[str]]
        データセットのたどった後の場所と, 見つからない理由 (片方は None. 場所に
        データセットがあるかは確かめない)
    """
    written = recorded_dataset(run)
    if written is None:
        return None, (
            "実験の config.yaml に学習のデータセット (data.dataset) が"
            "ありません。"
        )
    project = find_project(run)
    if project is None:
        return None, "実験がある学習のプロジェクトが見つかりません。"

    # データセットはプロジェクトの中だけ (書いた場所の .. やリンクで外を
    # 指すものは選ばない)
    project = project.resolve()
    place = Path(written).expanduser()
    root = (place if place.is_absolute() else project / place).resolve()
    if not root.is_relative_to(project):
        return None, (
            "学習のデータセットが学習のプロジェクトの外を指すので選べません。"
        )

    return root, None


def split_bundle(path: Path) -> Optional[str]:
    """
    推論パッケージが分割を推論できるパッケージかを確かめる関数

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    reason: Optional[str]
        推論できなければ理由 (できれば None)
    """
    # 表と時系列のバージョン 1 のデータセットの列の推論パッケージだけ (推論のときは
    # ML-Inference も確かめる)
    try:
        bundle = read_bundle(str(path))
    except Exception:
        return "推論パッケージを読めません。"
    special = (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise
    )
    if special or bundle.kind not in TABLE_KINDS:
        return "テスト用の分割を選べるのは表と時系列の推論パッケージだけです。"

    return None


def split_state(dataset: Path, copied: Path) -> str:
    """
    データセットが, 推論パッケージを作った学習のときのままかを返す関数

    同じ場所へ書き出し直すと, 学習に使った行がテスト用の分割に移ることがある.
    書き出した時刻と, 学習用と検証用に入った行の記録 (LEARNED_FILE の
    ROW_ARRAYS) を, 推論パッケージの中の写しと比べる

    Parameters
    ----------
    dataset: Path
        学習のデータセットのディレクトリ
    copied: Path
        推論パッケージの中の, データセットの説明と行の記録の写し

    Returns
    ----------
    state: str
        SPLIT_SAME, SPLIT_CHANGED, SPLIT_UNKNOWN のどれか. 書き出し直していても,
        学習用と検証用の行が同じなら SPLIT_SAME (値の種類が少なくて記録で行を
        見分けられない表は, 行が替わっても記録が同じになりうるので
        SPLIT_CHANGED). どちらかに記録が無いか, 読めなければ SPLIT_UNKNOWN
    """
    files = [place / LEARNED_FILE for place in (dataset, copied)]
    if not all(file.is_file() for file in files):
        return SPLIT_UNKNOWN
    # (ML-EDA は, 中身が全て同じ書き出し直しでは時刻を前のままにする)
    times = [
        info.get("created_at") if isinstance(info, dict) else None
        for info in (
            read_yaml(place / "dataset.yaml") for place in (dataset, copied)
        )
    ]
    if times[0] is not None and times[0] == times[1]:
        return SPLIT_SAME
    try:
        with (
            np.load(files[0], allow_pickle=False) as now,
            np.load(files[1], allow_pickle=False) as before
        ):
            names = [
                {name for name in stored.files if name in ROW_ARRAYS}
                for stored in (now, before)
            ]
            same = names[0] == names[1] and all(
                np.array_equal(now[name], before[name]) for name in names[0]
            )
        telling = read_learned_columns(copied) is not None
    except Exception as error:
        # 型だけをログに (中身はユーザーのデータの値を含みうる)
        LOGGER.info(
            "学習に使った行の記録を読めません: %s", type(error).__name__
        )
        return SPLIT_UNKNOWN
    state = SPLIT_SAME if same and telling else SPLIT_CHANGED

    return state


def search_test_split(entry: dict[str, Any]) -> dict[str, Any]:
    """
    推論パッケージの元のデータセットのテスト用の分割を見つける関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    found: dict[str, Any]
        split (分割の名前. 見つからなければ None), dataset (データセット
        のたどった後の場所), rows (分割の行の数), state (split_state),
        experiment (実験の場所), reason (見つからない理由. 見つかれば None)
    """
    # 推論パッケージ, 実験, プロジェクトの順
    found: dict[str, Any] = {
        "split": None, "dataset": None, "rows": None, "state": None,
        "experiment": None, "reason": None,
    }
    reason = split_bundle(Path(str(entry["path"])))
    if reason:
        found["reason"] = reason
        return found
    run = find_run(bundle_source(entry))
    if run is None:
        found["reason"] = "学習の結果 (実験) の中の推論パッケージではありません。"
        return found
    found["experiment"] = str(run)
    root, found["reason"] = dataset_root(run)
    if root is None:
        return found
    info = read_yaml(root / "dataset.yaml")
    if not isinstance(info, dict):
        found["reason"] = (
            "学習のデータセットの dataset.yaml を読めません。"
        )
        return found
    if info.get("format_version") != 1:
        found["reason"] = (
            "テスト用の分割を選べるのはバージョン 1 のデータセットだけです。"
        )
        return found

    # 分割のファイルはデータセットの中の普通のファイル
    splits = info.get("splits")
    test = splits.get(TEST_SPLIT) if isinstance(splits, dict) else None
    if not isinstance(test, dict):
        test = {}
    file = test.get("file")
    if not isinstance(file, str) or not file:
        found["reason"] = "学習のデータセットにテスト用の分割がありません。"
        return found
    relative = Path(file)
    if relative.is_absolute() or ".." in relative.parts or not inside(
        root / relative, root
    ) or not (root / relative).is_file():
        found["reason"] = "テスト用の分割のファイルを読めません。"
        return found
    rows = test.get("rows")
    counted = isinstance(rows, int) and not isinstance(rows, bool)
    found.update(split=TEST_SPLIT, dataset=str(root),
                 rows=rows if counted else None,
                 state=split_state(root, Path(str(entry["path"])) / "dataset"))

    return found


def split_source(entry: dict[str, Any], name: str) -> dict[str, str]:
    """
    推論に渡す分割の辞書を, 推論パッケージから見つけ直して返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    name: str
        画面で選んだ分割の名前

    Returns
    ----------
    source: dict[str, str]
        ML-Inference の分割の入力 ({"dataset": 場所, "split": 名前})

    Raises
    ----------
    ValueError
        選べない名前と, 見つからない場合 (理由付き)
    """
    # 画面からは名前だけ (場所は受け取らない)
    if name != TEST_SPLIT:
        raise ValueError(f"選べる分割は {TEST_SPLIT} だけです。")
    found = find_test_split(entry)
    if found["split"] is None:
        raise ValueError(str(found["reason"]))
    source = {"dataset": str(found["dataset"]), "split": TEST_SPLIT}

    return source


def result_source(
    meta: dict[str, Any], entry: Optional[dict[str, Any]]
) -> Optional[Union[Path, dict[str, str]]]:
    """
    結果を読み直すときの入力を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        結果の result.yaml
    entry: Optional[dict[str, Any]]
        結果の推論パッケージの登録 (登録が無ければ None)

    Returns
    ----------
    source: Optional[Union[Path, dict[str, str]]]
        分割の結果は ML-Inference の分割の辞書 ({"dataset": 場所,
        "split": 名前}), 他は入力のファイルの場所 (無ければ None)

    Raises
    ----------
    ValueError
        分割の結果で, 推論パッケージが登録されていない場合, パッケージの実験から分割を
        見つけ直せない場合 (データセットが消えたなど), 見つけ直した分割が
        記録と違う場合 (理由付き)
    """
    # 分割は推論と同じ道で推論パッケージの実験から見つけ直し, 記録と同じときだけ
    # (記録した場所をそのまま読まず, 実験が指すデータセットの変化にも
    # 気づくため)
    split = meta.get("split")
    if isinstance(split, dict):
        if entry is None:
            raise ValueError(
                "推論パッケージが登録されていないので、記録した分割をその推論パッケージの実験から"
                "バックテストできません。"
            )
        found = find_test_split(entry)
        if found["split"] is None:
            raise ValueError(
                "記録した分割のデータセットを推論パッケージの実験から見つけられません "
                f"({found['reason']})。"
            )
        if found["dataset"] != split.get("dataset") or (
            found["split"] != split.get("name")
        ):
            raise ValueError(
                "推論パッケージの実験が指すデータセットが推論したときの分割の"
                "データセットと違います。分割を選んで推論し直してください。"
            )
        source: Union[Path, dict[str, str]] = {
            "dataset": str(found["dataset"]), "split": str(found["split"])
        }
        return source
    path = meta.get("source_path")
    if isinstance(path, str) and Path(path).exists():
        return Path(path)

    return None


def find_test_split(entry: dict[str, Any]) -> dict[str, Any]:
    """
    推論パッケージの元のデータセットのテスト用の分割を見つけ, たどれない場所を理由に
    する関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    found: dict[str, Any]
        search_test_split の値. 場所をたどれない場合 (~ のユーザーが無い,
        リンクの輪, NUL の字, 読む権限が無いなど) は split を空にし理由
    """
    # 記録の値 1 つで推論パッケージの画面が止まらないように, 理由にして返す
    try:
        found = search_test_split(entry)
    except (OSError, RuntimeError, ValueError) as error:
        found = {
            "split": None, "dataset": None, "rows": None, "state": None,
            "experiment": None,
            "reason": f"学習のデータセットの場所をたどれません ({inner(error)})。",
        }

    return found


def split_key(meta: dict[str, Any]) -> Optional[str]:
    """
    結果の入力の分割を, 比べるための文字にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        結果の result.yaml

    Returns
    ----------
    key: Optional[str]
        分割の結果は「データセットの場所 の 名前」, 他と記録の欠けた結果は
        None
    """
    # 同じデータセットの同じ分割なら同じ入力
    split = meta.get("split")
    if not isinstance(split, dict):
        return None
    place, name = split.get("dataset"), split.get("name")
    if not isinstance(place, str) or not isinstance(name, str):
        return None
    key = f"{place} の {name}"

    return key
