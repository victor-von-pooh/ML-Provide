"""
数値の配列の推論パッケージの結果で, 1 件ごとの入力, 正解, 予測, 差を, 画面で
並べて描く形にする関数

予測は ML-Inference が結果の artifacts/ に書いた npy. 入力と正解は, 結果に
記録した推論したデータの場所 (source_path) の中だけを, 推論のときと同じ
読み込みで読む. 読めないものがあっても止めず, あるものだけと理由を返す
"""
import math
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_inference
import numpy as np
from ml_eda.frames import frame_file
from ml_eda.materials import material_root, read_material
from ml_eda.media import METADATA_TABLE
from ml_eda.paired import is_written
from ml_inference.arrays import array_errors, output_first
from ml_inference.truth import on_learned_grid

from ml_provide.array_view import PARTS, array_view
from ml_provide.briefs import uncompared_reason
from ml_provide.given_sides import used_partner
from ml_provide.item_lengths import answered_part, own_part, part_note
from ml_provide.sentences import inner
from ml_provide.sounds import channel_names, read_waves
from ml_provide.value_units import UNSCALED_WHY

# データの場所の外を指すリンクも読む設定. 結果の画面では使わない (推論した
# データの場所の外を読まないため)
FOLLOW_LINKS = "follow_links"

# 読んだデータを使い回すかを決める, フォルダの中の更新時刻を見る場所
WATCHED = ("inputs", "targets", METADATA_TABLE)

# 推論のときに数えた誤差と, 今読んだ正解との誤差を同じとみなす幅 (割合)
SAME_ERROR = 1e-3

# 推論のときの値の範囲と, 今読んだ配列の値の範囲を同じとみなす幅 (値の
# 大きさに対する割合). 同じ配列なら float32 の丸めの分しか違わない
SAME_RANGE = 1e-5

# 1 つのファイルに何件も並べた配列の, 件の番号 (flow.npy[3] など)
ITEM_NUMBER = re.compile(r"\[\d+\]$")

# 1 件に使う配列をまとめたファイルの拡張子. 件の場所は run_000.npz/force の形
PACKED_SUFFIX = ".npz"

# 画像の場所の列 (path) が無いロボットの記録で, 件を見分ける列. 何回目の記録の何行
# 目か
RECORDED = ("episode", "frame")

# 図にできる入力の種類と, 理由の文での呼び方. 正解と予測は, どの種類の入力でも
# 数値の配列
DRAWN = {"array": "配列", "image": "画像", "audio": "音声"}

# 画像と音のチャンネルの名前 (チャンネルの数ごと. 無い数は番号で見せる)
CHANNEL_NAMES = {
    "image": {1: ["明るさ"], 3: ["赤", "緑", "青"],
              4: ["赤", "緑", "青", "不透明度"]},
    "audio": {2: ["左", "右"]},
}

# 16 ビットと小数の画像を, 縮めずに元の数で使う, ML-EDA の手順
NUMBER_STEP = "raw_values"

# 縮めずに見せる画像の, 1 つだけのチャンネルの名前
RAW_NAMES = ["ファイルに入っている数"]

# 1 件の値が結果の表の行にそのまま残る入力の種類と, 文での呼び方
ROW_KINDS = {
    "table": "表の行", "timeseries": "表の行", "points": "座標の表の行",
    "text": "文",
}

# 長い音の図の描き方の断り
OUTLINED = (
    "長い音の波形は、短い区間ごとの一番小さい値と一番大きい値を結んで描いて"
    "います。"
)

# 図にできない入力の断り
UNDRAWN = "この件の入力は{name}なので、図にしていません。"
IN_ROWS = "値は「詳しく見る」の中の表で見られます。"

# 1 件の誤差の名前 (ML-Inference の array_errors が返すもの)
ERROR_NAMES = ("rmse", "mae", "relative_l2")

# 推論した後にデータが変わったので並べない理由 ({what} は入力か正解)
CHANGED = (
    "推論した後に{what}のデータが変わったので、並べていません。今のデータで"
    "見るには、推論し直してください。"
)

# 推論した後にファイルが書き換えられ, 同じ配列かを確かめられないときの断り
REWRITTEN = (
    "推論した後にこのファイルが書き換えられています。{what}が推論したときと"
    "同じかは確認できません。推論し直すと、今のデータで見られます。"
)

# 推論した後にデータが変わって読めないときに, 次にすること
RESTORE = "推論したときのデータに戻すか、今のデータで推論し直してください。"

# 読めない理由の文のうち, 直し方の案内の文に入る言葉. 案内は推論する前の
# データの直し方で, 結果の画面に無い欄を指すこともあるので出さない
ADVICE = ("ください", "保存し直しても")

# 推論した後に, 正解のデータが実数と複素数で変わったので並べない理由
OTHER_KIND = (
    "正解の配列 {given} は{theirs}で、予測は{ours}なので、並べられません "
    "(推論した後にデータが変わった可能性があります)。"
)

# 元の単位の値でない予測から, 正解との差を出さない理由 ({why} は
# UNSCALED_WHY)
UNSCALED_DIFF = (
    "{why}ので、正解とは色の範囲を合わせず、差も出していません。"
)

# 書いた式で求めた値の結果で, 正解を並べない断り. 形が正解と同じでも, 正解と別の
# ものを求めていることがあるので, 学習で正解とそのまま比べた値のほかは, 正解を渡し
# ていても比べない
FORMULA_ITEM = (
    "この推論パッケージでは正解と比べないので、入力と予測だけを並べています。"
)

# 学習に使った件の差に添える断り
LEARNED_NOTE = (
    "この件は学習に使った件なので、学習に使っていない件より外れが小さく出る"
    "ことがあります。"
)

# 最後に読んだデータ 1 つ (目印と中身). 件やチャンネルを替えるたびに, 大きな
# ファイルを読み直さないため
LOADED: dict[str, tuple[Any, ml_eda.Data]] = {}
LOCK = threading.Lock()


def without_errors(frame: Any, meta: dict[str, Any]) -> Any:
    """
    元の単位の値でない配列の結果の予測の表から, 正解との誤差の列を除く関数

    元の単位の値でない予測を元の単位の正解と比べた誤差は, 大きさも順番も
    意味が無い. 画面の表, 並べ替え, 書き出す CSV のどれにも出さないため.
    誤差の列を残していた前の結果を開くときにも除く

    Parameters
    ----------
    frame: Any
        予測の表 (pd.DataFrame)
    meta: dict[str, Any]
        result.yaml の中身 (value_unit は予測の値の単位. 持たない前の結果は,
        with_value_unit で足してから渡す)

    Returns
    ----------
    result: Any
        誤差の列の無い表 (他の列はそのまま). 他の結果の表は元のまま
    """
    if str(meta.get("value_unit")) not in UNSCALED_WHY:
        return frame
    channels = (meta.get("output_array") or {}).get("channels") or []
    names = {
        name for metric in ERROR_NAMES
        for name in (metric, *(f"{metric}:{item}" for item in channels))
    }
    result = frame.drop(columns=[
        name for name in frame.columns if name in names
    ])

    return result


def source_stamp(source: Path) -> tuple[Any, ...]:
    """
    推論したデータの場所の, 更新時刻と大きさの目印を返す関数

    Parameters
    ----------
    source: Path
        ファイルかフォルダ

    Returns
    ----------
    stamp: tuple[Any, ...]
        場所と, その下の見る場所 (WATCHED) の更新時刻と大きさ
    """
    # フォルダの 1 件ずつのファイルは, 開くたびに読むので見ない
    places = [source, *(source / name for name in WATCHED)]
    stamp = tuple(
        (str(place), place.stat().st_mtime_ns, place.stat().st_size)
        for place in places if place.exists()
    )

    return stamp


def loaded_data(
    bundle: ml_inference.Bundle, source: Path, options: dict[str, Any]
) -> ml_eda.Data:
    """
    推論したデータを, 推論のときと同じ読み込みで読む関数 (最後に読んだ 1 つは
    使い回す)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論した推論パッケージ
    source: Path
        推論したデータの場所
    options: dict[str, Any]
        推論のときの読み込みの設定

    Returns
    ----------
    data: ml_eda.Data
        読んだデータ
    """
    # 同じデータを同時に 2 度読まないように, 読み終わるまで待つ
    key = (str(bundle.path), source_stamp(source), repr(sorted(
        options.items()
    )))
    with LOCK:
        kept = LOADED.get("last")
        if kept is not None and kept[0] == key:
            return kept[1]
        LOADED.clear()
        data: ml_eda.Data = ml_inference.read_source(bundle, source, options)
        LOADED["last"] = (key, data)

    return data


def opened_source(source: Path) -> Path:
    """
    HDF5 なら, 同じ中身の .npz に広げた場所を返す関数

    推論は, HDF5 を .npz に広げて読む. 結果の表にある件の場所 (demo_0.npz/obs など)
    は, 広げた後の名前なので, 件のファイルは広げた場所で探す

    Parameters
    ----------
    source: Path
        推論したデータの場所

    Returns
    ----------
    place: Path
        広げた .npz か, .npz を並べたフォルダ (HDF5 でないか, HDF5 を広げない ML-EDA
        なら, 渡した場所)

    Raises
    ----------
    ValueError
        HDF5 を読めない場合
    """
    opening = getattr(ml_eda, "open_hdf5", None)
    if opening is None:
        return source
    place: Path = opening(source)[0]

    return place


def item_file(place: Path) -> Path:
    """
    1 件の場所から, その件の入っているファイルの場所を返す関数

    Parameters
    ----------
    place: Path
        件の場所 (動画の中の時刻, parquet の中の行, ファイルの中の件の番号が付く
        ことがある. 1 件を 1 つの .npz に入れたデータでは, .npz の中の配列の場所)

    Returns
    ----------
    file: Path
        ファイルの場所
    """
    file: Path = frame_file(place)
    # 名前が [3] で終わるファイルそのものは, そのまま使う
    if not file.exists():
        file = file.with_name(ITEM_NUMBER.sub("", file.name) or file.name)
    if not file.exists():
        # .npz の中の配列なら, その .npz
        file = next((
            pack for pack in file.parents
            if pack.suffix.lower() == PACKED_SUFFIX and pack.is_file()
            and ".." not in file.relative_to(pack).parts
        ), file)

    return file


def inside_source(source: Path, given: str) -> bool:
    """
    1 件の場所が, 推論したデータの場所の中かを返す関数

    Parameters
    ----------
    source: Path
        推論したデータの場所
    given: str
        結果の表の path か正解の列の値. フォルダを推論した結果は, フォルダ
        からの場所 (ロボットの記録では, 動画の中の時刻か parquet の中の行, 何件
        も並べた配列では件の番号も付く). ファイルを推論した結果は, ファイルの中
        の件の名前 (x[3] など)

    Returns
    ----------
    inside: bool
        フォルダでは, リンクと .. を解決した後もフォルダの中のファイルなら
        True. ファイルでは, そのファイルだけを読むので常に True
    """
    try:
        root = opened_source(source).resolve()
        if not root.is_dir():
            return True
        path: Path = item_file(root / given).resolve()
        inside = path.is_relative_to(root) and path.is_file()
    except (OSError, ValueError):
        inside = False

    return inside


def in_pack(source: Path, given: str) -> bool:
    """
    組の相手の場所が, 推論に渡した 1 つの .npz の中の配列かを返す関数

    Parameters
    ----------
    source: Path
        推論したデータの場所
    given: str
        結果の表の, 組の相手の列の値 (membrane.npz/heat[3] か run_000.npz/heat)

    Returns
    ----------
    inside: bool
        渡したものが .npz で, 場所がその中なら True
    """
    source = opened_source(source)
    packed: bool = source.suffix.lower() == PACKED_SUFFIX and (
        source.is_file() and item_file(source.parent / given) == source
    )

    return packed


def cell_text(frame: Any, column: Optional[str], row: int) -> str:
    """
    結果の表の 1 つの欄を文字にする関数

    Parameters
    ----------
    frame: Any
        結果の予測の表 (pd.DataFrame)
    column: Optional[str]
        列の名前 (None か表に無い列は空)
    row: int
        行の位置

    Returns
    ----------
    text: str
        欄の文字 (欠けた値は空)
    """
    if column is None or column not in frame.columns:
        return ""
    value = frame[column].iloc[row]
    text = "" if value is None or value != value else str(value)

    return text


def item_name(frame: Any, row: int) -> Optional[str]:
    """
    結果の件の名前を返す関数

    Parameters
    ----------
    frame: Any
        結果の予測の表 (pd.DataFrame)
    row: int
        行の位置

    Returns
    ----------
    name: Optional[str]
        渡したファイルの場所. ロボットの記録なら, 何回目の何行目か. どちらも無
        ければ None
    """
    cells = [cell_text(frame, column, row) for column in RECORDED]
    name = cell_text(frame, "path", row)
    if not name and all(cells):
        name = "、".join(
            f"{column} {cell}" for column, cell in zip(
                RECORDED, cells, strict=True
            )
        )

    return name or None


def happened(error: Exception) -> str:
    """
    読めない理由の文から, 直し方の案内を除いて, 起きたことだけを返す関数

    Parameters
    ----------
    error: Exception
        データを読んだときのエラー

    Returns
    ----------
    text: str
        起きたことの文 (案内しか無ければ空)
    """
    text = "".join(
        f"{sentence}。" for sentence in inner(error).split("。")
        if not any(word in sentence for word in ADVICE)
    )

    return text


def rewritten(meta: dict[str, Any], source: Path, given: str) -> bool:
    """
    1 件の入ったファイルが, 推論した後に書き換えられたかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (created_at は結果を作った時刻)
    source: Path
        推論したデータの場所
    given: str
        1 件の場所 (フォルダを推論した結果はフォルダからの場所)

    Returns
    ----------
    changed: bool
        ファイル (フォルダなら, その件のファイル) の更新時刻が, 結果を
        作った時刻より新しければ True. どちらかの時刻が分からなければ False
    """
    path = item_file(source / given) if source.is_dir() else source
    try:
        made = datetime.fromisoformat(str(meta.get("created_at")))
        changed = path.stat().st_mtime > made.timestamp()
    except (ValueError, OSError):
        return False

    return changed


def result_data(
    meta: dict[str, Any], bundle: Optional[ml_inference.Bundle], what: str
) -> tuple[Optional[ml_eda.Data], Optional[str]]:
    """
    結果に記録した場所から, 推論したデータを読む関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (source_path と options)
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ (登録から外したか読めなければ None)
    what: str
        理由の文での呼び方 (「入力」か「正解」)

    Returns
    ----------
    found: tuple[Optional[ml_eda.Data], Optional[str]]
        読んだデータと, 読めなければその理由 (画面に出す文)
    """
    source = meta.get("source_path")
    if not source:
        return None, (
            f"推論したデータの場所が記録に無いので、{what}を出せません。"
            "見るには、推論し直してください。"
        )
    place = Path(str(source)).expanduser()
    if not place.exists():
        return None, (
            f"推論したデータ {source} が見つからないので、{what}を出せません "
            "(動かしたか消した可能性があります)。元の場所に戻すか、今の"
            "データで推論し直してください。"
        )
    if bundle is None:
        return None, (
            "推論パッケージが登録に無いか、読めないので、推論のときと同じ"
            f"読み方で{what}を読めません。見るには、推論パッケージを登録し"
            "直してから、推論し直してください。"
        )
    options = {
        key: value for key, value in (meta.get("options") or {}).items()
        if key != FOLLOW_LINKS
    }
    try:
        data = loaded_data(bundle, place, options)
    except Exception as error:
        return None, (
            f"推論したデータから{what}を読めません。{happened(error)}"
            f"{RESTORE}"
        )

    return data, None


def undrawn_reason(kind: str) -> Optional[str]:
    """
    入力を図にできない種類の推論パッケージなら, その理由を返す関数

    Parameters
    ----------
    kind: str
        推論パッケージのデータの種類

    Returns
    ----------
    reason: Optional[str]
        画面に出す文 (図にできる種類は None)
    """
    if kind in DRAWN:
        return None
    names = {
        **ml_eda.KIND_NAMES, **ml_inference.BUNDLE_KIND_NAMES, **ROW_KINDS
    }
    reason = UNDRAWN.format(name=names.get(kind, kind))
    if kind in ROW_KINDS:
        reason += IN_ROWS

    return reason


def as_channels(kind: str, item: Any) -> np.ndarray:
    """
    読んだ 1 件を, 図にする (チャンネル, 空間...) の配列にする関数

    Parameters
    ----------
    kind: str
        データの種類 (DRAWN のどれか)
    item: Any
        ML-EDA の load_item の値 (画像は (高さ, 幅) か (高さ, 幅, 色), 音は
        (サンプル, チャンネル) の samples を持つ辞書, 数値の配列はそのまま)

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列. 16 ビットと小数の画像では, ファイルに入っている
        数
    """
    if kind == "audio":
        return np.asarray(item["samples"]).T
    # 深度などの画像の画素は, 0 から 255 に縮めてある. 元の数は別に持つ
    numbers = getattr(item, "numbers", None)
    array = np.asarray(item if numbers is None else numbers)
    if kind == "image":
        array = np.moveaxis(np.atleast_3d(array), -1, 0)

    return array


def number_step(
    bundle: ml_inference.Bundle, partner: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    深度などの画像を元の数で使う手順の設定を, 学習に使ったデータのレシピから返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    partner: Optional[dict[str, Any]] = None
        組の相手の入力データ (None なら, 件のファイル)

    Returns
    ----------
    step: dict[str, Any]
        scale (元の数に掛ける数) と missing (測れなかった所の印) を持つ手順. 使ってい
        なければ空
    """
    recipe = getattr(bundle.dataset, "recipe", None) or {}
    part = recipe if partner is None else next((
        item for item in recipe.get("materials") or []
        if item.get("column") == partner["column"]
    ), {})
    step: dict[str, Any] = next((
        item for item in part.get("item_steps") or []
        if item.get("op") == NUMBER_STEP
    ), {})

    return step


def item_input(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle],
    partner: Optional[dict[str, Any]] = None
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    結果の行の, 推論した入力の配列を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: Any
        結果の予測の表 (path の列か, ロボットの記録ならカメラの列に, 入力の場所)
    row: int
        行の位置 (表の中にあること)
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ
    partner: Optional[dict[str, Any]] = None
        組の相手の入力データ (name, kind と, 場所を書いた列 column. None なら, 件のファイ
        ル)

    Returns
    ----------
    found: tuple[Optional[np.ndarray], Optional[str]]
        (チャンネル, 空間...) の元の単位の入力 (組の相手の配列は, ファイルに入っている
        形のまま. 画像の測れなかった所の印は NaN) と, 出せなければその理由. 出せても,
        推論したときと同じかを確かめられなければその断り
    """
    kind = "array" if bundle is None else str((partner or {}).get(
        "kind", bundle.kind
    ))
    undrawn = undrawn_reason(kind)
    if undrawn is not None:
        return None, undrawn
    data, reason = result_data(meta, bundle, "入力")
    if data is None:
        return None, reason
    # ロボットの記録では, 1 台目のカメラの列が画像の場所
    column = data.roles.get("path", "path")
    main = cell_text(frame, column, row)
    given = main if partner is None else cell_text(
        frame, partner["column"], row
    )
    # 表の欄に数の並びそのものを書いた配列は, ファイルを読まない
    written = partner is not None and kind == "array" and is_written(given)
    # 推論した後に件が足されると, 行の位置の件が別の件になるので, 名前で探す
    found = data_row(data, column, given)
    source = Path(str(meta["source_path"])).expanduser()
    # 組の相手は場所から読む (1 つのファイルを渡した結果では, そのファイルの外を読まな
    # いように, 件の中か, 渡した .npz の中からだけ探す)
    by_place = partner is not None and (
        written or opened_source(source).is_dir() or in_pack(source, given)
    )
    if not written and (
        found is None and not by_place or not inside_source(source, given)
    ):
        return None, (
            f"入力の{DRAWN[kind]} {given or '(場所なし)'} が、推論した"
            f"データの場所 {source} の中に見つかりません (推論した後にデータが"
            f"変わった可能性があります)。{RESTORE}"
        )
    try:
        item = as_channels(kind, read_material(
            partner, given, material_root(data.source)
        ) if partner and by_place else data.load_item(found))
    except Exception as error:
        return None, (
            f"入力の{DRAWN[kind]} {given} を読めません。{happened(error)}"
            f"{RESTORE}"
        )
    # 値の範囲を表に残すのは, 件のファイルの数値の配列だけ. 画像と音の表では, min など
    # の列は正解の表に書いてあった別の値
    count = None
    if kind == "array" and given == main:
        item, count = own_part(data, "input", found, item)
        if not same_range(frame, row, item, "", count is not None):
            return None, CHANGED.format(what="入力")
    mark = None if bundle is None else number_step(bundle, partner).get(
        "missing"
    )
    if kind == "image" and mark is not None and item.dtype.kind == "f":
        item = np.where(item == np.float32(mark), np.nan, item)
    # 件の順を替えたり, 上下を返したりした入力は, 値の範囲では分からない
    note = part_note(data, "input", count) + (
        REWRITTEN.format(what="入力") if not written and rewritten(
            meta, source, given
        ) else ""
    )

    return item, note or None


def data_row(data: ml_eda.Data, column: str, given: str) -> Optional[int]:
    """
    推論したデータの中の, 件の行の位置を返す関数

    Parameters
    ----------
    data: ml_eda.Data
        推論のときと同じ読み込みで読んだデータ
    column: str
        場所を書いた列
    given: str
        結果の表に残した, 件の場所

    Returns
    ----------
    row: Optional[int]
        同じ場所を書いた最初の行の位置 (無ければ None)
    """
    if column not in data.frame.columns:
        return None
    found = np.flatnonzero(data.frame[column].astype(str) == given)
    row = int(found[0]) if found.size else None

    return row


def wide(values: np.ndarray) -> np.ndarray:
    """
    差を数えるための, 桁の多い型の配列にする関数

    Parameters
    ----------
    values: np.ndarray
        配列

    Returns
    ----------
    result: np.ndarray
        float64 の配列 (複素数なら, 虚部が消えないように complex128)
    """
    result = values.astype(
        np.complex128 if np.iscomplexobj(values) else np.float64
    )

    return result


def same_range(
    frame: Any, row: int, item: np.ndarray, prefix: str, part: bool = False
) -> bool:
    """
    今読んだ配列が, 推論のときの配列と同じと見てよいかを返す関数

    Parameters
    ----------
    frame: Any
        結果の予測の表 (min, max, mean の列は, 推論のときに読んだ件の値の
        範囲)
    row: int
        行の位置
    item: np.ndarray
        今読んだ配列 (複素数なら, 表の列と同じ大きさの値で比べる)
    prefix: str
        列の名前の前に付く文字 (入力は空, 正解は target_)
    part: bool = False
        item が, 推論のときの配列の一部だけか (記録は全体の範囲なので, その範囲に入る
        かだけを見る)

    Returns
    ----------
    same: bool
        最小, 最大, 平均のどれかが違えば (一部だけの配列では, 値が記録の範囲を出れば)
        False. 記録の無い結果と, 数でない値のある件は, 比べられないので True
    """
    values = np.abs(item) if np.iscomplexobj(item) else item
    now = {
        "min": float(values.min()), "max": float(values.max()),
        "mean": float(values.mean(dtype=np.float64)),
    }
    # 平均が 0 に近い件でも, 丸めの違いを変化と取らないように, 値の大きさを
    # 基準にする
    width = SAME_RANGE * max(abs(now["min"]), abs(now["max"]))
    gaps = {}
    for name, value in now.items():
        recorded = recorded_value(frame, f"{prefix}{name}", row)
        gaps[name] = 0.0 if recorded is None or not math.isfinite(value) else (
            value - recorded
        )
    if part:
        # 一部だけの配列では, 全体より範囲が狭いことがあり, 平均も違う
        gaps = {"min": min(gaps["min"], 0.0), "max": max(gaps["max"], 0.0)}
    same = all(abs(gap) <= width for gap in gaps.values())

    return same


def item_truth(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle], prediction: np.ndarray
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    結果の行の, 正解の配列を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (truth_metric は比べた列と, 比べなかった理由)
    frame: Any
        結果の予測の表 (正解の場所の列と, 比べた行の誤差の列)
    row: int
        行の位置 (表の中にあること)
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ
    prediction: np.ndarray
        (チャンネル, 空間...) の予測

    Returns
    ----------
    found: tuple[Optional[np.ndarray], Optional[str]]
        (チャンネル, 空間...) の元の単位の正解 (格子を粗くして学習した推論パッ
        ケージでは, 同じ割合で粗くした正解) と, 出せなければその理由
        (推論のときに正解が見つからなかった結果は ML-Inference の理由の文,
        書いた式で求めた値の結果は, 学習で正解とそのまま比べた記録 (truth)
        が無ければ, 正解を渡していても FORMULA_ITEM).
        出せても, 推論したときと同じかを確かめられなければその断り
    """
    formula = meta.get("formula")
    if formula and not formula.get("truth"):
        return None, FORMULA_ITEM
    truth = meta.get("truth_metric") or {}
    uncompared = uncompared_reason(meta)
    given = cell_text(frame, truth.get("column"), row)
    if not given:
        return None, uncompared or "この件には正解がありません。"
    data, reason = result_data(meta, bundle, "正解")
    if data is None:
        return None, reason
    source = Path(str(meta["source_path"])).expanduser()
    if data.file_loader is None or not inside_source(source, given):
        return None, (
            f"正解の配列 {given} が、推論したデータの場所 {source} の中に"
            "見つかりません (推論した後にデータが変わった可能性があります)。"
            f"{RESTORE}"
        )
    try:
        read = np.asarray(data.file_loader(given))
        item = read.astype(
            np.complex64 if np.iscomplexobj(read) else np.float32
        )
    except Exception as error:
        return None, (
            f"正解の配列 {given} を読めません。{happened(error)}{RESTORE}"
        )
    # 粗い格子で答える推論パッケージでは, 推論のときの誤差も, 同じ割合で粗くした
    # 正解と比べた値. 長さをそろえて読んだ正解は, 予測と同じく埋めた所を除く
    shown = answered_part(
        data, item if bundle is None else on_learned_grid(bundle, item),
        prediction
    )
    if shown.shape != prediction.shape:
        return None, uncompared or (
            f"正解の配列 {given} の形が予測と違うので、並べられません "
            f"(推論した後にデータが変わった可能性があります)。{RESTORE}"
        )
    if np.iscomplexobj(item) != np.iscomplexobj(prediction):
        ours, theirs = (
            "複素数" if np.iscomplexobj(array) else "実数"
            for array in (prediction, item)
        )
        return None, uncompared or (
            f"{OTHER_KIND.format(given=given, ours=ours, theirs=theirs)}"
            f"{RESTORE}"
        )
    # 推論のときの値の範囲と誤差に合わなければ, 別の正解を並べることになる. 値の範
    # 囲の記録は, ファイルに入っている元の格子の値
    recorded = recorded_value(frame, "rmse", row)
    now = float(np.sqrt(np.mean(np.abs(wide(prediction) - shown) ** 2)))
    item, count = own_part(data, "target", data_row(
        data, truth["column"], given
    ), item)
    if not same_range(frame, row, item, "target_", count is not None) or (
        recorded is not None and not math.isclose(
            now, recorded, rel_tol=SAME_ERROR, abs_tol=1e-12
        )
    ):
        return None, CHANGED.format(what="正解")
    # 誤差の記録が無い件 (学習に使った件など) は, 値の範囲しか比べていない
    note = part_note(data, "target", count) + (
        REWRITTEN.format(what="正解") if recorded is None and rewritten(
            meta, source, given
        ) else ""
    )

    return shown, note or None


def recorded_value(frame: Any, column: str, row: int) -> Optional[float]:
    """
    結果の表に残した, 推論のときの 1 件の数を返す関数

    Parameters
    ----------
    frame: Any
        結果の予測の表
    column: str
        列の名前 (rmse や min など)
    row: int
        行の位置

    Returns
    ----------
    value: Optional[float]
        数 (列が無い結果と, 学習に使った件の誤差のように空の欄は None)
    """
    try:
        value = float(cell_text(frame, column, row))
    except ValueError:
        return None

    return value if math.isfinite(value) else None


def channel_errors(
    prediction: np.ndarray, truth: np.ndarray, channel: int
) -> dict[str, Optional[float]]:
    """
    1 件の, 1 つのチャンネルの誤差を返す関数

    結果の表の列からは引かない. チャンネルの多い配列はチャンネルごとの列が
    無く, 学習に使った件は誤差の列が空のため

    Parameters
    ----------
    prediction: np.ndarray
        (チャンネル, 空間...) の予測
    truth: np.ndarray
        prediction と同じ形の正解
    channel: int
        チャンネルの番号

    Returns
    ----------
    errors: dict[str, Optional[float]]
        rmse, mae, relative_l2 (数でない値のある配列では, どれも None.
        正解が全て 0 のチャンネルでは relative_l2 が None)
    """
    errors: dict[str, Optional[float]] = dict.fromkeys(ERROR_NAMES)
    pair = [
        item[channel:channel + 1].reshape(1, 1, -1)
        for item in (prediction, truth)
    ]
    if all(np.isfinite(item).all() for item in pair):
        found = array_errors(*pair)
        for name in ERROR_NAMES:
            value = float(found[name][0])
            errors[name] = value if math.isfinite(value) else None

    return errors


def largest_gap(
    prediction: np.ndarray, truth: np.ndarray, channel: int
) -> Optional[dict[str, Any]]:
    """
    1 件の, 1 つのチャンネルの中で, 予測と正解の差が最も大きい所を返す関数

    画面の図は, 大きい配列では間引き, 空間が 3 次元以上では 1 つの切り口
    だけを見せるので, 図に出ない所の外れも分かるようにするため

    Parameters
    ----------
    prediction: np.ndarray
        (チャンネル, 空間...) の予測
    truth: np.ndarray
        prediction と同じ形の正解
    channel: int
        チャンネルの番号

    Returns
    ----------
    gap: Optional[dict[str, Any]]
        place (空間の軸の順の位置), target, prediction, diff (予測 -
        正解). 複素数の配列では, target と prediction は大きさで,
        target_phase と prediction_phase に位相 (ラジアン) が付き, diff は差の
        大きさ (絶対値). 差が全て 0 か, 数でない差しか無ければ None
    """
    diff = wide(prediction[channel]) - truth[channel]
    sizes: np.ndarray = np.where(np.isfinite(diff), np.abs(diff), 0.0)
    if sizes.size == 0 or not sizes.any():
        return None
    place = np.unravel_index(int(np.argmax(sizes)), sizes.shape)
    pair = {
        "target": truth[channel][place],
        "prediction": prediction[channel][place],
    }
    gap: dict[str, Any] = {"place": [int(at) for at in place]}
    if np.iscomplexobj(diff):
        for name, value in pair.items():
            gap[name] = float(np.abs(value))
            gap[f"{name}_phase"] = float(np.angle(value))
        gap["diff"] = float(sizes[place])
    else:
        gap.update({name: float(value) for name, value in pair.items()})
        gap["diff"] = float(diff[place])

    return gap


def source_channel(item: np.ndarray, channel: int) -> int:
    """
    見せるチャンネルの番号から, 元の配列のチャンネルの番号を返す関数

    Parameters
    ----------
    item: np.ndarray
        1 件の配列
    channel: int
        見せるチャンネルの番号 (array_view に渡すもの)

    Returns
    ----------
    source: int
        元の配列のチャンネルの番号. 実数の配列では channel と同じ. 複素数の
        配列では, 大きさと位相が同じ番号になる
    """
    # 複素数は, 元の 1 つのチャンネルが大きさと位相の 2 つに分かれる
    source = channel // len(PARTS) if np.iscomplexobj(item) else channel

    return source


def with_channels(
    item: np.ndarray, info: dict[str, Any]
) -> np.ndarray:
    """
    組の相手の配列を, 図にする (チャンネル, 空間...) の配列にする関数

    組の相手には, どの軸がチャンネルかの記録が無い. ML-Inference が式の答えの軸を決める
    ときと同じく, 件の配列か正解と同じ形ならその並びとみなし, ほかは全体を 1 つのチャン
    ネルにする (入力と予測の見え方をそろえるため)

    Parameters
    ----------
    item: np.ndarray
        ファイルに入っている形の配列
    info: dict[str, Any]
        データセットの説明 (dataset.yaml)

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列
    """
    arrays = info.get("arrays") or {}
    shapes = [tuple(side["shape"]) for side in arrays.values() if side]
    array = item if item.shape in shapes else item[None]

    return array


def input_view(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle], channel: int, picked: list[int]
) -> dict[str, Any]:
    """
    1 件の入力を画面で描く形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: Any
        結果の予測の表
    row: int
        行の位置
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ
    channel: int
        見せるチャンネルの番号
    picked: list[int]
        空間が 3 次元以上のときの切り口

    Returns
    ----------
    view: dict[str, Any]
        panels (input. 読めなければ空) と, 読めない理由 note と, 件のファイルでなく組
        の相手を計算に使った結果では, 図にした側 given (組の中での名前 name と, ファイ
        ルの場所 place. ほかの結果では None)

    Raises
    ----------
    ValueError
        チャンネルか切り口の指定が配列に合わない場合
    """
    # 件のファイルを使わない式では, 計算に使った側を見せる
    partner = used_partner(bundle)
    item, note = item_input(meta, frame, row, bundle, partner)
    panels = {}
    if item is not None and bundle is not None:
        info, kind = bundle.dataset.info, str(bundle.kind)
        channels = ((info.get("arrays") or {}).get("input") or {}).get(
            "channels"
        )
        if partner is not None:
            kind, channels = str(partner["kind"]), None
            item = with_channels(item, info) if kind == "array" else item
        names = CHANNEL_NAMES.get(kind, {}).get(len(item))
        if kind == "image" and item.dtype.kind == "f":
            names = RAW_NAMES
        sound = kind == "audio"
        panels["input"] = array_view(
            item, names or channels or [], channel, picked, sound
        )
        if sound and panels["input"]["reduced"]:
            note = f"{OUTLINED}{note or ''}"
    given = None
    if partner is not None:
        # 欄に書いた数の並びは, 場所ではない
        place = cell_text(frame, partner["column"], row)
        given = {"name": partner["side"],
                 "place": None if is_written(place) else place or None}
    view = {"panels": panels, "note": note, "given": given}

    return view


def sound_view(
    path: Path, meta: dict[str, Any], channel: int
) -> dict[str, Any]:
    """
    1 件の求めた音を画面で描く形にする関数

    Parameters
    ----------
    path: Path
        求めた音の wav
    meta: dict[str, Any]
        result.yaml の中身
    channel: int
        見せるチャンネルの番号

    Returns
    ----------
    view: dict[str, Any]
        panels (prediction だけ) と note (長い音の描き方の断り. 要らなければ
        None)

    Raises
    ----------
    ValueError
        wav を読めない場合と, チャンネルが無い場合
    """
    waves, _ = read_waves(path)
    names = channel_names(len(waves), meta["artifacts"].get("tracks"))
    panel = array_view(waves, names, channel, wave=True)
    view = {"panels": {"prediction": panel},
            "note": OUTLINED if panel["reduced"] else None}

    return view


def output_view(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle], raw: np.ndarray, channel: int,
    picked: list[int]
) -> dict[str, Any]:
    """
    1 件の正解, 予測, 差を画面で描く形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (output_array は出力の軸とチャンネル)
    frame: Any
        結果の予測の表
    row: int
        行の位置
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ
    raw: np.ndarray
        書き出した予測 (元の軸の並び)
    channel: int
        見せるチャンネルの番号 (複素数の予測では, 大きさと位相に分けた後の
        番号)
    picked: list[int]
        空間が 3 次元以上のときの切り口

    Returns
    ----------
    view: dict[str, Any]
        panels (target, prediction, diff. 正解を読めなければ prediction
        だけで, 元の単位の値でない予測では diff が無い. 複素数の diff は差の
        大きさで, 範囲は 0 から, チャンネルは分ける前のもの), 並べない配列が
        ある理由か, 並べた正解と差の断り note, 誤差 errors
        (channel_errors), 差が最も大きい所 gap (largest_gap). errors と gap は
        diff が無ければ空

    Raises
    ----------
    ValueError
        チャンネルか切り口の指定が配列に合わない場合
    """
    # 予測と正解は, 学習と同じ (チャンネル, 空間...) の並びで比べる
    output = meta["output_array"]
    channels = [str(name) for name in output["channels"]]
    prediction = output_first(raw, output)
    truth, note = item_truth(meta, frame, row, bundle, prediction)
    panels = {"prediction": array_view(prediction, channels, channel, picked)}
    errors: dict[str, Optional[float]] = dict.fromkeys(ERROR_NAMES)
    gap = None
    if truth is not None:
        panels["target"] = array_view(truth, channels, channel, picked)
    why = UNSCALED_WHY.get(str(meta.get("value_unit")))
    if truth is not None and why is not None:
        note = f"{UNSCALED_DIFF.format(why=why)}{note or ''}"
    elif truth is not None:
        # 位相どうしを引くと, -π と π の境目をまたぐ所が大きな差に見える.
        # 誤差の数と同じ, 複素数の差の大きさを見せる
        diff = prediction - truth
        source = source_channel(prediction, channel)
        panels["diff"] = array_view(
            np.abs(diff) if np.iscomplexobj(diff) else diff, channels,
            source, picked
        )
        # 差の大きさは 0 から塗る. 最小からでは, 差がどこも同じ件で丸めの
        # 誤差が模様に見え, 差の小さい所が差の無い所に見える
        if np.iscomplexobj(diff) and panels["diff"]["min"] is not None:
            panels["diff"]["min"] = 0.0
        errors = channel_errors(prediction, truth, source)
        gap = largest_gap(prediction, truth, source)
        if cell_text(frame, "learned", row):
            note = f"{LEARNED_NOTE}{note or ''}"
    view = {"panels": panels, "note": note, "errors": errors, "gap": gap}

    return view
