"""
知りたい情報がモデルのどの層に残っているかを, 層ごとに測った結果

測るのは ML-Inference の measure_layers. 1 件ごとの数を保存場所の
layer-measurements に 1 つずつ残し, 層の比べ方は読むたびに求める. 比べ方の決まり
が後で変わっても, 前の決まりの答えを返さないため.

結果の番号は, 測ったモデルと測り方の中身から決める. 同じモデルを同じ評価と同じ
データで測ると同じ番号になるので, 測り直さずに前の結果を返せる
"""

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
from ml_quest.conclusion import difference_side

from ml_provide.measure import folders_mark, read_kept
from ml_provide.store import Store

# 結果を置くディレクトリ (保存場所の中) と, ファイルの形と数え方のバージョン.
# ML-Inference の直しで, 同じモデルを同じデータで測った値が変わるときに上げる
LAYERS_DIR = "layer-measurements"
LAYERS_VERSION = 1

# 比べ方まで求めた結果を, 番号ごとに覚えておく数 (層と件が多いと数秒かかるため)
VIEWS_SIZE = 8

# 層の名前の言い方 (公開のモデルの層, 部品の中の層, 部品の出口)
LAYER_TITLE = "層 {number}"
INNER_TITLE = "「{node}」の層 {number}"
NODE_TITLE = "「{node}」の出力"

# 結果に添えて知らせる文 (画面の文)
UNREADABLE = (
    "層ごとに測った結果 {name} のファイルを読めません。測り直してください。"
)
NO_PERMISSION = (
    "{name} を読めません。このファイルを開く権限があるかを確かめてください。"
)
PUBLIC_NOTE = (
    "公開のモデルが何で学習したかは分からないので、評価のデータを学習に使って"
    "いても見分けられません。"
)
UNCHECKED_NOTE = (
    "この推論パッケージが学習に使った件を確かめられないので、実際より良い値が"
    "出ているかもしれません。"
)
LIMIT_NOTE = (
    "時間を抑えるため、評価のデータから {count} {unit}を選んで測りました。残り"
    "の {left} {unit}は使っていません。"
)
CHOSEN_NOTE = (
    "一番良い層は、{count} 個の層を同じ{unit}で比べて選びました。値は、別の"
    "データで測るより少し良く見えていることがあります。"
)
COMMIT_NOTE = (
    "配布元の変更の番号 {commit} の重みで測りました。その後に配布元で重みが替"
    "わっていても、この結果には入っていません。"
)
LOST_GROUP_NOTE = (
    "問題か学習のときの設定では、「{column}」が同じ{unit}をひとまとまりとして扱い"
    "ますが、評価のデータにこの列がありません。同じ「{column}」のほかの{unit}か"
    "ら答えを当てられて、実際より良い値が出ているかもしれません。"
)
FIXED_NOTE = (
    "{names} は、組み立てるたびに同じ重みを読むので、重みが乱数のモデルでも、重み"
    "の半分以上が同じです。そこから先の層では、重みが乱数のモデルとの差が小さくて"
    "も、学習していないからとは言えません。"
)
SKIPPED_NOTE = "{names} は、途中の値を取り出せないので測っていません。"

# 知らせる文に並べる, 部品や層の名前の数の上限. 何十個も並べると, 何が起きたかの部分
# が読まれない (全ての名前は, 応答の skipped と fixed にある)
MOST_NAMES = 5

# 番号ごとの, 比べ方まで求めた結果
VIEWS: OrderedDict[tuple[Path, str], dict[str, Any]] = OrderedDict()


@dataclass(frozen=True)
class LayerBasis:
    """
    層ごとに測るときの, モデルと測り方

    Attributes
    ----------
    model: dict[str, Any]
        measure_layers に渡すモデル (公開のモデルの name と revision か, bundle)
    subject: dict[str, Any]
        結果に残す, 測ったモデルを見分ける値
    evaluation: dict[str, Any]
        評価 (measure.checked_evaluation の値)
    source: Path
        評価のデータの場所
    mark: str
        評価のデータの中身の印
    reading: dict[str, Any]
        評価の形に無い測り方の設定 (measure_layers の引数の名前から値)
    guessed: bool
        まとまりの列を, 使う人が選ばずに, 学習のときの分け方か問題から決めたか. そ
        の列が評価のデータに無ければ, まとまりを分けずに測って知らせる
    """
    model: dict[str, Any]
    subject: dict[str, Any]
    evaluation: dict[str, Any]
    source: Path
    mark: str
    reading: dict[str, Any]
    guessed: bool

    @property
    def key(self) -> str:
        """
        結果の番号を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        key: str
            番号 (32 桁の 16 進)
        """
        # (名前は, 変えても同じ結果を使えるように入れない)
        subject = {name: value for name, value in self.subject.items()
                   if name != "title"}
        content = [
            LAYERS_VERSION, ml_quest.evaluation_version(self.evaluation),
            self.mark, self.reading, self.guessed, subject
        ]
        text = json.dumps(content, ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

        return key


def plain_mark(place: Path) -> str:
    """
    公開のモデルで測るときの, ファイルかフォルダの中身の印を返す関数

    Parameters
    ----------
    place: Path
        評価のデータか, 保存した公開のモデルの場所

    Returns
    ----------
    mark: str
        中身の印

    Raises
    ----------
    ValueError
        読めないファイルがある場合
    """
    try:
        mark = folders_mark(place, ())
    except ValueError as error:
        # (folders_mark の文は, 学習のときの読み方を確かめるように伝える)
        cause = error.__cause__
        if not isinstance(cause, PermissionError):
            raise
        raise ValueError(NO_PERMISSION.format(
            name=Path(cause.filename or place).name
        )) from error

    return mark


def public_mark(name: str) -> Optional[str]:
    """
    保存した場所で渡された公開のモデルの, 中身の印を返す関数

    Parameters
    ----------
    name: str
        Hugging Face の名前か, 保存した場所

    Returns
    ----------
    mark: Optional[str]
        フォルダの中身の印 (名前で渡されたら None)

    Raises
    ----------
    ValueError
        読めないファイルがある場合
    """
    mark = plain_mark(Path(name)) if os.path.isdir(name) else None

    return mark


def layers_file(store: Store, key: str) -> Path:
    """
    結果のファイルの場所を返す関数

    Parameters
    ----------
    store: Store
        保存場所
    key: str
        結果の番号

    Returns
    ----------
    path: Path
        ファイルの場所 (無いこともある)
    """
    path = store.home / LAYERS_DIR / f"{key}.json"

    return path


def read_layers(store: Store, key: str) -> Optional[dict[str, Any]]:
    """
    結果のファイルを読む関数

    Parameters
    ----------
    store: Store
        保存場所
    key: str
        結果の番号

    Returns
    ----------
    record: Optional[dict[str, Any]]
        layers_record の値 (無いか, 番号の形が違う場合は None)

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合
    """
    found = read_kept(
        store.home / LAYERS_DIR, key, LAYERS_VERSION, UNREADABLE
    )
    record = found[0] if found is not None else None

    return record


def layers_record(
    basis: LayerBasis, result: dict[str, Any], measured_at: str,
    lost_group: Optional[str] = None
) -> dict[str, Any]:
    """
    結果のファイルの中身を作る関数

    Parameters
    ----------
    basis: LayerBasis
        測ったモデルと測り方
    result: dict[str, Any]
        measure_layers の値
    measured_at: str
        測った時刻 (ISO 8601)
    lost_group: Optional[str] = None
        評価のデータに無いので使わなかった, まとまりの列

    Returns
    ----------
    record: dict[str, Any]
        format_version, subject, evaluation, reading (使った設定), lost_group,
        measured_at, result
    """
    reading = basis.reading if lost_group is None else {
        **basis.reading, "group_column": None
    }
    record = {
        "format_version": LAYERS_VERSION, "subject": basis.subject,
        "evaluation": basis.evaluation, "reading": reading,
        "lost_group": lost_group, "measured_at": measured_at,
        "result": result,
    }

    return record


def layer_title(entry: dict[str, Any]) -> str:
    """
    層の画面での呼び方を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        measure_layers の layers の 1 つ

    Returns
    ----------
    title: str
        呼び方. 番号は, 公開のモデルの部品で層を選ぶときの番号と同じ
    """
    node, number = entry["node"], entry["layer"]
    form = NODE_TITLE if number is None else (
        INNER_TITLE if node else LAYER_TITLE
    )
    title = form.format(node=node, number=number)

    return title


def listed(names: list[str]) -> str:
    """
    名前の並びを, 知らせる文に入れる長さにする関数

    Parameters
    ----------
    names: list[str]
        画面での呼び方

    Returns
    ----------
    text: str
        「、」でつないだ名前. MOST_NAMES より多ければ, 残りは数だけにする
    """
    text = "、".join(names[:MOST_NAMES])
    if len(names) > MOST_NAMES:
        text += f" など {len(names):,} 個"

    return text


def skipped_title(name: str) -> str:
    """
    測れなかった層の, 画面での呼び方を返す関数

    Parameters
    ----------
    name: str
        measure_layers の skipped の鍵 (部品の名前と, あれば : と中の層の番号)

    Returns
    ----------
    title: str
        呼び方
    """
    node, _, number = name.partition(":")
    title = layer_title({"node": node, "layer": number or None})

    return title


def measured_entry(
    record: dict[str, Any], entry: dict[str, Any]
) -> dict[str, Any]:
    """
    1 つの層の数を, ほかの測った結果と同じ形にする関数

    Parameters
    ----------
    record: dict[str, Any]
        layers_record の値
    entry: dict[str, Any]
        measure_layers の layers か untrained の 1 つか, blind

    Returns
    ----------
    content: dict[str, Any]
        ml_quest.measured の値
    """
    result = record["result"]
    content: dict[str, Any] = ml_quest.measured(
        record["evaluation"], record["subject"],
        ml_inference.layer_items(result, entry), result["unit"],
        record["measured_at"], result["data_version"], result["left_out"],
        result["learned_checked"]
    )

    return content


def layer_gap(
    content: dict[str, Any], other: dict[str, Any]
) -> dict[str, Any]:
    """
    主な項目の, 同じ件どうしの差を求める関数

    Parameters
    ----------
    content: dict[str, Any]
        層を測った結果
    other: dict[str, Any]
        比べる相手を測った結果

    Returns
    ----------
    gap: dict[str, Any]
        差 (content - other) と 90% 信頼区間 (ml_quest.difference の値) と,
        side (はっきり良ければ better, はっきり悪ければ worse, ほかは unsure)
    """
    main = content["metrics"][0]
    interval = ml_quest.difference(content, other, main["name"], main["form"])
    sides = {"reached": "better", "missed": "worse"}
    side = sides.get(difference_side(interval, main["better"]), "unsure")
    gap = {**asdict(interval), "side": side}

    return gap


def best_place(contents: list[dict[str, Any]]) -> Optional[int]:
    """
    主な項目が一番良い層の位置を返す関数

    Parameters
    ----------
    contents: list[dict[str, Any]]
        層の順の, 測った結果

    Returns
    ----------
    place: Optional[int]
        位置 (同じ値なら, 入力に近い層. 値を求められた層が無ければ None)
    """
    mains = [content["metrics"][0] for content in contents]
    places = [place for place, main in enumerate(mains)
              if main["value"] is not None]
    if not places:
        return None
    sign = 1 if mains[0]["better"] == "lower" else -1
    place = min(places, key=lambda one: sign * mains[one]["value"])

    return place


def layers_view(record: dict[str, Any]) -> dict[str, Any]:
    """
    層ごとの数から, 層の比べ方まで求めて返す形にする関数

    Parameters
    ----------
    record: dict[str, Any]
        layers_record の値

    Returns
    ----------
    view: dict[str, Any]
        - subject, reading, measured_at, unit, count (測った件の数),
          left_out, learned_checked, over_limit, reasons, skipped, classes:
          測ったものと測り方
        - metric: 主な項目の name, better, form
        - layers: 計算の順の, 層ごとの name, title (画面での呼び方), node,
          layer, width, metrics (ml_quest.measured の metrics) と, 差
          (layer_gap の値) の 3 つ. from_best (一番良い層との差. 一番良い層
          では None), from_untrained (重みが乱数のモデルの同じ層との差. 測ら
          なければ None), from_blind (中身を見ない答えとの差)
        - untrained: 重みが乱数のモデルの, 層ごとの name, title, metrics
          (測らなければ None)
        - blind: 中身を見ない答えの metrics
        - commit: 公開のモデルの, 読んだ重みの配布元での変更の番号 (分からなけれ
          ば None)
        - data_kind: 測ったデータの種類 (audio, image, text. 推論パッケージの測
          定と, 分からなければ None)
        - rate: 公開の音声のモデルが受け取る, 1 秒あたりの点の数 (音声でなければ
          None)
        - best: 一番良い層の name (決められなければ None)
        - even: 一番良い層のほかに, 差があると言い切れない層の name の並び (値
          を求められなかった層は入れない)
        - notes: 知らせる文
    """
    result = record["result"]
    contents = [measured_entry(record, entry) for entry in result["layers"]]
    bare = {entry["name"]: measured_entry(record, entry)
            for entry in result["untrained"] or []}
    blind = measured_entry(record, result["blind"])
    place = best_place(contents)
    best = None if place is None else result["layers"][place]["name"]

    layers = []
    for entry, content in zip(result["layers"], contents, strict=True):
        name = entry["name"]
        layers.append({
            "name": name, "title": layer_title(entry),
            **{key: entry[key] for key in ("node", "layer", "width")},
            "metrics": content["metrics"],
            "from_best": None if place is None or name == best
            else layer_gap(content, contents[place]),
            "from_untrained": None if name not in bare
            else layer_gap(content, bare[name]),
            "from_blind": layer_gap(content, blind),
        })
    main = blind["metrics"][0]
    view = {
        **{key: record[key] for key in ("subject", "reading", "measured_at")},
        **{key: result[key] for key in (
            "unit", "left_out", "learned_checked", "over_limit", "reasons",
            "skipped", "classes"
        )},
        "count": len(result["items"]), "commit": result["model"].get("commit"),
        "data_kind": result["model"].get("kind"),
        "rate": result["model"].get("rate"),
        "fixed": result["model"].get("fixed") or [],
        "metric": {key: main[key] for key in ("name", "better", "form")},
        "layers": layers,
        "untrained": None if result["untrained"] is None else [
            {"name": entry["name"], "title": layer_title(entry),
             "metrics": bare[entry["name"]]["metrics"]}
            for entry in result["untrained"]
        ],
        "blind": blind["metrics"], "best": best,
        "even": [layer["name"] for layer in layers
                 if layer["from_best"] is not None
                 and layer["metrics"][0]["value"] is not None
                 and layer["from_best"]["side"] == "unsure"],
    }
    # (一番良い層を選べたのは, 値のある層の中から)
    view["notes"] = layer_notes(record, sum(
        layer["metrics"][0]["value"] is not None for layer in layers
    ))

    return view


def layer_notes(record: dict[str, Any], count: int) -> list[str]:
    """
    結果に添えて知らせる文を返す関数

    Parameters
    ----------
    record: dict[str, Any]
        layers_record の値
    count: int
        値を求められた層の数

    Returns
    ----------
    notes: list[str]
        知らせる文
    """
    result, notes = record["result"], []
    subject = record["subject"]
    if subject["kind"] == "public":
        notes.append(PUBLIC_NOTE)
        # (変更の番号を選んで測ったなら, 後から替わることは無い)
        commit = result["model"].get("commit")
        if commit and commit != subject["revision"]:
            notes.append(COMMIT_NOTE.format(commit=commit[:7]))
    elif not result["learned_checked"]:
        notes.append(UNCHECKED_NOTE)
    if record["lost_group"] is not None:
        notes.append(LOST_GROUP_NOTE.format(
            column=record["lost_group"], unit=result["unit"]
        ))
    fixed = result["model"].get("fixed")
    if fixed and result["untrained"] is not None:
        notes.append(FIXED_NOTE.format(
            names=listed([f"「{name}」" for name in fixed])
        ))
    if result["over_limit"]:
        # (選んだ中には, 読めなかった件と学習に使った件もある)
        chosen = len(result["items"]) + sum(
            result["left_out"][key] for key in ("failed", "learned")
        )
        notes.append(LIMIT_NOTE.format(
            count=f"{chosen:,}", left=f"{result['over_limit']:,}",
            unit=result["unit"]
        ))
    if count > 1:
        notes.append(CHOSEN_NOTE.format(count=count, unit=result["unit"]))
    if result["skipped"]:
        notes.append(SKIPPED_NOTE.format(
            names=listed([*map(skipped_title, result["skipped"])])
        ))

    return notes


def kept_view(store: Store, key: str) -> Optional[dict[str, Any]]:
    """
    残した結果を, 比べ方まで求めて返す関数

    Parameters
    ----------
    store: Store
        保存場所
    key: str
        結果の番号

    Returns
    ----------
    view: Optional[dict[str, Any]]
        layers_view の値 (残した結果が無ければ None)

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合
    """
    # 番号が同じなら中身も同じなので, ファイルがある間は前に求めた値を返す
    known = VIEWS.get((store.home, key))
    if known is not None and layers_file(store, key).is_file():
        return known
    record = read_layers(store, key)
    if record is None:
        VIEWS.pop((store.home, key), None)
        return None
    try:
        view = layers_view(record)
    except (LookupError, TypeError, AttributeError) as error:
        # 項目が欠けたファイルも, 測り直すか消せるように, 壊れたものとして断る
        raise ValueError(UNREADABLE.format(name=key)) from error
    VIEWS[store.home, key] = view
    while len(VIEWS) > VIEWS_SIZE:
        VIEWS.popitem(last=False)

    return view
