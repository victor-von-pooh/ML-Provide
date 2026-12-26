"""
推論の結果の名前と, 段をつないだ結果どうしの違い

条件を変えて推論した結果を, 何を変えたかの名前で見分けて比べるため. 言葉は
学習・評価の段階の実験の名前 (名前, 名前の案) とそろえる
"""

import copy
import json
import math
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path, PurePath
from typing import Any, Optional

from ml_eda.loaders import number_value
from ml_found import read_experiment_name

from ml_provide.part_names import part_title
from ml_provide.result_verdicts import traced_run
from ml_provide.store import Store

# 結果に付ける名前の長さの上限 (一覧と比べの見出しに出すので短く.
# 学習・評価の段階の実験の名前と同じ)
MAX_TITLE = 60

# 名前の案につなぐ違いの数 (段ごとの実験の名前の数も)
HINT_ITEMS = 2

# 名前の案の出どころ (学習・評価の段階で実験に付けた名前と, 前の結果との違い)
FROM_EXPERIMENT = "experiment"
FROM_CHANGES = "changes"

# 学習のプロジェクトの出力先 (実験は <出力先>/<名前>/<日付>/<時刻>)
OUTPUTS = "outputs"

# 空白とみなす制御文字 (改行やタブ. 除かずに空白にまとめる. 画面の
# cleanTitle と同じ並び)
CONTROL_SPACES = "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f\x85"


def clean_title(title: str) -> str:
    """
    名前の見えない文字を除き, 続いた空白を 1 つにまとめ, 前後の空白を
    除く関数

    制御文字と書式の文字 (Unicode の Cc と Cf. ゼロ幅の空白, BOM, 書く
    向きの制御など) は, 一覧と見出しで見えないのに名前を違えるので除く.
    改行とタブは空白にする. 画面の cleanTitle と同じ整え方

    Parameters
    ----------
    title: str
        送られた名前

    Returns
    ----------
    cleaned: str
        整えた名前 (空なら名前を消す)
    """
    visible = "".join(
        " " if char in CONTROL_SPACES else char for char in title
        if char in CONTROL_SPACES
        or unicodedata.category(char) not in ("Cc", "Cf")
    )
    cleaned = re.sub(r"\s+", " ", visible).strip()

    return cleaned


def run_label(run: Path) -> str:
    """
    元の実験の場所を, 出力先からの場所 (名前/日付/時刻) にする関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    label: str
        出力先の下なら <名前>/<日付>/<時刻>, 他は実験のディレクトリの
        名前 (手元の場所を残さないため)
    """
    # 最も深い出力先から下 (出力先の名前の実験があっても下を使う)
    parts = run.parts
    found = [i for i, part in enumerate(parts) if part == OUTPUTS]
    if found and found[-1] + 1 < len(parts):
        label = PurePath(*parts[found[-1] + 1:]).as_posix()
    else:
        label = run.name

    return label


def part_experiment(
    bundle_id: Optional[str], bundle_path: Optional[str],
    store: Optional[Store]
) -> Optional[str]:
    """
    段の推論パッケージの元の実験の場所を返す関数

    Parameters
    ----------
    bundle_id: Optional[str]
        推論パッケージの id (登録をたどる)
    bundle_path: Optional[str]
        推論したときの推論パッケージの場所 (登録を消していてもたどる)
    store: Optional[Store]
        登録の保存場所

    Returns
    ----------
    label: Optional[str]
        run_label の場所 (たどれなければ None)
    """
    # 元の実験の判定と同じたどり方 (結果の記録の形を借りる)
    meta: dict[str, Any] = {"bundle_id": bundle_id}
    if bundle_path:
        meta["bundle"] = {"path": bundle_path}
    try:
        run = traced_run(meta, store)
    except (OSError, RuntimeError, ValueError):
        return None
    label = None if run is None else run_label(run)

    return label


def fill_experiments(meta: dict[str, Any], store: Optional[Store]) -> None:
    """
    前の段をつないだ結果の段に, 今の登録からたどった元の実験を足す関数

    推論のときに元の実験を残していない前の結果のため. 結果の記録は
    書き換えず, 読んだ中身だけに足す

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (chain の段を書き換える)
    store: Optional[Store]
        登録の保存場所

    Returns
    ----------
    None
    """
    for part in (meta.get("chain") or {}).get("parts") or []:
        if isinstance(part, dict) and "experiment" not in part:
            part["experiment"] = part_experiment(
                part.get("bundle_id"), None, store
            )


def trained_of(info: Any) -> dict[str, Any]:
    """
    推論パッケージを学習したときの問題の設定とデータの読み方を返す関数

    Parameters
    ----------
    info: Any
        推論パッケージにコピーしたデータセットの説明 (dataset.yaml の中身)

    Returns
    ----------
    trained: dict[str, Any]
        target (正解の列の並び), reading (loader と options), data (元の
        ファイルの名前 name と, 分割の行の数の和 rows). 説明に無い項目は
        None
    """
    info = info if isinstance(info, dict) else {}
    source = info.get("source")
    source = source if isinstance(source, dict) else {}

    # 正解の列 (targets が無ければ target だけ)
    targets = info.get("targets")
    if isinstance(targets, list) and targets:
        target: Optional[list[str]] = [str(name) for name in targets]
    elif info.get("target") is not None:
        target = [str(info["target"])]
    else:
        target = None

    # 読み方 (読み方を記録していない説明は None. 後で書き換えないようにコピーする)
    options = source.get("options")
    reading = {
        "loader": str(source["loader"]),
        "options": copy.deepcopy(options) if isinstance(options, dict)
        else {},
    } if source.get("loader") else None

    # 学習のデータ (行の数は分割の和. 分からない分割があれば None)
    splits = info.get("splits")
    counts = [
        split.get("rows") if isinstance(split, dict) else None
        for split in splits.values()
    ] if isinstance(splits, dict) else []
    numbers = [
        count for count in counts
        if isinstance(count, int) and not isinstance(count, bool)
    ]
    rows = sum(numbers) if numbers and len(numbers) == len(counts) else None
    name = source.get("name")
    data = {
        "name": str(name) if name else None, "rows": rows
    } if name or rows is not None else None
    trained = {"target": target, "reading": reading, "data": data}

    return trained


def fill_trained(
    meta: dict[str, Any], find: Callable[[str], Optional[dict[str, Any]]]
) -> None:
    """
    前の段をつないだ結果の段に, 今の登録からたどった学習のときの記録を
    足す関数

    推論のときに残していない前の結果のため. 結果の記録は書き換えず, 読んだ
    中身だけに足す

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (chain の段を書き換える)
    find: Callable[[str], Optional[dict[str, Any]]]
        推論パッケージの id から今の登録の学習のときの記録を返す関数
        (消した推論パッケージは None)

    Returns
    ----------
    None
    """
    for part in (meta.get("chain") or {}).get("parts") or []:
        if isinstance(part, dict) and "trained" not in part:
            part["trained"] = find(str(part.get("bundle_id")))


def join_words(left: str, right: str) -> str:
    """
    2 つの語をつなぐ関数 (英数字との間だけ空白を入れる)

    Parameters
    ----------
    left: str
        前の語
    right: str
        後の語

    Returns
    ----------
    joined: str
        つないだ文 (学習・評価の段階の joinWords と同じ)
    """
    def ascii_edge(char: str) -> bool:
        """空白を除く ASCII の文字か"""
        return "\x21" <= char <= "\x7e"

    spaced = bool(left) and ascii_edge(left[-1]) or (
        bool(right) and ascii_edge(right[0])
    )
    joined = f"{left} {right}" if spaced else f"{left}{right}"

    return joined


def number_text(number: float) -> str:
    """
    数を短い文字にする関数 (整数なら小数点を付けない)

    Parameters
    ----------
    number: float
        数

    Returns
    ----------
    text: str
        文字
    """
    if math.isfinite(number) and number.is_integer() and abs(number) < 1e21:
        return str(int(number))

    return repr(number)


def value_text(value: Any) -> str:
    """
    作る列の条件の値を文に書く形にする関数

    数として読める文字列は「」で囲む (数の列でなければ, 文字列のまま比べる
    ので, '1' と 1 は違う条件になりうる)

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    text: str
        文に書く形
    """
    if isinstance(value, str):
        return f"「{value}」" if number_value(value) is not None else value
    if isinstance(value, float) and value.is_integer():
        return number_text(value)

    return json.dumps(value, ensure_ascii=False)


def predicate_of(compare: Any, value: Any) -> Optional[tuple[str, bool]]:
    """
    比べ方と値を言葉にする関数

    Parameters
    ----------
    compare: Any
        比べ方 (==, !=, <, <=, >, >=, in, notna, isna)
    value: Any
        比べる値

    Returns
    ----------
    predicate: Optional[tuple[str, bool]]
        言葉 (例: 1 以上) と, 「から」「に」の前に「という条件」が要るか.
        分からない比べ方は None
    """
    def ordered(words: str) -> tuple[str, bool]:
        """大小を比べる言葉 (値は数にそろえる)"""
        number = number_value(value)
        text = number_text(number) if number is not None else (
            value_text(value)
        )
        return join_words(text, words), words == "より大きい"

    words = {"<": "未満", "<=": "以下", ">": "より大きい", ">=": "以上"}
    if compare in words:
        return ordered(words[compare])
    if compare == "==":
        return join_words(value_text(value), "と同じ"), True
    if compare == "!=":
        return join_words(value_text(value), "以外"), False
    if compare == "in":
        items = value.split(",") if isinstance(value, str) else (
            value if isinstance(value, list) else [value]
        )
        texts = [
            value_text(item.strip() if isinstance(item, str) else item)
            for item in items
        ]
        return join_words("、".join(texts), "のどれか"), False
    if compare == "notna":
        return "欠損でない", True
    if compare == "isna":
        return "欠損", False

    return None


def derived_specs(reading: Any) -> dict[str, dict[str, Any]]:
    """
    読み方にある条件から作る列を, 名前ごとに返す関数

    Parameters
    ----------
    reading: Any
        読み方 (loader と options)

    Returns
    ----------
    specs: dict[str, dict[str, Any]]
        名前から作り方 (column, compare, value, positive, negative. 書いて
        いない比べ方は ==, 値は 1 と 0. ML-EDA と同じ)
    """
    options = reading.get("options") if isinstance(reading, dict) else None
    raw = options.get("derive") if isinstance(options, dict) else None
    items = raw if isinstance(raw, list) else [raw] if isinstance(
        raw, dict
    ) else []
    specs: dict[str, dict[str, Any]] = {}
    for item in items:
        name = str(item.get("name") or "").strip() if isinstance(
            item, dict
        ) else ""
        if not name:
            continue
        specs[name] = {
            "column": item.get("column"),
            "compare": item.get("compare", "=="),
            "value": item.get("value"),
            "positive": item.get("positive", 1),
            "negative": item.get("negative", 0),
        }

    return specs


def condition_of(spec: dict[str, Any]) -> Optional[tuple[str, bool]]:
    """
    作る列の条件の言葉を返す関数

    Parameters
    ----------
    spec: dict[str, Any]
        作り方

    Returns
    ----------
    condition: Optional[tuple[str, bool]]
        言葉 (例: rain が 1 以上) と「という条件」が要るか (分からなければ
        None)
    """
    predicate = predicate_of(spec["compare"], spec["value"])
    if not isinstance(spec["column"], str) or predicate is None:
        return None
    condition = (
        join_words(f"{spec['column']} が", predicate[0]), predicate[1]
    )

    return condition


def derived_text(name: str, spec: dict[str, Any]) -> str:
    """
    作る列 1 つの説明を返す関数 (比べるときもこの文字列を使う)

    Parameters
    ----------
    name: str
        作る列の名前
    spec: dict[str, Any]
        作り方

    Returns
    ----------
    text: str
        例: umbrella (rain が 1 以上). 入れる値が 1 と 0 でなければ
        「合うとき yes、合わないとき no」を添える
    """
    condition = condition_of(spec)
    parts = [condition[0] if condition else "条件が分かりません"]
    if not (spec["positive"] == 1 and spec["negative"] == 0):
        def label(value: Any) -> str:
            """入れる値 (null は欠損)"""
            return "欠損" if value is None else value_text(value)
        parts.append(
            f"{join_words('合うとき', label(spec['positive']))}、"
            f"{join_words('合わないとき', label(spec['negative']))}"
        )
    text = f"{name} ({'、'.join(parts)})"

    return text


def derived_change(name: str, before: dict[str, Any],
                   after: dict[str, Any]) -> str:
    """
    作り方の変わった列の文を返す関数

    Parameters
    ----------
    name: str
        作る列の名前
    before: dict[str, Any]
        前の作り方
    after: dict[str, Any]
        今の作り方

    Returns
    ----------
    item: str
        例: umbrella の作り方を、rain が 1 以上から 5 以上に変えた
    """
    was, now = condition_of(before), condition_of(after)
    if was is None or now is None:
        return f"{name} の作り方を変えた"
    if was[0] == now[0]:
        return f"{name} の列に入れる値を変えた"
    # 元の列が同じなら, 2 つ目の列の名前を省く
    if before["column"] == after["column"]:
        now = predicate_of(after["compare"], after["value"]) or now

    def as_noun(predicate: tuple[str, bool]) -> str:
        """「から」「に」の前の言い方"""
        return f"{predicate[0]}という条件" if predicate[1] else predicate[0]

    start = join_words(as_noun(was), "から")
    end = join_words(as_noun(now), "に")
    item = f"{name} の作り方を、{join_words(start, end)}変えた"

    return item


def target_of(trained: Any) -> Optional[list[str]]:
    """
    学習のときの記録の目的変数を返す関数

    Parameters
    ----------
    trained: Any
        段の trained

    Returns
    ----------
    target: Optional[list[str]]
        正解の列の並び (分からなければ None)
    """
    target = trained.get("target") if isinstance(trained, dict) else None

    return [str(name) for name in target] if isinstance(target, list) else None


def target_text(trained: Any) -> Optional[str]:
    """
    目的変数とその作り方の説明を返す関数

    Parameters
    ----------
    trained: Any
        段の trained

    Returns
    ----------
    text: Optional[str]
        例: umbrella (rain が 5 以上). 作る列でなければ列の名前だけ.
        分からなければ None
    """
    target = target_of(trained)
    if not target:
        return None
    specs = derived_specs(trained.get("reading"))
    text = "、".join(
        derived_text(name, specs[name]) if name in specs else name
        for name in target
    )

    return text


def data_text(trained: Any) -> Optional[str]:
    """
    学習のデータの説明を返す関数

    Parameters
    ----------
    trained: Any
        段の trained

    Returns
    ----------
    text: Optional[str]
        例: tokyo.csv (3,653 行). 分からなければ None
    """
    data = trained.get("data") if isinstance(trained, dict) else None
    if not isinstance(data, dict):
        return None
    name, rows = data.get("name"), data.get("rows")
    count = f"{rows:,} 行" if isinstance(rows, int) else None
    if name and count:
        return f"{name} ({count})"

    return name or count


def trained_changes(name: str, before: Any, after: Any) -> list[str]:
    """
    段の学習のときの問題の設定とデータの読み方の違いの文を返す関数

    Parameters
    ----------
    name: str
        段の呼び方 (part_title. 「2 段目「傘」」)
    before: Any
        前の結果の段の trained (分からなければ None)
    after: Any
        この結果の段の trained

    Returns
    ----------
    items: list[str]
        目的変数の作り方, 他の読み方, 学習のデータの順の違い (分からない
        ものは比べない)
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return []
    head = f"{name}で、"
    items: list[str] = []

    # 目的変数とその作り方
    was_target, now_target = target_of(before), target_of(after)
    was_specs = derived_specs(before.get("reading"))
    now_specs = derived_specs(after.get("reading"))
    if was_target is not None and now_target is not None:
        if was_target != now_target:
            items.append(
                f"{head}目的変数を {'、'.join(was_target)} から "
                f"{'、'.join(now_target)} にした"
            )
        else:
            for column in now_target:
                old, new = was_specs.get(column), now_specs.get(column)
                if old and new and derived_text(column, old) != (
                    derived_text(column, new)
                ):
                    items.append(f"{head}{derived_change(column, old, new)}")

    # 他の読み方 (目的変数でない作る列も含めてまとめる)
    def rest(reading: Any, target: Optional[list[str]]) -> Optional[str]:
        """目的変数の作り方を除いた読み方の文字列 (無ければ None)"""
        if not isinstance(reading, dict):
            return None
        options = dict(reading.get("options") or {})
        options.pop("derive", None)
        specs = derived_specs(reading)
        others = {
            key: derived_text(key, spec) for key, spec in specs.items()
            if key not in (target or [])
        }
        return json.dumps(
            {"loader": reading.get("loader"), "options": options,
             "derived": others, "names": sorted(specs)},
            ensure_ascii=False, sort_keys=True, default=str
        )
    was_rest = rest(before.get("reading"), was_target)
    now_rest = rest(after.get("reading"), now_target)
    if was_rest is not None and now_rest is not None and was_rest != now_rest:
        items.append(f"{head}データの読み方を変えた")

    # 学習のデータ
    was_data, now_data = before.get("data"), after.get("data")
    if isinstance(was_data, dict) and isinstance(now_data, dict) and (
        was_data != now_data
    ):
        if was_data.get("name") != now_data.get("name"):
            items.append(f"{head}学習のデータを {data_text(after)} にした")
        elif isinstance(was_data.get("rows"), int) and isinstance(
            now_data.get("rows"), int
        ):
            items.append(
                f"{head}学習のデータを {was_data['rows']:,} 行から "
                f"{now_data['rows']:,} 行にした"
            )

    return items


def final_part(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    段をつないだ結果の, 最終の答えを決める段の記録を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    part: Optional[dict[str, Any]]
        最後の段の記録 (無ければ None)
    """
    chain = meta.get("chain") or {}
    parts = chain_parts(meta)
    part = parts.get(str(chain.get("final"))) or (
        list(parts.values())[-1] if parts else None
    )

    return part


def same_target(metas: list[dict[str, Any]]) -> Optional[bool]:
    """
    段をつないだ結果どうしで, 最終の答えの目的変数とその作り方が同じかを
    返す関数

    Parameters
    ----------
    metas: list[dict[str, Any]]
        result.yaml の中身 (段の trained を足したもの)

    Returns
    ----------
    same: Optional[bool]
        全て同じなら True, 違えば False (trained が分からない結果があれば
        None)
    """
    texts = []
    for meta in metas:
        part = final_part(meta)
        text = target_text(part.get("trained")) if part else None
        if text is None:
            return None
        texts.append(text)
    same = len(set(texts)) <= 1

    return same


# 値を書いて言う最終の答えの決め方の項目
DECISION_NAMES = {"miss_cost": "見逃しの損", "false_alarm_cost": "空振りの損"}


def decision_changes(before: Any, after: Any) -> list[str]:
    """
    最終の答えの決め方の違いの文を返す関数

    Parameters
    ----------
    before: Any
        前の結果の意思決定の値
    after: Any
        この結果の意思決定の値

    Returns
    ----------
    items: list[str]
        見逃しの損と空振りの損は値を書く. 他の項目だけが違えば「最終の答え
        の決め方を変えた」(同じなら空)
    """
    if before == after:
        return []
    if not isinstance(before, dict) or not isinstance(after, dict):
        return ["最終の答えの決め方を変えた"]

    def shown(value: Any) -> str:
        """損の値の書き方"""
        if isinstance(value, float) and value.is_integer():
            return number_text(value)
        return str(value)
    items = [
        f"{label}を {shown(before.get(key))} から {shown(after.get(key))} にした"
        for key, label in DECISION_NAMES.items()
        if before.get(key) != after.get(key)
    ]
    rest = {k: v for k, v in before.items() if k not in DECISION_NAMES}
    if rest != {k: v for k, v in after.items() if k not in DECISION_NAMES}:
        items.append("最終の答えの決め方を変えた")

    return items


def column_changes(
    name: str, before: Optional[list[str]], after: Optional[list[str]]
) -> list[str]:
    """
    段の使った列の違いの文を返す関数

    Parameters
    ----------
    name: str
        段の呼び方 (part_title. 「2 段目「傘」」)
    before: Optional[list[str]]
        前の結果の使った列 (分からなければ None)
    after: Optional[list[str]]
        この結果の使った列 (分からなければ None)

    Returns
    ----------
    items: list[str]
        足した列と外した列の文 (分からなければ空)
    """
    if before is None or after is None:
        return []
    added = [c for c in after if c not in before]
    removed = [c for c in before if c not in after]
    items = []
    if added:
        items.append(f"{name}に{columns_text(added)}を足した")
    if removed:
        items.append(f"{name}から{columns_text(removed)}を外した")

    return items


def columns_text(columns: list[str]) -> str:
    """
    列の並びを文にする関数

    Parameters
    ----------
    columns: list[str]
        列の名前 (1 つ以上)

    Returns
    ----------
    text: str
        2 つまでは「 rain、c の列」, 3 つ以上は「 rain ほか 2 つの列」
    """
    if len(columns) <= 2:
        text = f" {'、'.join(columns)} の列"
    else:
        text = f" {columns[0]} ほか {len(columns) - 1} つの列"

    return text


def chain_parts(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    段をつないだ結果の段を, 段の名前ごとに返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    parts: dict[str, dict[str, Any]]
        段の名前から段の記録
    """
    parts = {
        str(part.get("id")): part
        for part in (meta.get("chain") or {}).get("parts") or []
        if isinstance(part, dict)
    }

    return parts


def stage_changes(
    before: dict[str, Any], after: dict[str, Any]
) -> list[str]:
    """
    足した段と外した段の文を返す関数

    Parameters
    ----------
    before: dict[str, Any]
        前の結果の result.yaml の中身
    after: dict[str, Any]
        この結果の result.yaml の中身

    Returns
    ----------
    items: list[str]
        足した段 (この結果の段の順) と外した段 (前の結果の段の順) の文.
        どちらかが段をつないだ結果でなければ空 (段の並びが無い結果と
        比べると, 全ての段を足したように見えるため)
    """
    if not has_parts(before) or not has_parts(after):
        return []
    old = chain_parts(before)
    new = chain_parts(after)
    # (段は「2 段目「傘」」の形で呼ぶ. 足した段は今の結果の, 外した段は前の
    # 結果の段の順)
    items = [
        *(f"{part_title(index, name)}を足した"
          for index, name in enumerate(new) if name not in old),
        *(f"{part_title(index, name)}を外した"
          for index, name in enumerate(old) if name not in new),
    ]

    return items


def has_parts(meta: dict[str, Any]) -> bool:
    """
    結果に段の並び (chain.parts) が残っているかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    found: bool
        chain.parts が空でない並びなら True (空の並びは段が無いのと同じに扱う)
    """
    chain = meta.get("chain")
    parts = chain.get("parts") if isinstance(chain, dict) else None
    found = isinstance(parts, list) and len(parts) > 0

    return found


def known_columns(part: dict[str, Any]) -> Optional[list[str]]:
    """
    段の記録から使った列を返す関数

    Parameters
    ----------
    part: dict[str, Any]
        段の記録

    Returns
    ----------
    columns: Optional[list[str]]
        使った列 (残していなければ None)
    """
    columns = part.get("columns")
    if not isinstance(columns, list):
        return None
    names = [str(column) for column in columns]

    return names


def source_change(
    before: Optional[str], after: Optional[str]
) -> Optional[str]:
    """
    推論するデータの違いの文を返す関数

    Parameters
    ----------
    before: Optional[str]
        前の結果の推論するデータの場所
    after: Optional[str]
        この結果の推論するデータの場所

    Returns
    ----------
    item: Optional[str]
        違いの文 (同じか分からなければ None). 手元の場所でなく
        ファイルの名前で書く
    """
    if not before or not after or before == after:
        return None
    name = PurePath(after).name
    if PurePath(before).name == name:
        item = f"推論するデータを別のフォルダの {name} にした"
    else:
        item = f"推論するデータを {name} にした"

    return item


def options_change(before: Any, after: Any) -> Optional[str]:
    """
    読み方の違いの文を返す関数

    Parameters
    ----------
    before: Any
        前の結果の画面で決めた読み方 (決めていなければ None)
    after: Any
        この結果の画面で決めた読み方

    Returns
    ----------
    item: Optional[str]
        違いの文 (同じなら None)
    """
    if (before or None) == (after or None):
        return None
    if not after:
        return "読み方を学習のときと同じにした"

    return "読み方を変えた"


def decision_of(meta: dict[str, Any]) -> Any:
    """
    結果の最終の答えの決め方 (意思決定の値) を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    decision: Any
        意思決定の値 (無ければ None)
    """
    decision = (meta.get("decision") or {}).get("decision")

    return decision


def changes_between(
    before: dict[str, Any], after: dict[str, Any]
) -> list[str]:
    """
    前の段をつないだ結果からの違いの文を返す関数

    Parameters
    ----------
    before: dict[str, Any]
        前の結果の result.yaml の中身
    after: dict[str, Any]
        この結果の result.yaml の中身

    Returns
    ----------
    items: list[str]
        段ごとの目的変数の作り方, 他の読み方, 学習のデータ, 足した段と
        外した段, 段ごとの使った列, 推論パッケージ, 推論するデータ, 読み方,
        最終の答えの決め方の順の違い (分からないものは比べない)
    """
    # 段は今の結果の順. 学習のときの記録か列の変わった段は推論パッケージの
    # 違いを言わない (推論パッケージも必ず違うため)
    old_parts = chain_parts(before)
    trained: list[str] = []
    columns: list[str] = []
    bundles: list[str] = []
    for index, (name, part) in enumerate(chain_parts(after).items()):
        old = old_parts.get(name)
        if old is None:
            continue
        title = part_title(index, name)
        learned = trained_changes(
            title, old.get("trained"), part.get("trained")
        )
        trained.extend(learned)
        same = old.get("bundle_id") == part.get("bundle_id")
        before_columns = known_columns(old)
        if same and before_columns is not None:
            # 前のバージョンは, 推論に使わない正解の列も使った列に数えて残した
            kept = known_columns(part) or []
            answers = target_of(part.get("trained")) or []
            before_columns = [
                name for name in before_columns
                if name in kept or name not in answers
            ]
        found = column_changes(title, before_columns, known_columns(part))
        columns.extend(found)
        if not learned and not found and not same:
            bundles.append(
                f"{title}の推論パッケージを {part.get('bundle')} にした"
            )
    others = [
        source_change(before.get("source"), after.get("source")),
        options_change(before.get("options"), after.get("options")),
    ]
    items = [
        *trained, *stage_changes(before, after), *columns, *bundles,
        *(item for item in others if item),
        *decision_changes(decision_of(before), decision_of(after)),
    ]

    return items


def hint_of(items: list[str]) -> Optional[str]:
    """
    違いの文から名前の案を作る関数

    Parameters
    ----------
    items: list[str]
        違いの文

    Returns
    ----------
    hint: Optional[str]
        違いを 2 つまで「、」でつないだ案 (60 文字まで. 2 つ目が入らなけれ
        ば落とし, 1 つ目も入らなければ末尾を「…」にして切る. 違いが無ければ
        None)
    """
    if not items:
        return None
    hint = items[0]
    for item in items[1:HINT_ITEMS]:
        joined = f"{hint}、{item}"
        if len(joined) <= MAX_TITLE:
            hint = joined
    if len(hint) > MAX_TITLE:
        hint = hint[:MAX_TITLE - 1] + "…"

    return hint


def chain_order(
    entries: list[tuple[str, dict[str, Any]]]
) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """
    段をつないだ結果を, 問題ごとに推論した順に並べる関数

    Parameters
    ----------
    entries: list[tuple[str, dict[str, Any]]]
        結果の id と result.yaml の中身

    Returns
    ----------
    order: dict[str, list[tuple[str, dict[str, Any]]]]
        問題の識別子から, 推論した時刻の順 (同じ時刻は id の順) の結果
    """
    # 比べの画面 (ComparePage の byTime) も, 推論した時刻の順で同じ時刻は
    # id の順に並べる. 「何が違うか」の「→」と表の列の向きをそろえるため,
    # 並べ方を変えるときは両方を変える. 時刻は ML-Inference が書く ISO 8601
    # の文字列で, 1 つの手元では時刻帯が同じなので, 文字の順が時刻の順になる
    order: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for result_id, meta in entries:
        problem = (meta.get("chain") or {}).get("problem_id")
        if isinstance(problem, str):
            order.setdefault(problem, []).append((result_id, meta))
    for items in order.values():
        items.sort(key=lambda item: (str(item[1].get("created_at")), item[0]))

    return order


def title_hints(
    entries: list[tuple[str, dict[str, Any]]]
) -> dict[str, Optional[str]]:
    """
    名前を付けていない段をつないだ結果の, 名前の案を返す関数

    Parameters
    ----------
    entries: list[tuple[str, dict[str, Any]]]
        全ての結果の id と result.yaml の中身

    Returns
    ----------
    hints: dict[str, Optional[str]]
        結果の id から名前の案 (同じ問題の直前の結果との違いから作る.
        名前を付けた結果, 前の結果が無い結果, 違いが無い結果は None)
    """
    hints: dict[str, Optional[str]] = {}
    for items in chain_order(entries).values():
        for index, (result_id, meta) in enumerate(items):
            if meta.get("title") or index == 0:
                continue
            hints[result_id] = hint_of(
                changes_between(items[index - 1][1], meta)
            )

    return hints


def experiment_name(
    run: Optional[Path], cache: dict[str, Optional[str]]
) -> Optional[str]:
    """
    実験のディレクトリから, 学習・評価の段階で付けた名前を読む関数

    Parameters
    ----------
    run: Optional[Path]
        実験のディレクトリ (たどれなければ None)
    cache: dict[str, Optional[str]]
        実験の場所ごとの名前 (一覧で同じ実験を何度も読まないため)

    Returns
    ----------
    name: Optional[str]
        結果の名前と同じく整えた実験の名前. 実験をたどれないとき, 名前の
        ファイル (ML-Found の name.yaml) が無いか読めないときは None
    """
    if run is None:
        return None
    key = str(run)
    if key not in cache:
        # 名前の案は補助の情報なので, 読めなければ名前が無いものとする
        try:
            title = read_experiment_name(run)
        except (OSError, ValueError):
            title = None
        cache[key] = clean_title(title or "") or None

    return cache[key]


def experiment_hint(
    meta: dict[str, Any], store: Optional[Store],
    cache: dict[str, Optional[str]]
) -> Optional[str]:
    """
    結果の元の実験に付けた名前から, 名前の案を作る関数

    推論パッケージを作った後で実験の名前を付け直すことがあるので, 推論の
    パッケージや結果には残さず, 読むたびに元の実験のディレクトリから読む

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (元の実験をたどる)
    cache: dict[str, Optional[str]]
        実験の場所ごとの名前

    Returns
    ----------
    hint: Optional[str]
        元の実験の名前. 段をつないだ結果では, 段ごとの元の実験の名前を段の
        順に, 同じ名前を除いて 2 つまで「、」でつなぐ (前の結果との違いの
        案と同じ長さの決まり). 名前を付けた実験が無ければ None
    """
    chain = meta.get("chain")
    if isinstance(chain, dict):
        # 段をつないだ結果は段ごとの推論パッケージの登録からたどる
        # (段の推論パッケージの場所は結果に残していない)
        sources = [
            {"bundle_id": part.get("bundle_id")}
            for part in chain.get("parts") or [] if isinstance(part, dict)
        ]
    else:
        sources = [meta]
    names: list[str] = []
    for source in sources:
        try:
            run = traced_run(source, store)
        except (OSError, RuntimeError, ValueError):
            run = None
        name = experiment_name(run, cache)
        if name and name not in names:
            names.append(name)

    return hint_of(names)


def title_suggestions(
    entries: list[tuple[str, dict[str, Any]]], store: Optional[Store],
    only: Optional[set[str]] = None
) -> dict[str, dict[str, str]]:
    """
    名前を付けていない結果の, 名前の案と案の出どころを返す関数

    段をつないだ結果は, 前の結果との違いから案を作る (条件を変えた結果を
    見分けるため). 違いの案が無い段をつないだ結果と, 段をつないでいない
    結果は, 元の実験に付けた名前を案にする (学習・評価の段階と同じ名前で
    結果を呼べるようにするため)

    Parameters
    ----------
    entries: list[tuple[str, dict[str, Any]]]
        全ての結果の id と result.yaml の中身 (前の結果との違いに使う)
    store: Optional[Store]
        登録の保存場所 (元の実験をたどる)
    only: Optional[set[str]] = None
        案を作る結果の id (省くと全ての結果)

    Returns
    ----------
    suggestions: dict[str, dict[str, str]]
        結果の id から, 案 (text) と出どころ (source. 実験の名前なら
        experiment, 前の結果との違いなら changes). 案の無い結果は含めない
    """
    changes = title_hints(entries)
    cache: dict[str, Optional[str]] = {}
    suggestions: dict[str, dict[str, str]] = {}
    for result_id, meta in entries:
        if (only is not None and result_id not in only) or meta.get("title"):
            continue
        # 段をつないだ結果は, 条件を変えた結果を見分けるため前の結果との
        # 違いを先にし, 違いが無いとき (最初の結果など) だけ実験の名前に
        # する (違いを読むのに実験の名前は読まない)
        changed = changes.get(result_id)
        if changed:
            suggestions[result_id] = {"text": changed, "source": FROM_CHANGES}
            continue
        named = experiment_hint(meta, store, cache)
        if named:
            suggestions[result_id] = {"text": named, "source": FROM_EXPERIMENT}

    return suggestions
