"""
推論の結果の名前と, 段をつないだ結果どうしの違い

条件を変えて推論した結果を, 何を変えたかの名前で見分けて比べるため
(docs/DESIGN.md の「17. 結果の名前と条件の比べ」). 言葉は学習・評価の
段階の実験の名前 (名前, 名前の案) とそろえる
"""

import re
import unicodedata
from pathlib import Path, PurePath
from typing import Any, Optional

from ml_provide.result_verdicts import traced_run
from ml_provide.store import Store

# 結果に付ける名前の長さの上限 (一覧と比べの見出しに出すので短く.
# 学習・評価の段階の実験の名前と同じ)
MAX_TITLE = 60

# 名前の案につなぐ違いの数
HINT_ITEMS = 2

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


def column_changes(
    name: str, before: Optional[list[str]], after: Optional[list[str]]
) -> list[str]:
    """
    段の使った列の違いの文を返す関数

    Parameters
    ----------
    name: str
        段の名前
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
        items.append(f"「{name}」の段に{columns_text(added)}を足した")
    if removed:
        items.append(f"「{name}」の段から{columns_text(removed)}を外した")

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
        段ごとの使った列, 段ごとの推論パッケージ, 推論するデータ,
        読み方, 最終の答えの決め方の順の違い (分からないものは比べない)
    """
    # 段は今の結果の順. 列の変わった段は推論パッケージの違いを言わない
    old_parts = chain_parts(before)
    columns: list[str] = []
    bundles: list[str] = []
    for name, part in chain_parts(after).items():
        old = old_parts.get(name)
        if old is None:
            continue
        found = column_changes(name, known_columns(old), known_columns(part))
        columns.extend(found)
        if not found and old.get("bundle_id") != part.get("bundle_id"):
            bundles.append(
                f"「{name}」の段の推論パッケージを {part.get('bundle')} にした"
            )
    others = [
        source_change(before.get("source"), after.get("source")),
        options_change(before.get("options"), after.get("options")),
        None if decision_of(before) == decision_of(after)
        else "最終の答えの決め方を変えた",
    ]
    items = [*columns, *bundles, *(item for item in others if item)]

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
