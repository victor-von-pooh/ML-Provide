#!/usr/bin/env bash
# 画面の E2E テスト (Playwright) 用に, 作業用の保存場所でアプリを起動する.
# 画面は pnpm build で作っておく. README の画面の例を撮るときは e2e/screens.sh から,
# 作業用の保存場所の場所 (E2E_WORK) を変え, そこをホーム (E2E_AS_HOME) にして起動する
set -euo pipefail

cd "$(dirname "$0")"
WORK="${E2E_WORK:-$PWD/.work}"
E2E_DIR="$PWD"
PORT="${E2E_PORT:-8794}"

# 前回の結果を消し, 保存場所を作業用のディレクトリにする
rm -rf "$WORK"
mkdir -p "$WORK"
cd ../../backend

# 問題の設定の見本 (時系列の予測の見本) を, 日々の売上の見本の列 (日付, 店, 売上) に合わせて保存する.
# 今のやり方は前の週の同じ曜日と同じ量 (7 期前). 守る指標は欠品の率 (足りなかった行の割合) を
# 1 割以下. 役割を作るにした問題の設定も並べて保存する
uv run python - "$WORK/problem" <<'PY'
import copy
import sys

import ml_quest
from ml_quest import example_problem, find_example

# 見本は名前をコピーせず, 一から学習する列の予測で時系列の予測の最初の見本を使う (見本の名前は
# ML-Quest が決める). 問題の名前は, この E2E テストが決める (画面の確認が見本の名前に頼らない)
base = example_problem(find_example("scratch", "predict", "forecasting"))
problem = copy.deepcopy(base)
problem["name"] = "総菜の問題"
for key, value in (
    ("information.columns", ["date", "shop", "sales"]),
    ("ml.parts.0.series_by", ["shop"]),
    ("information.known", ["shop"]),
    ("information.unknown", None),
    ("action.current", {"type": "lag", "periods": 7}),
    ("issue.guard.name", "欠品の率"),
    ("issue.guard.better", "lower"),
    ("issue.guard.line", 0.1),
    ("issue.guard.counted", "shortage_rate"),
):
    problem = ml_quest.answer(problem, key, value)
ml_quest.save_problem(problem, sys.argv[1])

# 役割を作る (画像) にした問題の設定 (推論の結論はまだ扱わない)
other = copy.deepcopy(base)
other["name"] = "総菜の問題"
other["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    other["action"].pop(key, None)
for key, value in (
    ("role", "generate"), ("what", "品の見本の画像"),
    ("baseline", "手で撮る"), ("unit", "pair"), ("output", "image"),
    ("target.source", "files"), ("method", "finetune"),
    ("target.kind", "image"), ("evaluation.metric", "fid"),
):
    other = ml_quest.answer(other, f"ml.parts.0.{key}", value)
ml_quest.save_problem(other, sys.argv[1] + "-generate")
PY

# ML-Pathfinder の保存場所の問題の設定と, そこから書き出した骨組みのプロジェクト.
# 実験 (outputs/<名前>/<日付>/<時刻>) は, 学習のスクリプトのように問題の設定のコピーと
# 推論パッケージ (inference. 日々の売上の見本) を持つ. コピーは元の場所 (origin) を持つ
uv run python - "$WORK" <<'PY'
import json
import shutil
import copy
import sys
from pathlib import Path

import ml_quest
from ml_provide.samples import SAMPLES, write_sample

work = Path(sys.argv[1])
problem = ml_quest.load_problem(work / "problem")
store = work / "pathfinder" / "problems" / "p1"
project = work / "project"
ml_quest.save_problem(problem, store)
ml_quest.make_project(problem, project, origin=store)
ml_quest.save_problem(ml_quest.record_project(problem, project), store)
# 画像の領域の問題 (一から学習する画像の分類の見本の正解を領域にしたもの). 領域の推論パッケージを
# 作るときにつなぐ問題 (列の予測の問題は出力の形が合わないのでつながない)
region = ml_quest.example_problem(ml_quest.find_example(
    "scratch", "predict", "classification", {"data.loader": "image_folder"}
))
for key, value in (
    ("ml.parts.0.target.kind", "mask"), ("ml.parts.0.output", "region"),
    ("ml.parts.0.evaluation.metric", "miou"),
):
    region = ml_quest.answer(region, key, value)
ml_quest.save_problem(region, work / "pathfinder" / "problems" / "p3")
name = next(key for key in SAMPLES if "日々の売上" in key)
bundle, new_data, _ = write_sample(work / "experiment-source", name, 3, 0)
run = project / "outputs" / "sales" / "2026-01-02" / "09-00-00"
shutil.copytree(bundle, run / "inference")
shutil.copy(project / "problem.yaml", run / "problem.yaml")

# 判定が赤の実験 (学習のスクリプトがテスト用の分割で, いつも一番多い答えと比べた数を書いたもの)
red = project / "outputs" / "sales" / "2026-01-01" / "09-00-00"
shutil.copytree(bundle, red / "inference")
(red / "evaluations").mkdir()
(red / "evaluations" / "trivial_test.json").write_text(json.dumps({
    "name": "trivial_test", "split": "test", "kind": "table", "x": None,
    "columns": ["rows", "correct", "trivial_correct", "trivial_answer"],
    "rows": [{"rows": 12, "correct": 5, "trivial_correct": 9,
              "trivial_answer": "no"}],
    "description": None, "baseline": "いつも一番多い答え", "guard": False,
    "epoch": 2, "created_at": "2026-01-01T09:00:00+09:00",
}, ensure_ascii=False), encoding="utf-8")

# 問題の設定に記録していない, 判定が赤の実験の中の推論パッケージ (場所で登録して推論の結果の
# 画面を見るため. 実験の一覧に出さず, 他の手順の一覧を変えない) と, 推論するデータの場所
outside = work / "red-run"
shutil.copytree(bundle, outside / "inference")
shutil.copytree(red / "evaluations", outside / "evaluations")
(work / "red-new.txt").write_text(str(new_data), encoding="utf-8")

# 学習・評価の段階で名前を付けた実験の中の推論パッケージ (場所で登録し, 推論の結果の名前の案に
# 実験の名前が出ることを見るため. 名前は ML-Found の関数で name.yaml に書く)
from ml_found import write_experiment_name
named = work / "named-run"
shutil.copytree(bundle, named / "inference")
write_experiment_name(named, "rain の列を足した")

# 学習の結果から作るときに選ぶ, 判定が赤の実験 (run.json を持つ. 重みのファイルは選ぶだけで作らない)
weights_run = work / "red-weights"
shutil.copytree(red / "evaluations", weights_run / "evaluations")
(weights_run / "run.json").write_text("{}", encoding="utf-8")
PY

# 骨組みのプロジェクトに, 表の分類のデータセット (テスト用の分割を持つ) と, それを config.yaml の
# data.dataset に記録した実験と実験の中の推論パッケージを作る (元のデータセットのテスト用の分割の推論)
uv run python ../frontend/e2e/make_split.py "$WORK/project"

# 推論パッケージのバージョン 3 (列の出力でないパッケージ. 領域とベクトル)
uv run python ../frontend/e2e/make_v3.py "$WORK/v3"

# バージョン 2 のデータセット (画像と領域, 撮影と点群) と, 見本の定義を 2 エポック学習した実験.
# 骨組みのプロジェクトの実験の中にも, 学習のスクリプトのように推論パッケージ (バージョン 4) を作る
uv run python ../frontend/e2e/make_items.py "$WORK/items" "$WORK/project"

# 方策の問題の設定 (棒を立てる制御) とそこから書き出した骨組みのプロジェクトを別に作り,
# その実験の中に, 方策の骨組みの学習のように方策パッケージ (policy) を置く.
# 実験の一覧に出る名前のためのもので, 問題の設定の中身は総菜の見本の名前だけを変えたもの
uv run python - "$WORK" <<'PY'
import copy
import sys
from pathlib import Path

import ml_quest

work = Path(sys.argv[1])
problem = ml_quest.load_problem(work / "problem")
problem["name"] = "棒を立てる制御"
store = work / "pathfinder" / "problems" / "p2"
project = work / "policy-project"
ml_quest.save_problem(problem, store)
ml_quest.make_project(problem, project, origin=store)
ml_quest.save_problem(ml_quest.record_project(problem, project), store)
PY
uv run python ../frontend/e2e/make_policy.py "$WORK/policy-project"

# 拡散のモデルの雑音の予測器の定義と, 少しだけ学習した実験 (雑音だけの推論パッケージの元)
uv run python ../frontend/e2e/make_noise.py "$WORK/noise"

# ノイズから画像を作る小さなモデルの定義と 2 つの重み (2 つのモデルを見比べる画面のため)
uv run python ../frontend/e2e/make_images.py "$WORK/images"

# 渡した文の続きを書く小さな推論パッケージ 2 つと, 2 つに渡す文のデータ (文を見比べる画面のため)
uv run python ../frontend/e2e/make_texts.py "$WORK/texts"

# 骨組みのプロジェクトの実験の中に, 表の生成の骨組みの学習のように, 表を作る拡散のモデルの
# 重み, 列の符号化と, 表の出力の雑音だけの推論パッケージ (バージョン 7. ML-Inference の make_bundle) を作る
uv run python ../frontend/e2e/make_table.py "$WORK/project"

# 骨組みのプロジェクトの実験の中に, ランキングの骨組みの学習のように 2 塔のモデルの重み, 定義,
# ユーザーと品物の番号の表と, ランキングの推論パッケージ (バージョン 8. ML-Inference の make_rank_bundle) を作り,
# 並べるユーザー, 前の反応, 後の反応の表を書く
uv run python ../frontend/e2e/make_rank.py "$WORK/project" "$WORK/rank"

# 骨組みのプロジェクトの実験の中に, クラスタリングの骨組みの学習のように符号化器の重み, 定義,
# 列の符号化と群の中心, 群の割り当て, 群の安定性と群の要約と, 群分けの推論パッケージ (バージョン 9.
# ML-Inference の make_group_bundle) を作り, 群に割り当てる新しい行の表を書く
uv run python ../frontend/e2e/make_group.py "$WORK/project" "$WORK/group"

# 異常の検知の骨組みの実験と同じ成果物 (距離に基づく度合いの決め方, 前処理のレシピ, 行ごとの
# 度合い, 検証用の評価) と, 異常の度合いの推論パッケージ (バージョン 11. ML-Inference の make_anomaly_bundle) を作り,
# 度合いを出す新しい行の表を書く
uv run python ../frontend/e2e/make_anomaly.py "$WORK/anomaly"

# 効果の見積もりの骨組みの実験と同じ成果物 (効果の決め方, 前処理のレシピ, 行ごとの効果, 検証用と
# テスト用の評価と Qini 曲線, 2 つの予測のモデル) と, 効果の推論パッケージ (バージョン 12. ML-Inference の
# make_uplift_bundle) を作り, 効果を見積もる新しい顧客の表を書く
uv run python ../frontend/e2e/make_uplift.py "$WORK/uplift"

# 価格の最適化の骨組みと同じ形の見本の実験から, 値段の推論パッケージ (バージョン 13. ML-Inference の
# make_price_bundle) を作り, 値段を選ぶ新しい商品の表を書く
uv run python ../frontend/e2e/make_price.py "$WORK/price"

# 需要の予測と発注の学習のスクリプトと同じ成果物の見本の実験から, 需要の推論パッケージ (バージョン 14.
# ML-Inference の make_demand_bundle) を作り, 発注の数を決める新しい日ごとの記録の表を書く
uv run python ../frontend/e2e/make_demand.py "$WORK/demand"

# 似た写真を探す骨組みと同じ形の成果物から, 検索の推論パッケージ (バージョン 15. ML-Inference の
# make_search_bundle) を作り, 問いの写真を書く (ダミーの出どころの e2e_ready を読む)
PYTHONPATH="$E2E_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  uv run python ../frontend/e2e/make_search.py "$WORK/search"

# 学習済みの埋め込みの群分けの骨組みと同じ形の成果物から, 学習済みの埋め込みの群分けの推論パッケージ (群に分けた
# 写真を渡すので, 群の中心から遠い行の上限を持つバージョン 17. ML-Inference の make_group_bundle) を作り,
# 群に分ける新しい商品の写真 (学習に無い淡い赤を含む) を書く
# (ダミーの出どころの e2e_ready を読む)
PYTHONPATH="$E2E_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  uv run python ../frontend/e2e/make_group_ready.py "$WORK/group-ready"

# 雑音の除去の学習のスクリプトと同じ形の推論パッケージ (出力の形 audio. バージョン 22. ML-Inference の
# make_bundle) と, 推論する雑音の入った音声と正解の表のフォルダを書く
uv run python ../frontend/e2e/make_audio.py "$WORK/audio"

# 単位の違う 2 チャンネルの場の配列のデータセット, モデルの定義, 標準化して学習した実験と, 推論する
# 配列のファイルを書く
uv run python ../frontend/e2e/make_array.py "$WORK/array"

# 段に分けた問題 (傘を持っていくか) と, 段ごとの学習のプロジェクトの実験 (傘の段は湿度ありと
# 雨の量だけの 2 つ). 条件を変えた結果に名前を付けて比べるため
uv run python ../frontend/e2e/make_chain.py "$WORK"

# 段をつないで 3 日後に傘を持っていくかを答えた結果 (正解の列は 0.0 と 1.0 の数.
# テストが推論の結果の保存場所にコピーしてから開く)
uv run python ../frontend/e2e/make_chain_result.py "$WORK/chain-result"
# 前に作った学習済みのモデルの推論パッケージ (バージョン 6. ML-Inference の make_ready_bundle) と, それで
# 推論する画像 (赤, 緑, 青と, 読めないファイル) を書く (ダミーの出どころの e2e_ready を読む)
PYTHONPATH="$E2E_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  uv run python ../frontend/e2e/make_ready.py "$WORK/ready"

# 決まったトークンで起動. 自作の部品は起動の設定 (環境変数) で明示した
# 見本のモジュール (e2e/e2e_units.py と, 学習済みのモデルのダミーの出どころを足す
# e2e/e2e_ready.py) だけを読む
export PYTHONPATH="$E2E_DIR${PYTHONPATH:+:$PYTHONPATH}" ML_PROVIDE_UNITS=e2e_units,e2e_ready \
  ML_PATHFINDER_HOME="$WORK/pathfinder" ML_PROVIDE_TOKEN=e2e-token
if [ -n "${E2E_AS_HOME:-}" ]; then
  # 作業用の保存場所をホームにし, 推論パッケージの保存場所を既定の ~/.ml-provide にする
  # (画面の例に手元の場所が出ないように. uv の保存場所が変わらないよう venv を直に呼ぶ)
  unset ML_PROVIDE_HOME
  HOME="$WORK" exec .venv/bin/ml-provide --port "$PORT"
fi
ML_PROVIDE_HOME="$WORK/home" exec uv run ml-provide --port "$PORT"
