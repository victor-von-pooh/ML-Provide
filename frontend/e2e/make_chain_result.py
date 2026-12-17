"""
画面の E2E テスト用に, 段をつないで 3 日後に傘を持っていくかを答えた結果
のディレクトリを作る

正解の列 (umbrella) は 0.0 と 1.0 の数. 上の答え合わせの数は, 推論の
ときと同じ関数 (with_tally) で数で読んだ表から数える. 日付ごとの表は,
画面を開いたときに保存した表を文字で読み直して作るので, 正解の 1.0 を
陽性のクラスと読むかを, 上の数と表を並べて確認できる. テストは, この
ディレクトリを推論の結果の保存場所にコピーしてから開く (他のテストの結果の
一覧を変えないため)
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

from ml_provide.api import with_tally

# 結果の id (結果の保存場所のディレクトリの名前)
RESULT_ID = "20260110-090000-c0ffee"

# 日ごとの雨の量 (1 mm 以上の日に傘が要る) と, 3 日前に決めた行動
RAIN = [0.0, 2.0, 0.0, 0.0, 9.0, 0.0, 3.0, 0.0, 0.0, 0.5, 0.0, 0.0]
ACTION = [False, False, False, True, False, False, False, True, False,
          False, False, False]


def main(folder: Path) -> None:
    """
    段をつないだ結果のディレクトリを作る関数

    Parameters
    ----------
    folder: Path
        書き出すディレクトリ (この下に RESULT_ID のディレクトリを作る)

    Returns
    ----------
    None
    """
    # 最後の段の予測の表 (答えの日は 3 日後)
    dates = pd.date_range("2026-01-01", periods=len(RAIN), freq="D")
    chance = [0.6 if acted else 0.05 for acted in ACTION]
    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "rain": RAIN,
        "umbrella": [1.0 if rain >= 1 else 0.0 for rain in RAIN],
        "status": "ok",
        "reason": "",
        "prediction": "0",
        "p:0": [1 - value for value in chance],
        "p:1": chance,
        "target_time": (dates + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
        "decision": "0",
        "action": ACTION,
    })

    # 結果の記録 (答え合わせの数は推論のときと同じ関数で数える)
    meta = {
        "format_version": 3,
        "bundle": {"name": "umbrella_classification", "path": None},
        "source": "recent.csv",
        "created_at": "2026-01-10T09:00:00+09:00",
        "summary": {
            "rows": len(frame), "predicted": len(frame), "skipped": 0,
            "decisions": [{"decision": "0", "count": len(frame),
                           "share": 1.0}],
        },
        "sentences": [],
        "rules": {},
        "horizon": None,
        "ahead": {"horizon": 3, "part": "天気", "time": "date",
                  "freq": "1D", "target": "umbrella", "others": []},
        "task": "classification",
        "classes": ["0", "1"],
        "kind": "timeseries",
        "forecast": False,
        "has_target": True,
        "check_target": "umbrella",
        "learned_rows": 0,
        "role": "predict",
        "output_form": "class",
        "column_output": True,
        "target_info": {"kind": "column"},
        "chain": {
            "problem_id": "c0ffee000001",
            "problem": "3 日後に傘を持っていくか",
            "final": "傘",
            "parts": [
                {"id": "天気", "index": 0, "bundle_id": None,
                 "bundle": "天気の推論パッケージ", "outputs": ["rain"],
                 "inputs": [], "horizon": 3},
                {"id": "傘", "index": 1, "bundle_id": None,
                 "bundle": "傘の推論パッケージ", "outputs": ["umbrella"],
                 "inputs": [{"part": "天気", "output": "rain",
                             "column": "rain"}],
                 "horizon": None},
            ],
        },
        "problem_terms": {"action": "に傘を持っていく", "unit": "日",
                          "verb": "傘を持っていく",
                          "negative": "傘を持っていかない"},
        "decision": {
            "summary": {"acting": sum(ACTION), "rows": len(frame),
                        "threshold_min": 1 / 6, "threshold_max": 1 / 6,
                        "missing": 0, "limited": False},
            "sentences": [],
            "notes": [],
            "decision": {"type": "triage", "miss_cost": 5,
                         "false_alarm_cost": 1, "positive": "1"},
        },
    }
    meta = with_tally(meta, frame)

    # 予測の表, 途中の段の表, 結果の記録を書く
    place = folder / RESULT_ID
    (place / "chain").mkdir(parents=True)
    frame.to_csv(place / "predictions.csv", index=False, encoding="utf-8")
    frame[["date", "rain", "status", "reason", "target_time"]].to_csv(
        place / "chain" / "0.csv", index=False, encoding="utf-8"
    )
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
