"""
画面の E2E テスト用に, 雑音の除去の推論パッケージ (出力の形 audio. バージョン 22) と,
推論する雑音の入った音声のフォルダを作る

雑音の入った音声と雑音の無い正解の音声の対を正解の表 (metadata.csv) で結んだ
フォルダを ML-EDA で読み, 正解の音声を入力にそろえる手順 (align_audio) で
データセットを書き出す. モデルは入力を半分の大きさにして返す幅 1 の畳み込みで,
ML-Inference の make_bundle (form="audio") で推論パッケージを作る. 推論する
フォルダにも正解の表を置き, 正解と比べた SI-SDR を結論に出させる
"""

import sys
import wave
from pathlib import Path

import numpy as np
import torch
from ml_eda import export_dataset, load_data
from ml_inference import make_bundle

# サンプリング周波数, 1 件の秒, 1 件のサンプル数
RATE = 8000
SECONDS = 0.5
LENGTH = int(RATE * SECONDS)


def write_wave(path: Path, samples: np.ndarray) -> None:
    """
    1 チャンネルの 16 bit の PCM の音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    samples: np.ndarray
        (サンプル数,) の -1 から 1 の値

    Returns
    ----------
    None
    """
    # 16 bit の整数にして, 標準ライブラリの wave で書く
    path.parent.mkdir(parents=True, exist_ok=True)
    numbers = np.round(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(numbers.tobytes())


def write_pairs(root: Path, count: int, seed: int) -> None:
    """
    雑音の入った音声 (noisy/) と雑音の無い音声 (clean/) の対と, 正解の表を書く
    関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    count: int
        対の数
    seed: int
        雑音の乱数の種

    Returns
    ----------
    None
    """
    # 件ごとに高さの違う音に, 件ごとに強さの違う雑音を足す
    rng = np.random.default_rng(seed)
    times = np.arange(LENGTH) / RATE
    rows = ["file_name,clean"]
    for index in range(count):
        clean = 0.5 * np.sin(2 * np.pi * (220 + 40 * index) * times)
        noisy = clean + 0.05 * (index + 1) * rng.standard_normal(LENGTH)
        write_wave(root / "clean" / f"{index:02d}.wav", clean)
        write_wave(root / "noisy" / f"{index:02d}.wav", noisy)
        rows.append(f"noisy/{index:02d}.wav,clean/{index:02d}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")


def main(root: Path) -> None:
    """
    データセット, 推論パッケージ, 推論するフォルダを作る関数

    Parameters
    ----------
    root: Path
        作るディレクトリ (bundle/ と fresh/ を作る)

    Returns
    ----------
    None
    """
    # 学習のデータセット (正解の音声を入力と同じ形にそろえる)
    write_pairs(root / "pairs", 8, 0)
    recipe = {
        "target": "clean",
        "item_steps": [{"op": "resample", "rate": RATE},
                       {"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": SECONDS}],
        "target_steps": [{"op": "align_audio"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "pairs", loader="audio_folder"), recipe,
                   root / "dataset")

    # 入力を 0.5 倍して返すモデル ((件数, 1, サンプル数) から同じ形)
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, LENGTH]}},
        "nodes": {
            "gain": {"unit": "nn.Conv1d",
                     "params": {"in_channels": 1, "out_channels": 1,
                                "kernel_size": 1},
                     "inputs": "x"},
        },
        "outputs": {"waveform": "gain"},
    }
    weights = root / "w.pt"
    torch.save({"nodes.gain.weight": torch.full((1, 1, 1), 0.5),
                "nodes.gain.bias": torch.zeros(1)}, weights)
    make_bundle(root / "bundle", spec, root / "dataset", weights,
                form="audio", target={"kind": "audio"})

    # 推論する新しい対 (正解の表つき)
    write_pairs(root / "fresh", 3, 1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
