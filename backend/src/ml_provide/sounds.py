"""
音声の推論パッケージ (出力の形 audio) の結果で, 1 件ごとの入力と出力の音声を
画面で聞くための関数

出力の音声は ML-Inference が結果の artifacts/ に書いた wav (16 bit の PCM).
入力の音声は結果に記録した推論したデータの場所 (source_path) の中の
ファイルだけを読む (リンクの先も読む推論パッケージの結果では, その中に並べたリンクの
先も). 長い録音を区間に分けて推論した結果では, 録音ごとにつないだ出力も
聞ける
"""
import os
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
from ml_eda import read_audio
from ml_eda.audio import audio_chunks
from ml_eda.frames import frame_file, part_of, sound_part
from ml_inference.audio import write_wav

from ml_provide.linked_items import follows_links, linked_file

# 画面で鳴らせる入力の音声の拡張子と, 返すときの種類 (ML-EDA の読める音声の
# 拡張子. AIFF はブラウザーによっては鳴らせないが, ファイルはそのまま返す)
AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".m4a": "audio/mp4",
}

# 式で求めた音に掛けた倍率の列 (ML-Inference が書く)
GAIN = "gain"

# 録音ごとにつないだ出力を置く, 結果のディレクトリの中のフォルダ
JOINED_DIR = "joined"

# つないだ出力から 1 つのチャンネルを取り出すときに, 1 度に読むサンプルの数
BLOCK = 1 << 20


def channel_names(count: int, tracks: Optional[int]) -> list[str]:
    """
    1 つずつ聞くときの, チャンネルの呼び方を返す関数

    Parameters
    ----------
    count: int
        チャンネルの数
    tracks: Optional[int]
        チャンネルが別々の音なら, 音の数 (左右の音なら None)

    Returns
    ----------
    names: list[str]
        チャンネルの呼び方 (1 チャンネルなら, 分けて聞くものが無いので空)
    """
    if count == 1:
        return []
    names = ["左", "右"] if count == 2 and tracks is None else [
        f"{place} つ目" for place in range(1, count + 1)
    ]

    return names


def read_waves(path: Path) -> tuple[np.ndarray, int]:
    """
    出力の wav の波形を読む関数

    Parameters
    ----------
    path: Path
        出力の wav (ML-Inference が書く 16 bit の PCM)

    Returns
    ----------
    found: tuple[np.ndarray, int]
        (チャンネル数, サンプル数) の -1 から 1 の値と, サンプリング周波数

    Raises
    ----------
    ValueError
        16 bit の PCM の wav として読めない場合
    """
    try:
        with wave.open(str(path), "rb") as stream:
            channels, width = stream.getnchannels(), stream.getsampwidth()
            rate = stream.getframerate()
            data = stream.readframes(stream.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError(str(error)) from error
    if width != 2:
        raise ValueError(f"1 サンプルが {8 * width} bit の wav です")
    numbers = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
    found = (numbers.T.astype(np.float64) / 32767, rate)

    return found


def one_channel(path: Path, channel: int) -> Path:
    """
    出力の wav のチャンネル 1 つだけの wav を, 一時的なファイルに書く関数

    Parameters
    ----------
    path: Path
        出力の wav
    channel: int
        チャンネルの番号

    Returns
    ----------
    made: Path
        書いたファイル (送り終えたら, 呼ぶ側が消す)

    Raises
    ----------
    ValueError
        読めない場合と, チャンネルが無い場合
    """
    waves, rate = read_waves(path)
    if channel >= len(waves):
        raise ValueError(f"チャンネル {channel} がありません")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
        made = Path(file.name)
    write_wav(made, waves[channel:channel + 1], rate)

    return made


def wave_preview(path: Path, tracks: Optional[int] = None) -> dict[str, Any]:
    """
    出力の wav の頭から, 1 件の音声の形と長さを返す関数

    配列の見本 (array_preview) と同じ欄をそろえ, 見せ方 view を audio にする.
    中身は読まない (画面は wav をそのまま鳴らすため)

    Parameters
    ----------
    path: Path
        出力の wav
    tracks: Optional[int] = None
        チャンネルが別々の音なら, 音の数

    Returns
    ----------
    preview: dict[str, Any]
        form (audio), view (audio), shape ((チャンネル数, サンプル数)),
        dtype (1 サンプルの整数の型), values (空), size, norm (None), rate
        (サンプリング周波数), seconds (秒), parts (1 つずつ聞くチャンネルの
        呼び方. 1 チャンネルなら空), apart (チャンネルが, 左右の音でなく
        別々の音か)

    Raises
    ----------
    ValueError
        wav として読めない場合
    """
    # 頭の欄だけの読み込み
    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            frames = stream.getnframes()
            rate = stream.getframerate()
            width = stream.getsampwidth()
    except (wave.Error, EOFError) as error:
        raise ValueError(str(error)) from error
    preview = {
        "form": "audio",
        "view": "audio",
        "shape": [channels, frames],
        "dtype": f"int{8 * width}",
        "values": [],
        "size": channels * frames,
        "norm": None,
        "rate": rate,
        "seconds": frames / rate if rate > 0 else 0.0,
        "parts": channel_names(channels, tracks),
        "apart": tracks is not None,
    }

    return preview


def joined_sound(
    place: Path, result: dict[str, Any], index: int,
    channel: Optional[int] = None
) -> Path:
    """
    録音ごとに 1 本につないだ出力の wav を返す関数

    ブラウザーは鳴らす間に同じファイルの違う所を何度も読みに来る. 毎回つなぎ直さな
    いように, 初めの 1 度だけ作って, 結果のディレクトリに置く

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    result: dict[str, Any]
        read_result の結果 (output_runs を持つ)
    index: int
        録音の番号 (output_runs の位置)
    channel: Optional[int] = None
        1 つだけ聞くチャンネルの番号 (省略は全て)

    Returns
    ----------
    file: Path
        つないだ wav

    Raises
    ----------
    ValueError
        答えのある区間が無い場合と, チャンネルが無い場合
    """
    tail = "" if channel is None else f"-{channel}"
    file = place / JOINED_DIR / f"{index:06d}{tail}.wav"
    if file.is_file():
        return file
    file.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        suffix=".part", dir=file.parent, delete=False
    ) as opened:
        made = Path(opened.name)
    try:
        if channel is None:
            name = str(result["output_runs"][index]["name"])
            ml_inference.write_run(result, name, made)
        else:
            pick_channel(joined_sound(place, result, index), channel, made)
        os.replace(made, file)
    finally:
        made.unlink(missing_ok=True)

    return file


def pick_channel(source: Path, channel: int, made: Path) -> None:
    """
    16 bit の PCM の wav から, チャンネルを 1 つだけ取り出して書く関数

    長い録音の全体をメモリに置かないように, 少しずつ写す

    Parameters
    ----------
    source: Path
        もとの wav
    channel: int
        チャンネルの番号
    made: Path
        書くファイル

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        チャンネルが無い場合
    """
    # 書くファイルはチャンネルがあると分かってから開く (何も書かずに閉じると, wave が
    # 別のエラーを出し, 理由の文が届かない)
    with wave.open(str(source), "rb") as head:
        count = head.getnchannels()
    if channel >= count:
        raise ValueError(f"チャンネル {channel} がありません")
    with (wave.open(str(source), "rb") as given,
          wave.open(str(made), "wb") as taken):
        taken.setnchannels(1)
        taken.setsampwidth(given.getsampwidth())
        taken.setframerate(given.getframerate())
        while raw := given.readframes(BLOCK):
            values = np.frombuffer(raw, dtype="<i2").reshape(-1, count)
            taken.writeframes(values[:, channel].tobytes())


def cut_part(path: Path, given: str) -> Optional[Path]:
    """
    入力の録音の 1 つの区間だけの wav を, 一時的なファイルに書く関数

    Parameters
    ----------
    path: Path
        録音のファイル
    given: str
        結果の表の path の値 (区間なら, 後ろに #t=始まり,終わり が付く)

    Returns
    ----------
    made: Optional[Path]
        書いたファイル (送り終えたら, 呼ぶ側が消す. 区間でなければ None)

    Raises
    ----------
    ValueError
        音声として読めない場合
    ImportError
        soundfile が要る形式で, soundfile が無い場合
    """
    part = part_of(Path(given))
    if part is None:
        return None
    sound = read_audio(Path(sound_part(str(path), part.start, part.end)))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
        made = Path(file.name)
    write_wav(made, sound["samples"].T, sound["sample_rate"])

    return made


def part_label(given: str) -> str:
    """
    入力の場所を, 画面に出す文字にする関数

    Parameters
    ----------
    given: str
        結果の表の path の値

    Returns
    ----------
    label: str
        区間なら, ファイルの場所と, 始まりと終わりの秒. ほかはそのまま
    """
    part = part_of(Path(given))
    label = given if part is None else (
        f"{part.file.as_posix()} の {part.start:g} 秒から {part.end:g} 秒"
    )

    return label


def inside_audio(
    base: Path, given: str, links: bool = False
) -> Optional[Path]:
    """
    推論したデータの場所の中の音声のファイルだけを解決して返す関数

    Parameters
    ----------
    base: Path
        推論したデータの場所 (フォルダかファイル)
    given: str
        結果の表の path の値 (フォルダからの場所. 録音を分けた結果では, 後ろに
        区間の秒が付く)
    links: bool = False
        フォルダに並べたリンクの先が外でも返すか (follows_links)

    Returns
    ----------
    path: Optional[Path]
        解決したファイル (録音を分けた結果でも, 録音の全体のファイル). 場所の
        外を指すか, 音声のファイルとして読めなければ None. 外を指すリンクと, 実体の
        名前が音声でないリンクは, リンクの場所のまま返す
    """
    # リンクと .. を解決した後に, フォルダの中のファイルか (ファイルを
    # 推論した結果はそのファイルだけ)
    try:
        root = base.expanduser().resolve()
        if root.is_dir():
            path: Path = frame_file(root / given).resolve()
            found = path.is_relative_to(root) and path.is_file()
        else:
            path = root
            name = frame_file(root.with_name(given)).name
            found = root.is_file() and name == root.name
        named = path.suffix.lower() in AUDIO_TYPES
        if root.is_dir() and (not named if found else links):
            # リンクの先は中身が替わりうるので, 音声として読めるかも見る (フォルダの中
            # でも, 実体の名前に拡張子が無い置き方がある)
            linked = linked_file(root, given, tuple(AUDIO_TYPES))
            if linked is not None:
                audio_chunks(linked)
            return linked
    except (OSError, ValueError, ImportError):
        found = False
    if not found or not named:
        return None

    return path


def sound_gain(
    meta: dict[str, Any], frame: Any, row: int
) -> Optional[float]:
    """
    式で求めた音を, 割れないように小さくした倍率を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: Any
        結果の予測の表 (pd.DataFrame. 倍率は GAIN の列)
    row: int
        行の位置 (表の中にあること)

    Returns
    ----------
    gain: Optional[float]
        掛けた倍率 (小さくしていない音と, 式で求めていない音は None)
    """
    if not meta.get("formula") or GAIN not in frame.columns:
        return None
    value = float(frame[GAIN].iloc[row])
    gain = value if 0 < value < 1 else None

    return gain


def input_audio(
    meta: dict[str, Any], frame: Any, row: int,
    partner: Optional[dict[str, Any]] = None
) -> tuple[Optional[Path], Optional[str]]:
    """
    結果の行の, 推論した入力の音声のファイルを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (source_path に推論したデータの場所)
    frame: Any
        結果の予測の表 (pd.DataFrame. path の列に入力の場所)
    row: int
        行の位置
    partner: Optional[dict[str, Any]] = None
        件のファイルを使わない式の, 計算に使った相手の入力データ (kind と,
        場所を書いた列 column)

    Returns
    ----------
    found: tuple[Optional[Path], Optional[str]]
        入力のファイルと, 見つからなければその理由 (画面に出す文). 計算に
        使ったのが音声でなければ, どちらも None
    """
    used = partner or {"kind": "audio", "column": "path"}
    column = used["column"]
    if used["kind"] != "audio":
        return None, None
    # 推論したデータの場所と, 行の入力の場所 (分割を推論した結果は, 元の
    # 音声の場所をデータセットが持たないので聞けない)
    source = meta.get("source_path")
    if not source and meta.get("split"):
        reason = (
            "データセットの分割を推論した結果なので、元の入力の音声はここでは"
            "聞けません。"
        )
        return None, reason
    if not source:
        reason = (
            "推論したデータの場所が記録に無いので、入力の音声は聞けません。"
        )
        return None, reason
    if column not in frame.columns:
        return None, "この結果の表には入力の音声の場所がありません。"
    value = frame[column].iloc[row]
    given = "" if value is None or value != value else str(value)
    path = inside_audio(
        Path(str(source)), given, follows_links(meta)
    ) if given else None
    if path is None:
        reason = (
            f"入力の音声 {given or '(場所なし)'} が、推論したデータの場所 "
            f"{source} の中に見つかりません (動かしたか消した可能性があり"
            "ます)。"
        )
        return None, reason

    return path, None
