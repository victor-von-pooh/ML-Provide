"""
音声の推論パッケージ (出力の形 audio) の結果で, 1 件ごとの入力と出力の音声を
画面で聞くための関数

出力の音声は ML-Inference が結果の artifacts/ に書いた wav (16 bit の PCM).
入力の音声は, 結果に記録した推論したデータの場所 (source_path) の中の
ファイルだけを読む
"""
import wave
from pathlib import Path
from typing import Any, Optional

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
}


def wave_preview(path: Path) -> dict[str, Any]:
    """
    出力の wav の頭から, 1 件の音声の形と長さを返す関数

    配列の見本 (array_preview) と同じ欄をそろえ, 見せ方 view を audio にする.
    中身は読まない (画面は wav をそのまま鳴らすため)

    Parameters
    ----------
    path: Path
        出力の wav

    Returns
    ----------
    preview: dict[str, Any]
        form (audio), view (audio), shape ((チャンネル数, サンプル数)),
        dtype (1 サンプルの整数の型. ML-Inference が書く wav は int16),
        values (空), size, norm (None), rate (サンプリング周波数), seconds
        (秒)

    Raises
    ----------
    ValueError
        wav として読めない場合 (標準ライブラリの wave の文)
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
    }

    return preview


def inside_audio(base: Path, given: str) -> Optional[Path]:
    """
    推論したデータの場所の中の音声のファイルだけを解決して返す関数

    Parameters
    ----------
    base: Path
        推論したデータの場所 (フォルダかファイル)
    given: str
        結果の表の path の値 (フォルダからの場所. ファイルを推論した結果は
        ファイルの名前)

    Returns
    ----------
    path: Optional[Path]
        解決したファイル. 場所の外を指す, ファイルでない, 音声の拡張子で
        ない, 場所として読めない (NUL の文字を含むなど) 場合は None
    """
    # リンクと .. を解決した後に, フォルダの中のファイルか (ファイルを
    # 推論した結果はそのファイルだけ)
    try:
        root = base.expanduser().resolve()
        if root.is_dir():
            path = (root / given).resolve()
            found = path.is_relative_to(root) and path.is_file()
        else:
            path = root
            found = root.is_file() and given == root.name
    except (OSError, ValueError):
        found = False
    if not found or path.suffix.lower() not in AUDIO_TYPES:
        return None

    return path


def input_audio(
    meta: dict[str, Any], frame: Any, row: int
) -> tuple[Optional[Path], Optional[str]]:
    """
    結果の行の, 推論した入力の音声のファイルを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (source_path に推論したデータの場所. データセット
        の分割を推論した結果は split を持ち, source_path を持たない)
    frame: Any
        結果の予測の表 (pd.DataFrame. path の列に入力の場所)
    row: int
        行の位置 (表の中にあること)

    Returns
    ----------
    found: tuple[Optional[Path], Optional[str]]
        入力のファイルと, 見つからなければその理由 (画面に出す文)
    """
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
    if "path" not in frame.columns:
        return None, "この結果の表には入力の音声の場所がありません。"
    value = frame["path"].iloc[row]
    given = "" if value is None or value != value else str(value)
    path = inside_audio(Path(str(source)), given) if given else None
    if path is None:
        reason = (
            f"入力の音声 {given or '(場所なし)'} が、推論したデータの場所 "
            f"{source} の中に見つかりません (動かしたか消した可能性があり"
            "ます)。"
        )
        return None, reason

    return path, None
