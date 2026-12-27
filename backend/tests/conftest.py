from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def pathfinder_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    ML-Pathfinder の保存場所を一時ディレクトリにする関数

    アプリは作ったときに問題の設定の保存場所を決めるので, アプリを作る
    fixture より先に環境変数を置く (手元の保存場所を読まないためにも)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    home: Path
        一時ディレクトリの下の pathfinder (無いこともある)
    """
    home = tmp_path / "pathfinder"
    monkeypatch.setenv("ML_PATHFINDER_HOME", str(home))

    return home


@pytest.fixture
def legacy_rivals(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    推論した結果に比べる相手を残さず, 相手を残す前の数え方で数えさせる
    関数

    テストの推論パッケージは学習・評価の評価の表を持たないので, 比べる相手
    の決め方と関係の無いテスト (学習に使った件の除き方など) で使う. 相手の
    決め方は tests/test_rivals.py で確かめる

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    import ml_provide.api

    monkeypatch.setattr(ml_provide.api, "rival_spec", lambda *_, **__: None)
