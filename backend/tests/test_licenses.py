from types import SimpleNamespace
from typing import Any

from ml_modelcontrol import LICENSE_STATUS_NAMES
from ml_modelcontrol.pretrained import file_weights_info

from ml_provide.licenses import bundle_licenses, named_licenses


def trained_info(node: str, status: str) -> dict[str, Any]:
    """
    学習済みの重みを 1 つ持つ inference.yaml の中身を返す関数

    Parameters
    ----------
    node: str
        ノードの名前
    status: str
        ライセンスの分類

    Returns
    ----------
    info: dict[str, Any]
        model.pretrained だけを持つ中身
    """
    # 配布元の名前とライセンスだけの記録
    info = {"model": {"pretrained": [{
        "node": node, "hub_id": "org/demo", "license": "other",
        "status": status, "unknown_reason": "not_in_table",
    }]}}

    return info


def test_bundle_licenses_of_chain() -> None:
    """
    段をつないだ推論の全ての段から学習済みの重みのライセンスを集め, 同じ重みを
    1 つにし, 分類の名前を足すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 つの段が同じ重みを元に学習し, 3 つ目の段は学習済みの重みを使わない
    bundles: Any = [
        SimpleNamespace(info=trained_info("base", "unknown")),
        SimpleNamespace(info=trained_info("base", "unknown")),
        SimpleNamespace(info={"model": {}}),
    ]
    [entry] = bundle_licenses(bundles)
    assert entry["trained"] is True and entry["name"] == "org/demo"
    assert entry["status_name"] == LICENSE_STATUS_NAMES["unknown"]
    assert entry["reason"] and entry["steps"]

    # 知らない分類は分からないものの名前. 古い説明の None は空
    [named] = named_licenses([{"status": "other"}, "壊れた値"])
    assert named["status_name"] == LICENSE_STATUS_NAMES["unknown"]
    assert named_licenses(None) == []


def test_user_written_license_keeps_basis() -> None:
    """
    使う人が書いたライセンスの重み (ML-ModelControl の file_weights_info)
    が, 分類の根拠 (basis) を user のまま画面のまとめに届くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 書いたライセンスは商用で使えても basis は user. 書かなければ local_file
    written = file_weights_info("weights.pt", "mit")
    unwritten = file_weights_info("weights.pt")
    bundles: Any = [SimpleNamespace(info={"model": {"pretrained": [
        {"node": "fc", **written}, {"node": "head", **unwritten}
    ]}})]
    first, second = bundle_licenses(bundles)
    assert first["status"] == "commercial" and first["basis"] == "user"
    assert first["status_name"] == LICENSE_STATUS_NAMES["commercial"]
    assert second["status"] == "unknown" and second["basis"] == "user"
    assert second["unknown_reason"] == "local_file"
    assert second["steps"]


def test_gated_ready_weights() -> None:
    """
    申請制の学習済みのモデルの重みに gated を付け, 学習した推論パッケージの記録
    には付けないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 申請制で商用に使えない学習済みのモデル
    ready = {
        "library": "test", "model": "tiny", "weights": "V1",
        "license": {"status": "noncommercial", "gated": True,
                    "license": "other", "source": "テストの情報"},
    }
    bundles: Any = [SimpleNamespace(info={"ready": ready})]
    [entry] = bundle_licenses(bundles)
    assert entry["gated"] is True and entry["source"] == "テストの情報"
    [named] = named_licenses([{"status": "noncommercial"}], ready)
    assert named["gated"] is True
    [trained] = named_licenses(
        [{"status": "noncommercial", "trained": True}], ready
    )
    assert trained["gated"] is False
    assert named_licenses([{"status": "unknown"}])[0]["gated"] is False
