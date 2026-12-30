import json
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# 登録した推論パッケージの一覧のファイル
BUNDLES_FILE = "bundles.json"

# 書いている途中の結果のディレクトリの名前 (書き終えると, 名前の頭の点を取る)
UNFINISHED = re.compile(r"\.\d{8}-\d{6}-[0-9a-f]{6}(\.writing)?")

# 途中で落ちて残ったとみなすまでの, 最後に書いてからの秒数. 同じ保存場所を使う
# 別のアプリが書いている途中かもしれないので, 長く待つ
ABANDONED_SECONDS = 24 * 60 * 60


class Store:
    def __init__(self, home: Path):
        # 保存場所を保存 (消すときの保存場所の中かの確認を, リンクを辿った
        # 場所でそろえる)
        self.home = home.expanduser().resolve()
        self.lock = threading.Lock()

    @property
    def bundles_path(self) -> Path:
        """
        登録した推論パッケージの一覧のファイルの場所を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        path: Path
            bundles.json の場所
        """
        path = self.home / BUNDLES_FILE

        return path

    @property
    def results_dir(self) -> Path:
        """
        推論の結果を置くディレクトリを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        path: Path
            results の場所
        """
        path = self.home / "results"

        return path

    def read(self, quarantine: bool = True) -> list[dict[str, Any]]:
        """
        登録した推論パッケージの一覧を読む関数

        Parameters
        ----------
        quarantine: bool = True
            壊れたファイルを .bak に退避するか (偽なら何も書かない)

        Returns
        ----------
        bundles: list[dict[str, Any]]
            登録した推論パッケージ (無い, 壊れている場合は空)
        """
        # 壊れたファイルは, 登録を失わないように .bak に退避してから空
        try:
            loaded = json.loads(self.bundles_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as error:
            # 退避しない読み方では, 壊れた JSON だけ空にし, 読めない場所は
            # 例外を出す
            if not quarantine:
                if isinstance(error, OSError):
                    raise
                return []
            try:
                self.bundles_path.replace(self.bundles_path.with_suffix(".bak"))
            except OSError:
                pass
            return []
        bundles = [
            item for item in loaded if isinstance(item, dict)
        ] if isinstance(loaded, list) else []

        return bundles

    def write(self, bundles: list[dict[str, Any]]) -> None:
        """
        登録した推論パッケージの一覧を書く関数

        Parameters
        ----------
        bundles: list[dict[str, Any]]
            登録した推論パッケージ

        Returns
        ----------
        None
        """
        # 一時ファイルに書いてから置き換え
        self.home.mkdir(parents=True, exist_ok=True)
        temporary = self.bundles_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(bundles, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(self.bundles_path)

    def find(self, bundle_id: str) -> Optional[dict[str, Any]]:
        """
        登録した推論パッケージを id で探す関数

        Parameters
        ----------
        bundle_id: str
            推論パッケージの id

        Returns
        ----------
        bundle: Optional[dict[str, Any]]
            登録 (無ければ None)
        """
        bundle = next(
            (item for item in self.read() if item.get("id") == bundle_id),
            None
        )

        return bundle

    def new_bundle_dir(self) -> tuple[str, Path]:
        """
        保存場所で作る推論パッケージの id と場所を決める関数

        Parameters
        ----------
        None

        Returns
        ----------
        place: tuple[str, Path]
            id と, まだ無いディレクトリ
        """
        # 重ならない短い id
        bundle_id = uuid.uuid4().hex[:12]
        place = (bundle_id, self.home / "bundles" / bundle_id)

        return place

    def add(
        self, path: Path, name: str, managed: bool,
        bundle_id: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """
        推論パッケージを登録する関数

        Parameters
        ----------
        path: Path
            推論パッケージのディレクトリ
        name: str
            名前
        managed: bool
            保存場所で作ったか (登録を消すと推論パッケージも消す)
        bundle_id: Optional[str] = None
            id (省略すると作る)
        extra: Optional[dict[str, Any]] = None
            登録に足す項目 (見本の新しいデータの場所など)

        Returns
        ----------
        bundle: dict[str, Any]
            登録

        Raises
        ----------
        ValueError
            同じ場所が既に登録されている場合
        """
        # 同じ場所の二重の登録はエラー
        with self.lock:
            bundles = self.read()
            resolved = str(path.resolve())
            if any(item.get("path") == resolved for item in bundles):
                raise ValueError(f"{resolved} は既に登録されています。")
            if any(item.get("copied_from") == resolved for item in bundles):
                raise ValueError(
                    f"{resolved} は予測誤差を反映したときに保存先へコピーして"
                    "登録してあります (登録の一覧のコピーした方を使ってください)。"
                )
            bundle = {
                "id": bundle_id or uuid.uuid4().hex[:12],
                "name": name,
                "path": resolved,
                "managed": managed,
                "added_at": datetime.now().astimezone().isoformat(),
                **(extra or {}),
            }
            bundles.append(bundle)
            self.write(bundles)

        return bundle

    def relocate(self, bundle_id: str, path: Path) -> dict[str, Any]:
        """
        登録した推論パッケージの場所を, 保存場所にコピーしたパッケージに移す関数

        Parameters
        ----------
        bundle_id: str
            推論パッケージの id
        path: Path
            コピーした推論パッケージのディレクトリ (保存場所の中)

        Returns
        ----------
        bundle: dict[str, Any]
            移した後の登録 (保存場所で作った推論パッケージとして扱う)

        Raises
        ----------
        KeyError
            登録が無い場合
        """
        # 場所と, 消すときに推論パッケージも消す目印 (元の場所は登録に残す)
        with self.lock:
            bundles = self.read()
            bundle = next((item for item in bundles
                           if item.get("id") == bundle_id), None)
            if bundle is None:
                raise KeyError(bundle_id)
            bundle["copied_from"] = bundle["path"]
            bundle["path"] = str(path.resolve())
            bundle["managed"] = True
            self.write(bundles)

        return bundle

    def link_problem(
        self, bundle_id: str, problem: Optional[str],
        created: Optional[str] = None
    ) -> dict[str, Any]:
        """
        登録した推論パッケージに問題の設定をつなぐか, つなぎを外す関数

        Parameters
        ----------
        bundle_id: str
            推論パッケージの id
        problem: Optional[str]
            problem.yaml の場所 (None で外す)
        created: Optional[str] = None
            問題の設定を作った時刻 (置き換わったことを見分けるため)

        Returns
        ----------
        bundle: dict[str, Any]
            変えた後の登録

        Raises
        ----------
        KeyError
            登録が無い場合
        """
        # 場所と作った時刻の組 (外すときは両方とも除く)
        with self.lock:
            bundles = self.read()
            bundle = next((item for item in bundles
                           if item.get("id") == bundle_id), None)
            if bundle is None:
                raise KeyError(bundle_id)
            bundle.pop("problem", None)
            bundle.pop("problem_created", None)
            if problem is not None:
                bundle["problem"] = problem
                bundle["problem_created"] = created
            self.write(bundles)

        return bundle

    def remove(self, bundle_id: str) -> bool:
        """
        推論パッケージの登録を消す関数 (保存場所で作ったものはパッケージのファイルも消す)

        Parameters
        ----------
        bundle_id: str
            推論パッケージの id

        Returns
        ----------
        removed: bool
            消したか (無ければ False)
        """
        # 保存場所の中の推論パッケージだけ消す
        with self.lock:
            bundles = self.read()
            target = next(
                (b for b in bundles if b.get("id") == bundle_id), None
            )
            if target is None:
                return False
            self.write([b for b in bundles if b is not target])
        place = Path(str(target["path"]))
        if target.get("managed") and (self.home / "bundles") in place.parents:
            shutil.rmtree(place, ignore_errors=True)
        removed = True

        return removed

    def drop_unfinished(self, root: Path) -> None:
        """
        書いている途中で落ちて残った結果を消す関数

        一覧に出ないので, 使う人は気付けず, 画面から消せない

        Parameters
        ----------
        root: Path
            結果を置くディレクトリ

        Returns
        ----------
        None
        """
        # 途中の結果の名前のものだけ (使う人が置いたものは消さない). 読めない
        # か消せないものは残し, 起動を止めない
        limit = time.time() - ABANDONED_SECONDS
        try:
            places = [place for place in root.iterdir()
                      if UNFINISHED.fullmatch(place.name) and place.is_dir()]
        except OSError:
            return
        for place in places:
            try:
                written = max(path.lstat().st_mtime
                              for path in (place, *place.rglob("*")))
            except OSError:
                continue
            if written < limit:
                # リンクなら, 指す先もリンクも消さない
                shutil.rmtree(place, ignore_errors=True)

    def new_result_dir(self) -> tuple[str, Path]:
        """
        結果の id と場所を決める関数

        Parameters
        ----------
        None

        Returns
        ----------
        place: tuple[str, Path]
            id (時刻の順に並ぶ) と, まだ無いディレクトリ
        """
        # 時刻と短い乱数の id
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        result_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
        place = (result_id, self.results_dir / result_id)

        return place

    def result_dir(self, result_id: str) -> Optional[Path]:
        """
        結果の id からディレクトリを返す関数

        Parameters
        ----------
        result_id: str
            結果の id

        Returns
        ----------
        path: Optional[Path]
            結果のディレクトリ (無い, id の形が違う場合は None)
        """
        # id は英数字とハイフンだけ (保存場所の外を指せないように)
        if not result_id or not all(
            c.isalnum() or c == "-" for c in result_id
        ):
            return None
        path = self.results_dir / result_id
        if not (path / "result.yaml").is_file():
            return None

        return path

    def result_ids(self) -> list[str]:
        """
        結果の id を新しい順に返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        ids: list[str]
            結果の id
        """
        # result.yaml のある結果だけ (名前の頭に点のあるものは, 書いている途中)
        if not self.results_dir.is_dir():
            return []
        ids = sorted(
            (p.name for p in self.results_dir.iterdir()
             if not p.name.startswith(".")
             and (p / "result.yaml").is_file()),
            reverse=True
        )

        return ids
