# ML-Provide

学習したモデルで新しいデータを推論し, 予測から結論と「だから何をするか」を出すローカルの Web アプリ.

「機械学習を全て GUI 上で行う」のうち「推論」の段階の画面で, 推論には [ML-Inference](https://github.com/victor-von-pooh/ML-Inference) を使う. 推論パッケージ (モデルの定義, 学習した重み, 前処理のまとまり) は画面で作れる. 入力データは, [ML-Fathom](https://github.com/victor-von-pooh/ML-Fathom) で書き出したデータセット, [ML-CreateArchitecture](https://github.com/victor-von-pooh/ML-CreateArchitecture) で組んだモデルの定義, [ML-Found](https://github.com/victor-von-pooh/ML-Found) の実験.

![推論の結果: 50 件のうち 10 件を選ぶ結論と, その理由. 前提と決め直しは「調整する」に, 内訳と表は「詳しく見る」にたたむ](docs/images/result.png)

<table>
  <tr>
    <td><img src="docs/images/bundle.png" alt="推論パッケージの画面: 推論するデータを選んで「推論する」を押す欄. 問題, 意思決定, 結論の決め方は「調整する」に, 説明と結果の一覧は「詳しく見る」にたたむ"></td>
    <td><img src="docs/images/predictions.png" alt="予測の表: 元の列に, 予測, 信頼度, クラスごとの確率, 行ごとの行動と判断を足した表"></td>
  </tr>
  <tr>
    <td><img src="docs/images/decision-result.png" alt="意思決定と, 過去のデータでのバックテスト: この方針と確率の高い順の実際の得, 差の 90 % の幅"></td>
    <td><img src="docs/images/decision-quantity.png" alt="量を決める意思決定: 欠品の損を 3, 売れ残りの損を 1 として, 先の 7 日に置く量とその前提"></td>
  </tr>
  <tr>
    <td><img src="docs/images/explain.png" alt="列の重要度: 来店数の予測が店, 気温, 休日, 販促の順に頼っていることを示す横棒"></td>
    <td><img src="docs/images/policy.png" alt="方策パッケージの画面: 観測と行動の空間, 安全上の制約, 観測から決めた行動と安全上の制約の結果"></td>
  </tr>
</table>

画面の例は, 「見本の推論パッケージを入れる」で入る見本で撮った. 見本は作り方の分かる合成データと, その場で学習した小さなモデル. 各画面の例のデータは次の通り.

- 一番上と予測の表: 解約の予測の新しいデータ 50 行
- バックテスト: 解約の予測の過去のデータ 300 行
- 量を決める意思決定: 日々の売上の先の 7 日
- 列の重要度: 来店数の予測の新しいデータ
- 方策: CartPole の方策パッケージ. 方策のテンプレートの学習が実験の中に書き出したものを, 「実験の一覧から登録」で登録した

保存先のパスは既定の `~/.ml-provide` で示している.

## できること

- **推論パッケージを用意する**: 学習の結果 (モデルの定義, データセット, 実験) から作るか, ML-Inference の `make_bundle` で作ったものを場所で登録する. 問題に学習のプロジェクトを記録してあれば, 実験の一覧から選んで登録する. 試すだけなら見本の推論パッケージを入れる. ML-Studio の中では, その問題で最も新しい実験 (判定が赤の実験を除く) の推論パッケージを自動で登録する
- **推論する**: 学習のときと同じ列のファイル, 画像などのフォルダ, 音声 (WAVE, FLAC, MP3, Ogg, AIFF), 数値の配列 (`.npz` と `.npy`), 画面に書いた文を入れる. 時系列は何期も先まで予測できる. 段に分けた問題では, 前の段の予測を次の段の入力にして順に推論する
- **結論を見る**: 結果の上に, 決めたことの 1 文と, この結果が当てになるかの判定を出す. 結論の決め方を変えると, 推論し直さずに出し直す. 何期先を当てる結果では, 答えの日の実際の値と比べた答え合わせも出す. 結果は CSV で書き出せる
- **意思決定**: 量を決める, 対象を選ぶ, 振り分けるの 3 つの型で, 損得と制約から行ごとの行動を出す. 過去のデータでバックテストし, 素朴なやり方 (今のやり方を書いたときは, それも) と得を比べる. 損得と上限の値を動かして, 結論がどう変わるかも試せる. [ML-Pathfinder](https://github.com/victor-von-pooh/ML-Pathfinder) の問題をつなぐと, 問題で決めた損得と今のやり方が既定になる
- **求めた値が答えの問題の答えを受け取る**: 配置や配分のように, 学習で求めた値そのものが答えの問題を ML-Studio で選ぶと, 推論パッケージの画面の代わりに答えの表を出し, CSV で受け取れる. 守る条件を満たしていない実験や, 学習が終わっていない実験は, そのことを表示する
- **結果を比べる**: 同じ推論パッケージや同じ入力の結果, 条件を変えた結果を並べ, 何が違うかを見る
- **2 つのモデルを見比べる**: 画像を作る 2 つの推論パッケージには同じノイズを, 文から文を作る 2 つ (要約や, 文の続きを書くもの) には同じ文を渡し, 作ったものを左右に並べて, 良いほうを人が選ぶ. 30 組 (文は使える件が少なければそれより少ない組) の答えを数えて, どちらが良いと言えるかを出す. どちらのモデルが作ったかは, 見終わるまで伏せる. 文は, どちらのモデルも学習に使っていない件から選ぶ
- **予測の理由と誤差**: どの列が予測を動かしているかと, 選んだ 1 行の予測を上げた列と下げた列を出す. 推論パッケージに記録した予測誤差が実績に合っているかを確認し, 測り直す
- **表の予測の他の推論パッケージ**: 次のものも扱う
  - 画像の領域, 点群, ベクトル, 画像, 文を出すもの
  - 点群の 1 点ずつの値 (面の圧力, 動いた量, 部位の番号など) を出すもの. 渡した点群を値で色分けし, 回して見られる
  - 温度の場, 波形, 電波や光の波 (複素数) などの, 数値の配列を出すもの. 正解の配列も渡すと, 入力, 正解, 予測, 差を 1 件ずつ並べ, 外れの大きい件から見られる. 配列の名前が学習のときと違うデータでも, どれが入力と正解かを画面で選べる
  - 寸法や条件から, 部品の立体や断面の形を求めるもの. 選んだ件の立体は, 画面で回して見られる. 立体は STL, 平面の形は DXF (図面) のファイルで受け取れる
  - 道の網などのグラフ (頂点の表と辺の表) から, 頂点, 辺, グラフごとの値を求めるもの. 始めの何枚かのグラフは, 求めた値を網の図で見られる
  - 音声の分類と回帰, 時間の区間, 雑音の除去. 雑音の除去では, 入力のフォルダに正解の表 `metadata.csv` を置くと, 正解と比べた SI-SDR を参考に出す
  - 学習しない学習済みのモデルと, 似た写真の検索 (どちらも, ML-Inference で作ったものを場所で登録する)
  - 拡散やフローの生成, 表の生成
  - ランキング (推薦), グループ分け, 異常の検知, 効果の見積もり, 価格の最適化, 需要の予測と発注
  - 強化学習の方策 (観測から, 安全上の制約を当てた行動を出す)

## 使い方

### 必要なもの

- [uv](https://docs.astral.sh/uv/) 0.13.10 以上 (Python 3.11 以上が必要. uv が用意する)
- Node.js 24 以上と [pnpm](https://pnpm.io/) 11 以上 (`corepack enable` で `package.json` のバージョンが入る)

### 導入と起動

```bash
git clone --recursive https://github.com/victor-von-pooh/ML-Provide.git
cd ML-Provide
make setup   # submodule, Python と Node.js の依存 (PyTorch を含む. 初回は数分かかる)
make serve   # 画面をビルドして http://127.0.0.1:8769 で起動 (Ctrl+C で止める)
```

起動すると `ML-Provide を開く: http://127.0.0.1:8769/api/auth?token=...` の行が出るので, その URL をブラウザで開く (トークンは起動ごとに変わる. 決まったトークンにする場合は環境変数 `ML_PROVIDE_TOKEN`). ポートは `make serve PORT=8800` のように変えられる.

登録した推論パッケージ, 推論の結果, 決めた評価で測った結果, 層ごとに測った結果, 見比べの記録は `~/.ml-provide/` に置く. 場所は環境変数 `ML_PROVIDE_HOME` で変えられる. 問題の一覧は, ML-Pathfinder の保存場所 `~/.ml-pathfinder/` から読む. この場所は, ML-Pathfinder と同じ環境変数 `ML_PATHFINDER_HOME` で変えられる.

自作の部品と, 拡散のサンプリングのような繰り返しの手順も使える. 読み込むモジュールの名前を, 部品は環境変数 `ML_PROVIDE_UNITS` に, 手順は `ML_PROVIDE_PROCEDURES` に, `,` で区切って書く (`ml-provide` を直接起動するときは `--units` と `--procedures` でもよい). 部品の書き方は [ML-ModelControl の README](https://github.com/victor-von-pooh/ML-ModelControl#readme) にあり, 手順は `ml_inference.register_procedure` で登録する. モジュールを置いたディレクトリは, 環境変数 `PYTHONPATH` に足して, バックエンドの Python から import できるようにする. `make serve` は `backend` のディレクトリで起動するので, `PYTHONPATH` は絶対パスで書く. 読めないモジュールがあると起動しない. モジュールを直したら起動し直す.

組み立てたモデルは, 推論パッケージ 4 つ分までメモリに残して使い回す. メモリが足りなければ, 環境変数 `ML_PROVIDE_MODEL_CACHE` で数を減らす.

Hugging Face の学習済みのモデル (Whisper や wav2vec2 など) を使う推論パッケージに要る transformers も, `make setup` で入る.

画面は API を使って動くが, API は画面のためのもの. スクリプトから推論する場合は ML-Inference を直接使う.

## 開発

```bash
make dev-backend    # API (変更を自動で読み直す. 開く URL を出す)
make dev-frontend   # 画面 (別の端末で)
make check          # lint, 型検査, テスト
cd frontend && pnpm e2e   # 画面の E2E テスト
```

`make dev-frontend` の画面のサーバーは `/api` を Host を変えずに転送する (`frontend/vite.config.ts` の `changeOrigin: false`). バックエンドは Origin と Host が違う書き込みを断るので, Host を転送先に変えると画面からの書き込みが全て 403 になる.

README の画面の例 (`docs/images/`) は, 画面の E2E テストと同じ見本で撮る. `cd frontend && pnpm build` の後, `bash e2e/screens.sh` で起動し, 別の端末の `frontend` で `node e2e/screens.ts` を実行する.

| ディレクトリ | 内容 |
| --- | --- |
| `backend/` | API (Python, FastAPI). ML-Inference を呼び, 登録した推論パッケージと結果を保存する |
| `frontend/` | 画面 (TypeScript, React, Vite) |
| `ML-Inference/` | submodule (推論のライブラリ) |
| `ML-Quest/` | submodule (problem.yaml を読むため) |
| `docs/` | README の画面の例 (`images/`) |

## ライセンス

[MIT](LICENSE)
