import type { ArrayViewData } from '../components/array-view-utils'
import type { ValueUnit } from '../lib/arrays'

/** ディレクトリの中身の 1 つ */
export interface Entry {
  name: string
  path: string
  is_dir: boolean
  size: number | null
  bundle: boolean
}

export interface Listing {
  path: string
  parent: string | null
  home: string
  entries: Entry[]
  truncated: boolean
}

/** Finder のダイアログで選ぶ種類 */
export type FinderKind = 'file' | 'folder'

/** Finder のダイアログを使えるか (macOS で osascript があり, 手元の画面から開いたとき) */
export interface FinderInfo {
  available: boolean
}

/** Finder のダイアログで選んだ場所 (選ばずに閉じたら null) */
export interface FinderResult {
  path: string | null
}

/** 値の区分 (最後の区分は上限無し) */
export interface Band {
  label: string
  upper?: number | null
}

/** 結論の決め方 */
export interface Rules {
  min_confidence?: number | null
  positive?: string | null
  threshold?: number | null
  bands?: Band[] | null
  group_by?: string | null
}

export interface InputPlan {
  source: 'features' | 'items'
  prepend: number[]
}

/** 推論を取った実験の状態 */
export interface RunInfo {
  path: string
  status?: string | null
  monitor?: string | null
  best_value?: number | null
  best_epoch?: number | null
  final_weights?: string | null
  finished_at?: string | null
}

/** ML-Inference の describe_bundle */
export interface Description {
  path: string
  name: string | null
  created_at: string | null
  kind: string
  task: string
  target: string | null
  classes: string[]
  features: string[]
  text_column: string | null
  reading: { loader: string | null; options: Record<string, unknown> }
  steps: string[]
  item_steps: string[]
  /** 推論するデータに要る入力データ (入力データが 1 つの推論パッケージには無い) */
  materials?: { name: string; kind: string; column?: string; columns?: string[] }[]
  model: {
    name: string | null
    inputs: Record<string, InputPlan>
    output: string | null
    kind: string
  }
  run: RunInfo | null
  conclusion: Rules
  /** 意思決定の決め方の既定値 */
  decision?: Decision | null
  /** 目的の列の過去の値を使う回帰と予測の推論パッケージか (何期も先まで予測できるか) */
  forecastable?: boolean
  /** 推論パッケージ 1 つの画面で, 推論するファイルの読み方を決められるか (サーバが決める) */
  readable?: boolean
  /** 正解の列の並び (2 つ以上なら列ごとの予測だけで, 結論の決め方と意思決定は使えない. 無い前の API は 1 つ扱い) */
  targets?: string[]
  check: RunCheck | null
  /** 予測誤差の記録の要約 (意思決定の前提) */
  uncertainty?: UncertaintySummary | null
  notes: string[]
  /** 推論パッケージの形のバージョン (バージョン 3 から役割と出力の形を持つ) */
  format_version?: number | null
  /** 役割 (predict, generate, rank, group, effect. バージョン 2 までは predict) */
  role?: string
  /** 出力の形と形ごとの欄 */
  output?: OutputInfo
  /** 列の出力 (class, value, distribution) か. 偽なら結論の決め方と意思決定を使えない */
  column_output?: boolean
  /** 正解の種類と出どころ (target は前と同じく目的の列の名前) */
  target_info?: TargetInfo | null
  /** 繰り返しの手順 */
  procedure?: Procedure | null
  /** 学習済みの重みの置き方 (ノードごと) */
  pretrained?: PretrainedRecord[]
  /** 出どころから読んだ重みの警告 (モデルを組み立てた後に出る) */
  pretrained_warnings?: string[]
  /** 学習済みの重みのライセンス (重みごと. 学習済みの重みを使わなければ空) */
  licenses?: WeightLicense[]
  /** バージョン 2 のデータセットの推論パッケージ (バージョン 4) の 1 件の扱い */
  items?: ItemsInfo | null
  /** 学習済みのモデルの推論パッケージ (バージョン 6) の出どころ, 前処理, ライセンスと重みの保存場所 */
  ready?: ReadyInfo | null
  /** ランキングの推論パッケージ (バージョン 8) の番号の表と索引の大きさ, 件数の既定, 反応の表の列 */
  rank?: RankInfo | null
  /** 群分けの推論パッケージ (バージョン 9) の群の数, 群を作る列, 学習の群の安定性と群の要約 */
  group?: GroupInfo | null
  /** 異常の度合いの推論パッケージ (バージョン 11) の度合いの決め方, 列, 件数の上限, 正常の行の分布, 実験の評価 */
  anomaly?: AnomalyInfo | null
  /** 効果の推論パッケージ (バージョン 12 と 18) の効果の決め方, 列, 配る数の上限, 学習用の行の効果の分布, 実験の評価と Qini 曲線 */
  uplift?: UpliftInfo | null
  /** 値段の推論パッケージ (バージョン 13) の列, 値段の候補と変える幅の上限, 学習用の分割の要約, 実験の評価 */
  price?: PriceInfo | null
  /** 需要の推論パッケージ (バージョン 14) の列, 先の期間, 学んだ水準, 発注の損と上限, 学習用の分割の要約, 実験の評価 */
  demand?: DemandInfo | null
  /** 検索の推論パッケージ (バージョン 15) の索引の大きさ, 返す件数の既定, 待ち時間の上限, 骨組みの評価 */
  search?: SearchInfo | null
  /** 書いた式で値を求める推論パッケージ (バージョン 26) の値の名前と式 */
  formula?: FormulaInfo | null
  /** 言語モデルの推論パッケージ (バージョン 28) の文の渡し方と書かせ方 */
  language?: LanguageInfo | null
}

/** 言語モデルの推論パッケージの, 文の渡し方と書かせ方 */
export interface LanguageInfo {
  /** 学習で問いに使った列の名前 (2 つ以上の列をつないだモデルでは, つないだ名前) */
  column: string
  /** 学習で問いに使った列 (2 つ以上なら, この順につないで 1 つの文にする) */
  columns?: string[]
  /** 対話の返事を書くか (偽なら, 渡した文のすぐ後の続きを書く) */
  chat: boolean
  /** 文だけを渡したときに先頭に置く system の発言 (無ければ null) */
  system: string | null
  /** 渡せる長さと, 書かせる長さの上限のトークンの数 */
  max_tokens: number
  new_tokens: number
  /** 渡し方と書かせ方の説明の文 */
  sentences: string[]
}

/** 画面に書いた 1 件の文 (2 つ以上の列をつなぐモデルでは, 列の名前ごとの文) */
export type AskedText = string | Record<string, string>

/** 言語モデルに渡すファイルの, 文として読む列と件数 (`POST /api/bundles/{id}/asked`) */
export interface AskedFile {
  /** ファイルの列 (1 行に 1 つの文を書いた .txt など, 列が無ければ空) */
  columns: string[]
  /** 文として読む列 (どれか決められなければ null) */
  column: string | null
  /** 学習に使った列の名前 */
  trained: string
  /** つないで 1 つの文にする列 (1 つの列だけを読むモデルなら空) と, そのうちファイルに無い列 */
  joined: string[]
  lost: string[]
  /** 件の数と, そのうち空の文の数 (列を決められなければ null) */
  count: number | null
  empty: number | null
  /** 先頭の数件 (talk は会話のときだけ, モデルに渡す発言の並び) */
  samples: { text: string; talk: Turn[] | null }[]
  /** 前に 1 件を書くのにかかった秒 (測っていなければ null) */
  seconds: number | null
}

/** 言語モデルに, ファイルの全ての件を裏で書かせている処理の進み */
export interface Writing {
  running: boolean
  /** 止めるように頼んだか (書いている 1 件が終わると止まる) */
  stopping: boolean
  /** 書き終えた件の数と, 書く件の数 (モデルを読み込むまでは null) */
  count: number
  total: number | null
  /** 残りの件にかかる秒の見込み (1 件も書き終えていなければ null) */
  left: number | null
  /** 渡したファイル */
  source: string
  /** 残した結果の id (終わるまでは null) */
  result: string | null
  /** 書けなかった理由 */
  error: string | null
}

/** グラフ 1 枚の頂点の置き場所と, 辺の両端 (頂点の番号. 頂点の表に無い頂点なら null) */
export interface GraphPicture {
  names: (string | null)[]
  /** 置き場所. 横も縦も 0 から始まり, 長い方の端が 1 */
  x: number[]
  y: number[]
  from: (number | null)[]
  to: (number | null)[]
}

/** 図にするグラフの 1 枚 */
export interface PicturedGraph {
  name: string
  /** 推論しなかった理由 (推論したグラフは空) */
  reason: string
  nodes: number
  edges: number
  /** 大きすぎて図にしていないグラフは null */
  picture: GraphPicture | null
  /** 列ごとの求めた値 (頂点か辺の順. グラフ 1 枚に 1 つの値なら 1 つ) */
  values: Record<string, (number | null)[]>
}

/** 始めの何枚かのグラフの図と, 求めた値 (`GET /api/results/{id}/graphs`) */
export interface GraphPictures {
  /** 値が 1 行に 1 つある表 */
  table: 'nodes' | 'edges' | 'graphs'
  /** 渡したグラフの枚数 (graphs は始めの何枚かだけ) */
  count: number
  /** 図にする頂点と辺の数の上限 */
  most_nodes: number
  most_edges: number
  /** 求めた値の列 */
  columns: string[]
  graphs: PicturedGraph[]
}

/** 立体を回して見る図の値 (STL に書く面の三角形) */
export interface SolidShape {
  /** 頂点の座標 (x, y, z) */
  points: number[][]
  /** 三角形ごとの頂点の番号 (外から見て反時計回り) */
  faces: number[][]
  /** 閉じた面か (閉じた面では裏側が見えない) */
  closed: boolean
  /** 細かすぎるので, 三角形を減らしたか */
  coarse: boolean
}

/** 結果の 1 件から取り出した, 立体か平面の形の説明 */
export interface ShapeTold {
  /** 受け取るファイルの拡張子 (立体は .stl, 平面の形は .dxf) */
  suffix: '.stl' | '.dxf'
  /** ファイルを作れるか */
  made: boolean
  /** 大きさと, 使う前に知っておくことの文. 作れなければその理由 */
  sentences: string[]
  /** 立体の図の値 (平面の形と, 形が決まらない件では null) */
  solid: SolidShape | null
}

/** 書いた式で求める値の説明 */
export interface FormulaInfo {
  name: string
  formula: string
  /** 渡した件を一度に計算するか (件どうしの値を混ぜる式) */
  whole: boolean
  /** 式の中の乱数の種 (乱数を引かない式は null) */
  seed: number | null
  /** 結果に添える文 */
  sentences: string[]
  /**
   * 1 件の答えから立体の表面か平面の形の輪郭を取り出すときの書き方 (ほかの式は無し). 大きさは,
   * 1 マスの大きさ (cell) か, 座標の範囲 (axes) で決まる
   */
  shape?: {
    form: 'surface' | 'outline'
    relation: string
    cell?: number[]
    axes?: { name: string; low: number; high: number }[]
  } | null
  /** 座標から値を求める式の座標 (ほかの式は無し) */
  points?: FormulaPoint[]
  /**
   * 途中の値に, 測ったデータを渡す式の値 (ほかの式は無し). 音声か画像のファイルで渡す値は
   * FormulaFile, 配列か表で渡す値は FormulaTake (1 つの式に混ざらない)
   */
  takes?: FormulaTake[] | FormulaFile[]
  /** 推論パッケージの中の, 測ったデータの見本のファイルの名前 (無ければ null) */
  sample?: string | null
  /** グラフの頂点の表と辺の表などから値を求める式の, 渡す表 (ほかの式は無し) */
  tables?: FormulaTable[]
  /**
   * 学習で値をそのまま比べた正解の名前と, 比べた式の名前 (正解と比べない値は無し). column は, 1 件に 1 つの
   * 数を比べる, 渡すデータの列の名前 (正解の配列と比べる値は無し)
   */
  truth?: { data: string; compared: string; column?: string }
}

/** グラフの頂点の表のように, 1 件が何行かになる表の 1 つ */
export interface FormulaTable {
  name: string
  /** 画面の呼び名 (頂点, 辺, グラフ) */
  label: string
  /** どのグラフの行かの列 (1 枚だけを学習したなど, 無ければ null) */
  item: string | null
  /** 行の名前の列 (無ければ null) */
  key: string | null
  /** ほかの表の行の名前を書く列 (辺の両端) */
  links: string[]
  /** 式に使う値の列 */
  values: string[]
  /** 渡さないと計算できない表か */
  needed: boolean
  /** 答えの並ぶ表か */
  answer: boolean
}

/** 式の途中の値のうち, 学習の後に測ったデータを渡すものの 1 つ */
export interface FormulaTake {
  name: string
  /** 1 件の形 */
  shape: number[]
  complex: boolean
  /** 表で渡すときの, 1 件の中の順の列の名前 (列が多すぎれば空で, 配列のファイルだけを渡す) */
  columns: string[]
  /** 学習で見た値の範囲 (複素数は絶対値) */
  low: number
  high: number
  /** 学習で見た 1 件の大きさ (二乗平均の平方根) の範囲 */
  size_low: number
  size_high: number
  /** 文字の列 (材質など) の値を渡すときの, 番号の順の種類の名前 (ほかの値は無し) */
  kinds?: string[]
}

/** 式の途中の値のうち, 学習の後に音声か画像のファイルを渡すものの 1 つ */
export interface FormulaFile {
  name: string
  kind: 'audio' | 'image'
  /** 学習のデータに足した入力データのうち, 代わりに渡すものの名前 (先頭のものか, 入力データが 1 つなら null) */
  material: string | null
  /** 1 件の形 (音声はチャンネルとサンプル, 画像はチャンネル, 縦, 横) */
  shape: number[]
  /** 音声をそろえる周波数 (画像と, 分からない音声は null) */
  rate: number | null
}

/** 座標から値を求める式が受け取る座標の 1 つ */
export interface FormulaPoint {
  name: string
  /** 表から使う列の名前 (式が値を決めている座標は空) */
  columns: string[]
  /** 学習した範囲 */
  low: number
  high: number
}

/** 学習の後に使う値の 1 つと, その推論パッケージ */
export interface FormulaValue {
  name: string
  formula: string
  /** 登録した推論パッケージの id (登録していなければ null) */
  bundle_id: string | null
  /** 推論パッケージを作れなかった理由 (作れていれば null) */
  reason: string | null
  /** 開いている推論パッケージか */
  current: boolean
}

/** 検索の推論パッケージの骨組みの評価 (検証用の問いの Recall@K と NDCG@K と, 比べる相手) */
export interface SearchEvaluation {
  split: string
  queries: number
  k: number
  recall_at_k: number
  ndcg_at_k: number
  recall_at_k_baseline: number
  ndcg_at_k_baseline: number
  recall_at_k_diff: number
  ndcg_at_k_diff: number
  baseline: string | null
}

/** 検索の推論パッケージの search の欄 (ML-Inference の describe_bundle の search) */
export interface SearchInfo {
  /** 索引の写真の数 */
  items: number
  /** 埋め込みの幅 */
  width: number
  /** 返す件数の既定 */
  k: number
  /** 1 件の問いの待ち時間の上限 (ミリ秒. 無ければ null) */
  max_latency_ms: number | null
  /** 索引の写真に種類があるか */
  labeled: boolean
  /** 索引の写真のディレクトリ (無ければ null) */
  root: string | null
  /** 骨組みの評価 (種類が無ければ null) */
  evaluation: SearchEvaluation | null
}

/** 検索の結果の, 件数, 索引, 待ち時間, 評価 */
export interface SearchResultInfo {
  k: number
  items: number
  max_latency_ms: number | null
  labeled: boolean
  evaluation: SearchEvaluation | null
  /** 並べた問いの待ち時間の中央値と最大 (無ければ null) */
  latency: { median: number; max: number } | null
  /** 上限を超えた問いの数 (上限が無ければ null) */
  over_latency: number | null
}

/** 需要の推論パッケージの実験の 1 つの分割の評価 */
export interface DemandEvaluation {
  rows: number
  products: number
  /** 需要の 0.5 の分位点の MAE と, pinball loss */
  mae: number
  pinball_loss: number
  /** 選んだ発注の数の損の和と, 前の期間と同じ数の発注の損の和, 差と比 (比べる損が 0 なら null) */
  order_cost: number
  baseline_cost: number
  order_cost_saving: number
  order_cost_ratio: number | null
  /** 上限で切った行の数 */
  capped: number
}

/** 需要の推論パッケージの demand の欄 */
export interface DemandInfo {
  /** 予測に使う列 (前処理の後の列) */
  features: string[]
  product: string
  date: string
  units: string
  stock: string | null
  id: string
  /** 先の期間の日数と, 実験の発注を決める日の間隔の日数 */
  horizon: number
  interval: number
  /** 学んだ水準 (小さい順) */
  levels: number[]
  shortage_cost: number
  holding_cost: number
  max_order: number
  /** 実験の発注の数の表の行の数 */
  rows: number
  train: { rows: number; products: number; demand_mean: number | null } | null
  evaluations: Record<string, DemandEvaluation>
  /** 元の表で決めた発注の数と実験の発注の数の比べ (比べた場合だけ) */
  check: { rows: number; agreement: number; max_diff: number; pinball_loss: number | null } | null
}

/** 需要の結果のまとめ (ML-Inference の需要の結論) */
export interface DemandSummary extends Counts {
  id: string | null
  product: string | null
  date: string | null
  /** 予測の表の在庫の数の列 (在庫の数の列が無い推論パッケージか表に無ければ null) */
  stock: string | null
  horizon: number
  levels: number[]
  /** 予測した行の発注を決める日 (無ければ null) */
  dates: { min: string; max: string } | null
  /** 0.5 の点の平均と和 (予測した行が無ければ null) */
  prediction: { mean: number; total: number } | null
  /** 前の期間の合計の平均と数えた行 (予測した行が無ければ null) */
  previous: { mean: number | null; counted: number } | null
  train: DemandInfo['train']
  evaluations: Record<string, DemandEvaluation>
}

/** 水準 τ の分位点から在庫を引いて発注する判断のまとめ (意思決定の結果の summary) */
export interface OrderDecisionSummary {
  rows: number
  undecided: number
  ordered: number
  total: number
  capped: number
  /** 水準 τ と使った水準 (範囲の外なら端の水準) */
  level: number
  used_level: number
  outside: boolean
  expected_cost: number
  /** 前の期間の合計のある行の数と, その行のこの決め方と前の期間と同じ数の発注の見込みの損の和 */
  compared: number
  compared_cost: number
  baseline_cost: number
  saving: number
  /** compared_cost / baseline_cost (baseline_cost が 0 なら null) */
  ratio: number | null
  shortage_cost: number
  holding_cost: number
  max_order: number
}

/** 需要の結果の分位点の要約 (結果の demand の欄) */
export interface DemandQuantiles {
  horizon: number
  levels: number[]
  /** 水準ごとの予測した行の分位点の平均 (予測した行が無ければ null) */
  quantiles: number[] | null
  /** 幅を数える水準 (最も小さい水準と最も大きい水準) */
  low: number
  high: number
  /** 最も小さい水準から最も大きい水準までの分位点の幅の分布 (予測した行が無ければ null) */
  width: {
    counted: number
    mean: number
    min: number
    p10: number
    p50: number
    p90: number
    max: number
  } | null
}

/** 発注の数を決めた 1 行 (GET /api/results/{id}/orders) */
export interface OrderRow {
  row: number
  id: string | number | boolean | null
  product_id: string | number | boolean | null
  /** 水準の小さい順の分位点 */
  quantiles: (number | null)[]
  order_date: string | null
  on_hand: number | null
  previous_demand: number | null
  prediction: number | null
  quantile: number | null
  order: number | null
  capped: boolean | null
  expected_cost: number | null
  baseline_order: number | null
  baseline_cost: number | null
}

/** 発注の数 (発注の数の大きい順. offset から) */
export interface OrderRows {
  id: string | null
  product: string | null
  levels: number[]
  shortage_cost: number | null
  holding_cost: number | null
  max_order: number | null
  total: number
  offset: number
  rows: OrderRow[]
}

/** 値段の推論パッケージの実験の 1 つの分割の評価 */
export interface PriceEvaluation {
  rows: number
  products: number
  /** 記録の値段での売れた数の予測の MAE と RMSE */
  mae: number
  rmse: number
  /** 弾力性の平均 (%. 数えた行が無ければ null) */
  elasticity: number | null
  elasticity_counted: number
  /** 選んだ値段の見込みの利益の和と今の値段での和, 差と比 (今の和が 0 以下なら比は null) */
  profit: number
  current_profit: number
  profit_gain: number
  profit_ratio: number | null
  /** 値段を変える商品の数 */
  changed: number
  max_change: number
}

/** 値段の推論パッケージの price の欄 */
export interface PriceInfo {
  /** 予測に使う列 (前処理の後の列. 最後が値段の列) */
  features: string[]
  price: string
  units: string
  cost: string | null
  product: string | null
  id: string
  /** 今の値段に対する変える割合の候補 */
  candidates: number[]
  max_change: number
  /** 弾力性を数える値段の上げ幅 (割合) */
  elasticity_step: number
  /** 実験の今の値段の決め方 (median か row) */
  current: string
  /** 実験の選んだ値段の表の行の数 */
  rows: number
  train: { products: number; changed: number; elasticity: number | null }
  evaluations: Record<string, PriceEvaluation>
  /** 元の表で選んだ値段と実験の選んだ値段の比べ (比べられた場合だけ) */
  check: { rows: number; agreement: number; max_diff: number } | null
}

/** 弾力性の分布 (結果の price の欄) */
export interface ElasticityDistribution {
  counted: number
  mean: number
  min: number
  p10: number
  p50: number
  p90: number
  max: number
  /** 弾力性が負の行の割合 */
  negative: number
}

/** 値段の結果のまとめ (ML-Inference の値段の結論) */
export interface PriceSummary extends Counts {
  id: string | null
  product: string | null
  /** 予測の表の原価の列 (原価の列が無い推論パッケージか表に無ければ null) */
  cost: string | null
  /** 今の値段での予測した数 (予測した行が無ければ null) */
  units: { mean: number; total: number } | null
  /** 弾力性の平均 (数える行が無ければ null) と数えた行 */
  elasticity: { mean: number | null; counted: number } | null
  train: PriceInfo['train']
  evaluations: Record<string, PriceEvaluation>
  /** 渡した表の売れた数で数えた誤差 (数えなければ null) */
  measured: { rows: number; excluded: number; mae: number; rmse: number } | null
}

/** 上限の中で利益が最も大きい値段を選ぶ判断のまとめ (意思決定の結果の summary) */
export interface PriceDecisionSummary {
  rows: number
  undecided: number
  changed: number
  raised: number
  lowered: number
  total: number
  current_total: number
  gain: number
  /** total / current_total (current_total が 0 以下なら null) */
  ratio: number | null
  candidates: number[]
  max_change: number
  /** 上限を超える候補の方が見込みの利益の大きい行の数 */
  limited: number
}

/** 選んだ値段の 1 行 (GET /api/results/{id}/prices) */
export interface PriceRow {
  row: number
  id: string | number | boolean | null
  product_id: string | number | boolean | null
  current_price: number | null
  cost: number | null
  change: number | null
  price: number | null
  units: number | null
  price_units: number | null
  current_profit: number | null
  profit: number | null
  elasticity: number | null
}

/** 選んだ値段 (見込みの利益の差の大きい順. offset から) */
export interface PriceRows {
  id: string | null
  product: string | null
  candidates: number[] | null
  max_change: number | null
  total: number
  offset: number
  rows: PriceRow[]
}

/** 効果の分布 (学習用の行は rows も) */
export interface EffectDistribution {
  rows?: number
  mean: number
  min: number
  p10: number
  p50: number
  p90: number
  max: number
  /** 効果が 0 より大きい行の割合 */
  positive: number
}

/** 実験の 1 つの分割の Qini 係数と上位 K 割の効果の差 */
export interface UpliftEvaluation {
  rows: number
  /** 処置の群と対照の群の行の数 */
  treated: number
  control: number
  k: number
  qini: number
  /** 上位 K 割の効果の差 (上位に片方の群が無ければ null) */
  uplift_at_k: number | null
  /** 分割の全ての行の結果の差 (処置の群 − 対照の群) */
  effect: number
  /** 効果の見積もりの平均 */
  estimated: number
}

/** 実験の 1 つの分割の Qini 曲線 (列ごとの値の並び) */
export interface QiniCurve {
  rows: number[]
  fraction: number[]
  qini: number[]
  random: number[]
}

/** 効果の推論パッケージの uplift の欄 */
export interface UpliftInfo {
  /** t_learner (処置の群と対照の群の 2 つの予測の差) か s_learner (処置の列を入力の終わりに足した 1 つの予測の差) */
  learner: string
  /** binary (結果が起きたか) か amount (量) */
  outcome: string
  /** 見積もりに使う列 (前処理の後の列) */
  features: string[]
  id: string
  /** 処置の列 */
  treatment: string
  /** モデルの入力の名前 */
  input?: string
  /** t_learner のモデルの処置したときの予測の出力の名前 */
  treated?: string
  /** t_learner のモデルのしないときの予測の出力の名前 */
  control?: string
  /** s_learner のモデルの結果の予測の出力の名前 (処置の列を 1 と 0 にして 2 回予測する) */
  output?: string
  /** 配る数の上限 (無ければ null) */
  budget: number | null
  /** 評価の上位 K 割の K (0 より大きく 1 以下) */
  k: number
  /** 実験の行ごとの効果の表の行の数 */
  rows: number
  train: EffectDistribution
  evaluations: Record<string, UpliftEvaluation>
  curves: Record<string, QiniCurve>
  /** 元の表の効果と実験の効果の比べ (表を渡して作った場合だけ) */
  check: { rows: number; agreement: number; max_diff: number } | null
}

/** 効果の上位の 1 行 (ML-Inference の効果の結論の top) */
export interface UpliftTopRow {
  row: number
  id: string | number | boolean | null
  effect: number
  treated: number
  control: number
}

/** 渡した表で数え直した Qini 係数のブートストラップの信頼区間 */
export interface QiniInterval {
  /** 区間の下端 (2.5 % 点) */
  low: number
  /** 区間の上端 (97.5 % 点) */
  high: number
  /** 区間の水準 (0.95) */
  level: number
  /** 選び直した回数 */
  draws: number
  /** 乱数の種 */
  seed: number
  /** percentile は選び直した値の 2.5 % 点と 97.5 % 点, normal は表の値 ∓ 1.96 × 選び直しの標準偏差 (古い結果は無い) */
  method?: 'percentile' | 'normal'
  /** good は区間が 0 より上, bad は 0 より下, chance は 0 を含む */
  verdict: 'good' | 'bad' | 'chance'
}

/** 渡した表の処置と結果で数え直した評価 */
export interface UpliftMeasured {
  rows: number
  treated: number
  control: number
  /** 処置か結果を読めずに除いた行の数 */
  excluded: number
  k: number
  qini: number
  uplift_at_k: number | null
  effect: number
}

/** 効果の結果のまとめ (ML-Inference の効果の結論) */
export interface UpliftSummary extends Counts {
  outcome: string
  id: string | null
  /** 予測した行の効果の分布 (予測した行が無ければ null) */
  distribution: EffectDistribution | null
  train: EffectDistribution
  /** 効果の高い上位 K 割 (行が 0 なら null) */
  top_k: { k: number; rows: number; mean: number; lowest: number } | null
  top: UpliftTopRow[]
  evaluations: Record<string, UpliftEvaluation>
  measured: UpliftMeasured | null
}

/** 効果の上位から配る判断のまとめ (意思決定の結果の summary) */
export interface TreatSummary {
  rows: number
  acted: number
  budget: number
  /** 配る行の最も低い効果 (配る行が無ければ null) */
  lowest: number | null
  /** 配る行の効果の和 */
  gain: number
  /** 効果が正なのに上限で配らない行の数 */
  left_positive: number
  /** 上限の中で効果が 0 以下で配らない行の数 */
  nonpositive: number
}

/** 配る 1 行 (GET /api/results/{id}/treated) */
export interface TreatedRow {
  row: number
  id: string | number | boolean | null
  rank: number | null
  effect: number | null
  treated: number | null
  control: number | null
}

/** 配る行 (効果の高い順. offset から) */
export interface TreatedRows {
  id: string | null
  budget: number | null
  total: number
  offset: number
  rows: TreatedRow[]
}

/** 学習用の正常の行の度合いの分布 */
export interface AnomalyNormal {
  rows: number
  mean: number
  p50: number
  p90: number
  p95: number
  p99: number
  max: number
}

/** 実験の 1 つの分割の Precision@K と PR-AUC (異常の行のある分割だけ) */
export interface AnomalyEvaluation {
  rows: number
  anomalies: number
  k: number
  precision_at_k: number | null
  average_precision: number | null
}

/** 異常の度合いの推論パッケージの anomaly の欄 */
export interface AnomalyInfo {
  /** autoencoder (オートエンコーダーの再構成誤差) か distance (正常の行の中心からの距離) */
  score: string
  /** 度合いに使う列 (前処理の後の列) */
  features: string[]
  /** 行の id の列 (人の確認の記録が行を指す) */
  id: string
  /** 回せる件数の上限 (人が 1 回に確認する件数) */
  capacity: number
  /** 実験の評価の上位 K 件の K */
  k: number
  /** 実験の行ごとの度合いの表の行の数 */
  rows: number
  normal: AnomalyNormal
  /** 分割の名前から評価 */
  evaluations: Record<string, AnomalyEvaluation>
  /** 元の表の度合いと実験の度合いの比べ (表を渡して作った場合だけ) */
  check: { rows: number; agreement: number; max_diff: number } | null
}

/** 度合いの上位の 1 行 (ML-Inference の異常の度合いの結論の top) */
export interface AnomalyTopRow {
  /** 予測の表の行の位置 */
  row: number
  /** 行の id の値 (表に id の列が無ければ null) */
  id: string | number | boolean | null
  score: number
  /** 最も外れた列とその割合 */
  column: string | null
  column_share: number | null
}

/** 異常の度合いの結果のまとめ (ML-Inference の異常の度合いの結論) */
export interface AnomalySummary extends Counts {
  score: string
  /** 予測の表の行の id の列 (無ければ null) */
  id: string | null
  /** 予測した行の度合いの分布 (予測した行が無ければ null) */
  distribution: { p50: number; p90: number; p99: number; max: number } | null
  normal: AnomalyNormal
  /** 学習用の正常の行の 99 % 点を超えた行の数 */
  beyond_normal: number
  top: AnomalyTopRow[]
  evaluations: Record<string, AnomalyEvaluation>
}

/** 異常の度合いの振り分けのまとめ (意思決定の結果の summary) */
export interface TriageSummary {
  rows: number
  acted: number
  capacity: number
  /** 回した行の最も低い度合い (回す行が無ければ null) */
  lowest: number | null
  normal_p99: number
  /** 回さなかった行のうち 99 % 点を超えた行の数 */
  left_beyond: number
}

/** 人の確認の判断 */
export type Judgment = 'anomaly' | 'normal'

/** 人の確認に回した 1 行 (GET /api/results/{id}/queue) */
export interface ReviewQueueRow {
  row: number
  /** 記録に使う行の id (id の列の無い結果は行の位置. id の値の欠けた行は null) */
  key: string | number | null
  id: string | number | boolean | null
  score: number | null
  rank: number | null
  column: string | null
  column_share: number | null
  /** 今の判断 (その行の最後の記録. 無ければ null) */
  judgment: Judgment | null
  reviewer: string | null
  reviewed_at: string | null
}

/** 人の確認の待ち行列 */
export interface ReviewQueue {
  /** 行の id の列 (無ければ null) */
  id: string | null
  /** 回せる件数の上限 (人が 1 回に確認する件数. 振り分けていなければ null) */
  capacity: number | null
  /** 人の確認を使えない理由 (行の id の重なり. 使えれば null で, 理由があれば rows は空) */
  problem?: string | null
  rows: ReviewQueueRow[]
}

/** 人の確認の記録の 1 件 (ML-Inference の reviews.csv の 1 行) */
export interface ReviewRecord {
  id: string
  judgment: string
  reviewer: string
  reviewed_at: string
}

/**
 * 群の要約の 1 行 (ML-Inference の group_summary. ML-EDA の describe_groups の行の形).
 * group は群の番号か, 最後の行の「全体」. 群を作る列ごとの値. 数の列は平均,
 * 種類の列は最も多い値と割合の文 (行の無い群は null)
 */
export interface ClusterRow {
  group: number | string
  rows: number
  share: number
  /**
   * 学習のときの作り直した群との Jaccard 係数の平均 (全体は null). 公開モデルの特徴で分けた群は,
   * 群ごとの値を持たない
   */
  stability?: number | null
  [column: string]: number | string | null | undefined
}

/**
 * 学習の群の安定性 (実験の group_stability の行のコピーと, 比べる相手の名前とエポック).
 * 公開モデルの特徴で分けた群は, 比べる相手と ARI の最も低い値を持たず, stable を持つ
 */
export interface ClusterStability {
  k: number
  /** seed (種を変えて作り直す) か sample (標本を変えて作り直す) */
  method: string
  repeats: number
  ari: number
  ari_baseline?: number
  ari_diff?: number
  ari_min?: number
  ari_min_baseline?: number
  ari_min_diff?: number
  silhouette: number
  silhouette_baseline?: number
  silhouette_diff?: number
  baseline?: string | null
  epoch?: number | null
  /** 分け直しても同じ分け方になるか */
  stable?: boolean
}

/** 公開モデルの特徴で群に分けた件の種類 */
export type GroupItemKind = 'audio' | 'image' | 'text'

/** 公開モデルの特徴の取り出し方 (推論パッケージの group.extract) */
export interface GroupExtract {
  kind: GroupItemKind
  /** 公開モデルの名前か, 手元のフォルダの場所 */
  name: string
  layer: number
  /** 音声の 1 件から読む長さ (真ん中の秒数. 全体を読むなら null) */
  seconds: number | null
}

/** 挙げた 2 組を比べた結果 (推論パッケージの group.compared) */
export interface GroupCompared {
  first: string
  second: string
  /** 組の名前を持つ列 */
  column?: string | null
  /** 近い件が同じ組だった割合と, 組を混ぜたときの割合 */
  same: number
  chance: number
  /** 離れているか (件数が少なくて決められなければ null) */
  apart: boolean | null
}

/** 群分けの推論パッケージの group の欄 */
export interface GroupInfo {
  k: number
  /** 群を作る列 (群の要約の列の順) */
  columns: string[]
  /** 符号化した行の幅 (学習済みの埋め込みの群分けの推論パッケージ (バージョン 10) は列を符号化しないので null) と埋め込みの幅 */
  features: number | null
  width: number
  /** 実験の群の割り当ての表の行を見分ける列 (行の番号なら null) */
  id: string | null
  /** 学習で群に分けた行の数 */
  rows: number
  stability: ClusterStability
  /** 学習のときの群の要約 (最後は全体) */
  summary: ClusterRow[]
  /** 学習の表を推論パッケージで割り当て直した一致 (学習の表を渡して作った場合だけ) */
  check: { rows: number; agreement: number } | null
  /** 群の中心から遠い行の上限 (バージョン 16 と 17 と, 公開モデルの特徴で分けたもの) */
  far?: GroupFar | null
  /** 公開モデルの特徴の取り出し方 (公開モデルの特徴で分けたものだけ. columns は件ごとの情報の列) */
  extract?: GroupExtract | null
  compared?: GroupCompared | null
}

/** 群の中心から遠い行の上限 (推論パッケージの group.far) */
export interface GroupFar {
  /** 上限にした, 学習の行の距離の分位点 (0.99) */
  quantile: number
  /** 距離を数えた学習の行の数 */
  rows: number
  /** 群の番号の順の距離の上限 (行の無かった群は null) */
  thresholds: (number | null)[]
}

/** 群ごとの群の中心から遠い行の件数 (ML-Inference の group_far の groups の 1 つ) */
export interface ClusterFarGroup {
  group: number
  /** 群の中心から遠い行の数 */
  rows: number
  /** 群の距離の上限 (行の無かった群は null) */
  threshold: number | null
}

/** 群の中心から遠い行の件数 (結論の summary.far) */
export interface ClusterFar {
  quantile: number
  /** 群の中心から遠い行の数 */
  rows: number
  groups: ClusterFarGroup[]
}

/** 群の代表の行の 1 行 (ML-Inference の group_representatives の rows の 1 つ) */
export interface ClusterRepresentativeRow {
  /** 予測の表の行の位置 (0 から. 割り当てた行の表の # と同じ) */
  row: number
  /** 群の中心までの埋め込みの空間の距離 */
  distance: number
  /** 群を作る列の名前から元の値 (欠けは null) */
  values: Record<string, number | string | boolean | null>
}

/** 群ごとの代表の行 (群の中心に近い順. 行の無い群は rows が空) */
export interface ClusterRepresentatives {
  group: number
  rows: ClusterRepresentativeRow[]
}

/** 件数を変えて求めた群の代表の行 (GET /api/results/{id}/representatives) */
export interface Representatives {
  count: number
  groups: ClusterRepresentatives[]
}

/** 群分けの結果に残した, 群を作る列と学習のときの群の要約 */
export interface GroupingInfo {
  k: number
  columns: string[]
  learned: ClusterRow[]
  /** 推論した表で値が全て文字だった元の列 (読み直すときに文字で読む) */
  texts?: string[]
  /** 推論パッケージの群の中心から遠い行の上限のコピー (バージョン 16 と 17 のパッケージの結果だけ) */
  far?: GroupFar
  /** 推論した写真の縮小画像を読める目印 (写真を群に分けた結果だけ) */
  photos?: boolean
  /** 件の種類と, 件の場所か文の列 (公開モデルの特徴で分けた結果だけ) */
  kind?: GroupItemKind
  id?: string
}

/** 反応の表 (前に反応した品物と正解の反応) の列の名前 */
export interface RankColumns {
  user: string
  item: string
  reaction?: string | null
}

/** ランキングの推論パッケージの rank の欄 */
export interface RankInfo {
  users: number
  items: number
  width: number
  scale: number
  /** 並べる件数の既定 (問題の設定の rank.k) */
  k: number
  columns: RankColumns
}

/** ランキングの結果の Recall@K と NDCG (正解の反応の表を渡した場合) */
export interface RankMetrics {
  /** 数えたユーザー (正解のあるユーザー) の数 */
  users: number
  k: number
  recall_at_k: number
  ndcg: number
}

/** ランキングの結果に残した, 件数, 除いたか, 使った表と評価 */
export interface RankingInfo {
  k: number
  excluded: boolean
  columns: RankColumns
  seen: string | null
  truth: string | null
  metrics: RankMetrics | null
}

/** 学習済みのモデルの重みのライセンス (画面は alert が真なら message と source で警告する) */
export interface ReadyLicense {
  license: string | null
  status: string | null
  redistributable: boolean | null
  gated: boolean | null
  alert: boolean | null
  message: string | null
  source: string | null
  url: string | null
  /** 商用で使えるか分からない理由の印 (分類が unknown のときだけ) */
  unknown_reason?: string | null
  /** 分類の元 (source は配布元の記載, user は使う人の記載) */
  basis?: string | null
  /** ライセンスが求める表示の義務 */
  attribution?: string | null
  /** クレジット表記の例 */
  credit?: string | null
}

/**
 * 推論パッケージが使う学習済みの重みのライセンス (ML-Inference の weight_licenses に分類の名前を足したもの).
 * 理由の文と確認の手順は ML-ModelControl が持ち, 画面はコピーせずに出す
 */
export interface WeightLicense {
  /** ノードの名前 (学習済みのモデルの推論パッケージは null) */
  node: string | null
  name: string
  /** 推論パッケージの重みが, この重みを元に学習したものか */
  trained: boolean
  license: string | null
  status: string
  status_name: string
  unknown_reason: string | null
  /** 分からない理由の文 */
  reason: string | null
  /** 確認する手順の文 (分類が unknown のときだけ) */
  steps: string | null
  basis: string
  /** 申請制の重みか (学習済みのモデルの推論パッケージだけ. 学習した推論パッケージの記録には無い) */
  gated?: boolean | null
  /** 配布元のページ */
  url: string | null
  source: string | null
  attribution: string | null
  credit: string | null
}

/** 学習済みのモデルの前処理 (短い辺をそろえ, 真ん中を切り出し, 正規化する) */
export interface ReadyPreprocess {
  resize: number
  crop: number
  interpolation: string
  mean: number[]
  std: number[]
}

/** 学習済みのモデルの推論パッケージの ready の欄 */
export interface ReadyInfo {
  library: string
  model: string
  weights: string
  input: string
  preprocess: ReadyPreprocess
  url: string | null
  file: string | null
  license: ReadyLicense | null
  /** 出どころの重みのファイルを置く場所と, そこにあるか (無ければ初回に取りに行く) */
  weights_file: string
  weights_cached: boolean
}

/** バージョン 4 の推論パッケージの 1 件の扱い (学習のスクリプトと同じ扱いを推論でかける) */
export interface ItemsInfo {
  /** モデルに渡す入力の項目の名前と種類 (image, capture, point_cloud) */
  input: string
  input_kind?: string | null
  /** 正解の項目 (推論パッケージの確認で使う) */
  target: string | null
  /** 扱い方 (image, capture_points, points) */
  prepare: string
  /** 扱い方の設定 (点を選ぶ数 points, 正解から選ぶ数 target_points, 種 seed) */
  options: Record<string, unknown>
  /** 領域だけ: 出力のクラスの番号ごとの領域の値 */
  values: number[] | null
  /** 点群だけ: shift なら正規化の平行移動を戻して元の座標にする */
  restore: string | null
}

/** 書き出しでかけた中身の手順 (ML-EDA のバージョン 3 の項目の steps. op と引数) */
export interface ItemStep {
  op: string
  [key: string]: unknown
}

/** データセットの説明 (推論パッケージを作る画面で, ファイルの組 (バージョン 2 とバージョン 3) の項目を見せるため) */
export interface DatasetDescription {
  path: string
  format_version: number
  /** 正解が数値の配列のデータセットの, 正解の名前, 形, チャンネルの名前 (他は null) */
  array_target?: { name: string | null; shape: number[]; channels: string[] } | null
  name?: string | null
  role?: string | null
  target?: { kind: string | null; entries: string[]; origin: TargetOrigin | null }
  /** 項目 (points は点を選ぶ数が要る入力の種類か, steps はバージョン 3 の中身の手順) */
  entries?: {
    name: string
    kind: string
    role: string
    shape: number[] | null
    points: boolean
    steps?: ItemStep[]
  }[]
  /** 分割ごとの件数 */
  splits?: Record<string, number | null>
  /** 領域の値と名前 */
  classes?: { value: number; name: string | null }[]
  /** 撮影の正規化があるか */
  normalized?: boolean
}

/** 出力の形 (class, value, distribution, mask, point_cloud, vector, text, image, segments など) と形ごとの欄 */
export interface OutputInfo {
  form: string
  /** 分布の分位点の水準 */
  quantiles?: number[]
  /** 領域の番号ごとの名前 (時間の区間はクラスの名前の並び) */
  classes?: string[]
  /** 時間の区間の, モデルの出力の 1 刻みの秒, 区間にする確率の境目, 除く短い区間と隙間の秒 */
  step?: number
  threshold?: number
  min_seconds?: number
  /** 雑音から始まる手順の 1 件の形 (表は符号化した行の幅) */
  shape?: number[]
  /** 表の出力の列の符号化 (列の順. ML-Inference の output.columns) */
  columns?: TableColumnSpec[]
  [key: string]: unknown
}

/** 時間の区間の結果に残した, 区間に戻した設定 (区間の数と区間の無い件の数は結論の summary) */
export interface ResultSegments {
  /** クラスの名前の並び */
  classes: string[]
  /** モデルの出力の 1 刻みの秒 */
  step: number
  /** 区間にする確率の境目 */
  threshold: number
  /** これより短い区間と隙間を除く秒 */
  min_seconds: number
  /** 音声をそろえた秒 (推論でも先頭からこの秒までを見る. 読めなかった結果と前の結果は無い) */
  seconds?: number | null
}

/** 表の出力の 1 列の符号化 (数の列は mean, std, integer. 種類の列は categories) */
export interface TableColumnSpec {
  name: string
  type: 'number' | 'category' | string
  mean?: number
  std?: number
  integer?: boolean
  categories?: unknown[]
}

/** 結果に残した表の出力の 1 列 (名前と型. 種類の列は種類の数) */
export interface TableColumn {
  name: string
  type: 'number' | 'category' | string
  integer?: boolean
  categories?: number
}

/** 正解の出どころ (ML-EDA のバージョン 2 の target.origin) */
export interface TargetOrigin {
  type: 'process' | 'annotation' | 'measurement' | 'synthetic' | 'unknown' | string
  name?: string | null
  settings?: unknown
}

export interface TargetInfo {
  kind: string
  origin?: TargetOrigin | null
}

/** 繰り返しの手順 (拡散のサンプリング, 文の生成) */
export interface Procedure {
  name: string
  steps: number
  seed: number
  options?: Record<string, unknown> | null
}

/** 学習済みの重みを読むノードの置き方 */
export interface PretrainedRecord {
  node: string
  unit?: string | null
  model?: string | null
  hub_id?: string | null
  revision?: string | null
  pinned_revision?: string | null
  license?: string | null
  status?: string | null
  redistributable?: boolean | null
  source?: string | null
  /** bundle (推論パッケージの重みにコピーした) か source (出どころから読む) */
  place: 'bundle' | 'source' | string
  sha256?: string | null
  keys?: number | null
}

/** 予測誤差の記録の要約 (split は valid, train, recent (渡した実績)) */
export interface UncertaintySummary {
  split: string | null
  rows: number | null
  kind: string | null
  measured_at: string | null
  coverage: Record<'80' | '90', number> | null
  ece: number | null
  /** 推論パッケージを作ったときの記録に戻せるか */
  restorable?: boolean
  /** 期ごとの予測誤差を測った期の数と, 測れた最も先の期 (0 は測れていない) */
  horizon?: number | null
  steps_measured?: number
  /** 予測誤差を種類ごとに測った列と種類の数 (測っていなければ null) */
  groups?: { column: string | null; count: number } | null
}

/** 検証用の分割を推論パッケージで推論した評価と, 実験の記録との比べ */
export interface RunCheck {
  split: string
  rows: number
  /** accuracy, MAE, 領域の IoU, 点群の Chamfer 距離 */
  metric: 'acc' | 'mae' | 'iou' | 'chamfer'
  value: number
  recorded: number | null
  matches: boolean | null
  /** 記録が前処理の後の単位のときに, 単位をそろえて比べた 2 つの値 (recorded は null) */
  scaled?: { value: number; recorded: number }
}

/** 表だけを渡せばよい推論パッケージの, 渡す表の 1 列 */
export interface GivenColumn {
  name: string
  /** 書くもの (種類の名前, 数, 文, 日時. 記録から決められなければ value) */
  kind: 'name' | 'number' | 'text' | 'date' | 'value'
  /** 種類の名前の始めのいくつか (種類の列でなければ空) */
  names: string[]
  /** 種類の名前の数 */
  count: number
}

/** 画像などで学習し, 推論では表の列だけを使う推論パッケージに渡す表 */
export interface GivenTable {
  /** 学習に使ったが, 推論では渡さなくてよいファイルの種類 (image など) */
  unneeded: string
  columns: GivenColumn[]
  /** 例の行 (学習した名前と範囲から作る. 作れなければ空) */
  rows: string[][]
  /** 表の代わりに, 値の配列 (.npz と .npy) も渡せるか */
  arrays: boolean
}

/** 組にした 2 つ以上のファイルで学習しても, 片方だけを渡せばよい推論パッケージの, 渡す側 */
export interface GivenSide {
  /** フォルダかファイルか列の名前 (表の file_name の列の側と, 拡張子だけが違う組の側は null) */
  name: string | null
  /** ファイルの種類 (image など) */
  kind: string
  /** 学習に使ったが, 推論では渡さなくてよい側 */
  unneeded: { name: string | null; kind: string }[]
}

/** 組にした 2 つ以上のファイルをどちらも渡す推論パッケージの, 渡す側と置き方 */
export interface GivenPair {
  /** 名前 (GivenSide と同じ) と種類 */
  sides: { name: string | null; kind: string }[]
  /** 置き方の文 */
  text: string
}

/** 登録した推論パッケージ */
export interface Bundle {
  id: string
  name: string
  path: string
  managed: boolean
  added_at: string
  /** 学習の実験の中から保存場所にコピーした推論パッケージの, コピー元 */
  copied_from?: string
  /** 見本の推論パッケージの, 推論を試す新しいデータ */
  sample_input?: string
  /** 見本の推論パッケージの, たどり直しを試す目的の列のある過去のデータ */
  sample_past?: string
  /** つないだ問題の設定 (problem.yaml) の場所 */
  problem?: string
  ok: boolean
  error: string | null
  description: Description | null
  /** モデルを組み立てたか (学習済みの重みの警告は組み立てた後に分かる) */
  model_loaded?: boolean
  /** 問題の設定の欄を出すか (推論パッケージの種類から API が決める) */
  uses_problem?: boolean
  /** 写真 1 枚を受け付けるか (画像の分類の推論パッケージ. ML-Studio のスマホ用の API が使う) */
  accepts_photo?: boolean
  /** 推論に要るのに入っていないライブラリの名前 (無ければ null) */
  missing_library?: string | null
  /** 数値の配列の予測の値の単位 (ValueUnit. 配列でなければ null か無し) */
  value_unit?: ValueUnit | null
  /** 予測を元の単位の値と言えないときの注意 (他は null か無し) */
  unit_note?: UnitNote | null
  /** 同じ学習から値ごとに作った推論パッケージの一覧 (1 つの画面だけ. 値ごとに作ったものでなければ空) */
  formula_values?: FormulaValue[]
  /** 表だけを渡せばよいときの, 渡す表 (1 つの画面だけ. 他は null) */
  given_table?: GivenTable | null
  /** 組で学習しても片方だけを渡せばよいときの, 渡す側 (1 つの画面だけ. 他は null) */
  given_side?: GivenSide | null
  /** 組のどちらも渡すときの, 渡す側と置き方 (1 つの画面だけ. 他は null) */
  given_pair?: GivenPair | null
  /** つないだ問題が保存場所の <識別子>/problem.yaml なら識別子 (一覧だけ. ML-Studio で選んだ問題で絞る) */
  problem_id?: string | null
  /** 出どころ (登録の場所かコピー元) を出力先に持つプロジェクトを記録した問題の識別子 (一覧だけ) */
  problem_ids?: string[]
  /** 作るときに渡した問題をつなげなかった理由 (つないだか, 渡していなければ null か無し) */
  problem_note?: string | null
}

/** ML-Studio で選んだ問題を, 学習の結果から作る推論パッケージにつなげるか */
export interface ProjectProblem {
  usable: boolean
  reason: string | null
}

/** ML-Studio で選んだ問題への推論パッケージの自動の登録 (`POST /api/problems/{id}/bundle`) */
export interface AutoRegister {
  /** 登録したか (推論パッケージが既にあるとき, 別の画面が先に登録したときなどは偽) */
  created: boolean
  /** 登録した推論パッケージ (別の画面が先に登録したときはその推論パッケージ. 他は null) */
  bundle: Bundle | null
  /** 選んだ問題の名前 (登録したときだけ. 他は null) */
  problem_name: string | null
  /** 登録しなかった理由 (赤の実験しか無いなど. 何もしなくてよいときは null) */
  reason: string | null
  /** 段に分けた問題か (登録した後に段をつなぐ画面へ移る) */
  chained: boolean
}

/** 推論の段階の進み (`GET /api/progress`) */
export interface StageProgress {
  state: 'skip' | 'blocked' | 'stale' | 'done' | 'none'
  summary: string
  /** 戻る段階の鍵 (`blocked` は `train` か `problem`, `stale` は `problem`, 他は null) */
  back: 'train' | 'problem' | null
  /** 次の 1 手 (ML-Studio が「次の 1 手」に出す. 無ければ null か省く) */
  next?: StageNext | null
  /** 問題の設定の名前 (空か読めなければ null. 前の API には無い) */
  problem_name?: string | null
}

/** 進みの次の 1 手 */
export interface StageNext {
  /** 押すボタンの文 */
  label: string
  /** 理由の 1 行 */
  detail: string
  /** 段階のパスの頭からの相対の行き先 (`/` から始める). 段階の頭なら null */
  path: string | null
}

export interface DecisionCount {
  decision: string
  count: number
  share: number
}

export interface Counts {
  rows: number
  predicted: number
  skipped: number
  /** 判断ごとの件数 (列の出力でない推論パッケージの件数だけの結論には無い) */
  decisions?: DecisionCount[]
  /** ランキングの結果の, ユーザーごとに並べた件数と前に反応した品物を除いたか (rows はユーザーの数) */
  k?: number
  excluded?: boolean
  /** 群分けの結果の学習の群の安定性 (群の要約は Summary の groups. 群分けでは ClusterRow の並び) */
  stability?: ClusterStability
  /** 群分けの結果の群ごとの代表の行 (既定の 3 件) */
  representatives?: ClusterRepresentatives[]
  /** 群分けの結果の群の中心から遠い行の件数 (上限を持たない推論パッケージの結果は null) */
  far?: ClusterFar | null
  values?: { sum: number; mean: number | null; min: number | null; max: number | null }
  /**
   * 時間の区間の結果の, 見つけた区間の数, 推論したのに区間が 1 つも無かった件の数, クラスごとの秒の
   * 合計 (ML-Inference の conclude_segments. rows は区間の行でなく件の数)
   */
  segments?: number
  empty?: number
  /** 時間の区間はクラスごとの秒の合計. 音声は出力の音声の秒の合計 (ML-Inference の conclude_audio) */
  seconds?: Record<string, number> | number
}

export interface Summary extends Counts {
  groups?: (Counts & { group: string })[]
}

/**
 * 予測を正解の列と比べた確認 (分類は accuracy, 量は MAE, 量を決める型は置いた量の損 loss. 基準は
 * 学習・評価の判定と同じ相手のうち最も手強い相手の値). 元の実験が平均位置誤差で比べた量は
 * position_error (座標の列が 1 つなので MAE と同じ値)
 */
export interface ResultCheck {
  metric: 'accuracy' | 'mae' | 'loss' | 'position_error'
  value: number
  baseline: number
  /** 比べた相手の名前 (「常に中央値 (16.6) を返すモデル」など. 前の結果と行動で数えた答え合わせは無い) */
  baseline_name?: string | null
  /** 分類の, 相手が常に返す答え (量と, 行動で数えた答え合わせは null) */
  baseline_label: string | null
  /** 比べた相手の数 (前の結果は無い) */
  rivals?: number | null
  /** 比べた相手の名前の並び (前の結果は無い) */
  rival_names?: string[] | null
  /** 問題の設定で答えた比べる相手の名前 (今のやり方を書いた問題と, rivals を持たない結果は無いか null) */
  named?: string | null
  /** 今のやり方を書く問いの題 (named を出すときに, 何に答えれば比べるかを言うため) */
  question?: string | null
  /**
   * 答え合わせを行動で数えたときの基準が, いつも行動する方か (振り分ける型の答え合わせだけ.
   * 他は無い)
   */
  acting?: boolean | null
  /** 比べた行の数 */
  rows: number
  /** 分類で対象を選ぶか振り分ける意思決定の, 正解の列と比べた行動の数 (無い結果は無いか null) */
  actions?: ActionCounts | null
}

/** 意思決定の行動を正解の列と比べた数 */
export interface ActionCounts {
  /** 比べた行 */
  rows: number
  /** 正解が陽性のクラスの行 */
  positives: number
  /** そのうち行動する行 */
  caught: number
  /** 正解が陽性なのに行動しない行 (見逃し) */
  missed: number
  /** 行動するが正解が陽性でない行 (空振り) */
  false_alarms: number
}

/** 先の日の答え合わせのずらし方 */
export interface AheadRule {
  horizon: number
  /** 何期先を当てる段の名前 (単独の結果は null) */
  part: string | null
  /** 答えの日付と合わせる時刻の列 */
  time: string
  /** ずらす間隔 (例: 1D) */
  freq?: string | null
  /** 比べる正解の列 */
  target?: string | null
  /** 比べない他の正解の列 */
  others?: string[]
  /** 答えを何期前までの値から出したか (数えられなければ null) */
  lag?: number | null
  /** lag の 1 期の間隔 (例: 1D) */
  lag_freq?: string | null
  /** 推論のときに足した先の行の数 */
  added?: number
}

/** 先の日の答え合わせの数 */
export interface AheadTally {
  /** 実際の値と比べた行の数 */
  rows: number
  /** 答えの日付が入力の表より後で, まだ分からない行の数 */
  pending: number
  /** 答えの日付の行か実際の値が無い行の数 */
  missing: number
  /** 振り分ける型の分類の, 行動と実際の突き合わせ (他は null) */
  outcomes: { hit: number; miss: number; false_alarm: number; pass: number } | null
  /** 見逃しと空振りの損 (損が数でなければ null) */
  loss: { actual: number; always: number; never: number } | null
}

/** 当てになるかの 3 通り (黄と灰はどちらも unknown. 画面の語と色は BriefLevel から決める) */
export type Verdict = 'reliable' | 'unreliable' | 'unknown'

/** 結論の判定の色 (緑, 黄, 赤, 灰) */
export type BriefLevel = 'good' | 'unclear' | 'bad' | 'unknown'

/** 結果の画面の頭に置く 3 行の要約 (判定はバックエンドが決める) */
export interface Brief {
  /** 何を決めたか */
  decided: string
  /** 当てになるか */
  verdict: Verdict
  /** 当てになるかの文 (判定の言葉と理由) */
  reason: string
  /** 次にすること */
  next: string
  /** 理由の箇条 (画面の箇条書き. 3 つまで. 無い前の API と効果の結果は無い) */
  points?: string[]
  /**
   * 測った数と, 何件のどのデータで測ったか (判定に使った数 basis を先に. measures の無い前の API には出ない)
   */
  measures?: { text: string; role: 'basis' | 'other' }[]
  /** 結論のカードの常体の 1 文 (句点なし. 分類と量の結果だけ. 無い前の API は無い) */
  headline?: string
  /** 結論のカードの補足の文 (無ければ null) */
  headline_note?: string | null
  /**
   * 答え合わせの当たり, 見逃し, 空振りの数の文 (段をつないだ結果の答え合わせか, 正解の列と比べた
   * 行動の数. 数えていなければ無い)
   */
  answer_check?: string
  /**
   * 結論の型が最新の答え (`latest`) の結果の, 最新の行の答え. このとき decided と headline は
   * 最新の答えの文で, 推論した全体の集計は points の先頭にある. 他の結果は無い
   */
  latest?: LatestAnswer | null
  /**
   * 判定のラベルの横に添える, 何を上回ったかの見出し (問題の設定で答えた比べる相手と比べずに
   * 当てになるとした結果だけ. ML-Quest の判定と同じ文. 他の結果は無い)
   */
  title?: string | null
  /**
   * 結論の判定の色 (緑は当てになる, 黄は差がはっきりしない,
   * 赤は当てにならない, 灰は判定できない). ラベル, 理由の文の頭, 理由の見出しはこの色から決め,
   * verdict からは決めない (黄と灰は verdict がどちらも unknown のため). 無い前の API は無い
   */
  level?: BriefLevel
  /** 正解か実際の値と比べた判定の色 (分類と量の結果だけ. 結論は赤のときだけ下げる) */
  check_level?: 'good' | 'unclear' | 'bad' | 'unknown'
  /** 結論の判定の元 (`experiment` は元の実験のテスト用の分割の判定. 他の結果は無い) */
  basis?: 'experiment'
}

/** 最新の行 (系列があれば系列ごと) の答え */
export interface LatestAnswer {
  /** 最も新しい時刻 (0 時ちょうどなら日付だけ) */
  time: string | null
  /** 1 行なら答え (傘を持っていく など). 系列が複数なら null */
  answer: string | null
  /** 結論の頭の 1 文 (句点なし. 例「2026-12-12 は傘を持っていく」) */
  text: string
  /** 補足の 1 文 */
  note: string
  /** 系列ごとの最新の行の答え */
  rows: { time: string | null; series: Record<string, string>; answer: string | null }[]
  /** 答えが出なかった行の数 (前に作った結果には無い. 理由の箇条の頭を決める) */
  unanswered?: number
}

/** 行動するかを決める境目 (ML-Quest の decision_threshold) */
export interface DecisionThreshold {
  type: string
  /** 境目と比べる値 (probability は当たりの確率, uplift は確率の差, quantile は分位点の水準) */
  measure: 'probability' | 'uplift' | 'quantile'
  value: number
  /** 境目と同じ値で行動するか (分位点の水準は null) */
  inclusive: boolean | null
  name: string
}

/** 結論の型 (ML-Quest の conclusion_scope) */
export interface ConclusionScope {
  scope: 'latest' | 'batch'
  name: string
  time_column: string | null
  series_by: string[]
  part: number | null
}

/** 前提を変えて試した結論 */
export interface TrialResult {
  decision: DecisionResult
  /** 試した決め方の境目 (決まらなければ null. 無い前の API は無い) */
  threshold?: DecisionThreshold | null
  /** 試した前提の行動で数え直した答え合わせ (できなければ null) */
  ahead_tally?: AheadTally | null
  /** 試した前提の行動を正解の列と比べた数 (数えられなければ null. 無い前の API は無い) */
  actions?: ActionCounts | null
  /** 結論の型が最新の答えなら, 試した決め方での最新の行の答え (他は null) */
  latest?: LatestAnswer | null
}

/** 推論の結果のまとめ */
export interface Result {
  id: string
  /** 推論パッケージの名前と場所. target は目的の列 (前に保存した結果と, 目的の列の無い型には無い) */
  bundle: { name: string | null; path: string; target?: string | null } | null
  bundle_id: string | null
  source: string | null
  /** 元のデータセットの分割を推論した結果の分割 (データセットの場所と名前. 他の結果は無い) */
  split?: { dataset: string; name: string } | null
  /** 元のデータセットの分割の結果に戻した ID の列 (戻せなければ columns は空で理由 note. 他の結果は無い) */
  ids?: { columns: string[]; note: string | null } | null
  created_at: string | null
  task: string | null
  classes?: string[]
  rules?: Rules
  summary: Summary | null
  sentences: string[]
  columns?: string[]
  /** 数値の配列の出力の軸とチャンネルの名前 (配列の結果だけ. 予測が複素数の配列のときだけ dtype がある) */
  output_array?: {
    channel_axis: number | null
    channels: string[]
    target_shape: number[]
    dtype?: string
  } | null
  /**
   * 1 回の計算の全ての時刻を 1 つの .npy に並べて渡した結果の, 計算ごとの時刻の数と, 推論できなかった時刻の数.
   * 長い録音を区間に分けた音声の結果では, 録音ごとの区間の数と, 録音の秒数 seconds (他の結果と, 前に保存した
   * 結果は無いか null)
   */
  output_runs?: { name: string; steps: number; empty: number; seconds?: number }[] | null
  /**
   * 点群の 1 点ずつの値を求めた結果の, 1 点の値の形 (1 つの数なら空, 3 つの値なら [3], 行列なら [3, 3]. 他の
   * 結果は無いか null)
   */
  point_shape?: number[] | null
  /** 書いた式で値を求めた結果の, 値の名前と式 (他の結果は無い) */
  formula?: FormulaInfo | null
  /** グラフの答えの図 (`GET /api/results/{id}/graphs`) を残した結果か */
  graph_pictures?: boolean
  /** 文を書いた結果の, 渡した文と正解の文の列 (他の結果と, 前に保存した結果は無いか null) */
  written?: WrittenInfo | null
  /** 入力の配列の値の型 (複素数の配列は complex64. 実数の配列, 他の結果, 分からない結果は null) */
  input_dtype?: string | null
  /**
   * 渡したデータの正解と比べた件の数と RMSE (比べられなければ value は null で, 理由が reason. 配列の結果
   * だけ)
   */
  truth_metric?: { rows: number | null; value: number | null; reason: string | null } | null
  /** 数値の配列の予測の値の単位 (ValueUnit. 配列の結果だけ) */
  value_unit?: ValueUnit | null
  /** 予測を元の単位の値と言えないときの注意 (他は null か無し) */
  unit_note?: UnitNote | null
  kind?: string | null
  /** 何期も先の予測の結果か (表は先の行だけ) */
  forecast?: boolean
  /** 意思決定 (決め方を選んだ場合) */
  decision?: DecisionResult | null
  /**
   * 結論の 1 文と行ごとの答えに使う問題の設定の言葉 (何をするか action, 何を数えるか unit,
   * 行動しない言い方 negative). 推論したときにつないだ問題から読み, つないでいないか言葉が
   * 無ければ null
   */
  problem_terms?: {
    action?: string | null
    unit?: string | null
    verb?: string | null
    negative?: string | null
    /** 損得の値の単位 (ML-Quest の action.terms.loss_unit. 前に保存した結果には無い) */
    loss_unit?: string | null
  } | null
  /**
   * 結果の画面の「この問題」に出す, 推論したときにつないだ問題の識別子 (保存場所の外の問題は
   * null), 名前, 課題の 1 文 (無ければ null). つないでいないか, 前に保存した結果は null
   */
  problem_info?: {
    id: string | null
    name: string
    /** 課題の種類 (`issue.kind`). 種類の答えが無いときと, 前に保存した結果では, null か無い */
    kind?: string | null
    /** 課題. 作る課題では作りたいもの, 知る課題では知りたいこと (`issue.pain`) */
    pain: string | null
    /** 決めること (`action.what`). 答えが無いとき, 何かを決める課題でないとき, 前に保存した結果では, null か無い */
    what?: string | null
    /** 成功の基準 (`verification.success`. 無いか前に保存した結果は null か無い) */
    success?: string | null
    /** 比べる相手 (`ml.parts.0.baseline`. 無いか前に保存した結果は null か無い) */
    baseline?: string | null
    /** 意思決定の型 (`action.decision` の type. 無いか前に保存した結果は null か無い) */
    decision?: string | null
    /**
     * 最良を選ぶ指標をその他かテンプレートが記録しない表の指標にした段ごとの, 段の呼び方 (段をつないだ結果
     * だけ), 書いた名前 (表の指標は指標の名前), 表の指標か, 向き, 最良のモデルを選んだ代わりの指標の
     * 言葉. 断りの文は `brief.points` にあるので, 画面はこれを読まない. 前に保存した結果には無い
     */
    others?: {
      part: string | null
      name: string
      listed?: boolean
      better: 'lower' | 'higher' | null
      stand_in: string
    }[]
  } | null
  /** 推論したときにつないだ問題の結論の型 (つないでいないか, 前に保存した結果は null か無い) */
  conclusion_scope?: ConclusionScope | null
  /** 今の意思決定の境目 (ML-Quest の decision_threshold. 決まらなければ null) */
  decision_threshold?: DecisionThreshold | null
  /** 過去のデータでのたどり直し */
  backtest?: Backtest | null
  /** 入力に目的の列があったか (たどり直せるか) */
  has_target?: boolean
  /** 正解の列と比べた確認 (正解の列が無いか比べられない結果は null か無い) */
  check?: ResultCheck | null
  /** 確認を数えた結果か (数える前に作った結果は偽. 数えて比べられなかった結果は真で check が null) */
  check_counted?: boolean
  /**
   * 渡したもののうち, 答えを信じてよいかに関わることを伝える文 (音の一部だけから答えたことと, 学習した
   * 値の範囲の外の行があること. 要約の補足の先頭にも入っている. 式で求めた結果の範囲の外は要約の
   * 補足だけに入る. 伝えることが無い結果は null. 無い前の API は無い)
   */
  given_note?: string | null
  /**
   * 件の名前が, 計算に使っていないファイルのものだと伝える文 (使ったファイルの名前なら null. 前に保存し
   * た結果は null)
   */
  name_note?: string | null
  /** 先の日の答え合わせのずらし方 (答え合わせができない結果は null か無い) */
  ahead?: AheadRule | null
  /** 先の日の答え合わせの数 (答え合わせができない結果は null か無い) */
  ahead_tally?: AheadTally | null
  /** 意思決定の無い結果の, つないだ問題のガードレール指標 (数えていないことを言うため. 無い前の API と, つないでいない結果は無い) */
  problem_guard?: ProblemGuard | null
  /** 頭の 3 行の要約 (要約を持たない結果は null. 確かさは元の実験の判定にそろえる) */
  brief?: Brief | null
  /** 意思決定の後の答えの数 (結果の一覧だけ. 意思決定が無ければ null. 無い前の API は無い) */
  decision_counts?: { rows: number; acting: number } | null
  /** 推論パッケージの元の実験の結果の良し悪しの判定 (たどれないパッケージは判定できない. 無い前の API は null 扱い) */
  experiment_verdict?: RunVerdict | null
  /** 元の実験を作ったジョブの識別子 (元の実験をたどれない結果と, 識別子の無い実験から作った結果は null) */
  job?: string | null
  explanation?: Explanation | null
  /** 結果の形のバージョン (表に収まらない中身があれば 2) */
  format_version?: number
  role?: string
  output_form?: string | null
  /** 列の出力の推論パッケージの結果か (前の結果は真) */
  column_output?: boolean
  target_info?: TargetInfo | null
  /** 正解が今の処理の出力の場合の注意 (結論の文とは分ける) */
  origin_note?: string | null
  /** 結論の文のうち全体の文の数 (残りはまとめる列ごとの文) */
  overall_count?: number
  pretrained_warnings?: string[]
  /** 推論したときの学習済みの重みのライセンス (前に保存した結果は無い) */
  licenses?: WeightLicense[]
  /** 推論に使わなかった入力の列 (表と時系列の列の出力. 求められない結果は null か無し) */
  unused_columns?: string[] | null
  /**
   * 重複とみなして, 重複する行の予測を入れた行の数 (重複を除いてから過去の値の列を作ったモデルだけ.
   * 1 行も無い結果と, 数える前に保存した結果は null か無し. 段をつないだ結果は最後の段の数)
   */
  copied_rows?: number | null
  /**
   * 予測の表の列のうち, ユーザーが入れたデータの列 (見出しと値を日本語にしない. 前に保存した結果は
   * 無い)
   */
  input_columns?: string[] | null
  /** 推論に使わなかった列を学習のデータの列と照らし合わせたか (照らし合わせる前に保存した結果は false) */
  unused_checked?: boolean
  /** 正解を先へずらしたデータセットの, 何期先の予測か (無ければ null か無し) */
  horizon?: number | null
  artifacts?: {
    directory: string
    column: string
    /** npy (配列) か wav (音声) */
    format: string
    form: string
    count: number
    /** 音声の結果のサンプリング周波数 (wav だけ) */
    rate?: number
  } | null
  /** 表の出力の結果の列 (列の符号化の順. 他の結果は無いか null) */
  table_columns?: TableColumn[] | null
  /**
   * ロボットの何歩分かの操作の結果の, 歩数, 1 歩の操作の名前, 1 歩ずつの操作の列の名前 (行を steps
   * 付きで受け取ると付く列. 他の結果と, 前に保存した結果は無いか null)
   */
  step_values?: { steps: number; names: string[]; columns: string[] } | null
  /** ランキングの結果の件数, 使った表, Recall@K と NDCG */
  ranking?: RankingInfo | null
  /** 群分けの結果の群を作る列と学習のときの群の要約 */
  grouping?: GroupingInfo | null
  /** 効果の結果の, 推論パッケージの実験の Qini 曲線, 結果の種類, K, 効果の決め方 (t_learner か s_learner), 渡した表で数え直した Qini 係数の信頼区間 */
  uplift?: {
    curves: Record<string, QiniCurve>
    outcome: string
    k: number
    learner?: string
    measured_interval?: QiniInterval | null
  } | null
  /** 値段の結果の, 予測した行の弾力性の分布 (数えた行が無ければ null) と弾力性の上げ幅 */
  price?: { step: number; elasticity: ElasticityDistribution | null } | null
  /** 需要の結果の, 予測した行の水準ごとの分位点の平均と分位点の幅の分布 */
  demand?: DemandQuantiles | null
  /** 検索の結果の件数, 索引, 待ち時間, 評価 */
  search?: SearchResultInfo | null
  /** 時間の区間の結果の, 区間に戻した設定と区間の無い件の数 (他の結果は無いか null) */
  segments?: ResultSegments | null
  /** 画像の分類の写真 1 枚の結果の, 確率の大きい順の種類 (5 つまで. 他の結果は null) */
  top_classes?: { name: string; probability: number }[] | null
  /** 段をつないだ結果の段ごとの記録 (他の結果は無い) */
  chain?: ResultChain | null
  /** ユーザーが付けた名前 (付けていなければ null) */
  title?: string | null
  /**
   * 名前の案 (名前を付けていない結果だけ). 段をつないだ結果は同じ問題の前の結果との違いから作り,
   * 違いが無ければ段の実験に付けた名前. 他の結果は元の実験に学習・評価の段階で付けた名前. 無ければ null
   */
  title_hint?: string | null
  /** 名前の案の出どころ (実験に付けた名前は experiment, 前の結果との違いは changes. 案が無ければ null) */
  title_hint_source?: 'experiment' | 'changes' | null
  /** 画面で決めた読み方 (決めていなければ null) */
  options?: ShapeOptions | null
}

/** 結果どうしの比べ (GET /api/results/compare) */
export interface Comparison {
  results: Result[]
  /** 比べられるか (理由が無いか) */
  comparable: boolean
  /** 全ての結果で同じもの (bundle は推論パッケージ, source は入力のファイル, problem は段をつないだ問題) */
  basis: ('bundle' | 'source' | 'problem')[]
  /** 比べられない理由 */
  reasons: string[]
  /** 群分けの結果どうしか (群の要約を並べる) */
  grouping?: boolean
  /** 段をつないだ結果どうしか (答え合わせの数を並べる) */
  chain?: boolean
  /** 推論した順に並べた, 隣どうしの結果の違い (段をつないだ結果どうしのときだけ) */
  changes?: ResultChange[]
  /**
   * 最後の段の目的変数とその作り方が全ての結果で同じか (段をつないだ結果どうしのときだけ.
   * 学習のときの記録が無い結果があれば null)
   */
  same_target?: boolean | null
}

/** 前の結果からの違い (from と to は結果の id) */
export interface ResultChange {
  from: string
  to: string
  items: string[]
}

/** 結果の行の推論に使った元の画像 1 枚 */
export interface InputPicture {
  /** 組の中での名前 (組で学習していなければ null) */
  name: string | null
  /** 渡したファイルの場所 (無ければ null) */
  place: string | null
  /**
   * (チャンネル, 高さ, 幅) の形と, 間引いた 0 から 255 の画素 (出せなければ null). shade はどの値を黒と
   * 白にしたかの文 (画素が元から 0 から 255 なら null), lost は測れなかった所の文 (無ければ null)
   */
  picture: {
    shape: number[]
    image: (number | number[])[][]
    shade: string | null
    lost: string | null
  } | null
  /** 出せない理由か, 推論した後に書き換えられたことなどの断り */
  note: string | null
}

/** 結果の行の推論に使った元の音声 1 つ */
export interface InputSound {
  /** 組の中での名前 (組で学習していないか, 名前の無い置き方なら null) */
  name: string | null
  /** 場所を書いた列 (件のファイルは null) */
  column: string | null
  /** 渡したファイルの場所 (無ければ null) */
  place: string | null
  /** 聞けない理由 (聞ければ null) */
  note: string | null
}

/** 配列の出力の 1 件の見本 */
export interface ArtifactPreview {
  row: number
  file: string
  /** 件の名前 (渡したファイルの場所. 無ければ null) */
  name?: string | null
  form: string
  shape: number[]
  dtype: string
  /** 見せ方 (領域の格子, 画像, 点群, 値だけ, 音声) */
  view: 'grid' | 'image' | 'points' | 'values' | 'audio'
  /** 最初の値 */
  values: number[]
  size: number
  /** 長さ (L2. 数で表せない大きさは null) */
  norm: number | null
  grid?: number[][]
  labels?: { label: number; count: number }[]
  /** (高さ, 幅) か (高さ, 幅, 3) の 0 から 255 */
  image?: (number | number[])[][]
  /** どの値を黒と白にして描いたかの文 (画面と同じ絵を .png で受け取れる, 白黒か 3 色の画像と深度など) */
  shade?: string
  /** 範囲の外なので黒か白に切った値があることの文 (.png で受け取れる画像だけ. 無ければ null) */
  cut?: string | null
  /** 間引いた点 (最初の 3 つの次元まで) */
  points?: number[][]
  total?: number
  /** 音声のサンプリング周波数 (音声だけ) */
  rate?: number
  /** 音声の秒 (音声だけ) */
  seconds?: number
  /** 入力の音声の場所 (結果の表の path. 音声だけ. 聞けなければ null) */
  input?: string | null
  /** 入力の音声を聞けない理由 (音声だけ. 聞ければ null) */
  input_note?: string | null
  /** 1 つずつ聞くチャンネルの呼び方 (音声だけ. 1 チャンネルなら空) */
  parts?: string[]
  /** チャンネルが, 左右の音でなく別々の音か (音声だけ) */
  apart?: boolean
  /** 割れないように小さくした倍率 (音声だけ. そのままなら null) */
  gain?: number | null
}

/** 点群の図の色にするもの (求めた値, 正解, 求めた値と正解の差) */
export type PointSide = 'prediction' | 'target' | 'diff'

/** 点群の 1 点ずつの値の結果の, 1 件の点の位置と, 色分けに使う値 */
export interface ResultPoints {
  row: number
  /** 件の名前 (渡したファイルの場所. 無ければ null) */
  name: string | null
  /** 1 点の値の形 (Result の point_shape と同じ) */
  shape: number[]
  /** 色にしているものと, 選べるもの (正解と差は渡したデータに正解がある結果だけ) */
  side: PointSide
  sides: PointSide[]
  /** 描く点の x, y, z (点の位置か, 選んだ正解を読めなければ null) */
  points: number[][] | null
  /** 描く点の値 (数でなければ null) */
  values: (number | null)[]
  /**
   * 色の範囲 (数の値が無ければ null). 求めた値と正解は, 2 つを合わせた最小と最大. 正負のある差は 0 が
   * 真ん中, 差の大きさは 0 から
   */
  low: number | null
  high: number | null
  /** 種類の番号とみなせる値の, 番号ごとの点の数 (大きさのある値では null) */
  labels: { label: number; count: number }[] | null
  /** この件の, 見ている値の誤差 (正解を読めなければ, どれも null) */
  errors: { rmse: number | null; mae: number | null; relative_l2: number | null }
  /** 予測の点の数と, そのうち位置が数でないので描けない点の数 */
  total: number
  lost: number
  /** 点の位置か正解を読めない理由か, 図の断り (無ければ null) */
  note: string | null
}

/** まとめて受け取った画像の枚数と, 範囲の外の値を切った画像の枚数, 切った値の数, 推論しなかった件の数 */
export interface PicturesTold {
  count: number
  cut: number
  values: number
  skipped: number
}

/** 文を書いた結果を, 渡した文と並べて読むための列と, 言語モデルの書かせ方 */
export interface WrittenInfo {
  /** 渡した文か, 渡したファイルの列 (渡すものが無ければ null) */
  given: string | null
  /** 2 つ以上の列をつないで渡したときの, つないだ順の列の名前と表の列 (given は null) */
  parts?: { name: string; column: string }[] | null
  /** given がファイルの列か (音声の書き起こしなど) */
  file: boolean
  /** 正解の文の列 (比べなければ null) */
  truth: string | null
  /** 言語モデルが書いたのは渡した文への返事か, 続きか (言語モデルでなければ null) */
  way: 'reply' | 'continue' | null
  /** 言語モデルに書かせる長さの上限のトークンの数 */
  limit: number | null
  /** 長さの上限で途中で切れた件の数 */
  cut: number | null
  /** 言語モデルを計算したデバイス (cuda, mps, cpu. 言語モデルでなければ null) */
  device?: string | null
  /** GPU で計算できずに CPU に切り替えた理由の文 (切り替えなければ null) */
  switched?: string | null
  /** 言語モデルが 1 件を書くのにかかった秒 */
  seconds?: number | null
  /** ファイルの先頭だけに書かせたときの, 書かせた件の数と, ファイルにある件の数 (ほかは null) */
  first?: number | null
  total?: number | null
  /** 途中で止めたので書かなかった件の数 (止めていなければ null) */
  stopped?: number | null
}

/** 数値の配列の予測を, 元の単位の値と言えないときの注意 (text) と直し方 (next) */
export interface UnitNote {
  text: string
  next: string
}

/** 数値の配列か音声の結果の, 1 件の入力か, 正解と予測と差 */
export interface ResultArrays {
  row: number
  /** 件の場所か名前 (無ければ null) */
  name: string | null
  /**
   * 並べる配列の切り口 (diff は 予測 − 正解. 複素数の配列では差の大きさで, チャンネルは大きさと位相に
   * 分ける前のもの. 読めない配列は無い)
   */
  panels: Partial<Record<'input' | 'target' | 'prediction' | 'diff', ArrayViewData>>
  /** 並べない配列がある理由か, 学習に使った件の断り (無ければ null) */
  note: string | null
  /**
   * 件のファイルでなく, 組の相手を計算に使った結果での, 図にした側の名前とファイルの場所 (入力だけ.
   * ほかの結果では null)
   */
  given?: { name: string; place: string | null } | null
  /** 見ているチャンネルの誤差 (出力だけ. 差が無ければどれも null) */
  errors?: { rmse: number | null; mae: number | null; relative_l2: number | null }
  /** 見ているチャンネルの中で, 差が最も大きい所 (出力だけ. 差が無ければ null) */
  gap?: ArrayGap | null
}

/**
 * 1 件の配列の中で, 予測と正解の差が最も大きい所. 複素数の配列では, target と prediction は大きさで,
 * 位相 (ラジアン) が別に付き, diff は差の大きさ
 */
export interface ArrayGap {
  place: number[]
  target: number
  prediction: number
  diff: number
  target_phase?: number
  prediction_phase?: number
}

/** 意思決定の決め方 (値は数か, 予測の表の列の名前) */
export interface Decision {
  type: 'quantity' | 'select' | 'triage'
  [key: string]: unknown
}

/** 意思決定の結果 */
export interface DecisionResult {
  decision: Decision
  summary: Record<string, unknown> & {
    rows: number
    acting: number
    baselines?: Record<string, number>
  }
  sentences: string[]
  notes: string[]
}

/** たどり直し (方針ごとの実際の得 (正) と損 (負)) */
export interface Backtest {
  rows: number
  policies: Record<string, number>
  /** 問題の設定の守る指標をこの方針で数えた結果 (つないでいなければ null) */
  guard?: BacktestGuard | null
  sentences: string[]
}

/** 問題の設定で答えたガードレール指標 (ML-Quest の推論の受け渡しの guard の一部) */
export interface ProblemGuard {
  name: string
  unit: string | null
  better: 'lower' | 'higher' | null
  line: number | null
}

/** たどり直しで数えた守る指標 (ML-Inference の backtest の guard) */
export interface BacktestGuard {
  name: string
  unit: string | null
  /** 数えた量の名前 (指していなければ null. 画面には説明を出す) */
  counted: string | null
  description: string | null
  /** この方針で数えた値 (割合は 0 から 1. 数えなければ null) */
  value: number | null
  line: number | null
  better: 'lower' | 'higher' | null
  /** しきい値を守れたか (線が無いか数えなければ null) */
  kept: boolean | null
  note: string | null
  /** 単位が期間あたりなので, データの全体で数えた値を線と比べなかったか (無い前の API では無い) */
  per_period?: boolean
}

/** 列ごとの効き (並べ替えの重要度) */
export interface Explanation {
  measure: 'probability' | 'value'
  rows: number
  columns: {
    column: string
    /** column (列), series (系列を分ける列. 名前を入れ替える), past (目的の列の過去の値), time (求めない時刻の列) */
    kind: 'column' | 'series' | 'past' | 'time'
    effect: number | null
    spread: number | null
    rows: number
    lost: number
    error: string | null
  }[]
}

/** 1 行の列ごとの効きと理由 (ML-Inference の explain_rows) */
export interface RowReason {
  row: number
  measure: 'probability' | 'value'
  status: string
  prediction: string | number | null
  /** 効きの大きい 3 列の文 (無ければ null) */
  reason: string | null
  /** 効きの絶対値の大きい順 (求められない列は最後) */
  effects: { column: string; effect: number | null }[]
  /** 列の名前から求められない理由 */
  errors: Record<string, string>
  /** 選んだ行と一緒に渡した行の数 */
  rows: number
  repeats: number
}

export interface Rows {
  total: number
  offset: number
  columns: string[]
  rows: Record<string, unknown>[]
  /** 並べ替えた列 (行の位置の順なら null. 前の API では無い) */
  sort?: string | null
  descending?: boolean
  /** 行の題に使う列 (無ければ null. 前の API では無い) */
  title_column?: string | null
  /** rows と同じ順の題 (題の列が無ければ null の並び) */
  titles?: (string | null)[]
  /** rows と同じ順の, 言語モデルに渡した会話 (会話でない行は null. 言語モデルの結果でなければ null) */
  talks?: (Turn[] | null)[] | null
}

/** 言語モデルに渡した会話の, 1 つの発言 */
export interface Turn {
  /** system, user, assistant のどれか */
  role: string
  content: string
}

/** 繰り返しの手順の登録簿の 1 つ (GET /api/info) */
export interface ProcedureEntry {
  name: string
  builtin: boolean
  description: string
  /** 始まり (noise は雑音, given は渡した番号の並び) */
  start: string
  /** 時刻をモデルに渡すか */
  time: boolean
  /** 設定の名前 (何でも受け取る自作の手順は null) */
  options: string[] | null
  /** 設定の既定値 (数, 真偽値, 文字の既定値だけ) */
  defaults?: Record<string, unknown>
}

/** ML-Inference のバージョンと, 画面で使う登録簿と上限 */
export interface AppInfo {
  version: string
  rule_keys: string[]
  result_version: number
  procedures: ProcedureEntry[]
  procedure_modules: string[]
  unit_modules: unknown[]
  /** 雑音だけの推論パッケージで一度に作る件数の上限 */
  max_samples: number
  /** 画面で作る推論パッケージの手順の回数の上限 */
  max_procedure_steps: number
  /** このアプリを動かしているユーザーのホーム (場所を ~ から書くため) */
  home: string
}

/** モデルの入力ごとの出どころ (features, items, state, time) と先頭に足す番号 */
export interface InputSource {
  source: string
  prepend?: number[]
}

export interface BundleCreateBody {
  name: string
  spec: string
  /** 省くと雑音だけの推論パッケージ (データセットを持たない) */
  dataset?: string | null
  weights: string
  inputs?: Record<string, InputSource> | null
  output?: string | null
  kind?: string | null
  /** 引く値と割る値 (center, scale) か, 学習用の分割の平均と標準偏差 (train) */
  /** 数 1 つか, チャンネルの順の並び (数値の配列) */
  target_scale?: { center: number | number[]; scale: number | number[] } | 'train' | null
  conclusion?: Rules | null
  copy_weights: boolean
  role?: string | null
  form?: string | null
  /** 出力の形ごとの欄 (分布の水準 quantiles, 領域のクラスの名前 classes, 1 件の形 shape) */
  output_options?: Record<string, unknown> | null
  procedure?: Procedure | null
  /** バージョン 2 のデータセットの 1 件の扱い (省いた欄はデータセットから) */
  items?: { input?: string; options?: Record<string, number> } | null
  /** 作った推論パッケージにつなぐ問題の識別子 (ML-Studio で選んだ問題. つなげなければつながずに作る) */
  problem?: string | null
}

/** 予測誤差の測り直し (確かめるだけか, 推論パッケージに反映したか) */
export interface Remeasure {
  rows: number
  before: { coverage?: Record<'80' | '90', number>; ece?: number }
  sentences: string[]
  written: boolean
  /** 学習の実験の中の推論パッケージを反映するためにコピーした場所 (コピーしなければ null) */
  copied_to: string | null
}

/** 推論パッケージにつないだ問題の設定から読んだ推論の値 */
export interface LinkedProblem {
  name: string
  path: string
  /** 問題の設定のファイルの中身のハッシュ値 (変わったら既定を読み直す) */
  version: string
  created_at: string
  /** 機械学習の役割の名前 (作る, 正解の種類は画像 など) */
  role: string
  /**
   * 推論の結論を扱う役割か (列の予測だけ). 扱わない役割は意思決定が null で,
   * 結論の決め方は推論パッケージの既定値のまま
   */
  handled: boolean
  /**
   * 列でない出力の推論パッケージ (文, 時間の区間など) の出力の形の名前. 結論は出力の形ごとの
   * 決め方で作り, 問題からは意思決定を読まない. 列の出力の推論パッケージは null
   */
  output?: string | null
  /** 意思決定 (意思決定しない問題の設定と, 扱わない役割は null) */
  decision: Decision | null
  /**
   * 効果の推論パッケージで, 配る数の上限を問題の設定で聞かない課題 (作る課題と知る課題) か.
   * 真なら上限は推論の欄で書き, 空のままなら効果だけを出す
   */
  unasked?: boolean
  /** 推論パッケージの既定値に問題の設定の値を重ねた結論の決め方 */
  conclusion: Rules
  /** 何期先まで予測するか */
  horizon: number | null
  /** 損得の値の根拠 */
  basis: string | null
  /** 意思決定の文 */
  text: string
  /** 推論パッケージとの食い違い */
  issues: string[]
  /** 列の予測でない役割で, ガードレール指標を推論の段階で数えないことの文 */
  guard_note?: string | null
}

/** 学習の結果 (実験) から登録した推論パッケージの, 元のデータセットのテスト用の分割 */
export interface TestSplit {
  /** 選べる分割の名前 (見つからなければ null) */
  split: string | null
  /** データセットの場所 (サーバが推論パッケージの実験から見つけたもの) */
  dataset: string | null
  /** 分割の行の数 */
  rows: number | null
  /**
   * データセットが学習のときのままか. changed は学習の後に書き出し直していて, 学習に使った行が
   * 混ざっているかもしれない. unknown は推論パッケージに行の記録が無く, 確かめられない
   */
  state: 'same' | 'changed' | 'unknown' | null
  /** 実験の場所 */
  experiment: string | null
  /** 選べない理由 */
  reason: string | null
}

/** 推論パッケージと問題の設定のつなぎの状態 */
export interface ProblemState {
  /** つないだ場所 (つないでいなければ null) */
  path: string | null
  /** つないだ場所が問題の設定の保存場所の `<識別子>/problem.yaml` なら識別子 (他は null) */
  problem_id: string | null
  linked: LinkedProblem | null
  /** つないだ問題の設定を読めない理由 */
  error: string | null
  /**
   * つないでいない推論パッケージの, 上のディレクトリで見つけた候補 (元の場所を持つコピーなら元).
   * 上に無ければ ML-Studio で選んだ問題
   */
  hint: string | null
  /** 候補が元の問題の設定か, 学習の時点のコピーかを伝える文 */
  hint_note: string | null
  /** 候補が ML-Studio で選んだ問題か (推論パッケージの上に候補が無い場合) */
  hint_project: boolean
}

/** 問題の設定に記録したプロジェクトの, 推論パッケージを持つ実験 */
export interface ExperimentRow {
  /** 推論パッケージのディレクトリ (実験の inference. 推論パッケージを作れなかった値の行は null) */
  path: string | null
  /** 書いた式で学習した実験の, 使う値の名前 (他の実験は無し) */
  value?: string
  /** 使う値の推論パッケージを作れなかった理由 (作れていれば null. 他の実験は無し) */
  reason?: string | null
  /** プロジェクトのディレクトリ */
  project: string
  /** プロジェクトを記録した問題の設定の名前 */
  problem: string
  /** プロジェクトを記録した問題の設定の識別子 (保存場所のディレクトリの名前) */
  problem_ids: string[]
  /** 識別子ごとの問題の設定の名前 (`problem` は最初の問題の名前なので, 選んだ問題の名前はここから引く) */
  problems: { id: string; name: string }[]
  /** 出力先からの実験の場所 (名前/日付/時刻) */
  experiment: string
  /** 推論パッケージの更新の時刻 */
  modified: string
  /** 登録済みならその id */
  bundle_id: string | null
  /** 実験の結果の良し悪しの判定 (ML-Dashboard と同じ決まりと文) */
  verdict: RunVerdict
}

/**
 * 実験の結果の良し悪しの判定 (単純な答えと比べた判定). good: 緑, unclear: 黄, bad: 赤,
 * unknown: 判定できない
 */
export interface RunVerdict {
  level: 'good' | 'unclear' | 'bad' | 'unknown'
  /** 見出し */
  title: string
  /** 数を入れた 1 文 (判定できなければ null) */
  text: string | null
  /** 偶然で起きる見込みの文 (判定できなければ null) */
  chance: string | null
  /** 判定できない理由 (判定できれば null) */
  reason: string | null
  /** 使った分割 (test か valid) */
  split: string | null
  /** 評価の行の数 */
  rows: number | null
  /** 観た差の向きの片側の確率 */
  p_value: number | null
  /**
   * 問題の設定で選んだ指標で, 予測する列ごとに判定した結果 (列ごとに判定しなければ空.
   * 前の ML-Quest で作った応答には無い)
   */
  columns?: ColumnVerdict[]
}

/** 予測する列ごとに, 最も手強い相手と比べた判定 (ML-Quest の ColumnVerdict) */
export interface ColumnVerdict {
  /** 列の名前 */
  column: string
  /** 指標 (mae, rmse, loss, accuracy など) */
  metric: string
  /** 指標の画面の名前 */
  metric_name: string
  /** モデルの値 */
  value: number
  /** 最も手強い相手の名前 */
  trivial_name: string
  /** 相手の値 */
  trivial_value: number
  /** 差の割合 (1 - モデルの値 / 相手の値. 求められなければ null) */
  skill: number | null
  level: 'good' | 'unclear' | 'bad' | 'unknown'
  /** 判定が緑 (`good`) で, 差の割合が 20% 未満か (緑でない列では常に false) */
  small: boolean
  /** 観た差の向きの片側の確率 (検定しなければ null) */
  p_value: number | null
  /** 相手の行の数 */
  rows: number
  /** 画面に出す列の語 (ML-Quest の column_label. 学習・評価の段階の列の表と同じ語) */
  label: string
}

/** 選んだ場所 (場所で登録する推論パッケージか, 学習の結果から作るときの実験か重み) の元の実験の判定 */
export interface PlaceVerdict {
  /** たどった実験の場所 (たどれなければ null) */
  experiment: string | null
  /** 判定 (たどれなければ判定できない) */
  verdict: RunVerdict
  /** 学習の記録から分かる, 数値の配列の正解の標準化 */
  array_scale?: LearnedScale | null
}

/**
 * 数値の配列の正解を, 学習のコードがどう標準化したか. state は標準化した (scaled), していない
 * (plain), 学習のコードが作った推論パッケージに戻す値が無い (unstated), 分からない (unknown).
 * center と scale は標準化に使ったチャンネルの順の平均と標準偏差 (scaled だけ. 他は null)
 */
export interface LearnedScale {
  state: 'scaled' | 'plain' | 'unstated' | 'unknown'
  center: number[] | null
  scale: number[] | null
}

/** 問題の設定に記録したプロジェクトの, 方策パッケージ (実験の policy) を持つ実験 */
export interface PolicyExperimentRow extends Omit<ExperimentRow, 'bundle_id' | 'path' | 'verdict'> {
  /** 方策パッケージのディレクトリ (実験の policy) */
  path: string
  /** 登録済みならその方策パッケージの id */
  policy_id: string | null
}

export interface ExperimentList<Row = ExperimentRow> {
  /** 探した問題の設定の保存場所 (ML-Pathfinder) */
  problems: string
  /** 見たプロジェクトの数 */
  projects: number
  experiments: Row[]
  /** 上限で打ち切ったか */
  truncated: boolean
}

/** 方策パッケージの行動か観測の空間 (policy.json の observation_space, action_space) */
export type PolicySpace =
  | { type: 'discrete'; n: number; start: number }
  | { type: 'box'; shape: number[]; low: (number | null)[]; high: (number | null)[] }

/** 方策パッケージの守り (policy.json の guards. null は制限なし) */
export interface PolicyGuards {
  action_low?: (number | null)[] | null
  action_high?: (number | null)[] | null
  allowed_actions?: number[] | null
  observation_low?: (number | null)[] | null
  observation_high?: (number | null)[] | null
  fallback: { kind: 'stop' | 'handover' | 'action'; action?: unknown }
}

/** 方策パッケージの中身 (policy.json) */
export interface PolicySpec {
  format_version: number
  kind: 'policy'
  head: 'categorical' | 'deterministic'
  observation_space: PolicySpace
  action_space: PolicySpace
  guards: PolicyGuards
  metadata?: Record<string, unknown>
}

/** 登録した方策パッケージ */
export interface Policy {
  id: string
  name: string
  path: string
  added_at: string
  ok: boolean
  error: string | null
  spec: PolicySpec | null
  /** 推論パッケージの重みのうちモデルに無く読まなかったキー (中身を読んだときだけ) */
  unused_keys: string[] | null
}

/** 観測のファイルでまとめて決めた方策の結果 (保存場所の policy_results) */
export interface PolicyResult {
  id: string
  policy_id: string
  policy: { name: string; path: string } | null
  /** 観測のファイル */
  source: string
  created_at: string | null
  rows: number
  /** 守りの結果ごとの件数 (ok, clipped, fallback, stop, handover の順) */
  counts: Record<PolicyAct['status'], number>
}

/** 方策の結果の表の一部 (観測と行動は JSON の文字) */
export interface PolicyResultRows {
  total: number
  offset: number
  rows: {
    index: number
    observation: string
    action: string
    status: PolicyAct['status']
    /** 守りが働いた理由 (「 / 」で並べる) */
    reasons: string
  }[]
}

/** 守りを当てた行動の結果 */
export interface PolicyAct {
  /** 行動 (番号か数の入れ子の並び). 止めるか元の制御に戻す場合は null */
  action: number | unknown[] | null
  status: 'ok' | 'clipped' | 'fallback' | 'stop' | 'handover'
  reasons: string[]
}

/** 段に分けた問題の一覧の行 */
export interface ChainSummary {
  id: string
  name: string
  /** 段の名前 (段の順) */
  parts: string[]
  /** この段階で段をつなげるか (合うテンプレートの無い段がある問題と, 段の間で表の列でないものを渡す問題は偽) */
  joinable: boolean
}

/** 段のつなぎ (前の段の出力の列と, この段の入力の列) */
export interface ChainLink {
  part: string
  output: string
  column: string
}

/** 段に選べる推論パッケージ */
export interface ChainChoice {
  id: string
  name: string
  /** この段の学習のプロジェクトから作った推論パッケージか */
  from_part: boolean
}

/** 段に分けた問題の 1 つの段 */
export interface ChainPart {
  id: string
  index: number
  final: boolean
  outputs: string[]
  inputs: ChainLink[]
  project: string | null
  choices: ChainChoice[]
  /** 既定の推論パッケージ (この段の学習のプロジェクトから作ったもののうち最後に登録したもの) */
  selected: string | null
}

/** 段に分けた問題の段のつなぎ */
export interface Chain {
  id: string
  name: string
  final: string
  decision: Record<string, unknown> | null
  decision_text: string
  parts: ChainPart[]
  /** 推論するデータの既定 (その問題で段をつないで推論した最も新しい結果のファイル. 無ければ null) */
  source?: string | null
}

/** 段をつないだ結果に残した段ごとの記録 */
export interface ResultChain {
  problem_id: string
  problem: string
  final: string
  parts: {
    id: string
    index: number
    bundle_id: string
    bundle: string
    outputs: string[]
    inputs: ChainLink[]
    horizon: number | null
    /** 元の実験の, 学習のプロジェクトの出力先からの場所 (たどれなければ null. 無い前の結果もある) */
    experiment?: string | null
    /** 段のモデルが使う入力の列 (分からなければ null. 無い前の結果もある) */
    columns?: string[] | null
    /** 重複とみなして, 重複する行の予測を入れた行の数 (1 行も無ければ null. 無い前の結果もある) */
    copied_rows?: number | null
    /** 段の推論パッケージを学習したときの目的変数, 読み方, 学習のデータ (無い前の結果もある) */
    trained?: TrainedRecord | null
    /** 目的変数とその作り方の説明 (比べの応答だけ. 分からなければ null) */
    target_text?: string | null
    /** 学習のデータの説明 (比べの応答だけ. 分からなければ null) */
    data_text?: string | null
  }[]
}

/** 推論パッケージを学習したときの問題の設定とデータの読み方 */
export interface TrainedRecord {
  /** 正解の列の並び */
  target: string[] | null
  /** 元のデータの読み込みの名前と設定 (設定には条件から作る列 derive が入る) */
  reading: { loader: string; options: Record<string, unknown> } | null
  /** 元のファイルの名前と, 分割の行の数の和 */
  data: { name: string | null; rows: number | null } | null
}

/** 段をつないだ結果の行ごとの最終の答え */
export interface ChainAnswer {
  row: number
  /** 何期先を当てる段の予測の時点 (無ければ null) */
  time: string | null
  /** 意思決定があれば行動 (回すか, 選ぶか, 量を足すか), 無ければ判断か予測 (予測しなかった行は null) */
  answer: string | null
  /** 意思決定があれば判断か予測 (無ければ null) */
  prediction?: string | null
  status: string
  reason: string | null
  /** 振り分ける型の分類の, 行動が必要な確率 (他は null か無い) */
  chance?: number | null
  /** 答え合わせの実際の値 (答え合わせができなければ null か無い) */
  actual?: string | null
  /** 答え合わせの突き合わせ (hit, miss, false_alarm, pass, right, wrong, known, pending, missing) */
  outcome?: string | null
}

/** 段をつないだ結果の最終の答えと途中の段の表 */
export interface ChainDetail {
  answers: ChainAnswer[]
  parts: {
    id: string
    bundle: string
    columns: string[]
    rows: Record<string, string>[]
    total: number
  }[]
}

/** ML-EDA の表に整える設定 (推論するファイルの読み方) */
export interface ShapeOptions {
  header_row?: number | null
  data_start?: number | null
  columns?: number[]
  names?: string[]
  headers?: string[]
  /** 表に整える設定と一緒には使えないので, 画面で決めた読み方では null */
  header?: null
  /** 文字コード (学習のときか, 画面で選んだとき) */
  encoding?: string
  /** 区切り文字 (学習のときか, 画面で選んだとき) */
  sep?: string
  /** 言語モデルに渡したファイルの, 文として読んだ列 */
  text_column?: string
  /** 数値の配列のデータの中で, 入力と正解に選んだ配列の名前 */
  input?: string
  target?: string
  /** 1 件に何種類かの配列を置いたフォルダを, 組にして読むか */
  folders?: string
}

/** 推論するデータの中の数値の配列 (shape は 1 件の形. 表の列で選ぶときは分からないので null) */
export interface NamedArray {
  name: string
  shape: number[] | null
}

/** 推論するデータの中で, 入力と正解に選べる数値の配列 (名前で選ぶ配列が無ければ, どれも空) */
export interface ArrayChoices {
  /** 初めに選んでおく入力の配列 (決まらなければ null) */
  input: string | null
  inputs: NamedArray[]
  targets: NamedArray[]
  /** 学習のときと 1 件の形が違うので選べない配列 */
  others: NamedArray[]
  /** 選んだ名前と一緒に渡す読み込みの設定 */
  options: Record<string, string>
}

/** 推論するファイルの列ごとの見本 (ML-EDA の suggest_shape の columns) */
export interface ShapeColumn {
  position: number
  header: string
  note: string
  values: string[]
  used: boolean
}

/** 推論するファイルを読めるかと, 読み方の案 (段をつなぐ推論と, 推論パッケージ 1 つの推論で同じ形) */
export interface FileReading {
  /**
   * 1 段目 (推論パッケージ 1 つなら, その推論パッケージ) の学習のときの表に整える設定と, 学習の
   * ときに選んだ文字コードと区切り文字 (無ければ空. 推定した値は入らない)
   */
  recorded: ShapeOptions
  /** 生の行と読み方の案 (表として読めないファイルは null) */
  shape: {
    rows: string[][]
    options: ShapeOptions
    columns: ShapeColumn[]
    needed: boolean
    /** 案に使った文字コード (選んだ値か, 推定した値) */
    encoding?: string
    /** 案に使った区切り文字 (選んだ値か, 推定した値) */
    sep?: string
  } | null
  /** ファイルに要る列と, その列を使う段 (推論パッケージ 1 つなら段は空) */
  needs: { column: string; parts: string[] }[]
  /** 推論には使わないが, 答え合わせに使う列 (段ごとの正解の列と, 正解の列を作る元の列) */
  answers: string[]
  /**
   * 読めない理由の文 (読めれば null). 頭は付けず, 画面が「学習のときの読み方では、」などに
   * つないで出す
   */
  error: string | null
  /** 読めなかった段の名前 (段をつなぐ推論で, 段の学習のときの読み方で読めなかったときだけ) */
  part: string | null
  /** 読み方で読めなかったか (偽の理由は段ごとに読んだ行の数が違うなど読み方でないもので, 頭を付けずに出す) */
  by_reading: boolean
  /** 1 段目 (推論パッケージ 1 つなら, その推論パッケージ) の読み方で読んだ列の名前 */
  columns: string[]
  rows: number
  /** 要る列のうち, 読んだ列に無いもの */
  missing: string[]
  /** 要る列が分かったか (偽なら, 列がそろうかは推論のときまで分からない) */
  columns_known: boolean
}

/** 見比べの, 左右のどちらか */
export type Side = 'left' | 'right'

/** 1 組への答え (same は同じくらい) */
export type SideChoice = Side | 'same'

/** 見比べるモデル. bundle は推論パッケージの id (消した後も記録に残る) */
export interface SideBySideModel {
  bundle: string
  name: string
  added_at: string | null
  /** 推論パッケージの中身が, 始めたときと同じ, 作り直されて違う, 消えているか読めない */
  bundle_now: 'same' | 'changed' | 'missing'
}

/** 数え終えた見比べの結果 */
export interface SideBySideResult {
  /** モデルごとの選ばれた組の数と, 測った結果の番号 (models と同じ順) */
  models: { bundle: string; wins: number; measurement: string }[]
  /** 同じくらいと答えた組の数 */
  same: number
  /** 良いと言えるモデルの推論パッケージの id (分からなければ null) */
  chosen: string | null
  /** 選ばれた割合の差 (1 つ目 - 2 つ目) と 90 % の信頼区間 */
  gap: { value: number; low: number | null; high: number | null }
  /** 2 つの出力が同じだった件を外したことの文. 差は違った件だけでのもの (外していなければ null) */
  alike: string | null
  /** 答えの限界の文 */
  limits: string[]
  /** 分からなかったので, 組を足せるか */
  can_add: boolean
  /** 足せる組の数の上限 */
  more: number
}

/** 2 つのモデルに渡す入力のデータと, 使った件の数 */
export interface SideBySideData {
  source: string
  options: Record<string, unknown> | null
  /** データの中身が, 始めたときと同じ, 変わっている, 消えているか読めない */
  now: 'same' | 'changed' | 'missing'
  /** どちらのモデルも学習に使っていない件の数 */
  usable: number
  /** 出力を作った件の数 */
  tried: number
  /** 2 つの出力が同じだった件の数 */
  same: number
  /** どちらかのモデルが出力を作れなかった件の数 */
  failed: number
}

/** 2 つのモデルが作ったものを人が見比べる記録 (`/api/side-by-side`) */
export interface SideBySide {
  id: string
  /** 出力の種類 (見せる部品を選ぶ) */
  kind: string
  created_at: string
  /** 入力のデータ (画像のように入力の要らないモデルでは null) */
  data: SideBySideData | null
  /** 見比べる 2 つ (並びは左右と関係ない) */
  models: SideBySideModel[]
  /** 出力を作っている, 作れずに止まった, 答えられる, 数え終えた */
  state: 'making' | 'stopped' | 'answering' | 'counted'
  /** 出力を作り終えた組の数 */
  made: number
  /** 数え終えて, 答えを変えられなくなった組の数 (先頭から) */
  counted: number
  /** 出力の作り方の限界の文 (答えている間も見せる) */
  notes: string[]
  /** 作れなかった理由. 数え終えた後なら, 足す組を作れなかった理由 */
  error: string | null
  /** 組ごとの答えと, 左に置いたモデルの推論パッケージの id (見終わるまで null) */
  pairs: { choice: SideChoice | null; left: string | null }[]
  /** 数え終えるまで null */
  result: SideBySideResult | null
}

/** 答えの表 1 つ (rows は先頭の行だけ. total は全ての行の数) */
export interface AnswerTable {
  key: string
  title: string
  columns: string[]
  total: number
  rows: (string | number | boolean | null)[][]
}

/** 実験 1 つの答え */
export interface AnswerRun {
  experiment: string
  modified: string
  /** 学習が終わったか (途中で止めた実験を含む) */
  finished: boolean
  /** 実験の後で, 問題の式か数が変わったか */
  changed: boolean
  /** 問題と違う数で解いた (数を変えて試した) 実験か */
  variant: boolean
  /** 答えをそのまま使えない理由 (使えるなら null) */
  unusable: string | null
  tables: AnswerTable[]
}

/** 求めた値が答えの問題の答え (runs は新しい順) */
export interface Answers {
  solved: boolean
  /** 推論パッケージを使う問題か (求めた値から新しい入力での値も計算する問題では, solved も真) */
  bundled: boolean
  /** 式で組み立てる問題に, 学習の後に使う値を書いたか (式で組み立てない問題は null) */
  uses: boolean | null
  /** 学習した言語モデルに, 新しい文の続きを書かせる問題か (使う値を書かなくても推論パッケージができる) */
  writes: boolean
  /** 式で組み立てる問題から書き出した学習のコードが, 要る推論パッケージを全て作るか */
  makes: boolean
  runs: AnswerRun[]
}
