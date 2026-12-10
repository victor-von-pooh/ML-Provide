// 画面に出す日本語の名前 (設計の「画面に出す名前」). 変えるのは画面の表示だけで, 列のキー, CSV の列名,
// API の値は変えない

/** 予測と判断の表で, アプリが足した列の見出し */
const PREDICTION_HEADINGS: Record<string, string> = {
  index: '#',
  status: '状態',
  reason: '理由',
  step: '何期先',
  prediction: '予測',
  confidence: '信頼度',
  decision: '判断',
  action: '行動',
  level: '足した後の量',
  expected_cost: '見込みの損',
  point_expected_cost: '予測どおりに置いたときの見込みの損',
  gain_if_acted: '行動したときの見込みの得',
  expected_gain: '見込みの得',
  learned: '学習に使った分割',
}

/** 効果の結果の列の見出し */
const UPLIFT_HEADINGS: Record<string, string> = {
  effect: '効果',
  treated: '処置したときの予測',
  control: '処置しないときの予測',
  rank: '効果の順位',
}

/** 画像の結果で, 写真を読むときにアプリが足す列の見出し */
const IMAGE_HEADINGS: Record<string, string> = {
  path: 'ファイル',
  width: '幅',
  height: '高さ',
  channels: 'チャンネル数',
  mode: '色の形式',
  format: '画像の形式',
  bytes: 'ファイルの大きさ (バイト)',
  digest: 'ハッシュ値',
  label: '正解',
}

/** 文の結果で, 文を読むときにアプリが足す列の見出し (文の列の長さと語の数) */
const TEXT_HEADINGS: Record<string, string> = {
  length: '文字数',
  words: '語の数',
}

/** 予測の表の状態の値 */
export const PREDICTION_STATUS_LABELS: Record<string, string> = {
  ok: '予測済み',
  skipped: '予測なし',
}

/**
 * 予測と判断の表の見出しの名前 (種類ごとの確率の列とユーザーのデータの列は元の名前のまま)
 *
 * @param options - 効果の結果か, 画像の結果か, 文の結果か, 意思決定の型
 * @returns 列のキーから見出しへの対応
 */
export function predictionHeadings(options: {
  uplift?: boolean
  image?: boolean
  text?: boolean
  decisionType?: string | null
}): Record<string, string> {
  return {
    ...(options.image ? IMAGE_HEADINGS : {}),
    ...(options.text ? TEXT_HEADINGS : {}),
    ...PREDICTION_HEADINGS,
    ...(options.uplift ? UPLIFT_HEADINGS : {}),
    // 量を決める意思決定の行動の列は, 足す量の数
    ...(options.decisionType === 'quantity' ? { action: '足す量' } : {}),
  }
}

/** 学習のプロジェクトの既定の名前の型 (名前の後ろに付く) と日本語の名前 */
const SUFFIX_KINDS: Record<string, string> = {
  classification: '分類',
  regression: '回帰',
  forecasting: '時系列の予測',
  uplift: '効果の見積もり',
  price: '価格の最適化',
  demand: '需要の予測',
  rank: 'ランキング',
  policy: '方策',
}

/** 学習のプロジェクトの既定の名前の型 (名前の前に付く) と日本語の名前 */
const PREFIX_KINDS: Record<string, string> = {
  group: 'グループ分け',
  anomaly: '異常スコア',
}

/**
 * 学習のプロジェクトの既定の名前 (ML-Quest の experiment_name. 例 label_classification) なら型の
 * 日本語の名前を返す
 *
 * @param name - 名前
 * @returns 型の名前 (既定の名前の形でなければ null)
 */
export function defaultKind(name: string): string | null {
  const suffix = /^[\p{L}\p{N}_-]+_([a-z]+)$/u.exec(name)
  if (suffix?.[1] && SUFFIX_KINDS[suffix[1]]) return SUFFIX_KINDS[suffix[1]] ?? null
  const prefix = /^([a-z]+)_[\p{L}\p{N}_-]+$/u.exec(name)
  if (prefix?.[1] && PREFIX_KINDS[prefix[1]]) return PREFIX_KINDS[prefix[1]] ?? null
  return null
}

/** 学習の実験の場所 (既定の名前/日付/時刻) */
const RUN = /^([\p{L}\p{N}_-]+)\/(\d{4}-\d{2}-\d{2})\/(\d{2})-(\d{2})-\d{2}$/u

/**
 * 推論パッケージの画面に出す名前. 既定の名前なら「問題の名前 (分類)」(問題が分からなければ
 * 「分類の推論パッケージ」) にし, 登録の名前の括弧の既定の名前と学習の日時は「分類、2026-12-10 22:51 の学習」
 * にする. ユーザーが付けた名前はそのまま
 *
 * @param name - 推論パッケージの名前
 * @param problem - つないだ問題の名前 (分からなければ null)
 * @returns 画面に出す名前
 */
export function bundleLabel(name: string | null | undefined, problem?: string | null): string {
  if (!name) return ''
  const kind = defaultKind(name)
  if (kind) return problem ? `${problem} (${kind})` : `${kind}の推論パッケージ`
  const run = RUN.exec(name)
  const runKind = run?.[1] ? defaultKind(run[1]) : null
  if (run && runKind) return `${runKind}、${run[2]} ${run[3]}:${run[4]} の学習`
  // 「問題の名前 (既定の名前/日付/時刻)」の括弧の中
  const wrapped = /^(.*\S)\s*\(([^()]+)\)$/.exec(name)
  if (wrapped?.[1] && wrapped[2]) {
    const inner = bundleLabel(wrapped[2])
    if (inner !== wrapped[2]) return `${wrapped[1]} (${inner.replace(/の推論パッケージ$/, '')})`
  }
  return name
}
