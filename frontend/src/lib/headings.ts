import type { Result } from '../api/types'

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
  point_expected_cost: '予測の値で決めたときの見込みの損',
  gain_if_acted: '行動したときの見込みの得',
  expected_gain: '見込みの得',
  learned: '学習に使った分け方',
}

/** 効果の結果の列の見出し */
const UPLIFT_HEADINGS: Record<string, string> = {
  effect: '効果',
  treated: '処置したときの予測',
  control: '処置しないときの予測',
  rank: '効果の順位',
}

/** 画像の結果で, 画像を読むときにアプリが足す列の見出し */
const IMAGE_HEADINGS: Record<string, string> = {
  path: 'ファイル',
  width: '幅',
  height: '高さ',
  channels: 'チャンネルの数',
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

/** ML-Inference が, アプリが足す列と同じ名前の入力の列に付ける印 */
const INPUT_MARK = ' (入力)'

/**
 * 予測の表の列のうち, ユーザーが入れたデータの列. 見出しと状態の値を日本語にするのはアプリが足した
 * 列だけで, 入力の列は元の名前と値のまま出す
 *
 * @param result - 結果 (input_columns の無い前の結果は, 推論に使わなかった列, ID の列と「(入力)」付きの列)
 * @returns 入力の列の名前
 */
export function inputColumns(
  result: Pick<Result, 'input_columns' | 'unused_columns' | 'ids' | 'columns'>,
): Set<string> {
  if (Array.isArray(result.input_columns)) return new Set(result.input_columns)
  return new Set([
    ...(result.unused_columns ?? []),
    ...(result.ids?.columns ?? []),
    ...(result.columns ?? []).filter((name) => name.endsWith(INPUT_MARK)),
  ])
}

/** ML-Quest が付ける既定の名前 (目的の列_タスク) のタスクと日本語の名前 */
const TASK_KINDS: Record<string, string> = {
  classification: '分類',
  regression: '回帰',
  forecasting: '時系列の予測',
}

/** 既定の名前かを決めるための, 推論パッケージか結果が持つ手がかり */
export interface NameContext {
  /** つないだ問題の名前 (分からなければ null か無し) */
  problem?: string | null
  /** 目的の列 (推論パッケージの説明か, 結果の bundle の target. 分からなければ null か無し) */
  target?: string | null
  /** タスク (推論パッケージの説明か結果の task) */
  task?: string | null
}

/**
 * ML-Quest が付ける既定の名前 (目的の列_タスク. 例 label_classification) なら型の日本語の名前を返す
 *
 * ユーザーが指定した名前も同じ形になりうるので, 名前の形だけでは決めない. 名前の後ろがタスクと一致し,
 * さらに前が目的の列と一致するときだけ既定の名前と見なす (目的の列が分からなければ見なさない)
 *
 * @param name - 名前
 * @param context - タスクと目的の列
 * @returns 型の名前 (既定の名前と見なさなければ null)
 */
export function defaultKind(name: string, context: NameContext): string | null {
  const found = /^(.+)_([a-z]+)$/u.exec(name)
  const kind = found?.[2] ? TASK_KINDS[found[2]] : undefined
  if (!found || !kind || found[2] !== context.task || !context.target) return null
  // ML-Quest は名前に使えない文字を _ にする
  const target = context.target.replace(/[^\p{L}\p{N}_-]+/gu, '_')
  return found[1] === target ? kind : null
}

/** 学習の実験の場所 (既定の名前/日付/時刻) */
const RUN = /^([\p{L}\p{N}_-]+)\/(\d{4}-\d{2}-\d{2})\/(\d{2})-(\d{2})-\d{2}$/u

/** 推論パッケージの画面に出す名前と, どう言い換えたか */
export interface BundleNaming {
  /** 画面に出す名前 */
  text: string
  /**
   * 言い換えの形. problem は「問題の名前 (分類)」, plain は「分類の推論パッケージ」(問題が分からない),
   * run は学習の日時を入れた名前, null は言い換えていない (元の名前のまま)
   */
  form: 'problem' | 'plain' | 'run' | null
}

/**
 * 推論パッケージの画面に出す名前. 既定の名前なら「問題の名前 (分類)」(問題が分からなければ
 * 「分類の推論パッケージ」) にし, 登録の名前の括弧の中の既定の名前と学習の日時は
 * 「2026/12/10 22:51 に学習した分類」にする. 既定の名前と見なさなければ (ユーザーが付けた名前など)
 * そのまま. 言い換えた所では, 元の名前を title に残す
 *
 * @param name - 推論パッケージの名前
 * @param context - 問題の名前, 目的の列, タスク
 * @returns 画面に出す名前と言い換えの形
 */
export function bundleNaming(
  name: string | null | undefined,
  context: NameContext = {},
): BundleNaming {
  if (!name) return { text: '', form: null }
  const kind = defaultKind(name, context)
  if (kind)
    return context.problem
      ? { text: `${context.problem} (${kind})`, form: 'problem' }
      : { text: `${kind}の推論パッケージ`, form: 'plain' }
  const run = RUN.exec(name)
  const runKind = run?.[1] ? defaultKind(run[1], context) : null
  // 日付は画面の他の日時 (formatTime) と同じく「/」でつなぐ
  if (run?.[2] && runKind)
    return {
      text: `${run[2].replaceAll('-', '/')} ${run[3]}:${run[4]} に学習した${runKind}`,
      form: 'run',
    }
  // 「問題の名前 (既定の名前/日付/時刻)」の括弧の中 (見なす条件は括弧の外が無いときと同じ)
  const wrapped = /^(.*\S)\s*\(([^()]+)\)$/.exec(name)
  if (wrapped?.[1] && wrapped[2] && RUN.test(wrapped[2])) {
    const inner = bundleNaming(wrapped[2], context)
    if (inner.form) return { text: `${wrapped[1]} (${inner.text})`, form: 'run' }
  }
  return { text: name, form: null }
}

/**
 * 推論パッケージの画面に出す名前 (bundleNaming の文だけ)
 *
 * @param name - 推論パッケージの名前
 * @param context - 問題の名前, 目的の列, タスク
 * @returns 画面に出す名前
 */
export function bundleLabel(name: string | null | undefined, context: NameContext = {}): string {
  return bundleNaming(name, context).text
}

/** 学習で見張る指標の分割の日本語の名前 (指標の名前の / の前) */
const MONITOR_SPLITS: Record<string, string> = {
  valid: '検証用',
  train: '学習用',
  train_eval: '学習用',
  test: 'テスト用',
}

/** 学習で見張る指標の日本語の名前 (指標の名前の / の後) */
const MONITOR_METRICS: Record<string, string> = {
  loss: 'loss',
  accuracy: 'accuracy',
  mae: 'MAE',
  rmse: '二乗平均平方根誤差',
}

/**
 * 学習で見張った指標 (例 valid/loss) の画面に出す名前. 分かる名前なら「検証用の loss」にし,
 * 知らない名前はそのまま出す
 *
 * @param monitor - 指標の名前
 * @returns 画面に出す名前
 */
export function monitorLabel(monitor: string): string {
  const slash = monitor.lastIndexOf('/')
  const split = slash >= 0 ? MONITOR_SPLITS[monitor.slice(0, slash)] : undefined
  const metric = MONITOR_METRICS[monitor.slice(slash + 1)]
  if (!metric || (slash >= 0 && !split)) return monitor
  // 英字の名前 (loss など) は「の」との間に空白を置く (「検証用の loss」)
  return split ? `${split}の${/^[A-Za-z]/.test(metric) ? ' ' : ''}${metric}` : metric
}

/**
 * 種類の名前を画面の文で並べる (画面の文なので「、」でつなぐ. 全て数なら数の並びとして「, 」)
 *
 * @param classes - 種類の名前
 * @returns 並べた文
 */
export function classList(classes: string[]): string {
  const numeric = classes.every((value) => /^-?[0-9]+(\.[0-9]+)?$/.test(value.trim()))
  return classes.join(numeric ? ', ' : '、')
}
