import { axisNames } from '../components/array-view-utils'

import { evaluationColumnName } from './labels'

/** 数値の配列の出力の形 (ML-Inference の出力の形 array. 正解が数値の配列のデータセットだけで使える) */
export const ARRAY_FORM = 'array'

/**
 * 予測の値の単位 (元の単位, 標準化されたままの値, 標準化せずに学習したモデルの値に戻す計算をした値,
 * 戻す値を持たず, 標準化して学習したかも分からない値)
 */
export type ValueUnit = 'original' | 'standardized' | 'rescaled' | 'unsure'

/** 元の単位の値でないと分かっている予測か (正解との差と誤差に意味が無いので, 出さない) */
export function isUnscaled(unit: string | null | undefined): boolean {
  return unit === 'standardized' || unit === 'rescaled'
}

/** 数値の配列の推論パッケージの出力の説明 (推論パッケージの画面の出力の形の欄) */
export const ARRAY_OUTPUT_NOTE =
  '列の出力でないので、結論は件数と予測の値の範囲です (結論の決め方と意思決定は使えません)。1 件ごとの入力、正解、予測、差は結果の画面で見られます'

/** 数値の配列の推論パッケージの結論 (推論パッケージの画面の推論の欄) */
export const ARRAY_UNSUPPORTED =
  'この推論パッケージは数値の配列を出すので、結論は推論した件数と予測の値の範囲。結論の決め方と意思決定は使えない。渡したデータに正解の配列もあれば、RMSE を参考の数として出す。'

/** 数値の配列の, 推論するデータの欄の説明 */
export const ARRAY_SOURCE_HINT =
  '学習のときと同じ形の配列を、1 件ずつ並べる。正解の配列は有っても無くてもかまわない (あれば RMSE を参考の数として出し、件ごとに予測と並べて見られる)。読めない件は理由を付けて飛ばす。'

/** 予測の表に誤差の列が無い理由 (元の単位の値でない予測だけ. 表の上に出す) */
export const UNSCALED_ROWS_NOTE =
  '予測が元の単位の値ではないので、正解との誤差の列は出していません。'

/** 1 件ごとの誤差の指標 (ML-Inference の結果の表の列. チャンネルごとの列は「指標:チャンネル」) */
const ERROR_METRICS = ['rmse', 'mae', 'relative_l2']

/** 外れの大きい件を選ぶ指標 */
const MAIN_METRIC = 'rmse'

/** 数値の配列を読むときにアプリが足す列の見出し */
const ARRAY_HEADINGS: Record<string, string> = {
  target: '正解',
  min: '入力の最小',
  max: '入力の最大',
  mean: '入力の平均',
  target_min: '正解の最小',
  target_max: '正解の最大',
  target_mean: '正解の平均',
}

/** 誤差の列の指標 (誤差の列でなければ null) */
function errorMetric(column: string): string | null {
  return (
    ERROR_METRICS.find((metric) => column === metric || column.startsWith(`${metric}:`)) ?? null
  )
}

/**
 * 誤差の列の見出し. 全体の列とチャンネルごとの列の名前は ML-Quest の表から引く. 表にチャンネルごとの
 * 名前が無い指標は, 指標の名前にチャンネルの名前を添える
 */
export function errorHeading(column: string): string {
  const name = evaluationColumnName('items', column)
  const metric = errorMetric(column)
  if (name !== column || metric === null || column === metric) return name
  return `${column.slice(metric.length + 1)} の ${evaluationColumnName('items', metric)}`
}

/** 誤差の列 (表の並び) */
export function errorColumns(columns: string[]): string[] {
  return columns.filter((column) => errorMetric(column) !== null)
}

/** 数値の配列の結果の表の見出し (列のキーから) */
export function arrayHeadings(columns: string[]): Record<string, string> {
  return {
    ...ARRAY_HEADINGS,
    path: evaluationColumnName('items', 'file_name'),
    ...Object.fromEntries(errorColumns(columns).map((column) => [column, errorHeading(column)])),
  }
}

/**
 * 数値の配列の結果の表の列の並び. 件の名前と誤差を, 値の範囲より先に置く (どの件が外れたかを,
 * 横に送らずに見られるように). 並べ替えに使った列 (sort) は, 何の順かが分かるように誤差の先頭に置く
 */
export function arrayRowColumns(columns: string[], sort = ''): string[] {
  const found = errorColumns(columns)
  const errors = found.includes(sort) ? [sort, ...found.filter((column) => column !== sort)] : found
  const names = ['path', 'target'].filter((name) => columns.includes(name))
  const last = columns.filter((column) => column === 'learned')
  const rest = columns.filter((column) => ![...errors, ...names, ...last].includes(column))
  return [...names, ...errors, ...rest, ...last]
}

/** 外れの大きい件を選ぶ列 (見ているチャンネルの RMSE. チャンネルごとの列が無ければ全体の RMSE) */
export function worstColumn(columns: string[], channel: string | undefined): string {
  const name = `${MAIN_METRIC}:${channel ?? ''}`
  return columns.includes(name) ? name : MAIN_METRIC
}

/**
 * 配列の中の位置の文. 図の読み取りの文と同じ軸の名前で書く (1 次元は「位置 12」, 2 次元は「縦 3、横 12」,
 * 3 次元以上は「軸 1 の位置 5、縦 3、横 12」)
 *
 * @param shape - 配列の形 (チャンネル, 空間の軸...)
 * @param place - 空間の軸の順の位置
 */
export function placeText(shape: number[], place: number[]): string {
  if (place.length <= 1) return `位置 ${place[0] ?? 0}`
  const names = axisNames(shape).slice(1)
  return place
    .map((at, axis) => `${names[axis]}${axis < place.length - 2 ? ' の位置' : ''} ${at}`)
    .join('、')
}
