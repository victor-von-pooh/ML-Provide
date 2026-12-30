import type { ArrayGap, FormulaInfo } from '../api/types'
import { axisNames, formatArrayValue } from '../components/array-view-utils'

import { RECORDED } from './formulaValues'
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

/**
 * 渡したデータに正解があっても, 予測と比べない推論パッケージか. 書いた式で求める値は正解と違うものを表す
 * ことがあるので, 学習で正解とそのまま比べた値 (truth) だけを比べる
 */
export function isUncompared(formula: FormulaInfo | null | undefined): boolean {
  return !!formula && !formula.truth
}

/** 書いた式で値を求める推論パッケージの, 正解の欄の文 */
export function formulaTruthText(formula: FormulaInfo): string {
  if (isUncompared(formula)) {
    return '比べません (書いた式で求めた値は、データの正解と同じものとは限らないため)'
  }
  const name = formula.truth?.column ? `「${formula.truth.column}」` : '正解の配列'
  return `渡したデータに${name}があれば比べます (学習でも、求めた値とそのまま比べたため)`
}

/** 数値の配列の推論パッケージの出力の説明 (推論パッケージの画面の出力の形の欄) */
export function arrayOutputNote(uncompared: boolean): string {
  const seen = uncompared ? '入力と予測' : '入力、正解、予測、差'
  return `列の出力でないので、結論は件数と予測の値の範囲です (結論の決め方と意思決定は使えません)。1 件ごとの${seen}は結果の画面で見られます`
}

/** 数値の配列の推論パッケージの結論 (推論パッケージの画面の推論の欄) */
export function arrayUnsupported(uncompared: boolean): string {
  const truth = uncompared
    ? '正解の配列を渡しても、この推論パッケージでは比べない。'
    : '渡したデータに正解の配列もあれば、RMSE を参考の数として出す。'
  return `この推論パッケージは数値の配列を出すので、結論は推論した件数と予測の値の範囲。結論の決め方と意思決定は使えない。${truth}`
}

/**
 * 出力が数値の配列の推論パッケージの, 推論するデータの欄の説明. 渡す物は入力のデータの種類 (kind) で変わり,
 * 出力の形では決まらない (寸法の表から部品の形を作るなど). 渡したデータの正解と比べるのは, 入力も数値の配列で,
 * 出す値が正解と比べられる (uncompared でない) ときだけ
 */
export function arraySourceHint(kind: string | null | undefined, uncompared: boolean): string {
  if (kind === 'array') {
    const truth = uncompared
      ? '正解の配列は無くてよい (渡しても、この推論パッケージでは予測と比べない)。'
      : '正解の配列は有っても無くてもかまわない (あれば RMSE を参考の数として出し、件ごとに予測と並べて見られる)。'
    return `学習のときと同じ形の配列を、1 件ずつ並べる。${truth}読めない件は理由を付けて飛ばす。`
  }
  const truth = '正解は無くてよい (渡しても、この推論パッケージでは予測と比べない)。'
  return kind === 'table' || kind === 'timeseries'
    ? `学習のときと同じ列の表を渡す。1 行が 1 件になる。${truth}読めない行は理由を付けて飛ばす。`
    : `学習のときと同じ種類のデータを、1 件ずつ並べる。${truth}読めない件は理由を付けて飛ばす。`
}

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

/** 複素数の配列の値の型 (ML-EDA の書き出しと, ML-Inference の結果の dtype) */
const COMPLEX_DTYPE = 'complex64'

/**
 * 元のチャンネル 1 つを, 画面でいくつのチャンネルに分けて見せるか. 複素数は大小が無く 1 つの色では
 * 表せないので, 大きさと位相の 2 つに分ける (並びは大きさ, 位相)
 */
export function channelParts(dtype: string | null | undefined): number {
  return dtype === COMPLEX_DTYPE ? 2 : 1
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

/**
 * 数値の配列の結果の表の見出し (列のキーから). 複素数の配列では, 最小, 最大, 平均は大きさの値なので,
 * 見出しにもそう書く
 */
export function arrayHeadings(
  columns: string[],
  dtypes: { input?: string | null; target?: string | null } = {},
): Record<string, string> {
  const named = Object.entries(ARRAY_HEADINGS).map(([column, heading]) => {
    const dtype = column.startsWith('target_') ? dtypes.target : dtypes.input
    const sized = channelParts(dtype) > 1 && heading.includes('の')
    return [column, sized ? heading.replace('の', 'の大きさの') : heading]
  })
  return {
    ...Object.fromEntries(named),
    path: evaluationColumnName('items', 'file_name'),
    ...Object.fromEntries(errorColumns(columns).map((column) => [column, errorHeading(column)])),
  }
}

/**
 * 数値の配列の結果の表の列の並び. 件の名前と誤差を, 値の範囲より先に置く (どの件が外れたかを,
 * 横に送らずに見られるように). 並べ替えに使った列 (sort) は, 何の順かが分かるように誤差の先頭に置く.
 * ロボットの何歩分かの操作の列 (steps) は求めた値そのものなので, 件を見分ける回と行のすぐ後に置く
 */
export function arrayRowColumns(columns: string[], sort = '', steps: string[] = []): string[] {
  const found = errorColumns(columns)
  const errors = found.includes(sort) ? [sort, ...found.filter((column) => column !== sort)] : found
  const made = steps.filter((name) => columns.includes(name))
  const names = ['path', 'target', ...(made.length > 0 ? RECORDED : [])].filter((name) =>
    columns.includes(name),
  )
  const last = columns.filter((column) => column === 'learned')
  const rest = columns.filter((column) => ![...errors, ...names, ...made, ...last].includes(column))
  return [...names, ...errors, ...made, ...rest, ...last]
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

/** 1 つの所の値の文. 複素数は大きさと位相で書く (実数は値だけ) */
function valueText(value: number, phase: number | undefined): string {
  if (phase === undefined) return formatArrayValue(value)
  return `大きさ ${formatArrayValue(value)}・位相 ${formatArrayValue(phase)}`
}

/** 差が最も大きい所の, 正解と予測と差の文 */
export function gapText(gap: ArrayGap): string {
  const target = valueText(gap.target, gap.target_phase)
  const prediction = valueText(gap.prediction, gap.prediction_phase)
  const word = gap.target_phase === undefined ? '差' : '差の大きさ'
  return `正解 ${target}、予測 ${prediction}、${word} ${formatArrayValue(gap.diff)}`
}
