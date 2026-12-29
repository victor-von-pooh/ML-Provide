import type { Result, Rows } from '../api/types'
import { formatValue } from './format'

type Row = Rows['rows'][number]

/** 1 件の値をこの数まで, 1 つずつの列に分ける (多いと横に長くて読めないので, 1 つの欄にまとめる) */
const SPREAD = 6

/** 1 つの欄にまとめるときに見せる, 先頭の値の数 */
const HEAD = 4

/** 何歩分かの操作の列を, 行の表に出す数の上限 (多いと横に長くて読めないので, CSV だけにする) */
const MAX_STEP_COLUMNS = 20

/** 何歩分かの操作の列を, 行の表にも出すか */
export function stepsInTable(result: Result): boolean {
  const count = result.step_values?.columns.length ?? 0
  return count > 0 && count <= MAX_STEP_COLUMNS
}

/** 何歩分かの操作の列を行の表に出さないことと, CSV の中の列の並びの断り */
export function stepsNote({ steps, names, columns }: NonNullable<Result['step_values']>): string {
  return (
    `1 件に ${steps.toLocaleString()} 歩分、${columns.length.toLocaleString()} 個の操作があるので、` +
    `操作の列は表に出さず、CSV に入れる。CSV の列は、1 歩先の ${names.length} 個、2 歩先の ` +
    `${names.length} 個の順で、最後は「${columns[columns.length - 1] ?? ''}」。`
  )
}

/** 書いた式で求めた値の列 (値が表の列に無い結果は空) */
export function valueColumns(result: Result, columns: string[]): string[] {
  const { formula, step_values: steps } = result
  if (steps) {
    // 何歩分かの操作は, 1 つずつの列に分けられる歩までを出す (1 歩の操作が多ければ, 1 歩先の先頭の操作)
    const count = steps.names.length
    const head = count > SPREAD ? SPREAD : count * Math.floor(SPREAD / count)
    const known = new Set(columns)
    return steps.columns.slice(0, head).filter((column) => known.has(column))
  }
  if (!formula) return []
  const table = result.table_columns
  const inputs = new Set(result.input_columns ?? [])
  // 画像や文から求めた数の並びは, 値の名前の後に番号の付いた列 (複素数は実部と虚部)
  const numbered = (column: string) =>
    column.startsWith(`${formula.name} `) &&
    /^\d+( 実部| 虚部)?$/.test(column.slice(formula.name.length + 1))
  return columns.filter((column) =>
    table
      ? table.some((entry) => entry.name === column)
      : !inputs.has(column) && (column === formula.name || numbered(column)),
  )
}

/** ロボットの記録で件を見分ける列 (何回目の記録の何行目か. 画像の場所の列 path は無い) */
export const RECORDED = ['episode', 'frame']

/** グラフの答えの並ぶ表で, 行を見分ける列 (どのグラフの, どの頂点か. 辺は両端の頂点) */
function graphNames(result: Result): string[] {
  const table = result.formula?.tables?.find((each) => each.answer)
  if (!table) return []
  const names = [table.item, table.key, ...table.links].filter((name) => name !== null)
  return [...new Set(names)]
}

/**
 * 件を見分ける列 (渡した座標か, グラフと頂点の名前, 配列の中の番号やファイルの名前, ロボットの記録の
 * 回と行. 無ければ行の番号だけで見分ける)
 */
export function nameColumns(result: Result, columns: string[]): string[] {
  const places = (result.formula?.points ?? []).flatMap((point) => point.columns)
  const found = places.filter((column) => columns.includes(column))
  if (found.length > 0 && found.length <= SPREAD) return found
  const marks = graphNames(result).filter((column) => columns.includes(column))
  if (marks.length > 0) return marks
  if (columns.includes('path')) return ['path']
  return RECORDED.every((column) => columns.includes(column)) ? RECORDED : []
}

/** 値の欄の見出し */
export function valueHeadings(name: string, columns: string[]): string[] {
  return columns.length > SPREAD ? [`${name} (1 件に ${columns.length} 個)`] : columns
}

/** 1 行の値の欄 (見出しと同じ数) */
export function valueCells(row: Row, columns: string[]): string[] {
  if (columns.length <= SPREAD) return columns.map((column) => formatValue(row[column]))
  const head = columns.slice(0, HEAD).map((column) => formatValue(row[column]))
  return [`${head.join('、')}、…`]
}

/** 値をそのまま使えない行の断り (推論しなかった理由か, 学習で見た範囲の外. 無ければ空) */
export function rowNote(row: Row): string {
  if (row.status === 'skipped') return `推論しなかった。${String(row.reason ?? '')}`
  const outside = String(row.outside ?? '')
  return outside && `学習で見た範囲の外: ${outside}`
}
