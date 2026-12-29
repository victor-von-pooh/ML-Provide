import type { Result, Rows } from '../api/types'
import { formatValue } from './format'

type Row = Rows['rows'][number]

/** 1 件の値をこの数まで, 1 つずつの列に分ける (多いと横に長くて読めないので, 1 つの欄にまとめる) */
const SPREAD = 6

/** 1 つの欄にまとめるときに見せる, 先頭の値の数 */
const HEAD = 4

/** 書いた式で求めた値の列 (値が表の列に無い結果は空) */
export function valueColumns(result: Result, columns: string[]): string[] {
  const { formula } = result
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
const RECORDED = ['episode', 'frame']

/**
 * 件を見分ける列 (渡した座標か, 配列の中の番号やファイルの名前, ロボットの記録の回と行. 無ければ行の
 * 番号だけで見分ける)
 */
export function nameColumns(result: Result, columns: string[]): string[] {
  const places = (result.formula?.points ?? []).flatMap((point) => point.columns)
  const found = places.filter((column) => columns.includes(column))
  if (found.length > 0 && found.length <= SPREAD) return found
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
