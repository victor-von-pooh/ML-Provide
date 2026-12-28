import type { FormulaPoint } from '../api/types'

/** 学習した範囲を「0〜1」の形にする */
export function pointRange(point: FormulaPoint): string {
  return `${point.low}〜${point.high}`
}

/** 座標ごとに使う列の設定. 書いた列が無ければ undefined (座標と同じ名前の列を使う) */
export function pointOptions(
  points: FormulaPoint[],
  chosen: Record<string, string>,
): { points: Record<string, string[]> } | undefined {
  const changed = points
    .filter((point) => point.columns.some((column) => chosen[column]?.trim()))
    .map((point): [string, string[]] => [
      point.name,
      point.columns.map((column) => chosen[column]?.trim() || column),
    ])
  return changed.length > 0 ? { points: Object.fromEntries(changed) } : undefined
}
