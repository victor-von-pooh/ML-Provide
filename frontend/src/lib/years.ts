import { formatValue } from './format'

/**
 * 年を表す日本語の列の名前 (設置年, 製造年度, 年代, 西暦). 名前の終わり (後ろは括弧だけ) が年のもの.
 * 年齢や年収は終わりが年でなく, 「売上/年」「前年」「2020年」は 1 年あたりの数か, ある年の数なので除く
 */
const YEAR_NAME = /(?:西暦|(?<![\d/／毎前昨去翌来今]\s*)年(?:度|代)?)\s*(?:[(（].*)?$/

/** 年を表す英語の語 (install_year, YearBuilt, GarageYrBlt) */
const YEAR_WORDS = new Set(['year', 'yr'])

/** 一緒にあると, 年でなく 1 年あたりの数か, ある年の数になる英語の語 (sales_per_year, sales_last_year) */
const NOT_YEAR_WORDS = new Set(['per', 'every', 'each', 'last', 'previous', 'prev', 'this', 'next'])

/** 列の名前が年を表すか */
function namesYear(name: string): boolean {
  if (YEAR_NAME.test(name)) return true
  const words = name
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^a-z]+/)
  return (
    words.some((word) => YEAR_WORDS.has(word)) && !words.some((word) => NOT_YEAR_WORDS.has(word))
  )
}

/**
 * 年の列か (桁を区切らずに出すかを決める). 名前だけでも値だけでも決めず, 名前が年を表し, 値が全て 1000〜2999
 * の整数のときだけ年とみなす. 欠けた値と 0 (年が分からない印に使われる) は見ない
 *
 * @param name - 列の名前
 * @param values - 画面に出す列の値
 * @param mean - 値が平均か (小数になるので, 整数かを見ない)
 */
export function isYearColumn(name: string, values: unknown[], mean = false): boolean {
  if (!namesYear(name)) return false
  const given = values.filter(
    (value) => value !== null && value !== undefined && value !== '' && value !== 0,
  )
  return (
    given.length > 0 &&
    given.every(
      (value) =>
        typeof value === 'number' &&
        value >= 1000 &&
        value < 3000 &&
        (mean || Number.isInteger(value)),
    )
  )
}

/** 表の値の見せ方. 年の列の数は桁を区切らず, 平均は小数 1 桁まで (2012, 2011.4). 他は formatValue */
export function formatCell(value: unknown, year: boolean): string {
  if (!year || typeof value !== 'number') return formatValue(value)
  return value.toLocaleString(undefined, { useGrouping: false, maximumFractionDigits: 1 })
}
