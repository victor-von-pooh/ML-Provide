/**
 * 数値の配列の表示 (array-view.tsx) で使う型と関数.
 *
 * ML-Studio の parts/array-view-utils.ts が正で, 使うアプリ (データの分析と推論の段階) は
 * frontend/src/components/array-view-utils.ts にそのままコピーする. 部品でない関数を
 * array-view.tsx と分けるのは, 部品のファイルが部品だけを書き出すようにするため (oxlint の
 * react/only-export-components の警告を出さないため)
 */

/**
 * 色の使い方. values は値の大きさを 1 色の濃淡で, diff は 0 を中心にした 2 色で, phase は
 * -π と π が同じ色になる一周する並びで見せる
 */
export type ArrayTone = 'values' | 'diff' | 'phase'

/** 配列の 1 つの値 (有限でない値は null) */
export type ArrayCell = number | null

/**
 * バックエンドが返す, 配列の 1 つの切り口. 2 つの段階のバックエンドは同じ形で返す
 *
 * - shape: 元の配列の形 (チャンネル, 空間の軸...). 間引く前の形
 * - channels: チャンネルの名前
 * - view: 空間が 1 次元なら line, 2 次元以上なら grid
 * - slice: 空間が 3 次元以上のとき, 見せる 2 軸より前の軸の位置 (元の配列の番号). 3 次元未満は null
 * - values: line は値の並び, grid は行の並び. 長い辺は ARRAY_SIDE_LIMIT までに間引いた値
 * - min, max: 見せているチャンネルの全体 (全ての切り口, 間引く前) の最小と最大. 切り口を動かしても
 *   色の範囲が変わらないようにするため. 有限の値が無ければ null
 * - reduced: 間引いたか
 * - part: 複素数の配列だけにあり, 見せているのが大きさ (magnitude) か位相 (phase) か. channels は
 *   元のチャンネルごとに大きさ, 位相の順で, shape は元の配列の形のまま. 位相は値がラジアンで,
 *   min と max は常に -π と π
 */
export interface ArrayViewData {
  form: 'array'
  shape: number[]
  channels: string[]
  view: 'line' | 'grid'
  slice: number[] | null
  values: ArrayCell[] | ArrayCell[][]
  min: number | null
  max: number | null
  reduced: boolean
  part?: 'magnitude' | 'phase'
}

/** 画面へ送る値の, 1 辺の長さの上限 (これを超える辺は間引く) */
export const ARRAY_SIDE_LIMIT = 256

/** 値の範囲 */
export interface ValueRange {
  min: number
  max: number
}

/** 軸の目盛りの 1 つ. at は 0 から 1 の位置, label は元の配列の番号 */
export interface AxisTick {
  index: number
  at: number
  label: string
}

/** 画面に出す名前の, 空間の軸を除く部分 */
const CHANNEL_NAME = 'チャンネル'

/** 全ての値が有限の数か */
function isNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

/** 切り口の値を行の並びにする (line は 1 行) */
export function gridRows(data: ArrayViewData): ArrayCell[][] {
  if (data.view === 'line') return [data.values as ArrayCell[]]
  return data.values as ArrayCell[][]
}

/** 切り口の値の範囲 (バックエンドの min と max. 無ければ見せている値から求める. 有限の値が無ければ null) */
export function dataRange(data: ArrayViewData): ValueRange | null {
  if (isNumber(data.min) && isNumber(data.max) && data.min <= data.max) {
    return { min: data.min, max: data.max }
  }
  let min = Infinity
  let max = -Infinity
  for (const row of gridRows(data)) {
    for (const value of row) {
      if (!isNumber(value)) continue
      if (value < min) min = value
      if (value > max) max = value
    }
  }
  return min <= max ? { min, max } : null
}

/** 範囲を合わせる (範囲の無い切り口は無視する. 全て無ければ null) */
export function unionRange(ranges: (ValueRange | null)[]): ValueRange | null {
  let found: ValueRange | null = null
  for (const range of ranges) {
    if (range === null) continue
    found = found
      ? { min: Math.min(found.min, range.min), max: Math.max(found.max, range.max) }
      : { ...range }
  }
  return found
}

/** 0 を中心にした範囲 (差の色用. 全て 0 のときは 1) */
export function symmetricRange(range: ValueRange | null): ValueRange {
  const side = range ? Math.max(Math.abs(range.min), Math.abs(range.max)) : 0
  const half = side > 0 ? side : 1
  return { min: -half, max: half }
}

/**
 * 切り口ごとの色の範囲を決める. 同じ group の切り口は範囲を合わせ (正解と予測が同じ色の範囲で
 * 並ぶように), group の無い切り口は自分の範囲で塗る. diff の切り口は 0 を中心にする
 */
export function sharedRanges(
  panels: { data: ArrayViewData; tone?: ArrayTone; group?: string }[],
): ValueRange[] {
  const groups = new Map<string, ValueRange | null>()
  for (const panel of panels) {
    if (panel.group === undefined || panel.tone === 'diff') continue
    groups.set(panel.group, unionRange([groups.get(panel.group) ?? null, dataRange(panel.data)]))
  }
  return panels.map((panel) => {
    const own =
      panel.group !== undefined ? (groups.get(panel.group) ?? null) : dataRange(panel.data)
    const range = panel.tone === 'diff' ? dataRange(panel.data) : own
    if (panel.tone === 'diff') return symmetricRange(range)
    return range ?? { min: 0, max: 1 }
  })
}

/** 切り口の色の使い方 (位相は, 呼ぶ側の指定に関わらず一周する並び) */
export function viewTone(data: ArrayViewData, tone: ArrayTone = 'values'): ArrayTone {
  return data.part === 'phase' ? 'phase' : tone
}

/** 色の並び (値の小さい方から) */
const RAMPS: Record<ArrayTone, Record<'light' | 'dark', string[]>> = {
  // 1 色 (青) の濃淡. ライトは大きいほど濃く, ダークは地に溶けるよう大きいほど明るくする
  values: {
    light: ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'],
    dark: ['#0e3d7e', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd'],
  },
  // 負は青, 正は赤, 0 は灰. 0 から遠いほどライトは濃く, ダークは明るくする
  diff: {
    light: [
      '#0e3d7e',
      '#1b64be',
      '#519ced',
      '#b6d5f8',
      '#efefef',
      '#f8c9c9',
      '#f28b8c',
      '#d63a3c',
      '#8f1c20',
    ],
    dark: [
      '#cce3fd',
      '#6aabf1',
      '#2a73cc',
      '#1a3f73',
      '#383838',
      '#7a2326',
      '#c23b3d',
      '#f2797a',
      '#fbc9c9',
    ],
  },
  // -π から 0 は青, 0 から π は赤で, 両端は同じ無彩色. 色の差が一周のどこでも同じくらいになるように
  // 並べる (0 から遠いほどライトは濃く, ダークは明るくするのは diff と同じ)
  phase: {
    light: [
      '#262626',
      '#1f4471',
      '#1b61b2',
      '#3283e3',
      '#63a8fe',
      '#a3cdff',
      '#eeeeee',
      '#feb3ad',
      '#f37e77',
      '#d4524e',
      '#a53735',
      '#6b2d2a',
      '#262626',
    ],
    dark: [
      '#eeeeee',
      '#aad0ff',
      '#70affd',
      '#468de5',
      '#326eb8',
      '#31527c',
      '#353535',
      '#773e3a',
      '#ad4945',
      '#d8625c',
      '#f48981',
      '#fdb9b2',
      '#eeeeee',
    ],
  },
}

/** 色の並び (値の小さい方から) を返す */
export function rampColors(tone: ArrayTone, dark: boolean): string[] {
  return RAMPS[tone][dark ? 'dark' : 'light']
}

/** #rrggbb を [r, g, b] にする */
function hexToRgb(hex: string): [number, number, number] {
  return [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)) as [number, number, number]
}

/** 色の並びを 0 から 1 の位置で引き, 隣り合う色の間を混ぜた [r, g, b] を返す */
export function colorAt(colors: string[], position: number): [number, number, number] {
  const clamped = Math.min(1, Math.max(0, position))
  const scaled = clamped * (colors.length - 1)
  const low = Math.floor(scaled)
  const high = Math.min(colors.length - 1, low + 1)
  const mix = scaled - low
  const from = hexToRgb(colors[low]!)
  const to = hexToRgb(colors[high]!)
  return [0, 1, 2].map((at) => Math.round(from[at]! + (to[at]! - from[at]!) * mix)) as [
    number,
    number,
    number,
  ]
}

/** 値を範囲の中の 0 から 1 の位置にする (範囲の幅が 0 なら真ん中) */
export function positionIn(value: number, range: ValueRange): number {
  if (!(range.max > range.min)) return 0.5
  return (value - range.min) / (range.max - range.min)
}

/** 行の並びを RGBA の並び (行ごとに左から) にする. 値の無い位置は透明 */
export function colorize(
  rows: ArrayCell[][],
  range: ValueRange,
  tone: ArrayTone,
  dark: boolean,
): Uint8ClampedArray {
  const colors = rampColors(tone, dark)
  const width = rows[0]?.length ?? 0
  const pixels = new Uint8ClampedArray(rows.length * width * 4)
  rows.forEach((row, y) => {
    row.forEach((value, x) => {
      if (!isNumber(value)) return
      const [red, green, blue] = colorAt(colors, positionIn(value, range))
      const at = (y * width + x) * 4
      pixels[at] = red
      pixels[at + 1] = green
      pixels[at + 2] = blue
      pixels[at + 3] = 255
    })
  })
  return pixels
}

/** 色の目盛りの背景 (下が小さい値, 上が大きい値) */
export function gradientCss(tone: ArrayTone, dark: boolean): string {
  return `linear-gradient(to top, ${rampColors(tone, dark).join(', ')})`
}

/**
 * 間引いた配列の, 間引きの幅を求める (表示の長さ 1 つが元の何個ぶんか). バックエンドは長い辺が
 * ARRAY_SIDE_LIMIT に収まる幅で, 全ての軸を同じ幅で間引く. 長い辺では表示の長さから幅が正確に
 * 決まるので, 軸ごとに求めた幅の最大を使う. 間引いていなければ 1
 *
 * @param shown - 見せている軸の長さ (間引いた後)
 * @param original - 同じ軸の元の長さ
 */
export function thinStride(shown: number[], original: number[]): number {
  let stride = 1
  shown.forEach((size, at) => {
    const full = original[at] ?? size
    if (size > 0) stride = Math.max(stride, Math.ceil(full / size))
  })
  return stride
}

/**
 * 軸の目盛り. count 個の位置に, 元の配列の番号を付ける (表示の位置 × 間引きの幅). 位置が重なる
 * 目盛りは 1 つにする
 *
 * @param shown - 表示の長さ (間引いた後)
 * @param stride - 間引きの幅 (thinStride)
 * @param count - 目盛りの数の目安
 */
export function axisTicks(shown: number, stride: number, count = 5): AxisTick[] {
  if (shown <= 0) return []
  const ticks: AxisTick[] = []
  const seen = new Set<number>()
  for (let step = 0; step < count; step++) {
    const index = count === 1 ? 0 : Math.round(((shown - 1) * step) / (count - 1))
    if (seen.has(index)) continue
    seen.add(index)
    ticks.push({ index, at: (index + 0.5) / shown, label: String(index * stride) })
  }
  return ticks
}

/**
 * 値を画面に出す文字にする. 有効数字 4 桁を目安にし, 大きすぎる値と小さすぎる値は指数で書く.
 * 値の無い位置は「-」
 */
export function formatArrayValue(value: ArrayCell | undefined): string {
  if (!isNumber(value)) return '-'
  if (value === 0) return '0'
  const size = Math.abs(value)
  const rounded = Number(value.toPrecision(4))
  if (size >= 1e5 || size < 1e-3) return rounded.toExponential().replace('e+', 'e')
  return String(rounded)
}

/** 色の範囲の端の文字 (位相は π で書く) */
export function rangeLabels(range: ValueRange, tone: ArrayTone): { min: string; max: string } {
  if (tone === 'phase') return { min: '-π', max: 'π' }
  return { min: formatArrayValue(range.min), max: formatArrayValue(range.max) }
}

/**
 * 隣り合う 2 つの位相が, -π と π の境目をまたぐか (差が半周より大きい). 向きは近いのに値だけが
 * 跳ぶ所なので, 線ではつながない
 */
export function crossesTurn(before: number, after: number): boolean {
  return Math.abs(after - before) > Math.PI
}

/** 形の名前 (チャンネル, 空間の軸...). 空間が 1 次元は長さ, 2 次元は縦と横, 3 次元以上は先頭に「軸」を足す */
export function axisNames(shape: number[]): string[] {
  const space = shape.length - 1
  if (space <= 1) return [CHANNEL_NAME, '長さ'].slice(0, shape.length)
  const names = [CHANNEL_NAME]
  for (let at = 0; at < space - 2; at++) names.push(`軸 ${at + 1}`)
  names.push('縦', '横')
  return names
}

/** 形を「1×32×32 (チャンネル, 縦, 横)」の文にする */
export function shapeText(shape: number[]): string {
  return `${shape.join('×')} (${axisNames(shape).join(', ')})`
}

/** 見せる 2 軸より前の軸の長さ (空間が 3 次元以上のとき. 切り口を選ぶスライダーの数と範囲) */
export function sliceSizes(shape: number[]): number[] {
  return shape.length > 3 ? shape.slice(1, shape.length - 2) : []
}

/** 切り口の指定を, 軸の長さの中に収める (足りない軸は 0) */
export function clampSlice(slice: number[] | null | undefined, sizes: number[]): number[] {
  return sizes.map((size, at) => {
    const value = slice?.[at] ?? 0
    return Math.min(size - 1, Math.max(0, Math.round(value)))
  })
}

/** 切り口をバックエンドへ送る文字にする (「3,0」). 軸が無ければ空 */
export function sliceParam(slice: number[]): string {
  return slice.join(',')
}

/** 画面の位置 (0 から 1) を, n 個の並びの何番目かにする */
export function cellIndex(fraction: number, count: number): number {
  return Math.min(count - 1, Math.max(0, Math.floor(fraction * count)))
}
