import { afterEach, expect, test } from 'vitest'

import type { FormulaInfo } from '../api/types'
import names from '../test/names.json'
import {
  arrayHeadings,
  arrayRowColumns,
  arraySourceHint,
  errorHeading,
  formulaTruthText,
  gapText,
  placeText,
  worstColumn,
} from './arrays'
import { setNames } from './labels'

afterEach(() => {
  setNames(names)
})

const COLUMNS = [
  'path',
  'target',
  'min',
  'target_min',
  'status',
  'learned',
  'rmse',
  'rmse:y0',
  'mae:y0',
  'relative_l2:y0',
]

test('誤差の列の見出しは, チャンネルごとの列も名前で出す', () => {
  expect(errorHeading('rmse')).toBe('RMSE')
  expect(errorHeading('rmse:y0')).toBe('y0 の RMSE')
  // 表にチャンネルごとの名前が無い指標は, 指標の名前から作る
  expect(errorHeading('mae:y0')).toBe('y0 の MAE')
  expect(errorHeading('relative_l2:温度')).toBe('温度 の 相対 L2 誤差')
  // 名前に $ や : があっても, そのまま出す
  expect(errorHeading("rmse:$&$'")).toBe("$&$' の RMSE")
  expect(errorHeading('rmse:u:v')).toBe('u:v の RMSE')
})

test('式の値の正解の欄は, 学習で正解と比べた値だけ, 比べる相手を書く', () => {
  const formula = { formula: 'f(x)', sentences: [] } as unknown as FormulaInfo
  const compared = { data: 'y', compared: 'F' }
  expect(formulaTruthText(formula)).toMatch(/^比べません/)
  expect(formulaTruthText({ ...formula, truth: compared })).toMatch(
    /^渡したデータに正解の配列があれば比べます/,
  )
  expect(formulaTruthText({ ...formula, truth: { ...compared, column: 're' } })).toMatch(
    /^渡したデータに「re」があれば比べます/,
  )
})

test('件の一覧の見出しに, 列のキーを残さない', () => {
  const headings = arrayHeadings(COLUMNS)
  for (const column of COLUMNS.filter((name) => !['status', 'learned'].includes(name))) {
    expect(headings[column], column).toBeDefined()
    expect(headings[column], column).not.toMatch(/_|:/)
  }
  expect(headings.min).toBe('入力の最小')
  expect(headings.target_min).toBe('正解の最小')
})

test('複素数の側の最小と最大は, 大きさの値であることを見出しに書く', () => {
  const columns = [...COLUMNS, 'mean', 'target_mean']
  const wave = arrayHeadings(columns, { input: 'complex64', target: null })
  expect([wave.min, wave.mean, wave.target_min]).toEqual([
    '入力の大きさの最小',
    '入力の大きさの平均',
    '正解の最小',
  ])
  const field = arrayHeadings(columns, { input: null, target: 'complex64' })
  expect([field.min, field.target, field.target_mean]).toEqual([
    '入力の最小',
    '正解',
    '正解の大きさの平均',
  ])
})

test('差が最も大きい所は, 複素数なら大きさと位相で書く', () => {
  const gap = { place: [0], target: 1.5, prediction: 1.5, diff: 2.25 }
  expect(gapText({ ...gap, diff: 0 })).toBe('正解 1.5、予測 1.5、差 0')
  expect(gapText({ ...gap, target_phase: 0, prediction_phase: -1.7 })).toBe(
    '正解 大きさ 1.5・位相 0、予測 大きさ 1.5・位相 -1.7、差の大きさ 2.25',
  )
})

test('件の一覧は誤差を値の範囲より先に並べる', () => {
  expect(arrayRowColumns(COLUMNS)).toEqual([
    'path',
    'target',
    'rmse',
    'rmse:y0',
    'mae:y0',
    'relative_l2:y0',
    'min',
    'target_min',
    'status',
    'learned',
  ])
  // 並べ替えに使った列は, 誤差の先頭に出す
  expect(arrayRowColumns(COLUMNS, 'mae:y0').slice(0, 5)).toEqual([
    'path',
    'target',
    'mae:y0',
    'rmse',
    'rmse:y0',
  ])
})

test('件の一覧は、何歩分かの操作を、回と行のすぐ後に並べる', () => {
  const columns = ['episode', 'frame', 'camera', 'learned', '1 歩先の 肩', '2 歩先の 肩']
  expect(arrayRowColumns(columns, '', ['1 歩先の 肩', '2 歩先の 肩', '3 歩先の 肩'])).toEqual([
    'episode',
    'frame',
    '1 歩先の 肩',
    '2 歩先の 肩',
    'camera',
    'learned',
  ])
  expect(arrayRowColumns(columns)).toEqual([
    'episode',
    'frame',
    'camera',
    '1 歩先の 肩',
    '2 歩先の 肩',
    'learned',
  ])
})

test('チャンネルごとの誤差の列が無ければ, 全体の列を使う', () => {
  expect(worstColumn(COLUMNS, 'y0')).toBe('rmse:y0')
  expect(worstColumn(COLUMNS, 'y1')).toBe('rmse')
  expect(worstColumn(['rmse'], undefined)).toBe('rmse')
})

test('配列の中の位置は, 図の読み取りの文と同じ軸の名前で書く', () => {
  expect(placeText([1, 256], [61])).toBe('位置 61')
  expect(placeText([2, 16, 20], [3, 12])).toBe('縦 3、横 12')
  expect(placeText([1, 4, 6, 16, 20], [2, 5, 3, 12])).toBe(
    '軸 1 の位置 2、軸 2 の位置 5、縦 3、横 12',
  )
})

const NOT_COMPARED = '正解は無くてよい (渡しても、この推論パッケージでは予測と比べない)。'

test.each([
  ['array', '学習のときと同じ形の配列を、1 件ずつ並べる。正解の配列は無くてよい'],
  ['table', `学習のときと同じ列の表を渡す。1 行が 1 件になる。${NOT_COMPARED}読めない行は`],
  ['timeseries', `学習のときと同じ列の表を渡す。1 行が 1 件になる。${NOT_COMPARED}読めない行は`],
  ['image', `学習のときと同じ種類のデータを、1 件ずつ並べる。${NOT_COMPARED}読めない件は`],
  ['audio', `学習のときと同じ種類のデータを、1 件ずつ並べる。${NOT_COMPARED}読めない件は`],
])('推論するデータの欄に, 入力の種類 (%s) に合わせて渡す物を書く', (kind, words) => {
  expect(arraySourceHint(kind, true)).toContain(words)
})

test('入力も数値の配列で, 式を使わないときは, 正解の配列と比べられることを書く', () => {
  expect(arraySourceHint('array', false)).toContain('正解の配列は有っても無くてもかまわない')
})
