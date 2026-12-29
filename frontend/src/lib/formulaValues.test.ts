import type { Result } from '../api/types'
import { nameColumns, rowNote, valueCells, valueColumns, valueHeadings } from './formulaValues'

/** 書いた式で求めた値の結果 */
function result(more: object = {}): Result {
  return {
    formula: { name: '向き' },
    table_columns: [{ name: '向き', type: 'number' }],
    input_columns: [],
    ...more,
  } as unknown as Result
}

test('値の列だけを選び、名前の似た別の列を混ぜない', () => {
  const columns = ['index', 'path', 'status', '向き', 'outside']
  expect(valueColumns(result(), columns)).toEqual(['向き'])
  expect(valueColumns(result({ formula: null }), columns)).toEqual([])
  // 画像や文から求めた数の並びは, 列の一覧が無いので名前と番号で見分ける
  const vector = result({ table_columns: null, input_columns: ['向き 3'] })
  expect(
    valueColumns(vector, [
      '向き 1',
      '向き 2 実部',
      '向き 2 虚部',
      '向き 3',
      '向き メモ',
      '向き先 1',
    ]),
  ).toEqual(['向き 1', '向き 2 実部', '向き 2 虚部'])
})

test('件は、座標の式なら渡した座標、ほかはファイルの名前か配列の番号か記録の回と行で見分ける', () => {
  expect(nameColumns(result(), ['index', 'path', '向き'])).toEqual(['path'])
  expect(nameColumns(result(), ['index', '向き'])).toEqual([])
  expect(nameColumns(result(), ['episode', 'frame', 'camera_top'])).toEqual(['episode', 'frame'])
  expect(nameColumns(result(), ['episode', 'path', 'frame'])).toEqual(['path'])
  expect(nameColumns(result(), ['episode', '向き'])).toEqual([])
  const points = result({
    formula: { name: '温度', points: [{ columns: ['x'] }, { columns: [] }, { columns: ['t'] }] },
  })
  expect(nameColumns(points, ['index', 'x', 't', '温度'])).toEqual(['x', 't'])
})

test('1 件の値が多いときは、1 つの欄に先頭の値だけを出す', () => {
  const few = ['角度 1', '角度 2']
  const row = Object.fromEntries(Array.from({ length: 64 }, (_, at) => [`角度 ${at + 1}`, at / 2]))
  expect(valueHeadings('角度', few)).toEqual(few)
  expect(valueCells(row, few)).toEqual(['0', '0.5'])
  const many = Object.keys(row)
  expect(valueHeadings('角度', many)).toEqual(['角度 (1 件に 64 個)'])
  expect(valueCells(row, many)).toEqual(['0、0.5、1、1.5、…'])
})

test('範囲の外の件と、推論しなかった件を、行の断りで言う', () => {
  expect(rowNote({ status: 'ok', outside: '' })).toBe('')
  expect(rowNote({ status: 'ok', outside: null })).toBe('')
  expect(rowNote({ status: 'ok', outside: '電波' })).toBe('学習で見た範囲の外: 電波')
  expect(rowNote({ status: 'skipped', reason: '空の値があります。', outside: '' })).toBe(
    '推論しなかった。空の値があります。',
  )
})
