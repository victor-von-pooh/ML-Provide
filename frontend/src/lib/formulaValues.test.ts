import type { Result } from '../api/types'
import {
  nameColumns,
  rowNote,
  stepsInTable,
  stepsNote,
  valueCells,
  valueColumns,
  valueHeadings,
} from './formulaValues'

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

test('グラフの答えの行は、グラフと頂点の名前で見分け、辺は両端の頂点で見分ける', () => {
  const nodes = { name: 'nodes', item: '橋', key: '節点', links: [] }
  const edges = { name: 'edges', item: '橋', key: null, links: ['始点', '終点'] }
  const graphs = { name: 'graphs', item: '橋', key: '橋', links: [] }
  const names = (answer: string) =>
    nameColumns(
      result({
        formula: {
          name: 'たわみ',
          tables: [nodes, edges, graphs].map((each) => ({ ...each, answer: each.name === answer })),
        },
      }),
      ['index', '橋', '節点', '始点', '終点', '荷重', 'たわみ'],
    )
  expect(names('nodes')).toEqual(['橋', '節点'])
  expect(names('edges')).toEqual(['橋', '始点', '終点'])
  expect(names('graphs')).toEqual(['橋'])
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

test('何歩分かの操作は、1 つずつの列に分けられる歩までを出し、1 歩が多ければ先頭の操作を出す', () => {
  const made = (steps: number, names: string[]) => {
    const columns = Array.from({ length: steps }, (_, at) =>
      names.map((name) => `${at + 1} 歩先の ${name}`),
    ).flat()
    return result({ step_values: { steps, names, columns } })
  }
  const arm = made(5, ['肩', '肘'])
  const all = ['index', 'status', ...arm.step_values!.columns]
  expect(valueColumns(arm, all)).toEqual([
    '1 歩先の 肩',
    '1 歩先の 肘',
    '2 歩先の 肩',
    '2 歩先の 肘',
    '3 歩先の 肩',
    '3 歩先の 肘',
  ])
  expect(stepsInTable(arm)).toBe(true)

  // 4 つの操作は, 2 歩目の途中で切らない
  const four = made(100, ['x', 'y', 'z', '手'])
  expect(valueColumns(four, four.step_values!.columns)).toEqual([
    '1 歩先の x',
    '1 歩先の y',
    '1 歩先の z',
    '1 歩先の 手',
  ])
  expect(stepsInTable(four)).toBe(false)

  const both = made(
    100,
    Array.from({ length: 14 }, (_, at) => `関節 ${at}`),
  )
  // 1 歩の操作が多ければ, 1 歩先の先頭の操作だけを名前付きで出す
  const columns = valueColumns(both, both.step_values!.columns)
  expect(valueHeadings('次の操作', columns)).toEqual(
    [0, 1, 2, 3, 4, 5].map((at) => `1 歩先の 関節 ${at}`),
  )
  expect(stepsInTable(both)).toBe(false)
  expect(stepsNote(both.step_values!)).toBe(
    '1 件に 100 歩分、1,400 個の操作があるので、操作の列は表に出さず、CSV に入れる。' +
      'CSV の列は、1 歩先の 14 個、2 歩先の 14 個の順で、最後は「100 歩先の 関節 13」。',
  )
  expect(stepsInTable(result())).toBe(false)
})
