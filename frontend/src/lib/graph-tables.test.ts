import type { Description, FormulaTable } from '../api/types'
import { graphColumns, graphHint, graphLabel, graphTables } from './graph-tables'

/** 渡す表の 1 つ */
function table(name: string, label: string, more: Partial<FormulaTable> = {}): FormulaTable {
  return {
    name,
    label,
    item: '橋',
    key: null,
    links: [],
    values: [],
    needed: true,
    answer: false,
    ...more,
  }
}

const nodes = table('nodes', '頂点', { key: '節点', values: ['荷重', '高さ'], answer: true })
const edges = table('edges', '辺', { links: ['始点', '終点'], values: ['太さ'] })
const graphs = table('graphs', 'グラフ', { key: '橋', needed: false })

/** 渡す表を持つ推論パッケージの説明 */
function description(tables?: FormulaTable[]): Description {
  return { formula: tables ? { tables } : null } as unknown as Description
}

test('渡さなくても計算できる表は、渡す表に入れない', () => {
  expect(graphTables(description([nodes, edges, graphs]))).toEqual([nodes, edges])
  expect(graphTables(description())).toEqual([])
})

test('頂点の表と辺の表をフォルダに入れて渡すことと、何枚でも一度に渡せることを言う', () => {
  expect(graphLabel([nodes, edges])).toBe('推論するデータ (頂点の表と辺の表を入れたフォルダ)')
  expect(graphHint([nodes, edges])).toBe(
    '新しいグラフの頂点の表と辺の表 (CSV、Excel など) を 1 つのフォルダに入れ、フォルダの場所を渡す。表は列の名前で見分けるので、ファイルの名前は何でもよい。関係の無い表は入れない。列 橋 の値ごとに 1 枚のグラフとして計算し、何枚でも一度に渡せる。表には下の列を書く。ほかの列は、あってもかまわない。',
  )
})

test('辺の表だけで計算できる式では、ファイルを渡すと言う', () => {
  const alone = [{ ...edges, item: null }]
  expect(graphLabel(alone)).toBe('推論するデータ (辺の表のファイル)')
  expect(graphHint(alone)).toBe(
    '新しいグラフの辺の表 (CSV、Excel など) を渡す。表には下の列を書く。ほかの列は、あってもかまわない。',
  )
  expect(graphColumns(alone[0]!, alone)).toEqual([
    { names: '始点、終点', what: '両端の頂点の名前か番号' },
    { names: '太さ', what: '式に使う値 (学習のときと同じ意味と単位)' },
  ])
})

test('表ごとに、どの列に何を書くかを言う', () => {
  const whole = { ...graphs, needed: true, values: ['長さ'] }
  const tables = [nodes, edges, whole]
  expect(tables.map((each) => graphColumns(each, tables))).toEqual([
    [
      { names: '橋', what: 'どのグラフの頂点か' },
      { names: '節点', what: '頂点の名前か番号' },
      { names: '荷重、高さ', what: '式に使う値 (学習のときと同じ意味と単位)' },
    ],
    [
      { names: '橋', what: 'どのグラフの辺か' },
      { names: '始点、終点', what: '両端の頂点 (頂点の表の 節点 の値)' },
      { names: '太さ', what: '式に使う値 (学習のときと同じ意味と単位)' },
    ],
    [
      { names: '橋', what: 'グラフの名前か番号' },
      { names: '長さ', what: '式に使う値 (学習のときと同じ意味と単位)' },
    ],
  ])
})

test('グラフの式でなければ、文を出さない', () => {
  expect([graphLabel([]), graphHint([])]).toEqual([null, null])
})
