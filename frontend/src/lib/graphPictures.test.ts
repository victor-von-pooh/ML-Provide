import type { GraphPicture, PicturedGraph } from '../api/types'
import {
  drawPicture,
  LEVELS,
  levelOf,
  markNote,
  nearestMark,
  valueLook,
  type Drawing,
  type Look,
} from './graphPictures'

/** 正方形の町. A から B, B から C, C から A の順に辺がある */
const square: GraphPicture = {
  names: ['A', 'B', 'C', 'D'],
  x: [0, 1, 1, 0],
  y: [0, 0, 1, 1],
  from: [0, 1, 2],
  to: [1, 2, 0],
}

/** 値だけを持つグラフ */
const graph = (values: (number | null)[]): PicturedGraph => ({
  name: '町',
  reason: '',
  nodes: values.length,
  edges: 0,
  picture: null,
  values: { 値: values },
})

/** 図の中の辺 (描かない辺は無い前提) */
function edgesOf(drawing: Drawing) {
  return drawing.edges.map((edge) => {
    if (!edge) throw new Error('描かない辺がある')
    return edge
  })
}

test.each([
  // 選んだかどうかの値. 全てのグラフを合わせて決める
  [[[0, 1, null], [0]], { kind: 'chosen' }],
  [[[1], [1]], { kind: 'chosen' }],
  // 何種類かの整数と, 種類の多い整数
  [
    [
      [2, 0],
      [1, 2],
    ],
    { kind: 'steps', steps: [0, 1, 2] },
  ],
  [[[0, 1, 2, 3, 4, 5, 6, 7]], { kind: 'amount', low: 0, high: 7 }],
  [[[0.5, -2], [3]], { kind: 'amount', low: -2, high: 3 }],
  // 計算の端数で 0 にならなかった値は, 範囲の端を 0 にする
  [[[1e-25, 0.5, 1]], { kind: 'amount', low: 0, high: 1 }],
  [[[null], []], null],
])('値の見せ方を、値の種類で決める: %j', (values, look) => {
  expect(valueLook(values.map(graph), '値')).toEqual(look)
})

test('値の大きい方ほど濃い段にする', () => {
  const last = LEVELS - 1
  const amount: Look = { kind: 'amount', low: -2, high: 5 }
  expect([-2, -1.01, 1.5, 4.99, 5].map((value) => levelOf(amount, value))).toEqual([
    0,
    0,
    3,
    last,
    last,
  ])
  const steps: Look = { kind: 'steps', steps: [3, 5, 9] }
  expect([3, 5, 9].map((value) => levelOf(steps, value))).toEqual([0, last / 2, last])
  // 値が 1 種類だけでも, 薄すぎる色にしない
  expect(levelOf({ kind: 'amount', low: 0.5, high: 0.5 }, 0.5)).toBe(last)
  expect(levelOf({ kind: 'steps', steps: [4] }, 4)).toBe(last / 2)
})

test('網の形をゆがめずに、枠の真ん中に置く', () => {
  // 横と縦が同じ長さの網は, 縦に合わせて横を空ける
  const { ratio, nodes } = drawPicture(square)
  expect(ratio).toBe(0.8)
  expect(nodes.map(({ name, left, top }) => [name, left, top])).toEqual([
    ['A', 10, 0],
    ['B', 90, 0],
    ['C', 90, 100],
    ['D', 10, 100],
  ])

  // 1 列に並んだ網は, 潰れないだけの高さを取り, 真ん中の高さに並べる
  const row = drawPicture({ ...square, x: [0, 0.5, 1, 0.25], y: [0, 0, 0, 0] })
  expect(row.ratio).toBe(0.25)
  expect(row.nodes.map(({ left, top }) => [left, top])).toEqual([
    [0, 50],
    [50, 50],
    [100, 50],
    [25, 50],
  ])

  // 頂点が 1 つだけでも真ん中に出す
  const alone = drawPicture({ names: [null], x: [0], y: [0], from: [], to: [] })
  expect(alone.nodes).toMatchObject([{ name: '名前の無い頂点', left: 50, top: 50 }])
})

test('同じ 2 つの頂点を結ぶ辺は、向きによらず離して描く', () => {
  // A と B の間に, 行き, 帰り, 行きの 3 本. B と C の間は 1 本
  const drawing = drawPicture({ ...square, from: [0, 1, 0, 1], to: [1, 0, 1, 2] })
  const shifts = edgesOf(drawing).map(({ shift }) => [shift.x + 0, shift.y + 0])
  expect(shifts).toEqual([
    [0, -7],
    [0, 0],
    [0, 7],
    [0, 0],
  ])
})

test('頂点の表に無い頂点を指す辺は描かず、ほかの辺の順は変えない', () => {
  const drawing = drawPicture({ ...square, from: [null, 1, 2], to: [1, null, 0] })
  expect(drawing.edges.map((edge) => edge && [edge.start.name, edge.end.name])).toEqual([
    null,
    null,
    ['C', 'A'],
  ])
  expect(markNote(drawing, { part: 'edges', index: 0 })).toBeNull()
})

test('近くの頂点を先に選び、無ければ近くの辺を選ぶ', () => {
  const drawing = drawPicture(square)
  const size = { width: 500, height: 400 }
  // A は (50, 0), B は (450, 0), C は (450, 400)
  const at = (x: number, y: number) => nearestMark(drawing, size, { x, y })
  expect(at(55, 6)).toEqual({ part: 'nodes', index: 0 })
  expect(at(250, 5)).toEqual({ part: 'edges', index: 0 })
  expect(at(446, 200)).toEqual({ part: 'edges', index: 1 })
  expect(at(100, 300)).toBeNull()
  // 辺を延ばした先は, 辺の近くとみなさない
  expect(at(490, 0)).toBeNull()

  // 離して描いた行きと帰りの辺は, 線のある側で見分ける
  const both = drawPicture({ ...square, from: [0, 1], to: [1, 0] })
  expect(nearestMark(both, size, { x: 250, y: -4 })).toEqual({ part: 'edges', index: 0 })
  expect(nearestMark(both, size, { x: 250, y: 4 })).toEqual({ part: 'edges', index: 1 })
})

test('頂点の名前か、辺の両端の名前を、その場所に出す', () => {
  const drawing = drawPicture(square)
  expect(markNote(drawing, { part: 'nodes', index: 3 })).toMatchObject({
    name: 'D',
    left: 10,
    top: 100,
  })
  expect(markNote(drawing, { part: 'edges', index: 1 })).toEqual({
    name: 'B から C',
    left: 90,
    top: 50,
  })
})

test('頂点の名前は、つながる線の無い側に書く', () => {
  const sides = (picture: GraphPicture) =>
    drawPicture(picture).nodes.map(({ side }) => Math.round((side * 180) / Math.PI))
  // 左の列は右と下 (か上) に線があり, 図の左へははみ出させない
  expect(sides({ ...square, from: [0, 1, 2, 3], to: [1, 2, 3, 0] })).toEqual([270, 270, 90, 90])
  // 十字の真ん中は, 上下左右に線があるので, 斜めに書く
  const cross = {
    names: ['中', '上', '下', '左', '右'],
    x: [0.5, 0.5, 0.5, 0, 1],
    y: [0.5, 0, 1, 0.5, 0.5],
    from: [0, 0, 0, 0],
    to: [1, 2, 3, 4],
  }
  expect(sides(cross)).toEqual([45, 270, 90, 90, 90])
  // 自分に戻る辺の輪は, 頂点の上にある
  expect(sides({ ...cross, from: [0, 0, 1], to: [2, 0, 1] })[0]).toBe(0)
  // 線の無い頂点の名前は, 下に書く
  expect(sides({ ...cross, from: [], to: [] })).toEqual([90, 90, 90, 90, 90])
})
