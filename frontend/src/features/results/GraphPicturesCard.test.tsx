import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'

import type { GraphPictures, PicturedGraph, Result } from '../../api/types'
import { GraphPicturesCard } from './GraphPicturesCard'

// グラフの答えを, 頂点と辺の図で見られること

/** 3 つの交差点の町. 駅前から市場, 市場から港の 2 本の道がある */
const town = (name: string, values: PicturedGraph['values'], reason = ''): PicturedGraph => ({
  name,
  reason,
  nodes: 3,
  edges: 2,
  picture: {
    names: ['駅前', '市場', '港'],
    x: [0, 0.5, 1],
    y: [0, 0.4, 0],
    from: [0, 1],
    to: [1, 2],
  },
  values,
})

/** 道ごとに選んだかを求めた結果 (1 枚目は推論しなかった) */
const roads: GraphPictures = {
  table: 'edges',
  count: 3,
  most_nodes: 300,
  most_edges: 3000,
  columns: ['選んだ道'],
  graphs: [
    town('町0', { 選んだ道: [null, null] }, '辺の列「長さ」に、空の値があります。'),
    town('町1', { 選んだ道: [1, 0] }),
    town('町2', { 選んだ道: [1, 1] }),
  ],
}

let given = roads

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { resultGraphs: () => Promise.resolve(given) },
  }),
)

/** 図の欄を描いて返す */
async function show(data: GraphPictures) {
  given = data
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <GraphPicturesCard result={{ id: 'r1' } as Result} />
    </QueryClientProvider>,
  )
  return within(await screen.findByRole('region', { name: '求めた値の図' }))
}

/** 凡例の文 */
const legend = (card: Awaited<ReturnType<typeof show>>) =>
  within(card.getByRole('list', { name: '図の読み方' }))
    .getAllByRole('listitem')
    .map((item) => item.textContent)

test('選んだ辺を太く、選んでいない辺を細く描き、本数を凡例に出す', async () => {
  const card = await show(roads)
  // 推論したグラフを先に見せる
  const select = card.getByRole('combobox', { name: 'グラフ' })
  expect(
    within(select)
      .getAllByRole('option')
      .map((option) => option.textContent),
  ).toEqual(['町0 (推論しなかった)', '町1', '町2'])
  const picture = card.getByRole('img', { name: '町1 の図。頂点 3 個、辺 2 本' })
  const widths = Array.from(picture.querySelectorAll('line'), (line) =>
    Number(line.style.strokeWidth),
  )
  expect(widths[1]).toBeGreaterThan(2 * (widths[0] ?? 0))
  expect(legend(card)).toEqual(['選んだ道が 1 の辺 1 本', '0 の辺 1 本'])

  fireEvent.change(select, { target: { value: '2' } })
  expect(legend(card)).toEqual(['選んだ道が 1 の辺 2 本', '0 の辺 0 本'])
})

test('推論しなかったグラフは、理由を添えて図を灰色で出す', async () => {
  const card = await show(roads)
  fireEvent.change(card.getByRole('combobox', { name: 'グラフ' }), { target: { value: '0' } })
  expect(card.getByText('推論しなかった。辺の列「長さ」に、空の値があります。')).toBeInTheDocument()
  const picture = card.getByRole('img', { name: '町0 の図。頂点 3 個、辺 2 本' })
  const colors = Array.from(picture.querySelectorAll('line'), (line) => line.style.stroke)
  expect(colors).toEqual(['var(--text-3)', 'var(--text-3)'])
  expect(card.queryByRole('list', { name: '図の読み方' })).toBeNull()
})

test('矢印キーで辺を順に選ぶと、両端の名前と値が出る', async () => {
  const card = await show(roads)
  const picture = card.getByRole('img')
  fireEvent.keyDown(picture, { key: 'ArrowRight' })
  expect(card.getByRole('status')).toHaveTextContent('駅前 から 市場選んだ道: 1')
  fireEvent.keyDown(picture, { key: 'ArrowRight' })
  fireEvent.keyDown(picture, { key: 'ArrowRight' })
  expect(card.getByRole('status')).toHaveTextContent('市場 から 港選んだ道: 0')
  fireEvent.blur(picture)
  expect(card.queryByRole('status')).toBeNull()
})

test('ポインターを合わせた頂点の名前と値が出て、離すと消える', async () => {
  const card = await show({
    ...roads,
    table: 'nodes',
    columns: ['道のり'],
    graphs: [town('町1', { 道のり: [0, 1.25, null] })],
  })
  // グラフが 1 枚だけなら, 選ぶ欄は出さない
  expect(card.queryByRole('combobox')).toBeNull()
  const picture = card.getByRole('img')
  picture.getBoundingClientRect = () => ({ left: 0, top: 0, width: 500, height: 200 }) as DOMRect
  fireEvent.pointerMove(picture, { clientX: 250, clientY: 196, pointerType: 'mouse' })
  expect(card.getByRole('status')).toHaveTextContent('市場道のり: 1.25')
  // 値が頂点のものなら, 辺には名前だけを出す
  fireEvent.pointerMove(picture, { clientX: 125, clientY: 100, pointerType: 'mouse' })
  expect(card.getByRole('status')).toHaveTextContent(/^駅前 から 市場$/)
  fireEvent.pointerLeave(picture, { pointerType: 'mouse' })
  expect(card.queryByRole('status')).toBeNull()
  expect(legend(card)).toEqual(['道のり0から1.25', '値の無い頂点 1 個'])
})

test('何種類かの整数は、丸の中に値を書き、凡例に全ての値を並べる', async () => {
  const card = await show({
    ...roads,
    table: 'nodes',
    columns: ['組'],
    graphs: [town('町1', { 組: [2, 0, 2] }), town('町2', { 組: [1, 1, 1] })],
  })
  const texts = Array.from(
    card.getByRole('img').querySelectorAll('text'),
    (text) => text.textContent,
  )
  expect(texts).toEqual(['2', '駅前', '0', '市場', '2', '港'])
  // 見ているグラフに無い値も, ほかのグラフと同じ色で並べる
  expect(legend(card)).toEqual(['組が 0 の頂点 1 個', '1 の頂点 0 個', '2 の頂点 2 個'])
})

test('グラフ 1 枚に 1 つの値は、名前の横に出し、図は塗り分けない', async () => {
  const card = await show({
    ...roads,
    table: 'graphs',
    columns: ['一番遠い所', '道の数'],
    graphs: [
      town('町1', { 一番遠い所: [2.5], 道の数: [2] }),
      town('町2', { 一番遠い所: [0.75], 道の数: [2] }),
    ],
  })
  const select = card.getByRole('combobox', { name: 'グラフ' })
  expect(
    within(select)
      .getAllByRole('option')
      .map((option) => option.textContent),
  ).toEqual(['町1: 2.5', '町2: 0.75'])
  expect(card.getByText('2.5')).toBeInTheDocument()
  expect(card.queryByRole('list', { name: '図の読み方' })).toBeNull()

  fireEvent.change(card.getByRole('combobox', { name: '値' }), { target: { value: '道の数' } })
  expect(card.getByText('2')).toBeInTheDocument()
})

test('大きすぎるグラフと、図の無い残りのグラフと、描けない辺を伝える', async () => {
  const lost = town('町1', { 選んだ道: [1, 0] })
  const card = await show({
    ...roads,
    count: 35,
    graphs: [
      { ...town('大きい町', {}), nodes: 412, edges: 1200, picture: null },
      { ...lost, picture: lost.picture && { ...lost.picture, to: [1, null] } },
    ],
  })
  expect(card.getByText('両端のどちらかが頂点の表に無い辺 1 本は、描いていない。')).toBeVisible()
  expect(card.getByText('図があるのは、渡した 35 枚のうち先頭の 2 枚。')).toBeVisible()

  fireEvent.change(card.getByRole('combobox', { name: 'グラフ' }), { target: { value: '0' } })
  expect(
    card.getByText(
      '頂点 412 個と辺 1,200 本があるので、図にしていない。図にするのは、頂点 300 個、辺 3,000 本まで。',
    ),
  ).toBeVisible()
  expect(card.queryByRole('img')).toBeNull()
})
