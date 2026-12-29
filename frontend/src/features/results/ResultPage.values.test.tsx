import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// 書いた式で求めた値を, 欄を開かなくても結論のすぐ下で読めること

/** 測った電波から向きを求めた結果 (7 件のうち, 1 件は範囲の外で, 1 件は推論しなかった) */
const direction = {
  id: 'r1',
  bundle: { name: '向き', path: '/bundles/made', target: null },
  bundle_id: 'a1',
  source: 'waves.npy',
  created_at: '2026-01-01T00:00:00',
  task: '',
  rules: {},
  summary: { rows: 7, predicted: 6, skipped: 1 },
  sentences: ['7 件のうち 6 件を推論。'],
  overall_count: 1,
  columns: ['path', 'status', 'reason', '向き', 'outside', 'decision'],
  input_columns: [],
  kind: 'takes',
  role: 'predict',
  output_form: 'table',
  column_output: false,
  artifacts: null,
  table_columns: [{ name: '向き', type: 'number', integer: false }],
  formula: { name: '向き', formula: 'A(電波)', whole: false, seed: null, sentences: [] },
  brief: {
    decided: '6 件で「向き」を求めました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '正解とは比べていません。',
    next: '出力を見て、思った形になっているかを確認してください。',
    points: ['正解とは比べていません。'],
    headline: '6 件で「向き」を求めた',
    headline_note: null,
  },
} as unknown as Result

/** 結果の行 */
const table = Array.from({ length: 7 }, (_, index) => ({
  index,
  path: `電波[${index}]`,
  status: index === 2 ? 'skipped' : 'ok',
  reason: index === 2 ? '空の値があります。' : '',
  向き: index === 2 ? null : 10 * index,
  outside: index === 1 ? '電波' : '',
  decision: '',
}))

let shown = direction

const rows = vi.hoisted(() => vi.fn())
const graphs = vi.hoisted(() => vi.fn())

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows,
      resultGraphs: graphs,
      resultArrays: () => Promise.reject(new Error('無い')),
      artifactUrl: () => '',
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を描く (たたむ欄は閉じたまま) */
function show(result: Result) {
  shown = result
  rows.mockImplementation((_id: string, { limit }: { limit: number }) =>
    Promise.resolve({
      total: 7,
      offset: 0,
      columns: ['index', ...(result.columns ?? [])],
      rows: table.slice(0, limit),
    } as Rows),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/results/r1']}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('求めた値の先頭の 5 件を、欄を開かなくても結論のすぐ下に出す', async () => {
  show(direction)
  const values = await screen.findByRole('table', { name: '求めた値' })
  const conclusion = screen.getByText('6 件で「向き」を求めた')
  const write = screen.getByRole('button', { name: '1 枚に書き出す' })
  expect(conclusion.compareDocumentPosition(values)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  expect(values.compareDocumentPosition(write)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)

  // 状態や判断の列は出さず, 使えない値だけを行の中で断る
  const lines = within(values)
    .getAllByRole('row')
    .map((line) => Array.from(line.children, (cell) => cell.textContent))
  expect(lines).toEqual([
    ['#', '件', '向き', '注意'],
    ['0', '電波[0]', '0', ''],
    ['1', '電波[1]', '10', '学習で見た範囲の外: 電波'],
    ['2', '電波[2]', '-', '推論しなかった。空の値があります。'],
    ['3', '電波[3]', '30', ''],
    ['4', '電波[4]', '40', ''],
  ])
  expect(
    screen.getByText('残りの 2 件は、「詳しく見る」の「求めた値の表」と、CSV の書き出しにある。'),
  ).toBeInTheDocument()
})

test('グラフの図は、求めた値の表のすぐ下に 1 つだけ出す', async () => {
  graphs.mockResolvedValue({
    table: 'graphs',
    count: 1,
    most_nodes: 300,
    most_edges: 3000,
    columns: ['向き'],
    graphs: [
      {
        name: '町',
        reason: '',
        nodes: 2,
        edges: 1,
        picture: { names: ['駅前', '港'], x: [0, 1], y: [0, 0], from: [0], to: [1] },
        values: { 向き: [30] },
      },
    ],
  })
  show({ ...direction, graph_pictures: true })
  // 同じ欄が 2 つあれば, ここで止まる
  const picture = await screen.findByRole('region', { name: '求めた値の図' })
  const values = screen.getByRole('table', { name: '求めた値' })
  expect(values.compareDocumentPosition(picture)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
})

test('グラフの図の記録が無い結果では、図を取りに行かない', async () => {
  graphs.mockClear()
  show(direction)
  await screen.findByRole('table', { name: '求めた値' })
  expect(screen.queryByRole('region', { name: '求めた値の図' })).toBeNull()
  expect(graphs).not.toHaveBeenCalled()
})

test('件の名前が計算に使っていないファイルのものなら、欄を開かなくても表の下で伝える', async () => {
  const name_note =
    '件の名前は「前」のファイルです。計算に使った画像は「後」で、場所は結果の表の「後」の列にあります。'
  show({ ...direction, name_note, sentences: [...direction.sentences, name_note] })
  const values = await screen.findByRole('table', { name: '求めた値' })
  const card = within(values.closest('section')!)
  expect(card.getByText(name_note)).toBeVisible()
})

test('件の名前のファイルで計算した結果では、名前のことは何も言わない', async () => {
  show({ ...direction, name_note: null })
  await screen.findByRole('table', { name: '求めた値' })
  expect(screen.queryByText(/^件の名前/)).toBeNull()
})

test('1 件も求められなければ、値の無い表は出さない', async () => {
  show({ ...direction, summary: { rows: 7, predicted: 0, skipped: 7 } })
  expect(await screen.findByText('6 件で「向き」を求めた')).toBeInTheDocument()
  expect(screen.queryByRole('table', { name: '求めた値' })).toBeNull()
})

test('式でない推論パッケージが作った表は、今までどおり「詳しく見る」にたたむ', async () => {
  show({ ...direction, formula: null })
  expect(await screen.findByText('6 件で「向き」を求めた')).toBeInTheDocument()
  expect(screen.queryByRole('table', { name: '求めた値' })).toBeNull()
  expect(rows).not.toHaveBeenCalledWith('r1', expect.objectContaining({ limit: 5 }))
})

/** 何歩分かの操作を求めた結果 (1 歩の操作は肩と肘) */
function moves(steps: number): Result {
  const names = ['肩', '肘']
  const columns = Array.from({ length: steps }, (_, at) =>
    names.map((name) => `${at + 1} 歩先の ${name}`),
  ).flat()
  return {
    ...direction,
    columns: ['episode', 'frame', 'status', 'reason', 'artifact', ...columns],
    kind: 'image',
    output_form: 'array',
    table_columns: null,
    output_array: { channel_axis: null, channels: ['次の操作'], target_shape: [1, steps, 2] },
    formula: { ...direction.formula, name: '次の操作' },
    step_values: { steps, names, columns },
  } as unknown as Result
}

test('何歩分かの操作は、歩と操作の名前の付いた列で出す', async () => {
  show(moves(5))
  const values = await screen.findByRole('table', { name: '求めた値' })
  const [head] = within(values).getAllByRole('row')
  expect(Array.from(head?.children ?? [], (cell) => cell.textContent)).toEqual([
    '#',
    'episode',
    'frame',
    '1 歩先の 肩',
    '1 歩先の 肘',
    '2 歩先の 肩',
    '2 歩先の 肘',
    '3 歩先の 肩',
    '3 歩先の 肘',
    '注意',
  ])
  expect(rows).toHaveBeenCalledWith('r1', { offset: 0, limit: 5, steps: true })
  expect(
    screen.getByText(
      '残りの 2 件と、1 件の全ての値は、「詳しく見る」の「件の一覧」と、CSV の書き出しにある。',
    ),
  ).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
  const list = await screen.findByRole('table', { name: /^件の一覧/, hidden: true })
  expect(within(list).getByText('5 歩先の 肘')).toBeInTheDocument()
  expect(rows).toHaveBeenCalledWith('r1', expect.objectContaining({ limit: 50, steps: true }))
})

test('操作の列が多ければ、行の表に出さず、CSV にあると伝える', async () => {
  show(moves(50))
  await screen.findByRole('table', { name: '求めた値' })
  expect(
    screen.getByText('残りの 2 件と、1 件の全ての値は、CSV の書き出しにある。'),
  ).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
  expect(
    await screen.findByText(
      '1 件に 50 歩分、100 個の操作があるので、操作の列は表に出さず、CSV に入れる。CSV の列は、1 歩先の 2 個、2 歩先の 2 個の順で、最後は「50 歩先の 肘」。',
    ),
  ).toBeInTheDocument()
  expect(rows).not.toHaveBeenCalledWith('r1', expect.objectContaining({ limit: 50, steps: true }))
})
