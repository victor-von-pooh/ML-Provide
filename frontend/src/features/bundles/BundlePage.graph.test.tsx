import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, FormulaTable, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 大きさの違うグラフを学習した式の画面で, 渡すのが頂点の表と辺の表であることと, 表ごとの列を出す

const nodes: FormulaTable = {
  name: 'nodes',
  label: '頂点',
  item: '橋',
  key: '節点',
  links: [],
  values: ['荷重'],
  needed: true,
  answer: true,
}

const edges: FormulaTable = {
  name: 'edges',
  label: '辺',
  item: '橋',
  key: null,
  links: ['始点', '終点'],
  values: ['太さ'],
  needed: true,
  answer: false,
}

const description = {
  path: '/project/outputs/compose/2026-12-30/00-00-00/inference/1',
  name: 'たわみ',
  created_at: null,
  kind: 'graph',
  task: '',
  target: null,
  classes: [],
  features: [],
  text_column: null,
  reading: { loader: 'graph', options: { graph_column: '橋' } },
  steps: [],
  item_steps: [],
  model: {
    name: 'たわみ',
    inputs: { 荷重: { source: 'tables', prepend: [] } },
    output: null,
    kind: 'value',
  },
  run: null,
  conclusion: {},
  check: null,
  notes: [],
  format_version: 31,
  role: 'predict',
  output: { form: 'table', shape: [1], columns: [] },
  column_output: false,
  target_info: null,
  items: null,
  readable: false,
  formula: {
    name: 'たわみ',
    formula: 'M(荷重)',
    whole: false,
    seed: null,
    sentences: ['求めた値は「たわみ」です。', '答えは、頂点ごとに 1 行です。'],
    tables: [nodes, edges, { ...nodes, name: 'graphs', label: 'グラフ', needed: false }],
  },
} as unknown as Description

let bundle: Bundle

function renderPage() {
  bundle = {
    id: 'b1',
    name: 'たわみ',
    path: description.path,
    managed: false,
    added_at: '2026-12-30T00:00:00',
    ok: true,
    error: null,
    description,
    uses_problem: true,
    value_unit: null,
    unit_note: null,
    given_table: null,
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/bundles/b1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

const problem = {
  path: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  problem_id: null,
  hint_project: false,
} as ProblemState

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(bundle),
      bundles: () => Promise.resolve([bundle]),
      results: () => Promise.resolve([]),
      bundleProblem: () => Promise.resolve(problem),
    },
  }),
)

test('頂点の表と辺の表のフォルダを渡すことと、表ごとの列を、データの欄の下に出す', async () => {
  renderPage()
  expect(
    await screen.findByLabelText('推論するデータ (頂点の表と辺の表を入れたフォルダ)'),
  ).toBeInTheDocument()
  expect(screen.getByText(/^新しいグラフの頂点の表と辺の表/)).toHaveTextContent(
    '列 橋 の値ごとに 1 枚のグラフとして計算し、何枚でも一度に渡せる。',
  )
  expect(screen.queryByText(/目的変数の列は/)).toBeNull()
  const columns = screen.getByRole('table', { name: '渡す表の列' })
  expect(
    within(columns)
      .getAllByRole('row')
      .map((row) => Array.from(row.children, (cell) => cell.textContent)),
  ).toEqual([
    ['表', '列', '書くもの'],
    ['頂点の表', '橋', 'どのグラフの頂点か'],
    ['節点', '頂点の名前か番号'],
    ['荷重', '式に使う値 (学習のときと同じ意味と単位)'],
    ['辺の表', '橋', 'どのグラフの辺か'],
    ['始点、終点', '両端の頂点 (頂点の表の 節点 の値)'],
    ['太さ', '式に使う値 (学習のときと同じ意味と単位)'],
  ])
})

test('推論パッケージの説明では、渡す表と値の列を言い、入力の名前は並べない', async () => {
  renderPage()
  fireEvent.click(await screen.findByRole('button', { name: '詳しく見る' }))
  expect(
    await screen.findByText('頂点の表 (値の列 荷重)、辺の表 (値の列 太さ)'),
  ).toBeInTheDocument()
  expect(screen.queryByText('モデルの入力')).toBeNull()
})
