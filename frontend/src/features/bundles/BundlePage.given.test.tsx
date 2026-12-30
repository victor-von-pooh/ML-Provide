import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type {
  Bundle,
  Description,
  GivenPair,
  GivenSide,
  GivenTable,
  ProblemState,
} from '../../api/types'
import { BundlePage } from './BundlePage'

// 学習に使ったファイルの一部だけを渡せばよい式の画面で, 何を渡し, 何が要らないかを出す

const description = {
  path: '/project/outputs/draw/2026-12-29/10-00-00/inference/1',
  name: '作った絵',
  created_at: null,
  kind: 'table',
  task: '',
  target: null,
  classes: [],
  features: ['形', '横'],
  text_column: null,
  reading: { loader: 'image_folder', options: {} },
  steps: ['label_encode', 'cast'],
  item_steps: [],
  model: { name: '作った絵', inputs: {}, output: null, kind: 'value' },
  run: null,
  conclusion: {},
  check: null,
  notes: [],
  format_version: 26,
  role: 'predict',
  output: { form: 'image', shape: [3, 8, 8] },
  column_output: false,
  target_info: null,
  items: null,
  readable: false,
  formula: { name: '作った絵', formula: 'G(形, 横)', whole: false, seed: null, sentences: [] },
} as unknown as Description

const table: GivenTable = {
  unneeded: 'image',
  columns: [
    { name: '形', kind: 'name', names: ['三角', '丸'], count: 2 },
    { name: '横', kind: 'number', names: [], count: 0 },
  ],
  rows: [
    ['三角', '6'],
    ['丸', '12'],
  ],
  arrays: false,
}

let bundle: Bundle

function renderPage(
  given: GivenTable | null,
  side: GivenSide | null = null,
  pair: GivenPair | null = null,
) {
  bundle = {
    id: 'b1',
    name: '作った絵',
    path: description.path,
    managed: false,
    added_at: '2026-12-29T00:00:00',
    ok: true,
    error: null,
    description,
    uses_problem: true,
    value_unit: null,
    unit_note: null,
    given_table: given,
    given_side: side,
    given_pair: pair,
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

test('渡すのが表だけであることと、渡す表の例を、データの欄の下に出す', async () => {
  renderPage(table)
  expect(await screen.findByLabelText('推論するデータ (表のファイル)')).toBeInTheDocument()
  expect(screen.getByText(/^画像は要らない。/)).toHaveTextContent(
    '列 形 に種類の名前 (三角、丸)、列 横 に数を書く。',
  )
  const example = screen.getByRole('table', { name: '渡す表の例' })
  expect(
    within(example)
      .getAllByRole('row')
      .map((row) => row.textContent),
  ).toEqual(['形横', '三角6', '丸12'])
})

test('例の行を作れなければ、文だけを出す', async () => {
  renderPage({ ...table, rows: [] })
  expect(await screen.findByText(/^画像は要らない。/)).toBeInTheDocument()
  expect(screen.queryByText('渡す表の例')).toBeNull()
})

test('表だけを渡す式でなければ、今までの文のままにする', async () => {
  renderPage(null)
  expect(await screen.findByText(/目的変数の列は有っても無くてもかまわない。/)).toBeInTheDocument()
  expect(screen.queryByText(/要らない。/)).toBeNull()
  expect(screen.queryByText('渡す表の例')).toBeNull()
})

test('組で学習して片方だけを使う式では、渡す側と要らない側を出す', async () => {
  renderPage(null, { name: '後', kind: 'image', unneeded: [{ name: '前', kind: 'image' }] })
  expect(
    await screen.findByLabelText('推論するデータ (「後」の画像のファイルか、画像を並べたフォルダ)'),
  ).toBeInTheDocument()
  expect(
    screen.getByText(/^「後」の画像だけを使う。組にして学習した「前」の画像は要らない。/),
  ).toBeInTheDocument()
  expect(screen.queryByText('渡す表の例')).toBeNull()
})

test('組のどちらも使う式では、2 つとも要ることと置き方を出す', async () => {
  const text = 'フォルダ「写真」に画像、「音」に音声を入れて渡してください。'
  const sides = [
    { name: '写真', kind: 'image' },
    { name: '音', kind: 'audio' },
  ]
  renderPage(null, null, { sides, text })
  expect(
    await screen.findByLabelText('推論するデータ (「写真」の画像と「音」の音声を入れたフォルダ)'),
  ).toBeInTheDocument()
  expect(screen.getByText(new RegExp(`^${text}`))).toBeInTheDocument()
  expect(screen.queryByText(/目的変数の列は/)).toBeNull()
})
