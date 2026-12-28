import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 書いた式で値を求める推論パッケージの画面で, 求める値と, 同じ学習のほかの値への行き先を出す

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const NOTE = '渡したデータの値は、前処理 (標準化) で変えてから式に入れています。'

const description = {
  path: '/project/outputs/squeeze/2026-12-27/10-00-00/inference/1',
  name: '戻した画像',
  created_at: null,
  kind: 'image',
  task: '',
  target: null,
  classes: [],
  features: [],
  text_column: null,
  reading: { loader: 'image_folder', options: {} },
  steps: [],
  item_steps: ['resize'],
  model: { name: '戻した画像', inputs: {}, output: null, kind: 'value' },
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
  formula: {
    name: '戻した画像',
    formula: 'G(E(image))',
    whole: false,
    seed: null,
    sentences: ['求めた値は「戻した画像」で、式は「G(E(image))」です。', NOTE],
  },
} as unknown as Description

const bundle: Bundle = {
  id: 'b1',
  name: '戻した画像 / 画像を縮める (squeeze/1/10-00-00)',
  path: description.path,
  managed: false,
  added_at: '2026-12-28T00:00:00',
  ok: true,
  error: null,
  description,
  uses_problem: true,
  value_unit: null,
  unit_note: null,
  formula_values: [
    {
      name: '戻した画像',
      formula: 'G(E(image))',
      bundle_id: 'b1',
      reason: null,
      current: true,
    },
    { name: '縮めた数', formula: 'E(image)', bundle_id: 'b2', reason: null, current: false },
    {
      name: '求めた倍率',
      formula: 'scale',
      bundle_id: null,
      reason: '新しいデータから計算する値ではありません。',
      current: false,
    },
    { name: '半分の数', formula: 'E(image) / 2', bundle_id: null, reason: null, current: false },
  ],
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

test('求める値と式と、同じ学習のほかの値への行き先を出す', async () => {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/bundles/b1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const card = await screen.findByRole('region', { name: '求める値: 戻した画像' })
  expect(card).toHaveTextContent('学習したモデルで G(E(image)) を計算します。')
  expect(card).toHaveTextContent(NOTE)
  expect(card).not.toHaveTextContent('求めた値は')

  // 開いている値は並べず, 使えない値は理由を, 登録していない値は登録の仕方を書く
  const rows = within(screen.getByRole('list', { name: '同じ学習のほかの値' })).getAllByRole(
    'listitem',
  )
  expect(rows).toHaveLength(3)
  expect(within(rows[0]!).getByRole('link', { name: '縮めた数' })).toHaveAttribute(
    'href',
    '/bundles/b2',
  )
  expect(rows[1]).toHaveTextContent(
    '推論パッケージを作れませんでした。新しいデータから計算する値ではありません。',
  )
  expect(within(rows[1]!).queryByRole('link')).toBeNull()
  expect(rows[2]).toHaveTextContent('まだ登録していません。')

  // 正解の欄は「不明」と書かない
  expect(screen.getByText(/比べません \(書いた式で求めた値は/)).toBeInTheDocument()
  expect(screen.queryByText(/不明 \(正解の無い/)).toBeNull()
})
