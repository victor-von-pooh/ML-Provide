import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 書いた式で値を求める推論パッケージのうち, 座標の表を渡すものと, 件数と種を渡すもの

vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const predict = vi.hoisted(() => vi.fn((..._sent: unknown[]) => Promise.resolve({ id: 'r1' })))

/** 式の推論パッケージの説明 */
function description(more: object, formula: object): Description {
  return {
    path: '/runs/inference/1',
    name: '値',
    created_at: null,
    task: '',
    target: null,
    classes: [],
    features: [],
    text_column: null,
    reading: { loader: null, options: {} },
    steps: [],
    item_steps: [],
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 26,
    column_output: false,
    target_info: null,
    items: null,
    readable: false,
    formula: { whole: false, seed: null, sentences: ['求めた値'], ...formula },
    ...more,
  } as unknown as Description
}

const shown = vi.hoisted(() => ({ bundle: null as unknown }))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(shown.bundle),
      bundles: () => Promise.resolve([shown.bundle]),
      results: () => Promise.resolve([]),
      bundleProblem: () =>
        Promise.resolve({
          path: null,
          linked: null,
          error: null,
          hint: null,
          hint_note: null,
          problem_id: null,
          hint_project: false,
        } as ProblemState),
      predict,
    },
  }),
)

/** 推論パッケージの画面を開く */
function open(found: Description) {
  shown.bundle = {
    id: 'b1',
    name: '値',
    path: found.path,
    managed: false,
    added_at: '2026-12-28T00:00:00',
    ok: true,
    error: null,
    description: found,
    uses_problem: false,
    value_unit: null,
    unit_note: null,
    formula_values: [],
  } as unknown as Bundle
  predict.mockClear()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/bundles/b1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
          <Route path="/results/:id" element={null} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('座標の表を渡して推論し、式が値を決めている座標は聞かない', async () => {
  open(
    description(
      {
        kind: 'points',
        role: 'predict',
        model: { name: '温度', inputs: { x: { source: 'column', prepend: [] } }, output: null },
        output: { form: 'table', shape: [1], columns: [{ name: '温度', type: 'number' }] },
      },
      {
        name: '温度',
        formula: 'at(u(x, t, s), s=0)',
        points: [
          { name: 'x', columns: ['x'], low: 0, high: 1 },
          { name: 't', columns: ['t'], low: 0, high: 2.5 },
          { name: 's', columns: [], low: 0, high: 1 },
        ],
      },
    ),
  )
  expect(await screen.findByText(/渡した座標から、学習したモデルで/)).toBeInTheDocument()
  expect(screen.getByText('x (学習した範囲 0〜1)、t (学習した範囲 0〜2.5)')).toBeInTheDocument()
  // 式が値を決めている座標は聞かない
  expect(screen.queryByLabelText(/^s \(/)).toBeNull()

  fireEvent.change(screen.getByLabelText(/値を知りたい座標の表/), {
    target: { value: '/data/points.csv' },
  })
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', { source: '/data/points.csv' }),
  )
})

test('名前の違う列を書いたら、その座標だけを送る', async () => {
  open(
    description(
      {
        kind: 'points',
        role: 'predict',
        model: { name: '温度', inputs: {}, output: null },
        output: { form: 'table', shape: [1], columns: [{ name: '温度', type: 'number' }] },
      },
      {
        name: '温度',
        formula: 'u(p, t)',
        points: [
          { name: 'p', columns: ['p 1', 'p 2'], low: -1, high: 1 },
          { name: 't', columns: ['t'], low: 0, high: 1 },
        ],
      },
    ),
  )
  fireEvent.change(await screen.findByLabelText(/値を知りたい座標の表/), {
    target: { value: '/data/points.csv' },
  })
  fireEvent.change(screen.getByLabelText('p 2 (学習した範囲 -1〜1)'), { target: { value: '縦' } })
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', {
      source: '/data/points.csv',
      options: { points: { p: ['p 1', '縦'] } },
    }),
  )
})

test('乱数から作る式は、件数と種を渡す', async () => {
  open(
    description(
      {
        kind: 'noise',
        role: 'generate',
        model: { name: '新しい画像', inputs: {}, output: null },
        output: { form: 'image', shape: [1, 16, 16] },
        procedure: null,
      },
      { name: '新しい画像', formula: 'G(normal(件数, 8))', seed: 5 },
    ),
  )
  expect(await screen.findByText(/乱数から、学習したモデルで/)).toBeInTheDocument()
  expect(screen.getByText('使わない (件数と乱数の種から作る)')).toBeInTheDocument()
  expect(screen.queryByText('モデルの入力')).toBeNull()
  fireEvent.change(screen.getByLabelText('乱数の種 (空なら推論パッケージの種 5)'), {
    target: { value: '3' },
  })
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() => expect(predict).toHaveBeenLastCalledWith('b1', { count: 4, seed: 3 }))
})
