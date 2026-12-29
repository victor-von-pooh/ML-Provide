import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, FormulaTake, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 書いた式で値を求める推論パッケージのうち, 途中の値に測ったデータを渡すもの

vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const predict = vi.hoisted(() => vi.fn((..._sent: unknown[]) => Promise.resolve({ id: 'r1' })))

/** 測ったデータを渡す値 (2 個の複素数) */
const WAVE: FormulaTake = {
  name: '波',
  shape: [2],
  complex: true,
  columns: ['波 1 実部', '波 1 虚部', '波 2 実部', '波 2 虚部'],
  low: 0.75,
  high: 1.25,
  size_low: 0.9,
  size_high: 1.1,
}

/** 測ったデータを渡す式の推論パッケージの説明 */
function description(take: Partial<FormulaTake> = {}, sample: string | null = null): Description {
  return {
    path: '/runs/inference/1',
    name: '向き',
    created_at: null,
    kind: 'takes',
    role: 'predict',
    task: '',
    target: null,
    classes: [],
    features: [],
    text_column: null,
    reading: { loader: null, options: {} },
    steps: [],
    item_steps: [],
    model: { name: '向き', inputs: { 波: { source: 'takes', prepend: [] } }, output: null },
    output: { form: 'table', shape: [1], columns: [{ name: '向き', type: 'number' }] },
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 27,
    column_output: false,
    target_info: null,
    items: null,
    readable: false,
    formula: {
      name: '向き',
      formula: 'f(波)',
      whole: false,
      seed: null,
      sentences: ['求めた値'],
      takes: [{ ...WAVE, ...take }],
      sample,
    },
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
    path: '/bundles/b1',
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

/** 測ったデータの欄にファイルの場所を入れる */
async function give(path: string) {
  fireEvent.change(await screen.findByLabelText(/^測ったデータ/), { target: { value: path } })
}

test('渡すデータの中身と列の順を見せ、選んだファイルだけを送る', async () => {
  open(description())
  expect(await screen.findByText('渡すデータ')).toBeInTheDocument()
  expect(
    screen.getByText('波 (1 件が 2 個の複素数、学習で見た大きさ (RMS) 0.9〜1.1)'),
  ).toBeInTheDocument()
  // 順を間違えても値からは分からないので, 書く前から見せる
  expect(
    screen.getByText('波 の 4 列 (この順): 波 1 実部、波 1 虚部、波 2 実部、波 2 虚部'),
  ).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '見本を使う' })).toBeNull()
  // データセットを持たないので, 学習のデータの読み方は言わない
  expect(screen.queryByText('読み込み')).toBeNull()
  // 渡すデータの行と同じことを, モデルの入力として重ねて言わない
  expect(screen.queryByText('モデルの入力')).toBeNull()

  await give('/data/wave.csv')
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() => expect(predict).toHaveBeenLastCalledWith('b1', { source: '/data/wave.csv' }))
})

test('名前の違う列を書いたら、数が合うまで押せず、合えば送る', async () => {
  open(description())
  await give('/data/wave.csv')
  const box = screen.getByLabelText('代わりに使う 波 の列')
  fireEvent.change(box, { target: { value: 'a, b' } })
  expect(screen.getByText('波 の列は 4 列。今は 2 列なので、数を合わせる。')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '推論する' })).toBeDisabled()

  fireEvent.change(box, { target: { value: 'a, b, c, d' } })
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', {
      source: '/data/wave.csv',
      options: { takes: { 波: ['a', 'b', 'c', 'd'] } },
    }),
  )
})

test('配列のファイルには列の欄を出さず、書いた列も送らない', async () => {
  open(description())
  await give('/data/wave.csv')
  // 数の合わない列を書いたままでも, 配列なら止めない
  fireEvent.change(screen.getByLabelText('代わりに使う 波 の列'), { target: { value: 'a, b' } })
  await give('/data/wave.npy')
  expect(screen.queryByLabelText('代わりに使う 波 の列')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() => expect(predict).toHaveBeenLastCalledWith('b1', { source: '/data/wave.npy' }))
})

test('見本があれば、推論パッケージの中のファイルを入れる', async () => {
  open(description({}, 'sample.npz'))
  fireEvent.click(await screen.findByRole('button', { name: '見本を使う' }))
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', { source: '/bundles/b1/sample.npz' }),
  )
})

test('列が多すぎる値は、配列のファイルだけを案内する', async () => {
  open(description({ shape: [200], columns: [] }))
  expect(
    await screen.findByLabelText('測ったデータ (配列のファイル .npy か .npz)'),
  ).toBeInTheDocument()
  expect(screen.queryByText('表で渡すときの列')).toBeNull()
})

test('音声のファイルで渡す値は、元のデータでなく渡す音声の形を言う', async () => {
  const found = description()
  open({
    ...found,
    kind: 'audio',
    item_steps: ['resample', 'fix_length'],
    output: { form: 'audio', shape: [2, 4000] } as Description['output'],
    formula: {
      ...found.formula!,
      takes: [{ name: '混ざった音', kind: 'audio', material: null, shape: [1, 4000], rate: 16000 }],
    },
  })
  const form = '1 チャンネル、16,000 Hz、0.25 秒'
  const box = await screen.findByLabelText(
    `混ざった音 (音声のファイルか、音声を並べたフォルダ。${form})`,
  )
  expect(screen.getByText(`混ざった音 (音声のファイル。${form})`)).toBeInTheDocument()
  expect(screen.getByText(/ここでは本当の音声を渡す。/)).toBeInTheDocument()
  // 列の欄は, 表で渡す値だけ
  expect(screen.queryByText('表で渡すときの列')).toBeNull()

  fireEvent.change(box, { target: { value: '/data/mixed' } })
  fireEvent.click(screen.getByRole('button', { name: '推論する' }))
  await waitFor(() => expect(predict).toHaveBeenLastCalledWith('b1', { source: '/data/mixed' }))
})
