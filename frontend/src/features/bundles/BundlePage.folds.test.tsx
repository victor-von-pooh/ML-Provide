import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import type { Bundle, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 列の出力の分類の推論パッケージ (結論の決め方と意思決定を使える)
const sounds: Bundle = {
  id: 'a1',
  name: 'sounds',
  path: '/bundles/sounds',
  managed: true,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description: {
    path: '/bundles/sounds',
    name: 'sounds',
    created_at: null,
    kind: 'audio',
    task: 'classification',
    target: 'label',
    classes: ['high', 'low'],
    features: [],
    text_column: null,
    reading: { loader: 'audio_folder', options: {} },
    steps: [],
    item_steps: [],
    model: { name: 'flat', inputs: {}, output: null, kind: 'logits' },
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 3,
    role: 'predict',
    output: { form: 'class' },
    column_output: true,
    target_info: { kind: 'column' },
    items: null,
  },
}

const noProblem: ProblemState = {
  path: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  problem_id: null,
  hint_project: false,
}

// 日々の売上を先まで予測できる推論パッケージ (目的の列の過去の値を使う)
const sales = {
  ...sounds,
  id: 'a1',
  description: {
    ...sounds.description!,
    kind: 'table',
    task: 'forecasting',
    target: 'sales',
    classes: [],
    features: ['shop'],
    forecastable: true,
    output: { form: 'value' },
  },
} as Bundle

// 3 日後を答える問題 (つないだ問題の値が推論の既定)
const forecastProblem = {
  ...noProblem,
  path: '/p/problem.yaml',
  linked: {
    name: '総菜の問題',
    path: '/p/problem.yaml',
    version: 'v1',
    created_at: '2026-01-01T00:00:00',
    role: '予測',
    handled: true,
    decision: null,
    conclusion: {},
    horizon: 3,
    basis: null,
    text: '3 日後の売上を予測する',
    issues: ['目的の列が違う', '読み方が違う'],
  },
} as ProblemState

// クーポンの効果の推論パッケージ (配る数の上限の既定は budget)
function coupons(budget: number | null): Bundle {
  return {
    ...sounds,
    uses_problem: false,
    description: {
      ...sounds.description!,
      kind: 'uplift',
      task: '',
      target: null,
      classes: [],
      features: ['age'],
      decision: budget === null ? null : { type: 'treat', budget },
      role: 'effect',
      output: { form: 'effect' },
      column_output: false,
      target_info: null,
      uplift: {
        learner: 't_learner',
        outcome: 'binary',
        features: ['age'],
        id: 'customer_id',
        treatment: 'coupon',
        budget,
        k: 0.3,
        rows: 400,
        train: null,
        evaluations: {},
        curves: {},
        check: null,
      },
    },
  } as unknown as Bundle
}

let bundle: Bundle = sounds
let problem: ProblemState = noProblem
const predict = vi.fn()

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(bundle),
      results: () => Promise.resolve([]),
      bundleProblem: () => Promise.resolve(problem),
      info: () => new Promise(() => {}),
      testSplit: () =>
        Promise.resolve({ split: null, dataset: null, rows: null, experiment: null, reason: null }),
      predict: (id: string, body: unknown) => predict(id, body),
    },
  }),
)

// 今の履歴の項目の state (開いた後に書き換えたかを見るため)
let currentState: unknown

function StateProbe() {
  const { state } = useLocation()
  useEffect(() => {
    currentState = state
  }, [state])
  return null
}

function show(state?: unknown) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[{ pathname: '/bundles/a1', state }]}>
        <StateProbe />
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('推論パッケージの画面の 3 つの欄', () => {
  beforeEach(() => {
    bundle = sounds
    problem = noProblem
    predict.mockReset()
  })

  it('推論するデータと「推論する」を上に出し、調整と詳しい欄はたたんで始める', async () => {
    show()
    const run = await screen.findByRole('button', { name: '推論する' })
    expect(screen.getByRole('region', { name: '推論する' })).toContainElement(run)
    const adjust = screen.getByRole('button', { name: /^調整する/ })
    const more = screen.getByRole('button', { name: /^詳しく見る/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    expect(adjust).toHaveTextContent('既定のまま')
    expect(more).toHaveAttribute('aria-expanded', 'false')
    // たたんだ欄の中身は描かない
    expect(screen.queryByRole('region', { name: '結論の決め方' })).toBeNull()
    expect(screen.queryByRole('region', { name: '推論パッケージの説明' })).toBeNull()
    expect(screen.queryByRole('region', { name: 'この推論パッケージの結果' })).toBeNull()
  })

  it('調整する欄に結論の決め方と意思決定、詳しく見る欄に説明と結果を置く', async () => {
    show()
    fireEvent.click(await screen.findByRole('button', { name: /^調整する/ }))
    expect(screen.getByRole('region', { name: '結論の決め方' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: '意思決定' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(screen.getByRole('region', { name: '推論パッケージの説明' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'この推論パッケージの結果' })).toBeInTheDocument()
    // 緑のボタンは ① の「推論する」だけ
    const greens = screen
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-primary-bg'))
    expect(greens.map((button) => button.textContent)).toEqual(['推論する'])
  })
})

describe('推論パッケージの画面の調整する欄の値', () => {
  beforeEach(() => {
    problem = noProblem
    predict.mockReset()
  })

  it('問題が何期も先を答えるなら、たたんだまま推論しても先まで予測する', async () => {
    bundle = sales
    problem = forecastProblem
    predict.mockResolvedValue({ id: 'r1' })
    show()
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    // 問題との食い違いの件数を, たたんだ行に出す
    expect(adjust).toHaveTextContent('既定のまま、食い違い 2 件')
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    fireEvent.change(screen.getByLabelText(/^推論するデータ/), {
      target: { value: '/data/sales.csv' },
    })
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    await waitFor(() =>
      expect(predict).toHaveBeenCalledWith(
        'a1',
        expect.objectContaining({ source: '/data/sales.csv', forecast: true }),
      ),
    )
  })

  it('問題が何期も先を答えるなら、何期も先まで予測するを既定で選び、変えた数に数えない', async () => {
    bundle = sales
    problem = forecastProblem
    show()
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    fireEvent.click(adjust)
    const ahead = screen.getByLabelText('何期も先まで予測する')
    expect(ahead).toBeChecked()
    fireEvent.click(ahead)
    expect(adjust).toHaveTextContent('1 項目を変えた、食い違い 2 件')
  })

  it('配る数の上限の既定があれば判断の欄を調整する欄に置き、変えた数をたたんだ行に出す', async () => {
    bundle = coupons(8)
    show()
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    expect(screen.queryByLabelText(/^配る数の上限/)).toBeNull()
    fireEvent.click(adjust)
    fireEvent.change(screen.getByLabelText(/^配る数の上限/), { target: { value: '3' } })
    expect(adjust).toHaveTextContent('1 項目を変えた')
  })

  it('配る数の上限の既定が無ければ、判断の欄を推論の欄に出す', async () => {
    bundle = coupons(null)
    show()
    const run = await screen.findByRole('region', { name: '推論する' })
    const budget = await screen.findByLabelText(/^配る数の上限/)
    expect(run).toContainElement(budget)
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  })

  it('たたんだ調整する欄に直すところがあれば、推論の欄に理由を出してボタンと結ぶ', async () => {
    bundle = coupons(8)
    show()
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    fireEvent.change(screen.getByLabelText(/^効果を見積もる行の表/), {
      target: { value: '/data/customers.csv' },
    })
    fireEvent.click(adjust)
    fireEvent.change(screen.getByLabelText(/^配る数の上限/), { target: { value: '0' } })
    fireEvent.click(adjust)
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    const run = screen.getByRole('button', { name: '推論する' })
    expect(run).toBeDisabled()
    const text = '「調整する」の欄に直すところがあるので、推論できない。'
    expect(screen.getByText(text)).toBeVisible()
    expect(run).toHaveAccessibleDescription(text)
  })

  it('結果の画面の「前提を直す」から来たときは、調整する欄を開いて始める', async () => {
    bundle = coupons(8)
    show({ open: 'adjust' })
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByLabelText(/^配る数の上限/)).toBeVisible()
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  })

  it('「前提を直す」から来た印は履歴から外し、戻る操作や再読み込みでは開かない', async () => {
    bundle = coupons(8)
    const view = show({ open: 'adjust', problemNote: '問題が無い' })
    const adjust = await screen.findByRole('button', { name: /^調整する/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'true')
    // open だけを外し, 作った直後の通知などの値は残す
    await waitFor(() => expect(currentState).toEqual({ problemNote: '問題が無い' }))
    expect(adjust).toHaveAttribute('aria-expanded', 'true')
    // 同じ履歴の項目から画面を作り直す (戻る操作や再読み込みと同じ)
    view.unmount()
    show(currentState)
    expect(await screen.findByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  })

  it('「前提を直す」から来た印だけなら、外した後の state は空にする', async () => {
    bundle = coupons(8)
    show({ open: 'adjust' })
    await screen.findByRole('button', { name: /^調整する/ })
    await waitFor(() => expect(currentState).toBeNull())
  })

  it('問題のファイルを読めないときは、問題の欄をたたまずに上に出す', async () => {
    bundle = sounds
    problem = { ...noProblem, path: '/p/problem.yaml', error: '問題を読めない' }
    show()
    const card = await screen.findByRole('region', { name: '問題' })
    expect(card).toHaveTextContent('問題を読めない。問題のファイルを確認する。')
    expect(screen.getByRole('button', { name: /^調整する/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  })
})
