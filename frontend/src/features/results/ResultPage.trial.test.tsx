import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result } from '../../api/types'
import { ResultPage } from './ResultPage'

// 40 件の分類の結果と, 対象を選ぶ意思決定 (40 件のうち 7 件)
const result = {
  id: 'r1',
  bundle: { name: '解約', path: '/bundles/churn' },
  bundle_id: 'b1',
  source: 'churn.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['解約', '継続'],
  rules: {},
  summary: { rows: 40, predicted: 40, skipped: 0, decisions: [] },
  sentences: ['40 件のうち 40 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['label', 'prediction', 'decision'],
  problem_terms: { action: 'に連絡する', unit: '人' },
  decision: {
    decision: {
      type: 'select',
      positive: '解約',
      value: 24000,
      cost: 'cost_col',
      effect: 0.2,
      budget: 7,
    },
    summary: { rows: 40, acting: 7, amount: 10500, expected_gain: 3000 },
    sentences: ['40 件のうち 7 件'],
    notes: [],
  },
} as unknown as Result

const decideTrial = vi.fn()
// 結果の元の値 (赤の結果などに替えて使う)
let current: Result = result

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.resolve({ id: 'b1', name: '解約' }),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] }),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
      decideTrial: (...args: unknown[]) => decideTrial(...args),
    },
  }),
)

function renderPage() {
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

describe('前提を変えて試す', () => {
  beforeEach(() => {
    decideTrial.mockReset()
    current = result
    decideTrial.mockImplementation((_id: string, decision: { budget: number }) =>
      Promise.resolve({
        decision: {
          decision: { type: 'select', ...decision },
          summary: { rows: 40, acting: decision.budget, amount: 1000, expected_gain: 500 },
          sentences: [],
          notes: [],
        },
      }),
    )
  })

  it('数で書いた項目だけをスライダーにし, 動かすと結論の 1 文が替わる', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    // 値が列の名前の費用は動かさない
    expect(within(card).queryByRole('slider', { name: '1 件への行動の費用' })).toBeNull()
    expect(within(card).getAllByRole('slider')).toHaveLength(3)
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')

    fireEvent.change(within(card).getByRole('slider', { name: '行動する件数の上限' }), {
      target: { value: '4' },
    })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 4 人に連絡する。'))
    expect(conclusion).toHaveTextContent('前提を変えて試した結論。問題はまだ変わっていない。')
    // 動かした決め方だけが重なる
    expect(decideTrial).toHaveBeenCalledTimes(1)
    expect(decideTrial.mock.calls[0]?.[1]).toMatchObject({ budget: 4, value: 24000, effect: 0.2 })

    // 元に戻すと, 決め直さずに元の結論に戻る
    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。'))
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')
    expect(decideTrial).toHaveBeenCalledTimes(1)
  })

  it('数の欄は範囲の中の数だけ受け付け, 割合は % で書く', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const box = within(card).getByRole('textbox', { name: '行動する件数の上限 (数)' })
    fireEvent.change(box, { target: { value: '99' } })
    // 行の数 (40) を超える数は受け付けない
    await new Promise((resolve) => setTimeout(resolve, 400))
    expect(decideTrial).not.toHaveBeenCalled()
    fireEvent.change(box, { target: { value: '10' } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    expect(within(card).getByRole('slider', { name: '行動の効果' })).toHaveAttribute(
      'aria-valuetext',
      '20%',
    )
  })

  it('試しが成功した後に失敗したら, 前の試しの結論を外して試せなかったと添える', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const slider = within(card).getByRole('slider', { name: '行動する件数の上限' })
    const conclusion = screen.getByRole('region', { name: '結論' })
    fireEvent.change(slider, { target: { value: '4' } })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 4 人に連絡する。'))
    decideTrial.mockRejectedValue(new Error('決められません。'))
    fireEvent.change(slider, { target: { value: '9' } })
    expect(await within(card).findByText(/試せなかった/)).toBeInTheDocument()
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')
  })

  it('速く動かしても決め直しは 1 回で, 最後の値で決める', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const slider = within(card).getByRole('slider', { name: '行動する件数の上限' })
    for (const value of ['2', '3', '4', '5']) fireEvent.change(slider, { target: { value } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    expect(decideTrial.mock.calls[0]?.[1]).toMatchObject({ budget: 5 })
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent(
        '40 人のうち 5 人に連絡する。',
      ),
    )
  })

  it('古い応答は新しい表示を上書きしない', async () => {
    // 1 回目の応答を遅らせ, 2 回目の後に返す
    let slow: (value: unknown) => void = () => {}
    decideTrial.mockReset()
    decideTrial
      .mockImplementationOnce(() => new Promise((resolve) => (slow = resolve)))
      .mockImplementationOnce((_id: string, decision: { budget: number }) =>
        Promise.resolve({
          decision: {
            decision: { type: 'select', ...decision },
            summary: { rows: 40, acting: decision.budget, amount: 1000, expected_gain: 500 },
            sentences: [],
            notes: [],
          },
        }),
      )
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const slider = within(card).getByRole('slider', { name: '行動する件数の上限' })
    fireEvent.change(slider, { target: { value: '4' } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    fireEvent.change(slider, { target: { value: '6' } })
    const conclusion = screen.getByRole('region', { name: '結論' })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 6 人に連絡する。'))
    slow({
      decision: {
        decision: { type: 'select', budget: 4 },
        summary: { rows: 40, acting: 4, amount: 1000, expected_gain: 500 },
        sentences: [],
        notes: [],
      },
    })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(conclusion).toHaveTextContent('40 人のうち 6 人に連絡する。')
  })

  it('学習の評価が赤の結果は, 承知の上で結論を見るまで, カードも試した結論も出さない', async () => {
    current = {
      ...result,
      experiment_verdict: {
        level: 'bad',
        title: '比べる相手を明らかに下回りました',
        text: null,
        chance: null,
        reason: null,
        split: 'test',
      },
    } as unknown as Result
    renderPage()
    expect(await screen.findByText('結論はまだ出していません')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '前提を変えて試す' })).toBeNull()
    expect(screen.queryByText(/前提を変えて試した結論/)).toBeNull()
    expect(decideTrial).not.toHaveBeenCalled()
  })

  it('決め直せないときは, エラーを出して結論は替えない', async () => {
    decideTrial.mockRejectedValue(new Error('決められません。'))
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '行動する件数の上限' }), {
      target: { value: '4' },
    })
    expect(await within(card).findByText(/決められません。/)).toBeInTheDocument()
    expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent(
      '40 人のうち 7 人に連絡する。',
    )
  })
})
