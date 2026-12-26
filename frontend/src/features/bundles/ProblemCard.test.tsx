import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'

import type { ProblemState } from '../../api/types'
import { ProblemCard } from './ProblemCard'

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { info: () => new Promise(() => {}) },
  }),
)

/** つないだ問題の状態 (役割と文と出力の形だけを変える) */
function linkedState(role: string, text: string, output: string | null): ProblemState {
  return {
    path: '/p/problem.yaml',
    problem_id: null,
    error: null,
    hint: null,
    hint_note: null,
    hint_project: false,
    linked: {
      name: '問題',
      path: '/p/problem.yaml',
      version: 'v1',
      created_at: '2026-01-01',
      role,
      handled: false,
      output,
      decision: null,
      conclusion: {},
      horizon: null,
      basis: null,
      text,
      issues: [],
    },
  }
}

/** 問題のカードを描く */
function renderCard(state: ProblemState) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ProblemCard bundleId="b1" state={state} />
    </QueryClientProvider>,
  )
}

describe('問題のカードの結論の文', () => {
  it('出力の形が列でない推論パッケージは、出力の形ごとの結論を作るので注意の色にしない', () => {
    const text =
      'この問題の出力は時間の区間です。意思決定は付けず、結論は出力の形ごとの決め方で出します。'
    renderCard(linkedState('予測する、正解の種類は時間の区間', text, '時間の区間'))
    expect(screen.getByText(text)).not.toHaveClass('text-warning-text')
  })

  it('配る数の上限を聞かない課題は、推論の欄で上限を書けるので注意の色にしない', () => {
    const text = 'この課題では、配る数の上限を問題の設定で聞きません。'
    const state = linkedState('効果を見積もる', text, null)
    renderCard({ ...state, linked: { ...state.linked!, unasked: true } })
    expect(screen.getByText(text)).not.toHaveClass('text-warning-text')
  })

  it('推論の結論をまだ扱わない役割は、注意の色で出す', () => {
    const text = 'この問題の役割 (生成する、正解の種類は画像) の推論の結論はまだ扱いません。'
    renderCard(linkedState('生成する、正解の種類は画像', text, null))
    expect(screen.getByText(text)).toHaveClass('text-warning-text')
  })
})
