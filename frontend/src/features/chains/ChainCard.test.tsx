import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'

import type { ChainDetail, DecisionResult, Result, ResultChain } from '../../api/types'
import { ChainCard, type ChainTried } from './ChainCard'

// 傘の課題を 2 つの段につなぎ, 振り分けで傘を持っていくかを決めた結果 (保存した前提は
// 見逃し 1 日の損 5, 空振り 1 日の損 1)
const chain = {
  problem_id: 'c0ffee000001',
  problem: '傘を持っていくか',
  final: '傘',
  parts: [
    {
      id: '天気',
      index: 0,
      bundle_id: 'w1',
      bundle: '3 日後の気象',
      outputs: ['降水量'],
      inputs: [],
      horizon: 3,
    },
    {
      id: '傘',
      index: 1,
      bundle_id: 'u1',
      bundle: '傘が要るか',
      outputs: ['傘'],
      inputs: [{ part: '天気', output: '降水量', column: '降水量' }],
      horizon: null,
    },
  ],
} as unknown as ResultChain

const result = {
  id: 'r1',
  task: 'classification',
  classes: ['要らない', '要る'],
  rules: {},
  problem_terms: {
    action: 'に傘を持っていく',
    unit: '日',
    verb: '傘を持っていく',
    negative: '傘を持っていかない',
  },
  decision: {
    decision: { type: 'triage', positive: '要る', miss_cost: 5, false_alarm_cost: 1 },
    summary: { rows: 2, acting: 1 },
    sentences: [],
    notes: [],
  },
  decision_threshold: {
    type: 'triage',
    measure: 'probability',
    value: 1 / 6,
    inclusive: true,
    name: '',
  },
  ahead: { horizon: 3, part: '天気', time: '日付', freq: '1D', target: '傘', others: [] },
  ahead_tally: {
    rows: 2,
    pending: 0,
    missing: 0,
    outcomes: { hit: 1, miss: 0, false_alarm: 0, pass: 1 },
    loss: { actual: 0, always: 1, never: 5 },
  },
} as unknown as Result

// 保存した前提での答え (2 日目だけ持っていく)
const detail: ChainDetail = {
  answers: [
    {
      row: 0,
      time: '2026-01-01',
      answer: '傘を持っていかない',
      prediction: '要らない',
      chance: 0.09,
      actual: '要らない',
      outcome: 'pass',
      status: 'ok',
      reason: null,
    },
    {
      row: 1,
      time: '2026-01-02',
      answer: '傘を持っていく',
      prediction: '要らない',
      chance: 0.3,
      actual: '要る',
      outcome: 'hit',
      status: 'ok',
      reason: null,
    },
  ],
  parts: [],
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { resultChain: () => Promise.resolve(detail) },
  }),
)

/** 最終の答えのカードを描く */
function renderCard(tried: ChainTried | null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ChainCard result={result} chain={chain} tried={tried} />
    </QueryClientProvider>,
  )
}

describe('前提を変えて試している間の最終の答え', () => {
  it('試していなければ, 保存した前提の答えと答え合わせの数を出す', async () => {
    renderCard(null)
    expect(await screen.findByText('2026-01-02: 傘を持っていく')).toBeInTheDocument()
    const outcomes = screen.getByRole('list', { name: '答え合わせの数' })
    expect(outcomes.querySelector('[data-outcome="hit"]')).toHaveTextContent('1 日')
    expect(screen.queryByText(/前提を変えて試した値で決めた答え/)).toBeNull()
  })

  it('試している間は, 答え, 境目, 答え合わせの数を試した前提の値で出す', async () => {
    // 空振りの損を重くした前提では, どの日も持っていかない
    const tried: ChainTried = {
      decision: {
        ...result.decision,
        decision: { type: 'triage', positive: '要る', miss_cost: 1, false_alarm_cost: 1000 },
        summary: { rows: 2, acting: 0 },
      } as unknown as DecisionResult,
      threshold: {
        type: 'triage',
        measure: 'probability',
        value: 1000 / 1001,
        inclusive: true,
        name: '',
      },
      tally: {
        rows: 2,
        pending: 0,
        missing: 0,
        outcomes: { hit: 0, miss: 1, false_alarm: 0, pass: 1 },
        loss: { actual: 1, always: 1000, never: 1 },
      },
      answers: detail.answers.map((answer) => ({
        ...answer,
        answer: '傘を持っていかない',
        outcome: answer.outcome === 'hit' ? 'miss' : answer.outcome,
      })),
    }
    renderCard(tried)
    expect(await screen.findByText('2026-01-02: 傘を持っていかない')).toBeInTheDocument()
    expect(screen.queryByText('2026-01-02: 傘を持っていく')).toBeNull()
    expect(
      screen.getByText('前提を変えて試した値で決めた答え。この結果には保存していない。'),
    ).toBeInTheDocument()
    // 答え合わせの数も試した前提で数え直した数
    const outcomes = screen.getByRole('list', { name: '答え合わせの数' })
    expect(outcomes.querySelector('[data-outcome="miss"]')).toHaveTextContent('1 日')
    expect(outcomes.querySelector('[data-outcome="hit"]')).toHaveTextContent('0 日')
    // 境目の文も試した損得で言う (保存した前提の「損を 5」と言わない)
    expect(document.body).not.toHaveTextContent('損を 5')
  })
})
