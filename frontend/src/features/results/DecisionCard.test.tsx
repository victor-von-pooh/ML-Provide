import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'

import type { BacktestGuard, Brief, Result } from '../../api/types'
import { DecisionCard } from './DecisionCard'

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({ api: {} }),
)

// 日々の売上の見本の過去のデータで, 量を決めてたどり直した結果
function resultWith(guard: BacktestGuard | null, brief: Brief | null = null): Result {
  return {
    brief,
    id: 'r1',
    bundle: { name: '日々の売上', path: '/bundles/daily' },
    bundle_id: 'b1',
    source: 'past.csv',
    created_at: null,
    task: 'forecasting',
    summary: null,
    sentences: [],
    columns: ['date', 'shop', 'sales', 'prediction'],
    has_target: true,
    decision: {
      decision: { type: 'quantity', under_cost: 200, over_cost: 150 },
      summary: { rows: 30, acting: 30 },
      sentences: ['量を決めた'],
      notes: [],
    },
    backtest: {
      rows: 30,
      policies: { この方針: -1200, 予測のまま: -1500 },
      guard,
      sentences: [
        '過去の 30 行でバックテストした',
        'ガードレール指標「欠品の率」(足りなかった行の割合) は、この方針で 12.3 % (しきい値は 10 % 以下。守れなかった)',
      ],
    },
  }
}

/** 意思決定の欄を描く関数 */
function show(guard: BacktestGuard | null, brief: Brief | null = null) {
  const client = new QueryClient()
  render(
    <QueryClientProvider client={client}>
      <DecisionCard result={resultWith(guard, brief)} bundleAlive />
    </QueryClientProvider>,
  )
}

describe('バックテストのガードレール指標', () => {
  it('この方針の値、しきい値、守れたかを % で並べ、量の名前は出さない', () => {
    show({
      name: '欠品の率',
      unit: null,
      counted: 'shortage_rate',
      description: '足りなかった行の割合',
      value: 0.1234,
      line: 0.1,
      better: 'lower',
      kept: false,
      note: null,
    })
    const box = screen.getByRole('group', { name: 'ガードレール指標' })
    expect(
      within(box).getByText(/ガードレール指標「欠品の率」 \(足りなかった行の割合\)/),
    ).toBeInTheDocument()
    expect(within(box).getByText('12.3 %')).toBeInTheDocument()
    expect(within(box).getByText('10 % 以下')).toBeInTheDocument()
    expect(within(box).getByText('未達')).toBeInTheDocument()
    expect(box.textContent).not.toContain('shortage_rate')
    expect(screen.getByText(/この方針で 12.3 %/)).toBeInTheDocument()
  })

  it('数える量を指していなければ、課題の場で数えると添える', () => {
    show({
      name: '顧客の満足',
      unit: null,
      counted: null,
      description: null,
      value: null,
      line: null,
      better: null,
      kept: null,
      note: '過去のデータでは数えられない。課題の場で数える',
    })
    const box = screen.getByRole('group', { name: 'ガードレール指標' })
    expect(within(box).getByText('対象外')).toBeInTheDocument()
    expect(within(box).getByText(/課題の場で数える/)).toBeInTheDocument()
    // 値と線の無い欄は「-」
    for (const name of ['この方針での値', 'しきい値']) {
      expect(within(box).getByText(name, { selector: 'dt' }).nextElementSibling).toHaveTextContent(
        /^-$/,
      )
    }
  })

  it('問題の設定をつないでいなければガードレール指標の欄は無い', () => {
    show(null)
    expect(screen.queryByRole('group', { name: 'ガードレール指標' })).toBeNull()
  })
})

describe('バックテストの欄の断り', () => {
  const brief: Brief = {
    decided: '30 行の量を決めました',
    verdict: 'reliable',
    reason: '当てになる。学習の評価で比べる相手を上回りました。',
    next: '新しい表でも同じずれになるか確認してから使ってください。',
  }
  const note = '結論の判定は、学習のときの評価の期間で出しています。'

  it('結論を元の実験の判定で出したときだけ、テスト用の期間で出したと添える', () => {
    show(null, { ...brief, basis: 'experiment' })
    expect(screen.getByText(note)).toBeInTheDocument()
  })

  it('結論を推論した表の判定で出したときは添えない', () => {
    show(null, brief)
    expect(screen.queryByText(note)).toBeNull()
  })
})
