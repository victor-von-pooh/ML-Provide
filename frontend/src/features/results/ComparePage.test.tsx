import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Comparison, Result } from '../../api/types'
import { ComparePage } from './ComparePage'

// 同じ一式と入力で, 確信の下限だけが違う 2 つ
const first: Result = {
  id: 'r1',
  bundle: { name: '評判', path: '/bundles/reviews' },
  bundle_id: 'b1',
  source: 'new.csv',
  created_at: null,
  task: 'classification',
  rules: { min_confidence: 0.55 },
  summary: { rows: 40, predicted: 40, skipped: 0, decisions: [] },
  sentences: [],
}
const second: Result = { ...first, id: 'r2', rules: {} }

let view: Comparison
const compare = vi.fn((_ids: string[]) => Promise.resolve(view))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { compare: (ids: string[]) => compare(ids) },
  }),
)

/** 比べの画面を ids 付きで描く */
function show() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/results/compare?ids=r1,r2']}>
        <Routes>
          <Route path="/results/compare" element={<ComparePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('結果どうしの比べの画面', () => {
  beforeEach(() => compare.mockClear())

  it('選んだ結果を並べ、違う行に目印を付け、違う行だけに絞れる', async () => {
    view = { results: [first, second], comparable: true, basis: ['bundle', 'source'], reasons: [] }
    show()
    const row = (await screen.findByText('保留にする信頼度の下限')).closest('tr')!
    expect(within(row).getByText('違う')).toBeInTheDocument()
    expect(within(row).getByText('0.55')).toBeInTheDocument()
    expect(compare).toHaveBeenCalledWith(['r1', 'r2'])
    expect(
      screen.getByText(/同じ推論パッケージ、同じ入力のファイルの 2 つの結果/),
    ).toBeInTheDocument()
    expect(screen.getByText('推論パッケージ')).toBeInTheDocument()
    fireEvent.click(screen.getByLabelText('違う行だけを出す'))
    expect(screen.queryByText('推論パッケージ')).not.toBeInTheDocument()
    expect(screen.getByText('保留にする信頼度の下限')).toBeInTheDocument()
  })

  it('グループ分けの結果どうしはグループの大きさと列の特徴を並べる', async () => {
    const groups = [
      { group: 0, rows: 2, share: 1, stability: 0.9, spend: 5 },
      { group: '全体', rows: 2, share: 1, stability: null, spend: 5 },
    ] as unknown as NonNullable<Result['summary']>['groups']
    const cluster: Result = {
      ...first,
      task: null,
      rules: {},
      output_form: 'cluster',
      summary: { rows: 2, predicted: 2, skipped: 0, k: 1, groups },
      grouping: {
        k: 1,
        columns: ['spend'],
        learned: [
          { group: 0, rows: 4, share: 1, stability: 0.9, spend: 4 },
          { group: '全体', rows: 4, share: 1, stability: null, spend: 4 },
        ],
      },
    }
    view = {
      results: [cluster, { ...cluster, id: 'r2' }],
      comparable: true,
      basis: ['bundle'],
      reasons: [],
      grouping: true,
    }
    show()
    expect(
      await screen.findByText('グループの大きさ (件数、割合、学習のときの割合との差)'),
    ).toBeInTheDocument()
    expect(screen.getByText('グループ 0 (学習のとき 100.0%)')).toBeInTheDocument()
    expect(screen.getByText('全体の列の特徴')).toBeInTheDocument()
    expect(screen.queryByText('判断の内訳')).not.toBeInTheDocument()
  })

  it('比べられない組は理由と結果へのリンクだけを出す', async () => {
    view = {
      results: [first, { ...second, bundle_id: 'b2', source: 'other.csv' }],
      comparable: false,
      basis: [],
      reasons: ['推論パッケージも入力も違う結果は比べられません'],
    }
    show()
    expect(
      await screen.findByText('推論パッケージも入力も違う結果は比べられません'),
    ).toBeInTheDocument()
    expect(screen.getAllByRole('link', { name: /結果 \d/ })).toHaveLength(2)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })
})

describe('段をつないだ結果どうしの比べの画面', () => {
  // 同じ問題で, 傘の段の列だけを変えた 2 つ
  const part = (columns: string[], bundle: string) => ({
    id: '傘',
    index: 1,
    bundle_id: bundle,
    bundle,
    outputs: ['label'],
    inputs: [],
    horizon: null,
    experiment: 'umbrella/2026-12-08/10-00-00',
    columns,
  })
  const chained = (id: string, columns: string[], hit: number, miss: number): Result => ({
    ...first,
    id,
    created_at: '2026-12-09T10:00:00+09:00',
    problem_terms: {
      action: 'に傘を持っていく',
      unit: '日',
      verb: '傘を持っていく',
      negative: '傘を持っていかない',
    },
    ahead_tally: {
      rows: 20,
      pending: 3,
      missing: 0,
      outcomes: { hit, miss, false_alarm: 2, pass: 20 - hit - miss - 2 },
      loss: null,
    },
    chain: {
      problem_id: 'p',
      problem: '傘の問題',
      final: '傘',
      parts: [part(columns, `傘 ${id}`)],
    },
  })

  it('名前を見出しにし、何が違うかと答え合わせの数を並べる', async () => {
    const a = { ...chained('r1', ['c', 'rain'], 6, 1), title: 'rain あり' }
    const b = { ...chained('r2', ['c'], 3, 4), title_hint: '「傘」の段から rain の列を外した' }
    view = {
      results: [a, b],
      comparable: true,
      basis: ['problem'],
      reasons: [],
      chain: true,
      changes: [{ from: 'r1', to: 'r2', items: ['「傘」の段から rain の列を外した'] }],
    }
    show()
    expect(await screen.findByText('「傘の問題」の、段をつないだ 2 つの結果')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'rain あり' })).toBeInTheDocument()
    expect(screen.getByText('(名前の案)')).toBeInTheDocument()
    const change = screen.getByText(/「傘」の段から rain の列を外した。/, { selector: 'li' })
    expect(change).toHaveTextContent(
      /^結果 1 \(.+\) → 結果 2 \(.+\): 「傘」の段から rain の列を外した。$/,
    )
    const miss = screen.getByText('見逃し', { selector: 'th' }).closest('tr')!
    expect(within(miss).getByText('1 日')).toBeInTheDocument()
    expect(within(miss).getByText('4 日')).toBeInTheDocument()
    expect(within(miss).getByText('違う')).toBeInTheDocument()
    const columns = screen.getByText('「傘」の段で使った列').closest('tr')!
    expect(within(columns).getByText('c、rain')).toBeInTheDocument()
    // 英字の列の名前やプログラムの引数を見出しに出さない
    expect(screen.queryByText(/false_alarm|miss_cost|header_row/)).not.toBeInTheDocument()
  })

  it('案をそのまま名前にした結果でも、何が違うかに同じ文を 2 回並べない', async () => {
    const hint = '「傘」の段から rain の列を外した'
    view = {
      results: [
        { ...chained('r1', ['c', 'rain'], 6, 1), created_at: '2026-12-09T09:00:00+09:00' },
        { ...chained('r2', ['c'], 3, 4), title: hint },
      ],
      comparable: true,
      basis: ['problem'],
      reasons: [],
      chain: true,
      changes: [{ from: 'r1', to: 'r2', items: [hint] }],
    }
    show()
    const change = await screen.findByText(new RegExp(`${hint}。`), { selector: 'li' })
    expect(change.textContent?.split(hint)).toHaveLength(2)
    expect(change).toHaveTextContent(/^結果 1 \(.+\) → 結果 2 \(.+\): /)
    // 名前は表の見出しに出る
    expect(screen.getByRole('link', { name: hint })).toBeInTheDocument()
  })
})
