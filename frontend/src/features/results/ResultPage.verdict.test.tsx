import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Brief, Result, Rows, RunVerdict } from '../../api/types'
import { ResultList } from './ResultList'
import { ResultPage } from './ResultPage'

// 図形の写真の仕分け (40 行のうち 34 行を四角と予測した分類の結果)
const sorting = {
  id: 'r1',
  bundle: { name: '図形の仕分け', path: '/bundles/shapes' },
  bundle_id: 'b1',
  source: 'shapes.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['丸', '四角'],
  rules: {},
  summary: {
    rows: 40,
    predicted: 40,
    skipped: 0,
    decisions: [
      { decision: '四角', count: 34, share: 0.85 },
      { decision: '丸', count: 6, share: 0.15 },
    ],
  },
  sentences: ['40 件のうち 34 件を四角と判断'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: false,
  columns: ['prediction', 'decision'],
} as unknown as Result

// バックエンドが元の実験の判定にそろえた要約
const brief: Brief = {
  decided: '40 行のうち 34 行を「四角」と判断しました.',
  verdict: 'unreliable',
  reason:
    '当てになりません. 学習の評価で比べる相手を明らかに下回りました. テスト用の 12 行で正解率 41.7% (5/12). いつも「no」と答えるだけで 75.0% 当たります.',
  next: '正解の付け方と使う列を見直してから, 学び直してください.',
  points: ['学習の評価の判定は「比べる相手を明らかに下回りました」。'],
}

const bad: RunVerdict = {
  level: 'bad',
  title: '比べる相手を明らかに下回りました',
  text: 'テスト用の 12 行で正解率 41.7% (5/12). いつも「no」と答えるだけで 75.0% 当たります.',
  chance: 'この差が偶然で起きる見込み: 50 回に 1 回ほど',
  reason: null,
  split: 'test',
  rows: 12,
  p_value: 0.02,
}

const unclear: RunVerdict = {
  ...bad,
  level: 'unclear',
  title: '比べる相手と差があるとは言えません',
  text: 'テスト用の 12 行で正解率 75.0% (9/12). いつも「no」と答えるだけで 75.0% 当たります.',
  chance: 'この差が偶然で起きる見込み: 2 回に 1 回ほど',
  p_value: 0.6,
}

const unknown: RunVerdict = {
  level: 'unknown',
  title: '判定できません',
  text: null,
  chance: null,
  reason: '推論パッケージの元の学習の結果 (実験) をたどれません',
  split: null,
  rows: null,
  p_value: null,
}

let current: Result = sorting

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] } as Rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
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

describe('元の実験の判定と結論', () => {
  it('赤は結論を出さず, 判定と「承知の上で結論を見る」を出し, 押すと注意付きで結論を出す', async () => {
    current = { ...sorting, brief, experiment_verdict: bad }
    renderPage()
    const held = await screen.findByRole('region', { name: '結論はまだ出していません' })
    expect(held).toHaveTextContent('比べる相手を明らかに下回りました')
    expect(held).toHaveTextContent(bad.text as string)
    expect(held).toHaveTextContent('この差が偶然で起きる見込み: 50 回に 1 回ほど')
    expect(screen.queryByRole('region', { name: '要約' })).toBeNull()
    expect(screen.queryByRole('region', { name: '結論' })).toBeNull()
    expect(screen.queryByText('40 件のうち 34 件を四角と判断')).toBeNull()
    // 見出しの CSV と消す操作は残す
    expect(screen.getByRole('link', { name: 'CSV' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: '承知の上で結論を見る' }))
    // 承知の上で見ると, 失敗のラベルと, 学習の評価を含む理由を出す
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveAttribute('data-verdict', 'unreliable')
    expect(card).toHaveTextContent('失敗: 当てにできない')
    expect(card).toHaveTextContent('40 行のうち 34 行を「四角」と判断しました')
    expect(screen.getByRole('region', { name: 'なぜ当てにできないか' })).toHaveTextContent(
      '学習の評価の判定は「比べる相手を明らかに下回りました」。',
    )
    expect(screen.getByRole('complementary', { name: 'この結果の補足' })).toHaveTextContent(
      '学習の評価比べる相手を明らかに下回りました',
    )
    // 結論の文は「詳しく」の予測の内訳に残す
    expect(screen.getByText('40 件のうち 34 件を四角と判断')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '結論はまだ出していません' })).toBeNull()
  })

  it('黄は結論に注意を 1 行添える', async () => {
    current = { ...sorting, experiment_verdict: unclear }
    renderPage()
    expect(await screen.findByRole('region', { name: '結論' })).toBeInTheDocument()
    const note = screen.getByRole('note', { name: '判定の注意' })
    expect(note).toHaveTextContent(
      '学習の評価: 比べる相手と差があるとは言えません. テスト用の 12 行で正解率 75.0% (9/12).',
    )
    expect(screen.queryByRole('button', { name: '承知の上で結論を見る' })).toBeNull()
  })

  it('黄の学習の評価より悪いこの結果の赤をラベルに出し, 学習の評価は補足の欄に書き分ける', async () => {
    const own: Brief = {
      ...brief,
      reason: '当てになりません. 正解の列と比べた正解率は 50.0% (6 / 12) で, 基準を上回りません.',
      points: ['正解率は 50 % (12 件中 6 件)。'],
    }
    current = { ...sorting, brief: own, experiment_verdict: unclear }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveAttribute('data-verdict', 'unreliable')
    expect(screen.queryByRole('note', { name: '判定の注意' })).toBeNull()
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('比べる相手と差があるとは言えません')
  })

  it('この結果が確認できなければ, 注意のラベルを出す', async () => {
    const own: Brief = {
      ...brief,
      verdict: 'unknown',
      reason: '確認できません. 正解の列がありません.',
      points: ['渡した表に正解の列が無い。'],
    }
    current = { ...sorting, brief: own, experiment_verdict: unclear }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('注意: まだ当てにできない')
    expect(screen.getByRole('region', { name: 'なぜ当てにできないか' })).toHaveTextContent(
      '渡した表に正解の列が無い。',
    )
  })

  it.each([
    ['緑', { ...unclear, level: 'good', title: '比べる相手を上回りました' } as RunVerdict],
    ['灰', unknown],
    ['判定の無い前の API', null],
  ])('%s は今のまま結論を出す', async (_, verdict) => {
    current = { ...sorting, experiment_verdict: verdict }
    renderPage()
    expect(await screen.findByRole('region', { name: '結論' })).toBeInTheDocument()
    expect(screen.queryByRole('note', { name: '判定の注意' })).toBeNull()
    expect(screen.queryByRole('region', { name: '結論はまだ出していません' })).toBeNull()
  })
})

describe('結果の一覧の判定', () => {
  it('赤の結果は結論の文の代わりに, まだ出していないことを出す', () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList
            showBundle={false}
            results={[
              { ...sorting, experiment_verdict: bad },
              { ...sorting, id: 'r2', experiment_verdict: unknown },
            ]}
          />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(
      screen.getByText('結論はまだ出していません (学習の評価で比べる相手を明らかに下回りました)'),
    ).toBeInTheDocument()
    expect(screen.getAllByText('40 件のうち 34 件を四角と判断')).toHaveLength(1)
  })
})
