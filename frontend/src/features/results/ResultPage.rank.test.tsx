import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import names from '../../test/names.json'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// ユーザー 3 人を 2 件ずつ並べた結果 (1 人は番号の表に無い. 正解の反応の表あり)
const result: Result = {
  id: 'r1',
  bundle: { name: 'shop', path: '/bundles/shop' },
  bundle_id: 's1',
  source: 'ユーザー 3 人',
  created_at: '2026-01-01T00:00:00',
  task: '',
  classes: [],
  rules: {},
  summary: { rows: 3, predicted: 2, skipped: 1, k: 2, excluded: true },
  sentences: [
    'ユーザー 3 人のうち 2 人に、上位 2 件のアイテムを並べた (1 人は並べられず)',
    '前に反応したアイテムは除いて並べた',
  ],
  columns: ['user', 'status', 'reason', 'rank', 'item', 'score', 'decision'],
  kind: 'rank',
  role: 'rank',
  output_form: 'ranking',
  column_output: false,
  artifacts: null,
  ranking: {
    k: 2,
    excluded: true,
    columns: { user: 'member', item: 'item_id', reaction: 'qty' },
    seen: '/data/seen.csv',
    truth: '/data/later.csv',
    metrics: { users: 2, k: 2, recall_at_k: 0.75, ndcg: 0.6131 },
  },
}

const unknown = '番号の表に無いユーザーです (学習用の反応に無いユーザーは並べられません)'

const rows: Rows = {
  total: 5,
  offset: 0,
  columns: ['index', 'user', 'status', 'reason', 'rank', 'item', 'score', 'decision'],
  rows: [
    {
      index: 0,
      user: 'u0',
      status: 'ok',
      reason: '',
      rank: 1,
      item: 'i3',
      score: 2.5,
      decision: '',
    },
    {
      index: 1,
      user: 'u0',
      status: 'ok',
      reason: '',
      rank: 2,
      item: 'i1',
      score: 1.5,
      decision: '',
    },
    {
      index: 2,
      user: '007',
      status: 'ok',
      reason: '',
      rank: 1,
      item: 'i0',
      score: 3,
      decision: '',
    },
    {
      index: 3,
      user: '007',
      status: 'ok',
      reason: '',
      rank: 2,
      item: 'i5',
      score: 1,
      decision: '',
    },
    {
      index: 4,
      user: 'nobody',
      status: 'skipped',
      reason: unknown,
      rank: null,
      item: null,
      score: null,
      decision: '予測なし',
    },
  ],
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

describe('ランキングの結果の画面', () => {
  it('ユーザーごとの上位のアイテムと点数、並べられなかった理由、Recall@K と NDCG を出す', async () => {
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
    // 要約の無い結果は, 件数の文を結論にし, 同じ文を「詳しく」の内訳にも出す
    expect(
      await screen.findAllByText(
        'ユーザー 3 人のうち 2 人に、上位 2 件のアイテムを並べた (1 人は並べられず)',
      ),
    ).toHaveLength(2)
    expect(screen.getByText('各ユーザーに、上位のアイテムを並べました。')).toBeInTheDocument()
    const more = screen.getByRole('region', { name: '詳しく' })
    expect(within(more).getByText('並べ方と評価', { selector: 'summary' })).toBeInTheDocument()
    expect(within(more).getByText('並べたアイテム (ユーザー 3 人)')).toBeInTheDocument()
    expect(screen.getByText('並べたユーザー')).toBeInTheDocument()
    expect(screen.getAllByText('並べ不可のユーザー')).toHaveLength(2)
    expect(screen.getByText('2 件')).toBeInTheDocument()

    // 評価と使った表
    expect(screen.getByText('Recall@K (上位 2 件)')).toBeInTheDocument()
    expect(screen.getByText('NDCG (上位 2 件)')).toBeInTheDocument()
    // 指標の意味の文は ML-Quest の表から引き, 名前と並べる
    const notes = screen.getByLabelText('指標の意味')
    expect(within(notes).getByText(names.metric_notes.recall_at_k)).toBeInTheDocument()
    expect(within(notes).getByText('NDCG')).toBeInTheDocument()
    expect(screen.getByText('0.750')).toBeInTheDocument()
    expect(screen.getByText('0.613')).toBeInTheDocument()
    expect(screen.getByText('/data/seen.csv')).toBeInTheDocument()
    // 評価の補足の文は「。」を重ねず, 1 つの「。」で閉じる
    const note = screen.getByText(/全員で平均した値/)
    expect(note.textContent).toContain(
      '全員で平均した値。前に反応したアイテムは正解から除いている。',
    )
    expect(note.textContent).not.toContain('。。')
    expect(screen.getByText('/data/later.csv')).toBeInTheDocument()

    // 表の見出しと状態は日本語で, 判断の列は出さない
    const table = await screen.findByRole('table', {
      name: '並べたアイテム (ユーザーごとの上位のアイテムと点数)',
    })
    const headings = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(headings).toEqual(['#', 'ユーザー', '順位', 'アイテム', '点数', '状態', '理由'])
    const body = within(table).getAllByRole('row').slice(1)
    expect(body).toHaveLength(5)
    expect(body[2]).toHaveTextContent('007')
    expect(body[0]).toHaveTextContent('並べ済み')
    expect(body[4]).toHaveTextContent('並べ不可')
    expect(body[4]).toHaveTextContent(unknown)
    expect(screen.queryByText('ok')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('判断で絞る')).not.toBeInTheDocument()
    // 結論の決め方と意思決定の欄は出さない
    expect(screen.queryByText('結論の決め方')).not.toBeInTheDocument()
    expect(screen.getByText(/ユーザーごとのアイテムの一覧を出すので/)).toBeInTheDocument()
  })
})
