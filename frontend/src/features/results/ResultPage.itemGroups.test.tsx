import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { GroupItemKind, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const groups = [
  { group: 0, rows: 2, share: 1, year: 2012.5, hours: 2500 },
  { group: 1, rows: 0, share: 0, year: null, hours: null },
  { group: '全体', rows: 2, share: 1, year: 2012.5, hours: 2500 },
]

/** 音声, 画像, 文を公開モデルの特徴で 2 つの群に分けた結果 */
function itemResult(kind: GroupItemKind): Result {
  const id = kind === 'text' ? 'body' : 'path'
  const [first, second] = {
    audio: ['a.wav', 'b.wav'],
    image: ['a.png', 'b.png'],
    text: ['1 つ目の文', '2 つ目の文'],
  }[kind]
  return {
    id: 'r1',
    bundle: { name: 'items', path: '/bundles/items' },
    bundle_id: 'g1',
    source: '/data/items',
    created_at: '2026-01-01T00:00:00',
    task: '',
    classes: [],
    rules: {},
    summary: {
      rows: 2,
      predicted: 2,
      skipped: 0,
      k: 2,
      groups,
      representatives: [
        {
          group: 0,
          rows: [
            { row: 1, distance: 0.01, values: { [id]: second, year: 2013, hours: 3000 } },
            { row: 0, distance: 0.02, values: { [id]: first, year: 2012, hours: 2000 } },
          ],
        },
        { group: 1, rows: [] },
      ],
      stability: { k: 2, method: 'sample', repeats: 5, ari: 0.6, silhouette: 0.2, stable: false },
      far: {
        quantile: 0.99,
        rows: 1,
        groups: [
          { group: 0, rows: 1, threshold: 0.015 },
          { group: 1, rows: 0, threshold: 0.02 },
        ],
      },
    },
    brief: {
      decided: '2 件をグループに割り当てました。',
      verdict: 'unknown',
      reason: 'グループ分けには正解が無いので、正しさは確認できません。',
      next: '代表を確認してください。',
      points: ['グループ分けには正解が無いので、正しさは確認できません。'],
      headline: '2 件を 2 個のグループに分けた',
      headline_note: '最も多いのはグループ 0 で 100% です。',
    },
    sentences: [
      '2 件のうち 2 件を 2 個のグループに割り当てた。',
      '分け直すと変わることがあります。',
    ],
    overall_count: 2,
    columns: [id, 'year', 'hours', 'status', 'reason', 'group', 'distance', 'decision'],
    kind: 'group',
    role: 'group',
    output_form: 'cluster',
    column_output: false,
    artifacts: null,
    grouping: {
      k: 2,
      columns: ['year', 'hours'],
      learned: groups,
      kind,
      id,
      far: { quantile: 0.99, rows: 20, thresholds: [0.015, 0.02] },
      ...(kind === 'image' && { photos: true }),
    },
  } as unknown as Result
}

const rows: Rows = {
  total: 2,
  offset: 0,
  columns: ['index', 'path', 'year', 'hours', 'status', 'reason', 'group', 'distance'],
  rows: [2012, 2013].map((year, index) => ({
    index,
    path: `${index}.wav`,
    year,
    hours: 2000 + index,
    status: 'ok',
    reason: '',
    group: 0,
    distance: 0.01,
  })),
}

let result: Result
const representativesCall = vi.fn(() => new Promise(() => {}))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      representatives: () => representativesCall(),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
      inputUrl: (id: string, row: number) => `/api/results/${id}/inputs/${row}/file`,
      groupPhotoUrl: (id: string, path: string) => `/api/results/${id}/group-photo?path=${path}`,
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

describe('公開モデルの特徴でグループに分けた結果の画面', () => {
  it('代表の音声を結論のすぐ下に 1 回だけ出し、行の位置の音声を鳴らせる', async () => {
    result = itemResult('audio')
    renderPage()
    const card = await screen.findByRole('region', { name: 'グループの代表の音声' })
    expect(screen.getByText('音声ごとに、最も近いグループを決めました。')).toBeInTheDocument()
    const order = (a: HTMLElement, b: HTMLElement) => a.compareDocumentPosition(b)
    expect(order(screen.getByRole('region', { name: '結論' }), card)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    )
    expect(order(card, screen.getByRole('region', { name: 'グループの要約' }))).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    )
    expect(screen.getAllByRole('region', { name: /グループの代表の/ })).toHaveLength(1)
    expect(within(card).getByLabelText('グループ 0 の 1 番目の代表の音声 b.wav')).toHaveAttribute(
      'src',
      '/api/results/r1/inputs/1/file',
    )
    expect(within(card).getByLabelText('グループ 0 の 2 番目の代表の音声 a.wav')).toHaveAttribute(
      'src',
      '/api/results/r1/inputs/0/file',
    )
    expect(within(card).getByText(/聞き比べると、どんなグループかを言葉にできる/)).toBeVisible()
    expect(within(card).queryByRole('button', { name: /行を見る/ })).not.toBeInTheDocument()

    // 件数を変えたら API で求める
    expect(representativesCall).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('代表の音声の件数'), { target: { value: '5' } })
    await waitFor(() => expect(representativesCall).toHaveBeenCalled())
    expect(screen.getByText('代表の音声を求めています')).toBeInTheDocument()
  })

  it('割り当てたものを「行」でなく「件」と呼ぶ', async () => {
    result = itemResult('audio')
    renderPage()
    const far = await screen.findByRole('region', { name: 'グループの中心から遠い件' })
    expect(far).toHaveTextContent(
      '学習の 20 件について、グループの中心までの距離の 99 % 点を上限にし',
    )
    expect(
      within(far).getByRole('button', { name: 'グループ 0 の遠い件を見る' }),
    ).toHaveTextContent('件を見る')
    expect(screen.getByRole('button', { name: 'グループ 0 の件を見る' })).toBeInTheDocument()
    expect(screen.getByText('割り当てた件の数')).toBeInTheDocument()
    expect(screen.getByText('割り当て不可の件の数')).toBeInTheDocument()
    expect(screen.getByText('中心から遠い件 1 件')).toBeInTheDocument()
    expect(screen.getByText('グループに割り当てた件 (2 件)')).toBeInTheDocument()
    expect(screen.getByRole('option', { name: '中心から遠い件' })).toBeInTheDocument()
    await screen.findByRole('table', { name: /^グループに割り当てた件/ })
    expect(document.body.textContent).not.toMatch(/行/)
  })

  it('要約に安定性の列と比べる相手を出さず、行の表の年は桁を区切らない', async () => {
    result = itemResult('audio')
    renderPage()
    const summary = await screen.findByRole('table', {
      name: 'グループの要約 (グループごとの件数、割合、列の特徴と全体)',
    })
    expect(within(summary).queryByText('安定性')).not.toBeInTheDocument()
    expect(screen.getByRole('table', { name: '学習のグループの安定性' })).toHaveTextContent(
      '変わることがある',
    )
    const table = await screen.findByRole('table', {
      name: 'グループに割り当てた件 (件ごとのグループと距離)',
    })
    const body = within(table).getAllByRole('row').slice(1)
    expect(body[0]).toHaveTextContent(/2012\s*2,000$/)
    expect(body[1]).toHaveTextContent(/2013\s*2,001$/)
  })

  it('画像は縮小画像を代表に出す', async () => {
    result = itemResult('image')
    renderPage()
    expect(
      await screen.findByRole('img', { name: 'グループ 0 の 1 番目の代表の画像 b.png' }),
    ).toHaveAttribute('src', '/api/results/r1/group-photo?path=b.png')
    expect(document.querySelector('audio')).toBeNull()
  })

  it('文は文そのものを代表に出す', async () => {
    result = itemResult('text')
    renderPage()
    const card = await screen.findByRole('region', { name: 'グループの代表の文' })
    expect(within(card).getByText('2 つ目の文')).toHaveClass('whitespace-pre-wrap')
    expect(within(card).getByText(/読み比べると/)).toBeVisible()
    expect(document.querySelector('audio')).toBeNull()
  })
})
