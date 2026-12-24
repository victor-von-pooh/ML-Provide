import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 音声 4 件の時間の区間の結果. a.wav に 2 つの区間, b.wav に 1 つ, c.wav は読めず,
// d.wav は区間なし (表は 5 行だが, 件は 4)
const result: Result = {
  id: 'r1',
  bundle: { name: 'meeting', path: '/bundles/meeting', target: 'segments' },
  bundle_id: 's1',
  source: '/data/fresh',
  created_at: '2026-01-01T00:00:00',
  task: 'none',
  classes: ['loud', 'quiet'],
  rules: {},
  summary: {
    rows: 4,
    predicted: 3,
    skipped: 1,
    segments: 3,
    empty: 1,
    seconds: { loud: 0.15, quiet: 0.65 },
  },
  sentences: [
    '4 件のうち 3 件を推論 (1 件は推論できず)。',
    '区間は 3 個で、クラスごとの秒の合計は loud 0.15 秒、quiet 0.65 秒。',
  ],
  overall_count: 2,
  columns: ['path', 'duration', 'status', 'reason', 'item', 'start', 'end', 'label', 'score'],
  input_columns: ['path', 'duration'],
  kind: 'audio',
  role: 'predict',
  output_form: 'segments',
  column_output: false,
  artifacts: null,
  segments: { classes: ['loud', 'quiet'], step: 0.01, threshold: 0.9, min_seconds: 0.1 },
  brief: {
    decided: '3 件を推論し、区間を 3 個見つけました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '出力が列でないので、正解の列と比べていません。',
    next: '出力を見て、思った形になっているかを確認してください。',
    points: ['出力が列でないので、正解の列と比べていません。'],
    headline: '3 件を推論し、区間を 3 個見つけた',
    headline_note:
      'クラスごとの秒の合計は loud 0.15 秒、quiet 0.65 秒。区間が 1 つも無かったのは 1 件。推論しなかったのは 1 件。',
  },
}

const broken = '音声を読めませんでした。'

/** 区間の表の 1 行 */
function row(
  index: number,
  path: string,
  item: number,
  segment: [number, number, string, number] | null,
  status = 'ok',
) {
  return {
    index,
    path,
    duration: 0.4,
    status,
    reason: status === 'ok' ? '' : broken,
    item,
    start: segment?.[0] ?? null,
    end: segment?.[1] ?? null,
    label: segment?.[2] ?? null,
    score: segment?.[3] ?? null,
    decision: status === 'ok' ? '' : '予測なし',
  }
}

const rows: Rows = {
  total: 5,
  offset: 0,
  columns: [
    'index',
    'path',
    'duration',
    'status',
    'reason',
    'item',
    'start',
    'end',
    'label',
    'score',
    'decision',
  ],
  rows: [
    row(0, 'a.wav', 0, [0, 0.15, 'loud', 0.99995]),
    row(1, 'a.wav', 0, [0.15, 0.4, 'quiet', 0.99995]),
    row(2, 'b.wav', 1, [0, 0.4, 'quiet', 0.99995]),
    row(3, 'c.wav', 2, null, 'skipped'),
    row(4, 'd.wav', 3, null),
  ],
  sort: null,
  title_column: null,
  titles: [null, null, null, null, null],
}

// 画面に渡す結果 (テストごとに差し替える)
let shown: Result = result

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を描く */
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

describe('時間の区間の結果の画面', () => {
  afterEach(() => {
    shown = result
  })

  it('件で数えた結論、クラスごとの秒の合計、区間の表、区間の無い件を出す', async () => {
    renderPage()
    // 結論は区間の行でなく件で数え, 補足にクラスごとの秒の合計と区間の無い件
    expect(await screen.findByText('3 件を推論し、区間を 3 個見つけた')).toBeInTheDocument()
    expect(
      screen.getByText(
        'クラスごとの秒の合計は loud 0.15 秒、quiet 0.65 秒。区間が 1 つも無かったのは 1 件。推論しなかったのは 1 件。',
      ),
    ).toBeInTheDocument()
    expect(screen.getByText('音声ごとに、時間の区間を探しました。')).toBeInTheDocument()

    // 件数の札は件で数え, 4 つ目は見つけた区間
    const more = screen.getByRole('region', { name: '詳しく' })
    expect(within(more).getByText('件')).toBeInTheDocument()
    expect(within(more).getByText('推論した件の数')).toBeInTheDocument()
    expect(within(more).getByText('推論しなかった件の数')).toBeInTheDocument()
    expect(within(more).getByText('見つけた区間')).toBeInTheDocument()
    expect(within(more).getByText('3 個')).toBeInTheDocument()
    expect(within(more).getByText('区間が無かった件 1 件')).toBeInTheDocument()
    expect(within(more).getByText('時間の区間の表 (4 件、区間 3 個)')).toBeInTheDocument()

    // クラスごとの区間の秒の合計 (推論パッケージのクラスの順)
    const seconds = within(more).getByRole('table', { name: 'クラスごとの区間の秒の合計' })
    const lines = within(seconds)
      .getAllByRole('row')
      .slice(1)
      .map((line) => line.textContent)
    expect(lines).toEqual(['loud0.15 秒', 'quiet0.65 秒'])
    expect(within(more).getByText(/区間が 1 つも無かった件は 1 件/)).toBeInTheDocument()

    // 区間の表: 見出しは日本語で, 判断の列は出さない. 区間の無い件は「区間なし」
    const table = await screen.findByRole('table', {
      name: '時間の区間の表 (件ごとの区間の始まり、終わり、ラベル、確率)',
    })
    const headings = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(headings).toEqual([
      '#',
      '件',
      '始まり (秒)',
      '終わり (秒)',
      'ラベル',
      '確率',
      '状態',
      '理由',
      'path',
      'duration',
    ])
    const body = within(table).getAllByRole('row').slice(1)
    expect(body).toHaveLength(5)
    expect(body[1]).toHaveTextContent('quiet')
    expect(body[1]).toHaveTextContent('1.000')
    expect(body[3]).toHaveTextContent(broken)
    expect(body[3]).not.toHaveTextContent('区間なし')
    expect(body[4]).toHaveTextContent('区間なし')
    expect(screen.getByText(/区間が無かった件は、ラベルの列に「区間なし」/)).toBeInTheDocument()
    // 区間に戻した決め方はクラスごとの区間のカードに 1 度だけ
    expect(screen.getAllByText(/確率 0.9 以上の刻みが続く所を区間にし/)).toHaveLength(1)
    expect(screen.queryByLabelText('判断で絞る')).not.toBeInTheDocument()
    // 結論の決め方と意思決定の欄は出さない
    expect(screen.queryByText('結論の決め方')).not.toBeInTheDocument()
  })

  it('区間の無い件の数を持たない結果では、その数を言わない', async () => {
    // 結論の summary に empty の無い結果 (区間の数とクラスごとの秒の合計はある)
    shown = {
      ...result,
      summary: {
        rows: 4,
        predicted: 3,
        skipped: 1,
        segments: 3,
        seconds: { loud: 0.15, quiet: 0.65 },
      },
      brief: result.brief && {
        ...result.brief,
        headline_note:
          'クラスごとの秒の合計は loud 0.15 秒、quiet 0.65 秒。推論しなかったのは 1 件。',
      },
    }
    renderPage()
    const more = await screen.findByRole('region', { name: '詳しく' })
    expect(within(more).getByText('見つけた区間')).toBeInTheDocument()
    expect(within(more).getByText('3 個')).toBeInTheDocument()
    expect(within(more).queryByText(/区間が無かった件/)).not.toBeInTheDocument()
    expect(
      within(more).getByText(
        /^見つけた区間は 3 個。同じクラスの重なる区間は 1 つにつないで秒を数える。$/,
      ),
    ).toBeInTheDocument()
    expect(within(more).queryByText(/区間が 1 つも無かった件は/)).not.toBeInTheDocument()
  })
})
