import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, ResultCheck, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// 図形の写真の仕分け (40 件のうち 34 件を四角と予測した分類の結果)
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
  sentences: ['40 件のうち 40 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['label', 'prediction', 'decision'],
} as unknown as Result

// 来店数の予測 (量の結果)
const visitors = {
  ...sorting,
  task: 'regression',
  classes: [],
  summary: {
    rows: 300,
    predicted: 300,
    skipped: 0,
    decisions: [{ decision: 'ふつう', count: 300, share: 1 }],
    values: { mean: 441.55, sum: 132463.8, min: 4.2, max: 900.2 },
  },
} as unknown as Result

const accuracy = (value: number, baseline: number): ResultCheck => ({
  metric: 'accuracy',
  value,
  baseline,
  baseline_label: '四角',
  rows: 40,
})

const error = (value: number, baseline: number): ResultCheck => ({
  metric: 'mae',
  value,
  baseline,
  baseline_label: null,
  rows: 300,
})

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

/** 要約の札の当てになるかの欄 */
async function verdictRow(): Promise<HTMLElement> {
  const card = await screen.findByRole('region', { name: '要約' })
  return within(card).getByText('確かさ').nextElementSibling as HTMLElement
}

describe('分類の結果の要約の札', () => {
  it('正解率が基準を上回れば当てになると出す', async () => {
    current = { ...sorting, check: accuracy(0.8, 0.35) }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'reliable')
    expect(row).toHaveTextContent(
      '当てになります. 正解の列と比べた正解率は 80 % (32 / 40) で, この表で最も多い答え「四角」を選んだ場合 (35 %) を上回ります.',
    )
    expect(screen.getByText('40 行のうち 34 行を四角と判断しました.')).toBeInTheDocument()
    expect(screen.getByText(/^新しい表でも同じ正解率になるか/)).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになりません')
  })

  it('正解率が基準を上回らなければ当てにならないと出し, 次の手を添える', async () => {
    current = { ...sorting, check: accuracy(0.3, 0.35) }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unreliable')
    expect(row).toHaveTextContent(
      '当てになりません. 正解の列と比べた正解率は 30 % (12 / 40) で, この表で最も多い答え「四角」を選んだ場合 (35 %) を上回りません.',
    )
    expect(
      screen.getByText('正解の付け方と使う列を見直してから, 学び直してください.'),
    ).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになります')
  })

  it('基準と同じ正解率も当てにならない', async () => {
    current = { ...sorting, check: accuracy(0.35, 0.35) }
    renderPage()
    expect(await verdictRow()).toHaveAttribute('data-verdict', 'unreliable')
  })

  it('正解の列が無ければ確かめられないと出し, 正解のある表を頼む', async () => {
    current = { ...sorting, has_target: false, check: null }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unknown')
    expect(row).toHaveTextContent('確かめられません. 渡した表に正解の列がありません.')
    expect(screen.getByText('正解のある表を渡して確かめてください.')).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになります')
    expect(row).not.toHaveTextContent('当てになりません')
  })

  it('何段も先の予測は一行ずつ比べられないので確かめられないと出す', async () => {
    current = { ...sorting, forecast: true, check: null }
    renderPage()
    expect(await verdictRow()).toHaveTextContent(
      '何段も先まで予測した結果は, 正解の列と 1 行ずつ比べられません.',
    )
  })
})

describe('分類の結果の要約の札の細部', () => {
  it('基準と同じ正解率は当てにならず, 同じでは差が無いためと添える', async () => {
    current = { ...sorting, check: accuracy(0.35, 0.35) }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveTextContent('同じでは当てにしてよい差が無いためです.')
    expect(row).not.toHaveTextContent('当てになります')
  })

  it('保留の行は最も多い判断から外し, 保留の行の数を添える', async () => {
    current = {
      ...sorting,
      summary: {
        ...sorting.summary!,
        decisions: [
          { decision: '保留', count: 20, share: 0.5 },
          { decision: '四角', count: 14, share: 0.35 },
          { decision: '丸', count: 6, share: 0.15 },
        ],
      },
      check: accuracy(0.8, 0.35),
    }
    renderPage()
    await verdictRow()
    expect(
      screen.getByText('40 行のうち 14 行を四角と判断しました (保留 20 行は正解率に数えません).'),
    ).toBeInTheDocument()
    expect(screen.queryByText(/20 行を保留と判断/)).not.toBeInTheDocument()
  })

  it('確かめを数える前に作った結果は, 数える前だと言い, 推論し直しを勧める', async () => {
    current = { ...sorting, check: null, check_counted: false }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unknown')
    expect(row).toHaveTextContent('この結果は確かめを数える前に作られました.')
    expect(screen.getByText('同じ表で推論し直すと確かめられます.')).toBeInTheDocument()
    expect(row).not.toHaveTextContent('比べられる行がありません')
  })
})

describe('量の結果の要約の札', () => {
  it('誤差が基準を下回れば当てになると出す', async () => {
    current = { ...visitors, check: error(24.54, 165.18) }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'reliable')
    expect(row).toHaveTextContent(
      '当てになります. 正解の列と比べたずれの平均は 24.54 で, この表の正解の平均を答えた場合 (165.18) を下回ります.',
    )
    expect(screen.getByText('300 行の値を予測しました (平均 441.55).')).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになりません')
  })

  it('誤差が基準を下回らなければ当てにならないと出す', async () => {
    current = { ...visitors, check: error(180, 165.18) }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unreliable')
    expect(row).toHaveTextContent('を下回りません.')
    expect(
      screen.getByText('正解の付け方と使う列を見直してから, 学び直してください.'),
    ).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになります')
  })

  it('予測の平均が無い結果は, 平均を出さない', async () => {
    current = {
      ...visitors,
      summary: { ...visitors.summary!, values: { mean: null, sum: null, min: null, max: null } },
      check: error(24.54, 165.18),
    } as unknown as Result
    renderPage()
    await verdictRow()
    expect(screen.getByText('300 行の値を予測しました.')).toBeInTheDocument()
    expect(screen.queryByText(/平均 –/)).not.toBeInTheDocument()
  })

  it('正解の列が無ければ確かめられないと出す', async () => {
    current = { ...visitors, has_target: false, check: null }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unknown')
    expect(row).toHaveTextContent('確かめられません. 渡した表に正解の列がありません.')
    expect(row).not.toHaveTextContent('当てになります')
  })

  it('正解の列があっても比べた値が無い結果は, 比べられる行が無いと出す', async () => {
    current = { ...visitors, check: null, check_counted: true }
    renderPage()
    expect(await verdictRow()).toHaveTextContent('正解の列と比べられる行がありません')
  })
})

describe('要約の札を持たない結果', () => {
  it('他のタスクの結果には出さない', async () => {
    current = { ...sorting, task: 'segmentation', check: null }
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    expect(screen.queryByRole('region', { name: '要約' })).not.toBeInTheDocument()
  })
})
