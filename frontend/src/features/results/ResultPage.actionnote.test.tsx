import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 傘の課題の結果 (雨の確率が低くても, 見逃しの損が大きいので傘を持っていく行がある)
const umbrella = {
  id: 'r1',
  bundle: { name: '傘', path: '/bundles/umbrella' },
  bundle_id: 'u1',
  source: '/data/tokyo.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['0', '1'],
  rules: {},
  summary: { rows: 1, predicted: 1, skipped: 0 },
  sentences: ['1 件のうち 1 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  columns: ['date', 'status', 'prediction', 'p:0', 'p:1', 'decision', 'action'],
  input_columns: ['date'],
  problem_terms: { verb: '傘を持っていく', negative: '傘を持っていかない' },
  decision: {
    decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1 },
    summary: { rows: 1, acting: 1 },
    sentences: [],
    notes: [],
  },
} as unknown as Result

const rows: Rows = {
  total: 1,
  offset: 0,
  columns: ['index', 'date', 'status', 'reason', 'prediction', 'p:0', 'p:1', 'decision', 'action'],
  rows: [
    {
      index: 0,
      date: '2025-12-22',
      status: 'ok',
      reason: '',
      prediction: '0',
      'p:0': 0.7,
      'p:1': 0.3,
      decision: '0',
      action: true,
    },
  ],
}

/** 推論パッケージ (正解の列の数を変える) */
function bundleOf(targets: string[]): Bundle {
  return {
    id: 'u1',
    name: '傘',
    path: '/bundles/umbrella',
    ok: true,
    error: null,
    description: {
      kind: 'table',
      task: 'classification',
      target: targets[0],
      targets,
      classes: ['0', '1'],
      features: [],
      forecastable: false,
      output: { form: 'class' },
      column_output: true,
    },
  } as unknown as Bundle
}

let shown: Result = umbrella
let rowsShown: Rows = rows
// 前提を変えて試した決め直し (傘を持っていく日が 1 日から 0 日に変わる)
const decideTrial = vi.fn()
let bundle: Bundle = bundleOf(['rain'])

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.resolve(bundle),
      rows: () => Promise.resolve(rowsShown),
      decideTrial: (...args: unknown[]) => decideTrial(...args),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

beforeEach(() => {
  shown = umbrella
  rowsShown = rows
  bundle = bundleOf(['rain'])
  decideTrial.mockReset()
  decideTrial.mockImplementation((_id: string, decision: Record<string, unknown>) =>
    Promise.resolve({
      decision: {
        decision: { type: 'triage', ...decision },
        summary: { rows: 1, acting: 0 },
        sentences: [],
        notes: [],
      },
    }),
  )
})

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

const NOTE = /迷ったら、上の結論と同じ決め方の「行動」の列を見る。/
const TRIED =
  /前提を変えて試している間も、表の「行動」は、動かす前の前提で決めた答えのまま。試した前提での答えは、上の結論と「前提を変えて試す」に出ている。/

describe('予測と判断の表の上の、どの列を見るかの文', () => {
  it('行動、予測、判断の列を # と状態の次に置き、見出しのまとまりで入力の列と分ける', async () => {
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(heads.slice(1, 6)).toEqual(['#', '状態', '行動', '予測', '判断'])
    expect(heads.at(-1)).toBe('date')
    // まとまりの見出しは見た目だけで, 列の見出しの数を変えない
    const band = table.querySelector('thead tr[aria-hidden="true"]')
    expect(band).toHaveTextContent('予測と判断入れたデータ')
  })

  it('input_columns を持たない古い結果は、見出しのまとまりを出さない', async () => {
    shown = { ...umbrella, input_columns: undefined } as unknown as Result
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    expect(within(table).getByRole('columnheader', { name: '行動' })).toBeInTheDocument()
    expect(table.querySelector('thead tr[aria-hidden="true"]')).toBeNull()
    // クラスの言い方と, 中身の無い理由の列を出さない決まりは, 古い結果でも同じ
    const cells = within(table)
      .getAllByRole('cell')
      .map((cell) => cell.textContent)
    expect(cells).toContain('0 (傘を持っていく必要が無い)')
    expect(within(table).queryByRole('columnheader', { name: '理由' })).toBeNull()
  })

  it('予測と判断の値に、確率の列の見出しと同じ言葉を括弧で添える', async () => {
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    const cells = within(table)
      .getAllByRole('cell')
      .map((cell) => cell.textContent)
    expect(cells[heads.indexOf('予測')]).toBe('0 (傘を持っていく必要が無い)')
    expect(cells[heads.indexOf('判断')]).toBe('0 (傘を持っていく必要が無い)')
    // 行動の列は行動の言い方のまま
    expect(cells[heads.indexOf('行動')]).toBe('傘を持っていく')
  })

  it('「実際」の値にも予測と同じ言葉を添え、値が無い行は「-」のまま出す', async () => {
    shown = {
      ...umbrella,
      summary: { rows: 2, predicted: 2, skipped: 0 },
      columns: [...(umbrella.columns ?? []), 'actual'],
      ahead: { horizon: 3, time: 'date', freq: '1D', target: 'rain', others: [] },
    } as unknown as Result
    const base = rows.rows[0]!
    rowsShown = {
      ...rows,
      total: 2,
      columns: [...rows.columns, 'actual'],
      rows: [
        { ...base, actual: 1 },
        { ...base, index: 1, date: '2025-12-23', actual: null },
      ],
    }
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    const [first, second] = within(table).getAllByRole('row').slice(-2)
    const cellsOf = (row: HTMLElement | undefined) =>
      within(row!)
        .getAllByRole('cell')
        .map((cell) => cell.textContent)
    // 数値の 1 で返ってきた実際の値も, 予測と同じ言い方になる
    expect(cellsOf(first)[heads.indexOf('実際')]).toBe('1 (傘を持っていく必要がある)')
    expect(cellsOf(first)[heads.indexOf('予測')]).toBe('0 (傘を持っていく必要が無い)')
    // 実際がまだ無い行は「-」のまま
    expect(cellsOf(second)[heads.indexOf('実際')]).toBe('-')
  })

  it('答え合わせの無い結果では、使う人のデータの actual の列に言葉を添えない', async () => {
    // input_columns の無い古い結果では, 使う人の actual の列も結果の側に並ぶ
    shown = {
      ...umbrella,
      input_columns: undefined,
      columns: [...(umbrella.columns ?? []), 'actual'],
    } as unknown as Result
    rowsShown = {
      ...rows,
      columns: [...rows.columns, 'actual'],
      rows: [{ ...rows.rows[0]!, actual: 1 }],
    }
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const cells = within(table)
      .getAllByRole('cell')
      .map((cell) => cell.textContent)
    expect(cells).toContain('1')
    expect(cells).not.toContain('1 (傘を持っていく必要がある)')
  })

  it('予測しなかった行が無い結果は、理由の列を出さない', async () => {
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    expect(within(table).queryByRole('columnheader', { name: '理由' })).toBeNull()
  })

  it('予測しなかった行がある結果は、今のページの理由が空でも理由の列を出す', async () => {
    shown = { ...umbrella, summary: { rows: 2, predicted: 1, skipped: 1 } } as unknown as Result
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    expect(within(table).getByRole('columnheader', { name: '理由' })).toBeInTheDocument()
  })

  it('振り分けの結果は、見る列と確率が低くても行動する理由を出し、確率の列を課題の言葉で出す', async () => {
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(await screen.findByText(NOTE)).toHaveTextContent(
      '確率が低くても見逃しの損が大きければ「傘を持っていく」になる。',
    )
    expect(
      screen.getByRole('columnheader', { name: '傘を持っていく必要がある確率' }),
    ).toBeInTheDocument()
    // 結論の決め方の欄は、変わるのが「判断」の列だけだと言う
    expect(
      screen.getByText(
        'ここで変わるのは、下の「予測と判断の表」の「判断」の列だけ。結論と「行動」の列は、見逃しと空振りの損で決めているので変わらない。',
      ),
    ).toBeInTheDocument()
  })

  it('前提を変えて試している間は、表の「行動」が動かす前の前提のままだと言い、戻すと元の文に戻る', async () => {
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(await screen.findByText(NOTE)).toBeInTheDocument()
    expect(screen.queryByText(TRIED)).not.toBeInTheDocument()

    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getAllByRole('slider')[0]!, { target: { value: '15' } })
    expect(await screen.findByText(TRIED)).toHaveTextContent(
      '確率が低くても見逃しの損が大きければ「傘を持っていく」になる。',
    )
    expect(screen.queryByText(NOTE)).not.toBeInTheDocument()

    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(screen.queryByText(TRIED)).not.toBeInTheDocument())
    expect(screen.getByText(NOTE)).toBeInTheDocument()
  })

  it('正解の列が複数の結果は、結論の決め方の欄が無いので出さない', async () => {
    bundle = bundleOf(['rain', 'temp'])
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(screen.queryByText(NOTE)).not.toBeInTheDocument()
  })

  it('効果を確率の差で渡した選ぶ型は、予測が確率の高いクラスと結び付かないので出さない', async () => {
    shown = {
      ...umbrella,
      decision: {
        ...umbrella.decision!,
        decision: { type: 'select', positive: '1', effect_kind: 'uplift', value: 10, cost: 1 },
      },
    }
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(screen.queryByText(NOTE)).not.toBeInTheDocument()
  })
})
