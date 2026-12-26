import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Brief, Result, Rows } from '../../api/types'
import { StageContext, type StageValue } from '../../lib/stage'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 来店数の予測 (300 件の値を予測した回帰の結果)
const visitors = {
  id: 'r1',
  bundle: { name: '来店数', path: '/bundles/visitors' },
  bundle_id: 'b1',
  source: 'visitors.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'regression',
  classes: [],
  rules: {},
  summary: {
    rows: 300,
    predicted: 300,
    skipped: 0,
    decisions: [{ decision: 'ふつう', count: 300, share: 1 }],
    values: { mean: 441.55, sum: 132463.8, min: 4.2, max: 900.2 },
  },
  sentences: ['300 件のうち 300 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'value',
  column_output: true,
  has_target: true,
  columns: ['visitors', 'prediction', 'decision'],
} as unknown as Result

// バックエンドが決めた要約
const reliable: Brief = {
  decided: '300 行の値を予測しました (平均 441.55)。',
  verdict: 'reliable',
  reason:
    '当てになります。正解の列と比べた MAE は 24.54 で、この表の正解の平均を答えた場合 (165.18) を下回ります。',
  next: '新しい表でも同じずれになるか確認してから使ってください。',
  points: [
    'MAE は 24.54。',
    'いつも正解の平均を答えると、MAE は 165.18 になる。',
    'いつも平均を答えるより、ずれが小さい。',
  ],
  headline: '予測の平均は 441.6',
  headline_note: '300 件の値を予測した。範囲は 4.2 から 900.2。',
}

let current: Result = visitors
let targets: string[] = []

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () =>
        Promise.resolve({
          id: 'b1',
          name: '来店数',
          path: '/bundles/visitors',
          ok: true,
          error: null,
          description: {
            kind: 'table',
            task: current.task,
            target: targets[0] ?? 'visitors',
            targets,
            classes: [],
            features: [],
            forecastable: false,
            output: { form: 'value' },
            column_output: true,
          },
        }),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] } as Rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

function renderPage(stage?: StageValue) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const page = (
    <MemoryRouter initialEntries={['/results/r1']}>
      <Routes>
        <Route path="/results/:id" element={<ResultPage />} />
      </Routes>
    </MemoryRouter>
  )
  render(
    <QueryClientProvider client={client}>
      {stage ? <StageContext.Provider value={stage}>{page}</StageContext.Provider> : page}
    </QueryClientProvider>,
  )
}

describe('量の結果の結論、理由、前提', () => {
  beforeEach(() => {
    targets = []
  })

  it('回帰の結果は予測の平均を結論にし、理由、何をするか、詳しくの順に並べる', async () => {
    current = { ...visitors, brief: reliable }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveTextContent('この結果: 良い')
    expect(card).toHaveTextContent('予測の平均は 441.6')
    expect(card).toHaveTextContent('300 件の値を予測した。範囲は 4.2 から 900.2。')
    expect(screen.getByText('予測から、行ごとの値を出しました。')).toBeInTheDocument()
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(within(reasons).getAllByRole('listitem')).toHaveLength(3)
    // 意思決定が無い量の結果は, 量を決める案内
    const premise = screen.getByRole('region', { name: '何をするか' })
    expect(premise).toHaveTextContent('足りない時と余った時の損を書くと、行ごとの量を決めます。')
    // 要約のカードは出さず, 表は「詳しく」に畳み, 決め直しは「調整する」に置く
    expect(screen.queryByRole('region', { name: '要約' })).toBeNull()
    const adjust = screen.getByRole('region', { name: '調整する' })
    expect(within(adjust).getByText('意思決定 (だから何をするか)')).toBeInTheDocument()
    const more = screen.getByRole('region', { name: '詳しく' })
    expect(within(more).getByText('予測と判断の表 (300 件)')).toBeInTheDocument()
    expect(within(more).getByText('予測誤差の確認')).toBeInTheDocument()
    for (const details of Array.from(more.querySelectorAll('details')))
      expect(details.open).toBe(false)
  })

  it('意思決定しないと答えた問題の量の結果は、損を書くよう勧めない', async () => {
    current = {
      ...visitors,
      brief: reliable,
      problem_info: { id: 'p1', name: '来店数', pain: null, decision: 'none' },
    }
    renderPage()
    const premise = await screen.findByRole('region', { name: '何をするか' })
    expect(premise).toHaveTextContent(
      '問題の設定で、意思決定はしないと答えました。予測を見て人が決めます。',
    )
    expect(premise).not.toHaveTextContent('損を書くと')
    // 損を書くよう勧めるボタンは出さず, 問題の設定で型を選び直すよう案内する
    expect(within(premise).queryByRole('button', { name: '前提を決めて試す' })).toBeNull()
    expect(premise).toHaveTextContent(
      '損得で決めたいときは、問題の設定で意思決定の型を選び直してください。',
    )
    // 単独の起動では移る先の段階が無いので, 問題の設定を開くボタンは出さない
    expect(within(premise).queryByRole('button', { name: '問題の設定を開く' })).toBeNull()
  })

  it.each(['build', 'learn'])(
    '損得を聞かない課題 (%s) の結果は、意思決定しないと答えたとは言わずに課題の種類を案内する',
    async (kind) => {
      current = {
        ...visitors,
        brief: reliable,
        problem_info: { id: 'p1', name: '来店数', kind, pain: null, decision: 'none' },
      }
      renderPage()
      const premise = await screen.findByRole('region', { name: '何をするか' })
      expect(premise).toHaveTextContent('この課題では行動を決めません。予測をそのまま使います。')
      expect(premise).toHaveTextContent(
        '損得で決めたいときは、問題の設定で課題の種類を「出力を使って何かを決める」に変えてください。',
      )
      expect(premise).not.toHaveTextContent('答えました')
      expect(premise).not.toHaveTextContent('損を書くと')
      expect(within(premise).queryByRole('button', { name: '前提を決めて試す' })).toBeNull()
    },
  )

  it('ML-Studio の下では、意思決定しないと答えた問題の設定の段階へ移れる', async () => {
    current = {
      ...visitors,
      brief: reliable,
      problem_info: { id: 'p1', name: '来店数', pain: null, decision: 'none' },
    }
    const onProjectChange = vi.fn()
    const onStageChange = vi.fn()
    renderPage({
      project: 'p1',
      onProjectChange,
      embedded: true,
      onStageChange,
      onProgressChange: () => {},
    })
    const premise = await screen.findByRole('region', { name: '何をするか' })
    expect(within(premise).queryByRole('button', { name: '前提を決めて試す' })).toBeNull()
    fireEvent.click(within(premise).getByRole('button', { name: '問題の設定を開く' }))
    expect(onProjectChange).toHaveBeenCalledWith('p1')
    expect(onStageChange).toHaveBeenCalledWith('problem')
  })

  it('保存場所の外の問題では、ML-Studio の下でも問題の設定を開くボタンを出さない', async () => {
    current = {
      ...visitors,
      brief: reliable,
      problem_info: { id: null, name: '来店数', pain: null, decision: 'none' },
    }
    renderPage({
      project: null,
      onProjectChange: () => {},
      embedded: true,
      onStageChange: () => {},
      onProgressChange: () => {},
    })
    const premise = await screen.findByRole('region', { name: '何をするか' })
    expect(premise).toHaveTextContent(
      '損得で決めたいときは、問題の設定で意思決定の型を選び直してください。',
    )
    expect(within(premise).queryByRole('button', { name: '問題の設定を開く' })).toBeNull()
  })

  it('時系列の結果も同じ並びで、判定できなければ判定できないのラベルを出す', async () => {
    current = {
      ...visitors,
      task: 'forecasting',
      kind: 'timeseries',
      brief: {
        ...reliable,
        verdict: 'unknown',
        level: 'unknown',
        reason: '渡した表に正解の列がありません。',
        points: ['渡した表に正解の列が無い。'],
        headline: '予測の平均は 441.6',
        headline_note: '300 件の先の値を予測した。',
      },
    }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveTextContent('この結果: 判定できない')
    expect(card).toHaveTextContent('300 件の先の値を予測した。')
    expect(screen.getByRole('region', { name: 'なぜ判定できないか' })).toHaveTextContent(
      '渡した表に正解の列が無い。',
    )
  })

  it('正解の列が複数の結果は、予測した列を結論に並べ、前提のカードを出さない', async () => {
    targets = ['降水量', '平均気温']
    current = { ...visitors, task: 'forecasting', brief: reliable }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(await within(card).findByText('300 件で、降水量、平均気温を予測した')).toBeVisible()
    expect(card).not.toHaveTextContent('予測の平均は')
    expect(screen.queryByRole('region', { name: '何をするか' })).toBeNull()
    const adjust = screen.getByRole('region', { name: '調整する' })
    expect(within(adjust).queryByText('意思決定 (だから何をするか)')).toBeNull()
    expect(within(adjust).queryByText('結論の決め方')).toBeNull()
  })

  it('英数字で終わる列の名前は、「を」の前に空白を入れる', async () => {
    targets = ['temp', 'pressure']
    current = { ...visitors, task: 'forecasting', brief: reliable }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(await within(card).findByText('300 件で、temp、pressure を予測した')).toBeVisible()
  })
})
