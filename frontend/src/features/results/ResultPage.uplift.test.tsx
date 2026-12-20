import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import type { Result, Rows, TreatedRows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 4 行のうち 3 行の効果を見積もり, 上位 2 行に配った結果
const train = {
  rows: 200,
  mean: 0.36,
  min: -0.3,
  p10: -0.02,
  p50: 0.32,
  p90: 0.83,
  max: 0.97,
  positive: 0.89,
}
const result = {
  id: 'r1',
  bundle: { name: 'coupons', path: '/bundles/coupons' },
  bundle_id: 'u1',
  source: '/data/customers.csv',
  created_at: '2026-01-01T00:00:00',
  task: '',
  classes: [],
  rules: {},
  summary: {
    rows: 4,
    predicted: 3,
    skipped: 1,
    outcome: 'binary',
    id: 'customer_id',
    distribution: {
      mean: 0.4,
      min: -0.1,
      p10: 0.0,
      p50: 0.5,
      p90: 0.7,
      max: 0.75,
      positive: 0.667,
    },
    train,
    top_k: { k: 0.3, rows: 1, mean: 0.75, lowest: 0.75 },
    top: [
      { row: 2, id: 'c12', effect: 0.75, treated: 0.9, control: 0.15 },
      { row: 0, id: 'c10', effect: 0.5, treated: 0.7, control: 0.2 },
      { row: 3, id: 'c13', effect: -0.1, treated: 0.1, control: 0.2 },
    ],
    evaluations: {
      valid: {
        rows: 100,
        treated: 48,
        control: 52,
        k: 0.3,
        qini: 0.139,
        uplift_at_k: 0.402,
        effect: 0.327,
        estimated: 0.377,
      },
      test: {
        rows: 100,
        treated: 50,
        control: 50,
        k: 0.3,
        qini: 0.2,
        uplift_at_k: 0.3,
        effect: 0.3,
        estimated: 0.35,
      },
    },
    measured: {
      rows: 3,
      treated: 2,
      control: 1,
      excluded: 0,
      k: 0.3,
      qini: 0.5,
      uplift_at_k: null,
      effect: 0.2,
    },
  },
  sentences: [
    '4 行のうち 3 行の効果 (処置したときの結果 − しないときの結果。確率の差) を見積もった (1 行は出せず)',
  ],
  overall_count: 1,
  columns: [
    'customer_id',
    'status',
    'reason',
    'effect',
    'treated',
    'control',
    'rank',
    'decision',
    'action',
  ],
  kind: 'uplift',
  role: 'effect',
  output_form: 'effect',
  column_output: false,
  artifacts: null,
  uplift: {
    outcome: 'binary',
    k: 0.3,
    learner: 't_learner',
    curves: {
      valid: { rows: [0, 50, 100], fraction: [0, 0.5, 1], qini: [0, 20, 32], random: [0, 16, 32] },
    },
    measured_interval: {
      low: -0.12,
      high: 0.8,
      level: 0.95,
      draws: 1000,
      seed: 0,
      method: 'percentile',
      verdict: 'chance',
    },
  },
  decision: {
    decision: { type: 'treat', budget: 2 },
    summary: {
      rows: 3,
      acted: 2,
      budget: 2,
      lowest: 0.5,
      gain: 1.25,
      left_positive: 0,
      nonpositive: 0,
    },
    sentences: [
      '効果は処置したときとしないときの 2 つの予測の差の見積もりで、処置を無作為に配った記録を前提にしている',
      '効果の高い順に 2 件に配る (配る数の上限 2 件)。配る行の効果は 0.5 以上で、効果の和は 1.25 (見積もりで増える結果)',
    ],
    notes: [
      '効果は処置したときとしないときの 2 つの予測の差の見積もりで、処置を無作為に配った記録を前提にしている',
    ],
  },
} as unknown as Result

// S-learner の推論パッケージの結果 (効果の決め方だけが違う)
const single = { ...result, uplift: { ...result.uplift!, learner: 's_learner' } } as Result
let shown: Result = result

const rows: Rows = { total: 0, offset: 0, columns: ['index'], rows: [] }
const treated = vi.fn((_id: string, offset: number, _limit: number): Promise<TreatedRows> =>
  Promise.resolve({
    id: 'customer_id',
    budget: 2,
    total: 2,
    offset,
    rows: [
      { row: 2, id: 'c12', rank: 1, effect: 0.75, treated: 0.9, control: 0.15 },
      { row: 0, id: 10234, rank: 2, effect: 0.5, treated: 0.7, control: 0.2 },
    ],
  }),
)

// 推論パッケージが残っているか (残っていれば, 前提を直すボタンで推論パッケージの画面へ移れる)
let bundleAlive = false

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () =>
        bundleAlive
          ? Promise.resolve({ id: 'b1', name: 'coupons' })
          : Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      treated: (id: string, offset: number, limit: number) => treated(id, offset, limit),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 移った先の推論パッケージの画面の代わりに, 渡された state を出す */
function BundleState() {
  const location = useLocation()
  return <p>推論パッケージの画面 {JSON.stringify(location.state)}</p>
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/results/r1']}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
          <Route path="/bundles/:id" element={<BundleState />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('効果の結果の画面', () => {
  beforeEach(() => {
    shown = result
    treated.mockClear()
  })

  it('言葉の説明、効果の分布、実験の評価と曲線、上位の行、配る行を出し、列の出力だけの欄を出さない', async () => {
    renderPage()
    // 結論に初めて出る言葉の説明
    const glossary = await screen.findByLabelText('言葉の説明')
    expect(glossary).toHaveTextContent(/効果は処置したとき .* \(確率の差\)/)
    expect(glossary).toHaveTextContent('処置群は、学習の記録で処置した行')
    expect(glossary).toHaveTextContent('処置群と対照群の 2 つの予測の差 (T-learner)')
    expect(glossary).toHaveTextContent('Qini 曲線は')
    // Qini 係数の見出しには表の向きを添える
    expect(glossary).toHaveTextContent('Qini 曲線と Qini 係数 (大きいほど良い)')
    expect(glossary).toHaveTextContent('上位 30 % の効果の差')
    expect(glossary).toHaveTextContent('無作為に配った記録を前提にした見積もり')

    const distribution = screen.getByRole('table', { name: /^効果の分布/ })
    const [, found, learned] = within(distribution).getAllByRole('row')
    expect(found).toHaveTextContent('新しい行 (3 行)')
    expect(found).toHaveTextContent('66.7 %')
    expect(learned).toHaveTextContent('学習用の行 (200 行)')
    expect(screen.getByText(/^効果の高い上位 30 % \(1 行\):/)).toBeInTheDocument()

    const evaluations = screen.getByRole('table', { name: /^実験の評価/ })
    expect(within(evaluations).getAllByRole('row')[1]).toHaveTextContent('0.139')
    expect(within(evaluations).getAllByRole('columnheader')[4]).toHaveTextContent(
      'Qini 係数 (大きいほど良い)',
    )
    expect(screen.getByRole('img', { name: /^検証用の Qini 曲線/ })).toBeInTheDocument()
    expect(screen.getByText('渡した表の処置と結果で数え直した評価')).toBeInTheDocument()
    // 数え直した Qini 係数の信頼区間と, 0 を含むときの偶然の範囲の文
    expect(screen.getByText(/^Qini 係数の 95 % 信頼区間は/)).toHaveTextContent(
      'Qini 係数の 95 % 信頼区間は -0.120 〜 0.800 (ブートストラップ 1,000 回)。' +
        '区間が 0 を含むので、でたらめに配る場合との差は偶然の範囲に収まる。',
    )

    const top = screen.getByRole('table', { name: /^効果の上位の行/ })
    expect(within(top).getAllByRole('row')).toHaveLength(4)
    expect(within(top).getAllByRole('row')[1]).toHaveTextContent('c12')

    const list = await screen.findByRole('table', { name: /^配る行/ })
    expect(within(list).getAllByRole('row')).toHaveLength(3)
    expect(within(list).getAllByRole('row')[1]).toHaveTextContent('c12')
    // 数の行の id も桁区切りを付けずにそのまま
    expect(within(list).getAllByRole('row')[2]).toHaveTextContent('10234')
    expect(within(list).getAllByRole('row')[2]).not.toHaveTextContent('10,234')
    expect(treated).toHaveBeenCalledWith('r1', 0, 100)
    expect(screen.getByText(/効果の高い順に 2 件に配る/)).toBeInTheDocument()
    expect(screen.getByText('効果を見積もった行の数')).toBeInTheDocument()
    expect(screen.getByText('上限 2 件')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: '結論の決め方を変える' })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /意思決定/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: '人の確認' })).not.toBeInTheDocument()
  })

  it('S-learner の推論パッケージの結果は言葉の説明に効果の決め方と予測の出し方を出す', async () => {
    shown = single
    renderPage()
    const glossary = await screen.findByLabelText('言葉の説明')
    expect(glossary).toHaveTextContent('処置の列を入力の終わりに足した 1 つの予測の差 (S-learner)')
    expect(glossary).toHaveTextContent('処置の列を 1 に、しないときの予測は 0 にして')
    expect(glossary).not.toHaveTextContent('T-learner')
    expect(await screen.findByRole('table', { name: /^配る行/ })).toBeInTheDocument()
  })

  it('効果の決め方をコピーしていない結果は言葉の説明に決め方を出さない', async () => {
    shown = { ...result, uplift: { ...result.uplift!, learner: undefined } } as Result
    renderPage()
    const glossary = await screen.findByLabelText('言葉の説明')
    expect(glossary).not.toHaveTextContent('効果の決め方')
  })

  it('曲線の図は矢印のキーで点を選ぶと値を出し、表でも読める', async () => {
    renderPage()
    const chart = await screen.findByRole('img', { name: /^検証用の Qini 曲線/ })
    fireEvent.keyDown(chart, { key: 'ArrowRight' })
    fireEvent.keyDown(chart, { key: 'ArrowRight' })
    await waitFor(() => expect(screen.getByText(/上位 50 % \(50 行\)/)).toBeInTheDocument())
    const values = screen.getByRole('table', { name: '検証用の Qini 曲線の値', hidden: true })
    expect(within(values).getAllByRole('row', { hidden: true })).toHaveLength(4)
  })
})

/** 要約のバッジの当てになるかの欄 */
describe('効果の結果の結論、理由、前提', () => {
  afterEach(() => {
    bundleAlive = false
  })

  beforeEach(() => {
    // バックエンドが決めた要約 (判定は ML-Provide のバックエンドの 1 か所)
    shown = {
      ...result,
      brief: {
        decided: '効果の高い 2 行に配る案です。',
        verdict: 'reliable',
        reason:
          '当てになります。分けて残した行で確認すると、でたらめに配るより良い結果でした、渡した表で数え直しても同じでした。',
        next: '配る前に少数の人で試験をして、実際の効果を確認してください。',
        points: [
          '分けて残した行では、でたらめに配るより良い。',
          '渡した表で数え直すと、でたらめに配るより良い。',
        ],
        headline: '効果の高い 2 件に配る',
        headline_note: '配る数の上限は 2 件。効果が 0 より大きい行は 66.7%。',
      },
    } as Result
  })

  it('結論のカードに配る件数を出し、専門の語と表を「詳しく」に畳む', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveTextContent('この結果: 良い')
    expect(card).toHaveTextContent('効果の高い 2 件に配る')
    expect(card).toHaveTextContent('配る数の上限は 2 件。')
    expect(screen.getByText('効果を見積もり、配る相手を決めました。')).toBeInTheDocument()
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(within(reasons).getAllByRole('listitem')).toHaveLength(2)
    // 前提は配る数の上限で, 推論パッケージの画面で変えて推論し直す
    const premise = screen.getByRole('region', { name: '決めた前提' })
    expect(premise).toHaveTextContent('配る数の上限')
    expect(screen.queryByRole('region', { name: '要約' })).toBeNull()
    // 実験の評価と配る行は「詳しく」の中 (閉じている)
    const more = screen.getByRole('region', { name: '詳しく' })
    expect(more).toContainElement(screen.getByRole('table', { name: /^実験の評価/ }))
    for (const details of Array.from(more.querySelectorAll(':scope > details')))
      expect(details).not.toHaveAttribute('open')
    expect(within(more).getByText('効果の分布と配る行')).toBeInTheDocument()
    // 専門の語と係数は, 結論と理由に出さない
    expect(card).not.toHaveTextContent('Qini')
    expect(reasons).not.toHaveTextContent('Qini')
    // 列の出力だけの項目は出さない
    expect(within(more).queryByText('結論の決め方')).toBeNull()
    expect(within(more).queryByText('何をするかの決め直し')).toBeNull()
  })

  it('前提を直すと、推論パッケージの画面へ調整する欄を開く印を付けて移る', async () => {
    bundleAlive = true
    renderPage()
    const premise = await screen.findByRole('region', { name: '決めた前提' })
    fireEvent.click(await within(premise).findByRole('button', { name: '前提を直す' }))
    expect(await screen.findByText('推論パッケージの画面 {"open":"adjust"}')).toBeInTheDocument()
  })
})
