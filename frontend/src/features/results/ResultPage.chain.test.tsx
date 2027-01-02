import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, ChainDetail, Result, ResultChain, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 傘の課題を 2 つの段につないだ結果 (最後の段は傘が要るかの分類)
const shown = {
  id: 'r1',
  bundle: { name: '傘が要るか', path: '/bundles/umbrella' },
  bundle_id: 'u1',
  source: '/data/latest.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['要らない', '要る'],
  rules: {},
  summary: { rows: 3, predicted: 2, skipped: 1, decisions: [] },
  sentences: ['3 件のうち 2 件を予測 (1 件は予測できず)'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['日付', '降水量', 'status', 'reason', 'prediction'],
  chain: {
    problem_id: 'c0ffee000001',
    problem: '傘を持っていくか',
    final: '傘',
    parts: [
      {
        id: '天気',
        index: 0,
        bundle_id: 'w1',
        bundle: '3 日後の気象',
        outputs: ['降水量'],
        inputs: [],
        horizon: 3,
      },
      {
        id: '傘',
        index: 1,
        bundle_id: 'u1',
        bundle: '傘が要るか',
        outputs: ['傘'],
        inputs: [{ part: '天気', output: '降水量', column: '降水量' }],
        horizon: null,
      },
    ],
  },
} as unknown as Result

const detail: ChainDetail = {
  answers: [
    {
      row: 0,
      time: '2025-12-31',
      answer: null,
      status: 'skipped',
      reason: '1 段目「天気」で予測できなかった行です。',
    },
    { row: 1, time: '2026-01-01', answer: '要らない', status: 'ok', reason: null },
    { row: 2, time: '2026-01-02', answer: '要る', status: 'ok', reason: null },
  ],
  parts: [
    {
      id: '天気',
      bundle: '3 日後の気象',
      columns: ['日付', 'prediction:降水量', 'target_time'],
      rows: [{ 日付: '2025-12-30', 'prediction:降水量': '4.2', target_time: '2026-01-02' }],
      total: 3,
    },
  ],
}

// 最後の段に意思決定をかけた結果の答え (答えは行動で, 予測のクラスも返る. 画面は出さない)
const decidedDetail: ChainDetail = {
  answers: [
    {
      row: 0,
      time: '2026-01-01',
      answer: '回さない',
      prediction: '要らない',
      status: 'ok',
      reason: null,
    },
    {
      row: 1,
      time: '2026-01-02',
      answer: '回す',
      prediction: '要らない',
      status: 'ok',
      reason: null,
    },
  ],
  parts: [],
}

// 振り分けで傘を持っていくかを決め、答え合わせのできる結果 (確率が 0.5 より低くても持っていく)
const checked = {
  ...shown,
  problem_terms: {
    action: 'に傘を持っていく',
    unit: '日',
    verb: '傘を持っていく',
    negative: '傘を持っていかない',
  },
  decision: {
    decision: { type: 'triage', positive: '要る', miss_cost: 5, false_alarm_cost: 1 },
    summary: { rows: 2, acting: 1, threshold_min: 1 / 6, threshold_max: 1 / 6 },
    sentences: [],
    notes: [],
  },
  decision_threshold: {
    type: 'triage',
    measure: 'probability',
    value: 1 / 6,
    inclusive: true,
    name: '回す確率のしきい値',
  },
  ahead: { horizon: 3, part: '天気', time: '日付', freq: '1D', target: '傘', others: [] },
  brief: {
    decided: '',
    verdict: 'unreliable',
    reason: '当てにならない。',
    next: '',
    points: [],
  },
  experiment_verdict: { level: 'good', title: '比べる相手を上回りました', text: '' },
  ahead_tally: {
    rows: 14,
    pending: 3,
    missing: 0,
    outcomes: { hit: 0, miss: 3, false_alarm: 0, pass: 11 },
    loss: { actual: 15, always: 11, never: 15 },
  },
} as unknown as Result

const checkedDetail: ChainDetail = {
  answers: [
    {
      row: 0,
      time: '2026-01-01',
      answer: '傘を持っていかない',
      prediction: '要らない',
      chance: 0.09,
      actual: '要る',
      outcome: 'miss',
      status: 'ok',
      reason: null,
    },
    {
      row: 1,
      time: '2026-01-02',
      answer: '傘を持っていく',
      prediction: '要らない',
      chance: 0.175,
      actual: null,
      outcome: 'pending',
      status: 'ok',
      reason: null,
    },
  ],
  parts: [],
}

// result と resultChain が返す値 (テストごとに替える)
let current = detail
let currentResult = shown

const rows: Rows = { total: 0, offset: 0, columns: ['index'], rows: [] }

const umbrella = {
  id: 'u1',
  name: '傘が要るか',
  path: '/bundles/umbrella',
  ok: true,
  error: null,
  description: {
    kind: 'table',
    task: 'classification',
    target: '傘',
    targets: ['傘'],
    classes: ['要らない', '要る'],
    features: [],
    forecastable: false,
    output: { form: 'class' },
    column_output: true,
  },
} as unknown as Bundle

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(currentResult),
      bundle: () => Promise.resolve(umbrella),
      rows: () => Promise.resolve(rows),
      resultChain: () => Promise.resolve(current),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を開く */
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

describe('段をつないだ結果', () => {
  afterEach(() => {
    current = detail
    currentResult = shown
  })

  it('最終の答えを日付と出し、学習のときより悪くなりうることと途中の段の表を出す', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '最終の答え' })
    expect(await screen.findByText('2026-01-02: 要る')).toBeInTheDocument()
    expect(card).toHaveTextContent('日付は 1 段目「天気」が予測した時点 (各行の 3 期先) です。')
    expect(card).toHaveTextContent('結果は学習のときより悪くなることがあります。')
    expect(card).toHaveTextContent('予測なし1 段目「天気」で予測できなかった行です。')

    // 途中の段の表は開けば見られる
    fireEvent.click(screen.getByText('途中の段の結果'))
    expect(screen.getByText('1 段目「天気」 (推論パッケージ 3 日後の気象)')).toBeVisible()
    expect(screen.getByText('4.2')).toBeVisible()
    // 推論が足した列は日本語の見出しにする
    expect(screen.getByRole('columnheader', { name: '降水量の予測' })).toBeVisible()
    expect(screen.getByRole('columnheader', { name: '予測の対象 (各行の 3 期先)' })).toBeVisible()
    expect(screen.queryByRole('columnheader', { name: 'target_time' })).toBeNull()

    // 入力のファイルを読み直す操作は出さない
    expect(screen.queryByText('予測誤差の確認')).not.toBeInTheDocument()
  })

  it('予測していない行があれば、その数と理由のある場所を答えの下で伝える', async () => {
    const summary = { rows: 1200, predicted: 1100, skipped: 100, decisions: [] }
    currentResult = { ...shown, summary } as unknown as Result
    renderPage()
    const note =
      '1,200 行のうち 100 行は予測していません。行ごとの理由は「詳しく見る」の予測の表にあります。'
    expect(await screen.findByText(note)).toBeInTheDocument()
  })

  it('予測できた行が無いか、全ての行を予測していれば、予測していない行の数は出さない', async () => {
    currentResult = {
      ...shown,
      summary: { rows: 1, predicted: 0, skipped: 1, decisions: [] },
    } as unknown as Result
    current = { ...detail, answers: detail.answers.slice(0, 1) }
    renderPage()
    expect(await screen.findByText(/予測できた行がありません。/)).toBeInTheDocument()
    expect(screen.queryByText(/行は予測していません。/)).toBeNull()

    cleanup()
    currentResult = {
      ...shown,
      summary: { rows: 2, predicted: 2, skipped: 0, decisions: [] },
    } as unknown as Result
    current = detail
    renderPage()
    expect(await screen.findByText('2026-01-02: 要る')).toBeInTheDocument()
    expect(screen.queryByText(/行は予測していません。/)).toBeNull()
  })

  it.each([
    ['失敗', 'unreliable', 'good', true],
    ['良い', 'reliable', 'good', false],
    ['学習の評価が下回る結果を承知の上で見た失敗', 'unreliable', 'bad', false],
  ] as const)('%s の結論のカードと「最終の答え」の並びの順', async (_, verdict, level, above) => {
    currentResult = {
      ...shown,
      brief: { ...shown.brief, verdict, reason: '理由。', points: ['理由の箇条。'] },
      experiment_verdict: { ...shown.experiment_verdict, level },
    } as Result
    renderPage()
    if (level === 'bad') {
      fireEvent.click(await screen.findByRole('button', { name: '承知の上で結論を見る' }))
    }
    const answer = await screen.findByRole('region', { name: '最終の答え' })
    const conclusion = screen.getByRole('region', { name: '結論' })
    // 失敗の結論だけを「最終の答え」より上に出す. 「最終の答え」は消さずに残す
    const before = answer.compareDocumentPosition(conclusion) & Node.DOCUMENT_POSITION_PRECEDING
    expect(Boolean(before)).toBe(above)
    expect(conclusion.hasAttribute('data-weak')).toBe(above)
  })

  it('失敗のときは結論のカードの先頭に、成功の基準と答え合わせの損を並べ、同じ損の箇条は外す', async () => {
    currentResult = {
      ...shown,
      problem_info: {
        id: 'c0ffee000001',
        name: '傘を持っていくか',
        pain: null,
        success: '損が、いつも傘を持っていく場合より小さい',
        baseline: '天気予報の降水確率',
      },
      problem_terms: { unit: '日', verb: '傘を持っていく', negative: '傘を持っていかない' },
      ahead_tally: {
        rows: 40,
        pending: 3,
        missing: 0,
        outcomes: null,
        loss: { actual: 12, always: 8, never: 15 },
      },
      brief: {
        ...shown.brief,
        verdict: 'unreliable',
        reason: '理由。',
        points: [
          '見逃しと空振りの損は 12。いつも傘を持っていく場合は 8、いつも傘を持っていかない場合は 15。',
          '湿度 は実際の値と比べていません。',
        ],
      },
      experiment_verdict: { ...shown.experiment_verdict, level: 'good' },
    } as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    const criteria = conclusion.querySelector('[data-criteria]')
    expect(criteria?.textContent).toBe(
      '成功の基準 (問題の設定): 損が、いつも傘を持っていく場合より小さい。' +
        'この基準に届いたかは、アプリでは判定していない。この画面の数を見て、自分で確かめる。' +
        '損 (答え合わせできた 40 日): この結論どおりにした場合 12、常に傘を持っていく場合 8、常に傘を持っていかない場合 15。',
    )
    // 基準を満たすかと, 使うかどうかは言わない. 1 つ目の段の比べる相手も出さない
    expect(criteria).not.toHaveTextContent('満たす')
    expect(criteria).not.toHaveTextContent('天気予報の降水確率')
    expect(conclusion).not.toHaveTextContent('見逃しと空振りの損は')
    expect(conclusion).toHaveTextContent('湿度 は実際の値と比べていません。')
  })

  it('推論に使わなかった列はどの段の学習のデータにも無い列と書き、列を使いたい段を指す', async () => {
    currentResult = { ...shown, unused_columns: ['メモ'], unused_checked: true }
    renderPage()
    const notes = await screen.findByRole('note', { name: '推論に使わなかった列の補足' })
    expect(notes).toHaveTextContent(
      'どの段の学習のデータにも無い列なので、モデルは使っていません。',
    )
    expect(notes).toHaveTextContent('学習・評価の段階で、列を使いたい段を学習し直してください。')
  })

  it('前の段で重複する行の予測を入れた行も、段の呼び方と一緒に出す', async () => {
    const chain = shown.chain as ResultChain
    const parts = chain.parts.map((part) => (part.index === 0 ? { ...part, copied_rows: 2 } : part))
    currentResult = { ...shown, chain: { ...chain, parts } }
    renderPage()
    expect(await screen.findByRole('note', { name: '推論に渡したデータの注意' })).toHaveTextContent(
      '1 段目「天気」で重複とみなした 2 行には、その行の予測ではなく、',
    )
  })

  it('対象を選ぶ型の分類では、答え (行動) の下にも一覧にも予測のクラスを出さない', async () => {
    current = decidedDetail
    currentResult = {
      ...shown,
      decision: {
        decision: { type: 'select', positive: '要る', gain: 5, cost: 1 },
        summary: { rows: 2, acting: 1 },
        sentences: [],
        notes: [],
      },
    }
    renderPage()
    const card = await screen.findByRole('region', { name: '最終の答え' })
    expect(await screen.findByText('2026-01-02: 回す')).toBeInTheDocument()
    expect(card).toHaveTextContent('答えは 2 段目「傘」の予測から意思決定で決めました。')
    // 「要らない」は予測のクラスで、行動と並ぶとどちらが答えか分からなくなる
    expect(card).not.toHaveTextContent('予測: ')
    expect(card).not.toHaveTextContent('要らない')
    expect(
      within(card)
        .getAllByRole('columnheader')
        .map((cell) => cell.textContent),
    ).toEqual(['日付', '答え'])
  })

  it('意思決定の記録が無い古い結果でも、答えの下にも一覧にも予測のクラスを出さない', async () => {
    current = decidedDetail
    currentResult = { ...shown, decision: null }
    renderPage()
    const card = await screen.findByRole('region', { name: '最終の答え' })
    expect(await screen.findByText('2026-01-02: 回す')).toBeInTheDocument()
    expect(card).not.toHaveTextContent('予測: ')
    expect(card).not.toHaveTextContent('要らない')
    expect(
      within(card)
        .getAllByRole('columnheader')
        .map((cell) => cell.textContent),
    ).toEqual(['日付', '答え'])
  })

  it('量を決める意思決定では、一覧にだけ何の予測かが分かる見出しで予測の値を出す', async () => {
    current = {
      answers: [
        {
          row: 0,
          time: '2026-01-01',
          answer: '足さない',
          prediction: '0.4',
          status: 'ok',
          reason: null,
        },
        {
          row: 1,
          time: '2026-01-02',
          answer: '3 足す',
          prediction: '2.71828',
          status: 'ok',
          reason: null,
        },
      ],
      parts: [],
    }
    currentResult = {
      ...shown,
      task: 'regression',
      classes: [],
      decision: {
        decision: { type: 'quantity', under_cost: 3, over_cost: 1 },
        summary: { rows: 2, acting: 1 },
        sentences: [],
        notes: [],
      },
    }
    renderPage()
    const card = await screen.findByRole('region', { name: '最終の答え' })
    expect(await screen.findByText('2026-01-02: 3 足す')).toBeInTheDocument()
    // 大きく出す答えの下には予測の値を出さない (足す量と違う数で、答えと読み違えるため)
    expect(card).not.toHaveTextContent('予測: ')
    // 一覧には最終の答えを決める段の列の予測として、丸めて出す
    expect(screen.getByRole('columnheader', { name: '傘の予測' })).toBeInTheDocument()
    expect(screen.getByRole('cell', { name: '2.718' })).toBeInTheDocument()
  })

  it('振り分けの答えは予測のクラスでなく確率と決め方を出し、答え合わせを行動の言葉で出す', async () => {
    current = checkedDetail
    currentResult = checked
    renderPage()
    const card = await screen.findByRole('region', { name: '最終の答え' })
    expect(await screen.findByText('2026-01-02: 傘を持っていく')).toBeInTheDocument()
    expect(card).toHaveTextContent('傘を持っていく必要がある確率は 17.5%。')
    expect(card).toHaveTextContent(
      '傘を持っていく必要があるのに傘を持っていかない損を 5、必要が無いのに傘を持っていく損を 1 としたので、確率が 16.7% 以上なら傘を持っていくと決めた。',
    )
    expect(card).not.toHaveTextContent('予測: 要らない')
    expect(
      screen.getByRole('columnheader', { name: '傘を持っていく必要がある確率' }),
    ).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: '実際' })).toBeInTheDocument()
    expect(card).toHaveTextContent('必要だった (見逃し)')
    expect(card).toHaveTextContent('まだ分からない')
    expect(card).toHaveTextContent('日付は 1 段目「天気」が予測した時点 (各行の 3 日後) です。')

    // 5 つの数を行動の言葉で (行動しないで当たった数も同じ並びに)
    const counts = screen.getByRole('list', { name: '答え合わせの数' })
    expect(counts).toHaveTextContent(
      '見逃し3 日傘を持っていく必要があったのに、傘を持っていかないと答えた日',
    )
    expect(counts).toHaveTextContent('「傘を持っていかない」で当たり11 日')
    expect(counts).toHaveTextContent('まだ分からない3 日')

    // 右の欄の学習の評価は答え合わせが失敗なら緑にせず, 1 文を添える
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('学習のときの評価 (過去のデータ): 良い')
    expect(side).toHaveTextContent('学習のときは良かったものの、今回の期間では当たっていません。')
  })
})
