import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Brief, Result, Rows, RunVerdict } from '../../api/types'
import { ResultList } from './ResultList'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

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
  decided: '40 行のうち 34 行を「四角」と判断しました。',
  verdict: 'unreliable',
  reason:
    '当てになりません。学習の評価で比べる相手を明らかに下回りました。テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
  next: '正解の付け方と使う列を見直してから、学び直してください。',
  points: ['学習の評価の判定は「比べる相手を明らかに下回りました」。'],
}

const bad: RunVerdict = {
  level: 'bad',
  title: '比べる相手を明らかに下回りました',
  text: 'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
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
  text: 'テスト用の 12 行で、accuracy は 75.0% (9/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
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
  it('赤は結論を出さず、判定と「承知の上で結論を見る」を出し、押すと注意付きで結論を出す', async () => {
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
    // 承知の上で見た後は, 失敗のラベルと, 学習の評価を含む理由
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveAttribute('data-verdict', 'unreliable')
    expect(card).toHaveTextContent('この結果: 失敗')
    expect(card).toHaveTextContent('40 行のうち 34 行を「四角」と判断しました')
    // 承知の上で見ると決めたので, 失敗でも結論を弱めずに出す
    expect(card).not.toHaveAttribute('data-weak')
    expect(card.querySelector('[data-reference]')).toBeNull()
    expect(screen.getByRole('region', { name: 'なぜ当てにできないか' })).toHaveTextContent(
      '学習の評価の判定は「比べる相手を明らかに下回りました」。',
    )
    expect(screen.getByRole('complementary', { name: 'この結果の補足' })).toHaveTextContent(
      '学習の評価: 失敗比べる相手を明らかに下回りました',
    )
    // 結論の文の置き場所は「詳しく」の予測の内訳
    expect(screen.getByText('40 件のうち 34 件を四角と判断')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '結論はまだ出していません' })).toBeNull()
  })

  it('黄は結論に注意を 1 行添える', async () => {
    current = { ...sorting, experiment_verdict: unclear }
    renderPage()
    expect(await screen.findByRole('region', { name: '結論' })).toBeInTheDocument()
    const note = screen.getByRole('note', { name: '判定の注意' })
    expect(note).toHaveTextContent(
      '学習の評価: 比べる相手と差があるとは言えません。テスト用の 12 行で、accuracy は 75.0% (9/12) でした。',
    )
    expect(screen.queryByRole('button', { name: '承知の上で結論を見る' })).toBeNull()
  })

  it('比べる相手との差が小さい列があれば、学習の評価の見出しの下に 1 行出す', async () => {
    // 傘の課題の 1 段目 (MAE で列ごとに比べ, pressure は上回るが差が 9% だけ)
    const column = {
      metric: 'mae',
      metric_name: 'MAE',
      trivial_name: 'いつも平均を返す場合',
      p_value: 0.0001,
      rows: 547,
    }
    current = {
      ...sorting,
      experiment_verdict: {
        ...unclear,
        columns: [
          {
            ...column,
            column: 'temp_mean',
            value: 2.514,
            trivial_value: 2.442,
            skill: -0.029,
            level: 'unclear',
            small: false,
            label: '差がはっきりしない',
          },
          {
            ...column,
            column: 'humidity',
            value: 9.474,
            trivial_value: 12.18,
            skill: 0.222,
            level: 'good',
            small: false,
            label: '上回る',
          },
          {
            ...column,
            column: 'pressure',
            value: 4.865,
            trivial_value: 5.352,
            skill: 0.091,
            level: 'good',
            small: true,
            label: '差が小さい (9%)',
          },
        ],
      },
    }
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent(
      '比べる相手と差があるとは言えませんpressure は比べる相手をわずかに上回るだけです。',
    )
    expect(side).not.toHaveTextContent('humidity')
  })

  it('差が小さい列が無ければ、学習の評価に 1 行も足さない', async () => {
    current = { ...sorting, experiment_verdict: { ...unclear, columns: [] } }
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).not.toHaveTextContent('わずかに上回るだけ')
  })

  it('列ごとの判定を持たない前の結果でも落ちず、1 行を足さない', async () => {
    const { columns: _columns, ...old } = { ...unclear, columns: [] }
    current = { ...sorting, experiment_verdict: old }
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('比べる相手と差があるとは言えません')
    expect(side).not.toHaveTextContent('わずかに上回るだけ')
  })

  it('黄の学習の評価より悪いこの結果の赤をラベルに出し、学習の評価は補足の欄に書き分ける', async () => {
    const own: Brief = {
      ...brief,
      reason:
        '当てになりません。正解の列と比べた accuracy は 50.0% (6 / 12) で、基準を上回りません。',
      points: ['accuracy は 50 % (12 件中 6 件)。'],
    }
    current = { ...sorting, brief: own, experiment_verdict: unclear }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card.querySelector('[data-verdict]')).toHaveAttribute('data-verdict', 'unreliable')
    // 学習の評価が赤でないのに推論で失敗と分かった結論は, 弱めて見せる
    expect(card).toHaveAttribute('data-weak')
    expect(card.querySelector('[data-reference]')).toHaveTextContent('出た結論 (参考): ')
    expect(screen.queryByRole('note', { name: '判定の注意' })).toBeNull()
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('比べる相手と差があるとは言えません')
  })

  it('この結果が判定できなければ、判定できないのラベルを出す', async () => {
    const own: Brief = {
      ...brief,
      verdict: 'unknown',
      level: 'unknown',
      reason: '正解の列がありません。',
      points: ['渡した表に正解の列が無い。'],
    }
    current = { ...sorting, brief: own, experiment_verdict: unclear }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('この結果: 判定できない')
    expect(card).not.toHaveAttribute('data-weak')
    expect(screen.getByRole('region', { name: 'なぜ判定できないか' })).toHaveTextContent(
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

describe('測った数とデータ', () => {
  it('「詳しく」に、判定に使った数を先にして測った数を並べ、理由の文は重ねない', async () => {
    const table = '渡した表の、学習に使っていない 150 件で測った accuracy は 94.7% (142 件が正解)。'
    const trained =
      '学習のときの評価 (学習に使っていない行): テスト用の 225 行で、accuracy は 93.3% (210/225) でした。'
    const good: RunVerdict = {
      ...bad,
      level: 'good',
      title: '比べる相手を上回りました',
      text: 'テスト用の 225 行で、accuracy は 93.3% (210/225) でした。',
    }
    current = {
      ...sorting,
      experiment_verdict: good,
      brief: {
        ...brief,
        verdict: 'reliable',
        reason: '当てになる。正解の列と比べた accuracy は 94.7 % (142 / 150) で、…を上回ります。',
        points: [table, '同じ 150 件で、いつも「丸」と答えるだけでも 74.7% になる。'],
        measures: [
          { text: table, role: 'basis' },
          { text: trained, role: 'other' },
        ],
      },
    }
    renderPage()
    const reasons = await screen.findByRole('region', { name: '当てにできる理由' })
    expect(reasons).toHaveTextContent(table)
    const summary = screen.getByText('測った数')
    fireEvent.click(summary)
    const items = screen.getAllByRole('listitem').filter((item) => item.dataset.role)
    expect(items.map((item) => item.dataset.role)).toEqual(['basis', 'other'])
    expect(items[0]).toHaveTextContent(`判定に使った数:${table}`)
    expect(items[1]).toHaveTextContent(trained)
    expect(screen.queryByText(/正解の列と比べた accuracy は 94.7 %/)).toBeNull()
    expect(screen.queryByText('学習の評価の数字')).toBeNull()
  })
})

describe('結果の一覧の判定', () => {
  it('赤の結果は結論の文の代わりに、まだ出していないことを出す', () => {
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
      screen.getByText('結論はまだ出していない (学習の評価で比べる相手を明らかに下回りました)'),
    ).toBeInTheDocument()
    expect(screen.getAllByText('40 件のうち 34 件を四角と判断')).toHaveLength(1)
  })
})

describe('予測する列が複数ある元の実験の判定', () => {
  // 傘の課題の 1 段目 (3 つの列の MAE. pressure は緑だが差が小さい)
  const columns: NonNullable<RunVerdict['columns']> = [
    {
      column: 'humidity',
      metric: 'mae',
      metric_name: 'MAE',
      value: 9.474,
      trivial_name: '今のやり方',
      trivial_value: 12.18,
      skill: 0.222,
      level: 'good',
      small: false,
      label: '上回る',
      p_value: 0.001,
      rows: 547,
    },
    {
      column: 'pressure',
      metric: 'mae',
      metric_name: 'MAE',
      value: 4.865,
      trivial_name: 'いつも平均を返す場合',
      trivial_value: 5.352,
      skill: 0.091,
      level: 'good',
      small: true,
      label: '差が小さい (9%)',
      p_value: 0.001,
      rows: 547,
    },
  ]
  const good: RunVerdict = {
    ...bad,
    level: 'good',
    title: '比べる相手を上回りました',
    text: 'テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。列ごとの結果は次のとおりです。',
    chance: 'この差が偶然で起きる見込み: 1000 回に 1 回もない',
    rows: 547,
    p_value: 0.001,
    columns,
  }

  it('差が小さい列を補足の欄の見出しの下に 1 行で出し、詳しくには列ごとの結果を並べる', async () => {
    current = { ...sorting, experiment_verdict: good }
    renderPage()
    const side = await screen.findByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('pressure は比べる相手をわずかに上回るだけです。')
    expect(side).not.toHaveTextContent('humidity は比べる相手をわずかに上回るだけです。')
    expect(
      screen.getByText(
        'pressure の MAE は 4.865 です。比べる相手の「いつも平均を返す場合」の MAE は 5.352 です。判定: 差が小さい (9%)。',
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'humidity の MAE は 9.474 です。比べる相手の「今のやり方」の MAE は 12.18 です。判定: 上回る。',
      ),
    ).toBeInTheDocument()
  })

  it('差が小さい列の 1 行を、結論のカードの次にも置く', async () => {
    current = { ...sorting, experiment_verdict: good }
    renderPage()
    const note = await screen.findByRole('complementary', { name: '元の学習の差が小さい列' })
    expect(note).toHaveTextContent(
      '元の学習の判定: pressure は比べる相手をわずかに上回るだけです。',
    )
    // 結論のカードのすぐ次の要素 (補足の欄は詳しく見る欄にたたむので, 幅によらず出す)
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion.nextElementSibling).toBe(note)
    expect(note.className).not.toContain('hidden')
  })

  it('差が小さい列が無ければ、補足の欄に 1 行を足さない', async () => {
    current = {
      ...sorting,
      experiment_verdict: {
        ...good,
        columns: [columns[0]!, { ...columns[1]!, small: false, label: '上回る' }],
      },
    }
    renderPage()
    const side = await screen.findByRole('complementary', { name: 'この結果の補足' })
    expect(side).not.toHaveTextContent('差が小さい列です')
    expect(
      screen.queryByRole('complementary', { name: '元の学習の差が小さい列' }),
    ).not.toBeInTheDocument()
  })
})
