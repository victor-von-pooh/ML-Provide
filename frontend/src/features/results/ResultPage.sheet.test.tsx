import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result } from '../../api/types'
import { StageContext } from '../../lib/stage'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 40 件の分類の結果と, 対象を選ぶ意思決定 (40 件のうち 7 件)
const result = {
  id: 'r1',
  bundle: { name: '解約', path: '/bundles/churn' },
  bundle_id: 'b1',
  source: 'churn.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['解約', '継続'],
  rules: {},
  summary: { rows: 40, predicted: 40, skipped: 0, decisions: [] },
  sentences: ['40 件のうち 40 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['label', 'prediction', 'decision'],
  problem_terms: { action: 'に連絡する', unit: '人' },
  decision: {
    decision: {
      type: 'select',
      positive: '解約',
      value: 24000,
      cost: 'cost_col',
      effect: 0.2,
      budget: 7,
    },
    summary: { rows: 40, acting: 7, amount: 10500, expected_gain: 3000 },
    sentences: ['40 件のうち 7 件'],
    notes: [],
  },
} as unknown as Result

const decideTrial = vi.fn()
const sheets: string[] = []
// ポップアップを阻止されたか
let blocked = false
// 結果の元の値 (問題をつないだ結果や赤の結果などに替えて使う)
let current: Result = result

vi.mock('../../lib/sheet', async (original) => ({
  ...(await original<typeof import('../../lib/sheet')>()),
  openSheet: (html: string) => {
    sheets.push(html)
    return !blocked
  },
}))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.resolve({ id: 'b1', name: '解約' }),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] }),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
      decideTrial: (...args: unknown[]) => decideTrial(...args),
    },
  }),
)

function renderPage() {
  // jsdom は dialog の showModal を持たないので, 開いた目印だけ付ける
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <StageContext.Provider
        value={{
          project: null,
          onProjectChange: () => {},
          embedded: false,
          onProgressChange: () => {},
        }}
      >
        <MemoryRouter initialEntries={['/results/r1']}>
          <Routes>
            <Route path="/results/:id" element={<ResultPage />} />
          </Routes>
        </MemoryRouter>
      </StageContext.Provider>
    </QueryClientProvider>,
  )
}

describe('1 枚に書き出す', () => {
  beforeEach(() => {
    decideTrial.mockReset()
    sheets.length = 0
    blocked = false
    current = {
      ...result,
      created_at: '2026-01-01T09:00:00',
      brief: {
        decided: '40 件のうち 7 件を選ぶ。',
        verdict: 'reliable',
        reason: '当てになります。',
        next: '確認する。',
        points: ['accuracy は 80 %。'],
      },
    } as unknown as Result
  })

  it('結論, 根拠, 前提を 1 枚の HTML に入れる', async () => {
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: '1 枚に書き出す' }))
    expect(sheets).toHaveLength(1)
    const html = sheets[0] ?? ''
    expect(html).toContain('40 人のうち 7 人に連絡する。')
    expect(html).toContain('この結果: 良い')
    expect(html).toContain('<h2>根拠</h2>')
    expect(html).toContain('accuracy は 80 %。')
    expect(html).toContain('連絡する人数の上限')
  })

  it('前提を変えて試している間は, 試した結論と試した値を入れる', async () => {
    decideTrial.mockImplementation((_id: string, decision: { budget: number }) =>
      Promise.resolve({
        decision: {
          decision: { type: 'select', ...decision },
          summary: { rows: 40, acting: decision.budget, amount: 1000, expected_gain: 500 },
          sentences: [],
          notes: [],
        },
      }),
    )
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent('4 人に連絡する'),
    )
    fireEvent.click(screen.getByRole('button', { name: '1 枚に書き出す' }))
    const html = sheets[0] ?? ''
    expect(html).toContain('40 人のうち 4 人に連絡する。')
    expect(html).toContain('前提を変えて試した結論')
    expect(html).toContain('<td class="num">7 人</td><td class="num">4 人</td>')
  })

  it('判定が赤の結果は, 承知の上で結論を見た後も結論の文を書き出さない', async () => {
    current = {
      ...current,
      experiment_verdict: {
        level: 'bad',
        title: '比べる相手を明らかに下回りました',
        text: 'accuracy は基準を下回る。',
        chance: null,
        reason: null,
        split: 'test',
      },
    } as unknown as Result
    renderPage()
    // 結論を出していない間は書き出しも出ない
    await screen.findByText('結論はまだ出していません')
    expect(screen.queryByRole('button', { name: '1 枚に書き出す' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: '承知の上で結論を見る' }))
    fireEvent.click(await screen.findByRole('button', { name: '1 枚に書き出す' }))
    const html = sheets[0] ?? ''
    expect(html).not.toContain('40 人のうち')
    expect(html).toContain('比べる相手を明らかに下回りました')
    expect(html).toContain('学習の評価: 失敗')
    expect(html).toContain('class="label red"')
  })

  it('最新の答えの型は, 結論の頭と 1 枚の題を問題の名前, 決めること, 最新の答えにする', async () => {
    current = {
      ...current,
      problem_terms: { action: 'に傘を持っていく', unit: '日' },
      problem_info: {
        id: '0123456789ab',
        name: '傘を持っていくか',
        pain: null,
        what: '折り畳み傘を持っていくか',
      },
      brief: {
        decided: '2026-12-12 は傘を持っていく。',
        verdict: 'unknown',
        reason: '確認できません。',
        next: '確認する。',
        points: ['推論した全体では、14 日のうち 4 日に傘を持っていく。'],
        headline: '2026-12-12 は傘を持っていく',
        headline_note: '推論した 14 日のうち、最も新しい日の答え。',
        latest: {
          time: '2026-12-12',
          answer: '傘を持っていく',
          text: '2026-12-12 は傘を持っていく',
          note: '推論した 14 日のうち、最も新しい日の答え。',
          rows: [{ time: '2026-12-12', series: {}, answer: '傘を持っていく' }],
        },
      },
    } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('2026-12-12 は傘を持っていく')
    expect(conclusion).toHaveTextContent('推論した 14 日のうち、最も新しい日の答え。')
    expect(conclusion).not.toHaveTextContent('40 日のうち')
    fireEvent.click(screen.getByRole('button', { name: '1 枚に書き出す' }))
    const html = sheets[0] ?? ''
    expect(html).toContain('<h1>傘を持っていくか</h1>')
    expect(html).toContain('決めること: 折り畳み傘を持っていくか')
    expect(html).toContain('2026-12-12 は傘を持っていく')
    expect(html).toContain('推論した全体では、14 日のうち 4 日に傘を持っていく。')
  })

  it('最新の答えの型で前提を変えて試すと, 試した決め方での最新の答えを結論にする', async () => {
    const latest = {
      time: '2026-12-12',
      answer: '傘を持っていく',
      text: '2026-12-12 は傘を持っていく',
      note: '推論した 14 日のうち、最も新しい日の答え。',
      rows: [],
    }
    current = {
      ...current,
      brief: {
        ...current.brief,
        headline: latest.text,
        latest,
        points: ['推論した全体では、40 人のうち 2 人に連絡する。', '見逃しと空振りの損は 10。'],
      },
    } as unknown as Result
    decideTrial.mockImplementation((_id: string, decision: { budget: number }) =>
      Promise.resolve({
        decision: {
          decision: { type: 'select', ...decision },
          summary: { rows: 40, acting: decision.budget, amount: 1000, expected_gain: 500 },
          sentences: [],
          notes: [],
        },
        threshold: null,
        latest: {
          ...latest,
          answer: '傘を持っていかない',
          text: '2026-12-12 は傘を持っていかない',
        },
        // 試した前提で決め直した要約 (推論した全体の集計も試した決め方で数える)
        brief: {
          ...current.brief,
          headline: '2026-12-12 は傘を持っていかない',
          points: [
            `推論した全体では、40 人のうち ${decision.budget} 人に連絡する。`,
            '見逃しと空振りの損は 10。',
          ],
        },
      }),
    )
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent(
        '2026-12-12 は傘を持っていかない',
      ),
    )
    // 理由の箇条は, 試した前提で決め直した要約の箇条
    expect(screen.getByText('推論した全体では、40 人のうち 4 人に連絡する。')).toBeInTheDocument()
    expect(screen.queryByText('推論した全体では、40 人のうち 2 人に連絡する。')).toBeNull()
    expect(screen.getByText('見逃しと空振りの損は 10。')).toBeInTheDocument()
  })

  it('新しいタブを開けなかったら, 通知する', async () => {
    blocked = true
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: '1 枚に書き出す' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(
      '新しいタブを開けませんでした。ブラウザーのポップアップの設定を確認してください。',
    )
  })

  it('要約が無く学習の評価だけが赤でも, 赤のラベルを書く', async () => {
    current = {
      ...current,
      brief: null,
      experiment_verdict: {
        level: 'bad',
        title: '比べる相手を明らかに下回りました',
        text: null,
        chance: null,
        reason: null,
        split: 'test',
      },
    } as unknown as Result
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: '承知の上で結論を見る' }))
    fireEvent.click(await screen.findByRole('button', { name: '1 枚に書き出す' }))
    const html = sheets[0] ?? ''
    expect(html).toContain('学習の評価: 失敗')
    expect(html).toContain('class="label red"')
    expect(html).not.toContain('40 人のうち')
  })
})
