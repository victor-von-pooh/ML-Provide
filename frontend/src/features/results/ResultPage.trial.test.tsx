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

const onProgress = vi.fn()
const decideTrial = vi.fn()
const problemDecision = vi.fn()
const answerProblemDecision = vi.fn()
// 結果の元の値 (問題をつないだ結果や赤の結果などに替えて使う)
let current: Result = result

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.resolve({ id: 'b1', name: '解約' }),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] }),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
      decideTrial: (...args: unknown[]) => decideTrial(...args),
      problemDecision: (...args: unknown[]) => problemDecision(...args),
      answerProblemDecision: (...args: unknown[]) => answerProblemDecision(...args),
    },
  }),
)

// 描いた画面の QueryClient (キャッシュの無効化を見るため)
let queryClient: QueryClient

function renderPage(canReflect = false) {
  // jsdom は dialog の showModal を持たないので, 開いた目印だけ付ける
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const client = queryClient
  render(
    <QueryClientProvider client={client}>
      <StageContext.Provider
        value={{
          project: null,
          onProjectChange: () => {},
          embedded: canReflect,
          canReflect,
          onProgressChange: onProgress,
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

describe('前提を変えて試す', () => {
  beforeEach(() => {
    decideTrial.mockReset()
    problemDecision.mockReset()
    answerProblemDecision.mockReset()
    onProgress.mockReset()
    current = result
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
  })

  it('数で書いた項目だけをスライダーにし, 動かすと結論の 1 文が替わる', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    // 値が列の名前の費用は動かさない
    expect(within(card).queryByRole('slider', { name: '1 人あたりの費用' })).toBeNull()
    expect(within(card).getAllByRole('slider')).toHaveLength(3)
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')

    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 4 人に連絡する。'))
    expect(conclusion).toHaveTextContent(
      '前提を変えて試した結論。試しただけで、問題の設定はまだ変えていない。',
    )
    // 動かした決め方だけが重なる
    expect(decideTrial).toHaveBeenCalledTimes(1)
    expect(decideTrial.mock.calls[0]?.[1]).toMatchObject({ budget: 4, value: 24000, effect: 0.2 })

    // 元に戻すと, 決め直さずに元の結論に戻る
    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。'))
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')
    expect(decideTrial).toHaveBeenCalledTimes(1)
  })

  it('数の欄は範囲の中の数だけ受け付け, 割合は % で書く', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const box = within(card).getByRole('textbox', { name: '連絡する人数の上限 (数)' })
    fireEvent.change(box, { target: { value: '99' } })
    // 行の数 (40) を超える数は受け付けない
    await new Promise((resolve) => setTimeout(resolve, 400))
    expect(decideTrial).not.toHaveBeenCalled()
    fireEvent.change(box, { target: { value: '10' } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    expect(within(card).getByRole('slider', { name: '防げる割合' })).toHaveAttribute(
      'aria-valuetext',
      '20%',
    )
  })

  it('試しが成功した後に失敗したら, 前の試しの結論を外して試せなかったと添える', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const slider = within(card).getByRole('slider', { name: '連絡する人数の上限' })
    const conclusion = screen.getByRole('region', { name: '結論' })
    fireEvent.change(slider, { target: { value: '4' } })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 4 人に連絡する。'))
    decideTrial.mockRejectedValue(new Error('決められません。'))
    fireEvent.change(slider, { target: { value: '9' } })
    expect(await within(card).findByText(/試せなかった/)).toBeInTheDocument()
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion).not.toHaveTextContent('前提を変えて試した結論')
  })

  it('速く動かしても決め直しは 1 回で, 最後の値で決める', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const slider = within(card).getByRole('slider', { name: '連絡する人数の上限' })
    for (const value of ['2', '3', '4', '5']) fireEvent.change(slider, { target: { value } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    expect(decideTrial.mock.calls[0]?.[1]).toMatchObject({ budget: 5 })
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent(
        '40 人のうち 5 人に連絡する。',
      ),
    )
  })

  it('古い応答は新しい表示を上書きしない', async () => {
    // 1 回目の応答を遅らせ, 2 回目の後に返す
    let slow: (value: unknown) => void = () => {}
    decideTrial.mockReset()
    decideTrial
      .mockImplementationOnce(() => new Promise((resolve) => (slow = resolve)))
      .mockImplementationOnce((_id: string, decision: { budget: number }) =>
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
    const slider = within(card).getByRole('slider', { name: '連絡する人数の上限' })
    fireEvent.change(slider, { target: { value: '4' } })
    await waitFor(() => expect(decideTrial).toHaveBeenCalledTimes(1))
    fireEvent.change(slider, { target: { value: '6' } })
    const conclusion = screen.getByRole('region', { name: '結論' })
    await waitFor(() => expect(conclusion).toHaveTextContent('40 人のうち 6 人に連絡する。'))
    slow({
      decision: {
        decision: { type: 'select', budget: 4 },
        summary: { rows: 40, acting: 4, amount: 1000, expected_gain: 500 },
        sentences: [],
        notes: [],
      },
    })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(conclusion).toHaveTextContent('40 人のうち 6 人に連絡する。')
  })

  it('学習の評価が赤の結果は, 承知の上で結論を見るまで, カードも試した結論も出さない', async () => {
    current = {
      ...result,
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
    expect(await screen.findByText('結論はまだ出していません')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '前提を変えて試す' })).toBeNull()
    expect(screen.queryByText(/前提を変えて試した結論/)).toBeNull()
    expect(decideTrial).not.toHaveBeenCalled()
  })

  it('決め直せないときは, エラーを出して結論は替えない', async () => {
    decideTrial.mockRejectedValue(new Error('決められません。'))
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    expect(await within(card).findByText(/決められません。/)).toBeInTheDocument()
    expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent(
      '40 人のうち 7 人に連絡する。',
    )
  })

  const linked = () => {
    current = {
      ...result,
      problem_info: { id: 'p1', name: '解約の引き止め', pain: null },
    } as Result
    problemDecision.mockResolvedValue({
      questions: [
        { id: 'action.decision', value: { type: 'select', value: 24000, effect: 0.2, budget: 7 } },
      ],
    })
    answerProblemDecision.mockResolvedValue({})
  }

  it('問題の API を使えない単独の起動と, 動かす前は反映のボタンを出さない', async () => {
    linked()
    renderPage(false)
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    expect(within(card).queryByRole('button', { name: 'この値を問題に反映する' })).toBeNull()
  })

  it('反映は確認の後に, 動かした項目だけを問題の今の値に重ねて書く', async () => {
    linked()
    renderPage(true)
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    expect(within(card).queryByRole('button', { name: 'この値を問題に反映する' })).toBeNull()
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    fireEvent.click(await within(card).findByRole('button', { name: 'この値を問題に反映する' }))
    const dialog = await screen.findByRole('dialog', { name: 'この値を問題に反映する' })
    expect(dialog).toHaveTextContent('連絡する人数の上限: 7 人 から 4 人')
    expect(answerProblemDecision).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: '書き換える' }))
    await waitFor(() => expect(onProgress).toHaveBeenCalled())
    expect(answerProblemDecision).toHaveBeenCalledWith('p1', {
      type: 'select',
      value: 24000,
      effect: 0.2,
      budget: 4,
    })
    expect(
      await screen.findByText('問題に反映した。次の推論から、この値を使う。この結果は変わらない。'),
    ).toBeVisible()
  })

  it('問題の意思決定の型が違えば書き換えずに通知する', async () => {
    linked()
    problemDecision.mockResolvedValue({
      questions: [{ id: 'action.decision', value: { type: 'triage', miss_cost: 9 } }],
    })
    renderPage(true)
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    fireEvent.click(await within(card).findByRole('button', { name: 'この値を問題に反映する' }))
    const dialog = await screen.findByRole('dialog', { name: 'この値を問題に反映する' })
    fireEvent.click(within(dialog).getByRole('button', { name: '書き換える' }))
    expect(await within(dialog).findByText(/型と違う/)).toBeInTheDocument()
    expect(answerProblemDecision).not.toHaveBeenCalled()
  })

  /** 動かして反映のボタンを押し, 確認のダイアログを開く */
  const openReflect = async () => {
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '4' },
    })
    fireEvent.click(await within(card).findByRole('button', { name: 'この値を問題に反映する' }))
    return { card, dialog: await screen.findByRole('dialog', { name: 'この値を問題に反映する' }) }
  }

  it('書き込みに失敗したら, ダイアログを開いたままエラーを出す', async () => {
    linked()
    answerProblemDecision.mockRejectedValue(new Error('問題を書けません。'))
    renderPage(true)
    const { dialog } = await openReflect()
    fireEvent.click(within(dialog).getByRole('button', { name: '書き換える' }))
    expect(await within(dialog).findByText('問題を書けません。')).toBeInTheDocument()
    expect(dialog).toHaveAttribute('open')
    expect(onProgress).not.toHaveBeenCalled()
    expect(screen.queryByText(/問題に反映した。/)).toBeNull()
  })

  it('確認で「やめる」を押したら書き込まない', async () => {
    linked()
    renderPage(true)
    const { dialog } = await openReflect()
    fireEvent.click(within(dialog).getByRole('button', { name: 'やめる' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(problemDecision).not.toHaveBeenCalled()
    expect(answerProblemDecision).not.toHaveBeenCalled()
  })

  it('反映したら結果と推論パッケージの読みを無効にし, 次に動かしたら通知を消す', async () => {
    linked()
    renderPage(true)
    const invalidate = vi.spyOn(queryClient, 'invalidateQueries')
    const { card, dialog } = await openReflect()
    fireEvent.click(within(dialog).getByRole('button', { name: '書き換える' }))
    await screen.findByText(/問題に反映した。/)
    const keys = invalidate.mock.calls.map((call) => JSON.stringify(call[0]?.queryKey))
    expect(keys).toContain(JSON.stringify(['results']))
    expect(keys).toContain(JSON.stringify(['bundles']))
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '5' },
    })
    expect(screen.queryByText(/問題に反映した。/)).toBeNull()
  })

  it('失敗のエラーは, 開き直したときに消す', async () => {
    linked()
    answerProblemDecision.mockRejectedValueOnce(new Error('問題を書けません。'))
    renderPage(true)
    const { card, dialog } = await openReflect()
    fireEvent.click(within(dialog).getByRole('button', { name: '書き換える' }))
    await within(dialog).findByText('問題を書けません。')
    fireEvent.click(within(dialog).getByRole('button', { name: 'やめる' }))
    fireEvent.click(within(card).getByRole('button', { name: 'この値を問題に反映する' }))
    const again = await screen.findByRole('dialog', { name: 'この値を問題に反映する' })
    expect(within(again).queryByText('問題を書けません。')).toBeNull()
  })
})

describe('前提を変えて試すと答え合わせを数え直す', () => {
  // 答え合わせのある振り分けの結果 (14 日のうち 4 日に傘を持っていく)
  const triaged = {
    ...result,
    problem_terms: {
      action: 'に傘を持っていく',
      verb: '傘を持っていく',
      negative: '傘を持っていかない',
      unit: '日',
    },
    decision: {
      decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1 },
      summary: { rows: 14, acting: 4, expected_cost: 12.5 },
      sentences: [],
      notes: [],
    },
    ahead_tally: {
      rows: 11,
      pending: 3,
      missing: 0,
      outcomes: { hit: 1, miss: 2, false_alarm: 2, pass: 6 },
      loss: { actual: 12, always: 8, never: 15 },
    },
  } as unknown as Result

  beforeEach(() => {
    decideTrial.mockReset()
    current = triaged
    decideTrial.mockResolvedValue({
      decision: {
        decision: { type: 'triage', positive: '1', miss_cost: 10, false_alarm_cost: 1 },
        summary: { rows: 14, acting: 11, expected_cost: 20 },
        sentences: [],
        notes: [],
      },
      ahead_tally: {
        rows: 11,
        pending: 3,
        missing: 0,
        outcomes: { hit: 3, miss: 0, false_alarm: 6, pass: 2 },
        loss: { actual: 6, always: 8, never: 30 },
      },
      threshold: {
        type: 'triage',
        measure: 'probability',
        value: 1 / 11,
        inclusive: true,
        name: '回す確率のしきい値',
      },
    })
  })

  it('答え合わせは結論のカードより後に出す (狭い幅でも結論を先に読むため)', async () => {
    renderPage()
    const check = await screen.findByRole('region', { name: '答え合わせ' })
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(
      conclusion.compareDocumentPosition(check) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('動かす前と試した前提の数を並べ, 見込みの損は出さない', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent(
      '見込みの損は 12.5。見逃し 1 日の損を 5、空振り 1 日の損を 1 として、予測の確率から見積もった。',
    )
    fireEvent.change(within(card).getByRole('slider', { name: '見逃し 1 日の損' }), {
      target: { value: '10' },
    })
    const table = await within(card).findByRole('table')
    expect(card).toHaveTextContent(
      '傘を持っていく必要がある確率が 9.1% 以上の日を「傘を持っていく」と答える。',
    )
    const row = (name: string) => within(table).getByRole('rowheader', { name }).closest('tr')
    expect(row('「傘を持っていく」と答えた日')).toHaveTextContent('4 日11 日')
    expect(row('見逃し')).toHaveTextContent('2 日0 日')
    expect(row('空振り')).toHaveTextContent('2 日6 日')
    expect(card).toHaveTextContent('前提どうしは、見逃しと空振りの数で比べる。')
    // 損の数は並べず, 結論の補足からも見込みの損を外す
    expect(table).not.toHaveTextContent('損')
    expect(conclusion).not.toHaveTextContent('見込みの損')

    // 元に戻すと数え直しを外す
    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(within(card).queryByRole('table')).toBeNull())
  })
})

describe('前提を変えて試す間の, 判定の印と理由', () => {
  // 答え合わせで当てにできないと判定した振り分けの結果
  const judged = {
    ...result,
    problem_terms: {
      action: 'に傘を持っていく',
      verb: '傘を持っていく',
      negative: '傘を持っていかない',
      unit: '日',
    },
    decision: {
      decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1 },
      summary: { rows: 16, acting: 1, expected_cost: 12.5 },
      sentences: ['16 日のうち 1 日に傘を持っていく。'],
      notes: ['見逃しの損は 5。'],
    },
    ahead_tally: {
      rows: 16,
      pending: 3,
      missing: 0,
      outcomes: { hit: 1, miss: 3, false_alarm: 0, pass: 12 },
      loss: { actual: 15, always: 12, never: 20 },
    },
    brief: {
      decided: '16 日のうち 1 日に傘を持っていく。',
      verdict: 'unreliable',
      reason: '当てにできない。',
      next: '',
      points: ['当たり 13 日、見逃し 3 日。', '見逃しと空振りの損は 15。'],
    },
  } as unknown as Result

  beforeEach(() => {
    decideTrial.mockReset()
    current = judged
    // 試した前提で決め直した要約は, 決め直した後の結果と同じ決め方 (損を変えたので確認できない)
    decideTrial.mockResolvedValue({
      decision: {
        decision: { type: 'triage', positive: '1', miss_cost: 10, false_alarm_cost: 1 },
        summary: { rows: 16, acting: 3, expected_cost: 20 },
        sentences: ['16 日のうち 3 日に傘を持っていく。'],
        notes: ['見逃しの損は 10。'],
      },
      ahead_tally: {
        rows: 16,
        pending: 3,
        missing: 0,
        outcomes: { hit: 2, miss: 2, false_alarm: 1, pass: 11 },
        loss: { actual: 21, always: 12, never: 40 },
      },
      brief: {
        decided: '16 日のうち 3 日に傘を持っていく。',
        verdict: 'unknown',
        level: 'unknown',
        reason: '確認できない。',
        next: '',
        points: ['決め直した損得では、まだ判定していません。', '当たり 13 日、見逃し 2 日。'],
      },
    })
  })

  it('動かしている間は, 判定の印と箇条も試した前提の数にし, 戻すと元に戻す', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    // 「この結果: 失敗」の理由は, 結論のカードの中にある
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('この結果: 失敗')
    expect(conclusion).toHaveTextContent('当たり 13 日、見逃し 3 日。')
    fireEvent.change(within(card).getByRole('slider', { name: '見逃し 1 日の損' }), {
      target: { value: '10' },
    })
    await within(card).findByRole('table')
    // 印も箇条も試した前提で決め直した要約から出す (動かす前の前提の数と混ぜない)
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent('この結果: 注意'),
    )
    const tried = screen.getByRole('region', { name: '結論' })
    expect(tried).not.toHaveTextContent('この結果: 失敗')
    expect(document.body).toHaveTextContent('当たり 13 日、見逃し 2 日。')
    expect(document.body).not.toHaveTextContent('当たり 13 日、見逃し 3 日。')
    expect(document.body).toHaveTextContent(
      '結論の「この結果: 注意」の印と下の箇条も、試した前提で決め直したもの。',
    )
    // 印のすぐ下で, 試した前提の判定だと言う (保存した判定と取り違えないように)
    expect(tried).toHaveTextContent(
      'この印は、試した前提で決め直した判定。元に戻すと、保存した結果の判定に戻る。',
    )
    // 答え合わせの数も試した前提で数え直した数
    const outcomes = screen.getByRole('list', { name: '答え合わせの数' })
    expect(outcomes.querySelector('[data-outcome="miss"]')).toHaveTextContent('2 日')

    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() =>
      expect(screen.getByRole('region', { name: '結論' })).toHaveTextContent('この結果: 失敗'),
    )
    expect(document.body).toHaveTextContent('当たり 13 日、見逃し 3 日。')
    expect(document.body).not.toHaveTextContent('試した前提で決め直したもの。')
    expect(document.body).not.toHaveTextContent('この印は、試した前提で決め直した判定。')
  })

  it('動かしている間は, 意思決定の欄の件数と前提も試した値で決めた答えにする', async () => {
    renderPage()
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    const decision = screen.getByRole('region', { name: '意思決定 (だから何をするか)' })
    expect(decision).toHaveTextContent('16 日のうち 1 日に傘を持っていく。')
    fireEvent.change(within(card).getByRole('slider', { name: '見逃し 1 日の損' }), {
      target: { value: '10' },
    })
    await within(card).findByRole('table')
    await waitFor(() => expect(decision).toHaveTextContent('16 日のうち 3 日に傘を持っていく。'))
    expect(decision).not.toHaveTextContent('16 日のうち 1 日に傘を持っていく。')
    expect(decision).toHaveTextContent('見逃しの損は 10。')
    expect(decision).toHaveTextContent(
      '前提を変えて試した値で決めた答え。この結果には保存していない。',
    )

    fireEvent.click(within(card).getByRole('button', { name: '元に戻す' }))
    await waitFor(() => expect(decision).toHaveTextContent('16 日のうち 1 日に傘を持っていく。'))
    expect(decision).not.toHaveTextContent('前提を変えて試した値で決めた答え。')
  })
})

describe('正解の列と比べた行動の数と, 問題の設定の基準', () => {
  // 正解の列のある結果 (解約 10 人のうち 6 人に連絡し, 1 人は空振り)
  const counted = {
    ...result,
    check: {
      metric: 'accuracy',
      value: 0.9,
      baseline: 0.75,
      baseline_label: '継続',
      rows: 40,
      actions: { rows: 40, positives: 10, caught: 6, missed: 4, false_alarms: 1 },
    },
    brief: {
      decided: '40 人のうち 7 人に連絡する。',
      verdict: 'reliable',
      reason: '当てになる。',
      next: '',
      points: ['accuracy は 90%。'],
    },
    problem_info: {
      id: null,
      name: '解約',
      pain: null,
      success: '見逃しが今のやり方より少ない',
      baseline: '先月に問い合わせた人',
    },
  } as unknown as Result

  beforeEach(() => {
    decideTrial.mockReset()
    current = counted
    decideTrial.mockImplementation((_id: string, decision: { budget: number }) =>
      Promise.resolve({
        decision: {
          decision: { type: 'select', ...decision },
          summary: { rows: 40, acting: decision.budget, amount: 1000, expected_gain: 500 },
          sentences: [],
          notes: [],
        },
        actions: { rows: 40, positives: 10, caught: 9, missed: 1, false_alarms: 3 },
      }),
    )
  })

  it('結論の下に見逃しと空振りを出し, 試すと数え直す', async () => {
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent(
      '正解と比べた 40 人のうち、「解約」が正解なのは 10 人。そのうち 6 人は連絡する。残りの 4 人は見逃す。連絡する 7 人の内訳は、当たりが 6 人、空振りが 1 人。',
    )
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(reasons).toHaveTextContent('成功の基準 (問題の設定): 見逃しが今のやり方より少ない。')
    expect(reasons).toHaveTextContent('比べる相手 (問題の設定): 先月に問い合わせた人。')
    expect(reasons).toHaveTextContent(
      'この画面で確認できること (正解と比べた 40 人): 連絡する 7 人の内訳は、当たりが 6 人、空振りが 1 人。見逃し (「解約」が正解なのに、連絡する方に入らなかった人) は 4 人。',
    )
    expect(reasons).toHaveTextContent(
      'この画面は、上の比べる相手とは比べていない。比べているのは、常に「継続」と答える決め方との差。',
    )
    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '12' },
    })
    await waitFor(() =>
      expect(conclusion).toHaveTextContent(
        '正解と比べた 40 人のうち、「解約」が正解なのは 10 人。そのうち 9 人は連絡する。残りの 1 人は見逃す。連絡する 12 人の内訳は、当たりが 9 人、空振りが 3 人。',
      ),
    )
  })

  it('正解が欠けた行があれば, 比べた行で言い切って全体の件数を添える', async () => {
    current = {
      ...counted,
      check: {
        ...counted.check,
        actions: { rows: 36, positives: 10, caught: 6, missed: 4, false_alarms: 0 },
      },
    } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent(
      '全 40 人のうち、正解と比べたのは 36 人。その 36 人のうち、「解約」が正解なのは 10 人。そのうち 6 人は連絡する。残りの 4 人は見逃す。連絡する 6 人に空振りは無い。',
    )
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(reasons).toHaveTextContent(
      'この画面で確認できること (正解と比べた 36 人): 連絡する 6 人の内訳は、当たりが 6 人、空振りが 0 人。見逃し (「解約」が正解なのに、連絡する方に入らなかった人) は 4 人。',
    )
  })

  it('前の形の結果 (行動の数も基準も無い) では, 数の文と基準のまとまりを出さない', async () => {
    current = {
      ...counted,
      check: { ...counted.check, actions: undefined },
      problem_info: { id: null, name: '解約', pain: null },
    } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion.querySelector('[data-counted]')).toBeNull()
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(reasons.querySelector('[data-criteria]')).toBeNull()
    expect(reasons).toHaveTextContent('accuracy は 90%。')
  })

  it('段をつないだ結果では, 基準の文だけを出し, 1 つ目の段の比べる相手は出さない', async () => {
    current = {
      ...counted,
      chain: { problem: '解約', parts: [] },
    } as unknown as Result
    renderPage()
    const reasons = await screen.findByRole('region', { name: '当てにできる理由' })
    const criteria = reasons.querySelector('[data-criteria]')
    expect(criteria).toHaveTextContent('成功の基準 (問題の設定):')
    expect(criteria).not.toHaveTextContent('比べる相手')
    expect(criteria).not.toHaveTextContent('この画面で確認できること')
  })

  it('段をつないだ結果で試している間は, 基準の文だけを出し, 損の箇条を断りの下に戻す', async () => {
    const loss = '見逃しと空振りの損は 12。いつも連絡する場合は 8、いつも連絡しない場合は 15。'
    current = {
      ...counted,
      chain: { problem: '解約', parts: [] },
      problem_terms: { action: 'に連絡する', unit: '人', verb: '連絡する', negative: '連絡しない' },
      ahead_tally: {
        rows: 40,
        pending: 0,
        missing: 0,
        outcomes: null,
        loss: { actual: 12, always: 8, never: 15 },
      },
      brief: { ...counted.brief, points: [loss] },
    } as unknown as Result
    renderPage()
    const reasons = await screen.findByRole('region', { name: '当てにできる理由' })
    const criteria = reasons.querySelector('[data-criteria]')
    expect(criteria).toHaveTextContent(
      '損 (答え合わせできた 40 人): この結論どおりにした場合 12、常に連絡する場合 8、常に連絡しない場合 15。',
    )
    expect(within(reasons).queryByText(loss)).toBeNull()

    const card = await screen.findByRole('region', { name: '前提を変えて試す' })
    fireEvent.change(within(card).getByRole('slider', { name: '連絡する人数の上限' }), {
      target: { value: '12' },
    })
    await waitFor(() => expect(reasons.querySelector('[data-reasons-note]')).not.toBeNull())
    expect(reasons.querySelector('[data-criteria]')?.textContent).toBe(
      '成功の基準 (問題の設定): 見逃しが今のやり方より少ない。',
    )
    expect(within(reasons).getByText(loss)).toBeInTheDocument()
  })
})
