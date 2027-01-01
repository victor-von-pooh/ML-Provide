import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Brief, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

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

let current: Result = sorting

// 行の表 (行動の列は真偽)
let tableRows = { total: 0, offset: 0, columns: [], rows: [] } as Rows

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(tableRows),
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

/** 結論のカードの判定のラベル (data-verdict を持つ要素) */
async function verdictLabel(): Promise<HTMLElement> {
  const card = await screen.findByRole('region', { name: '結論' })
  return card.querySelector('[data-verdict]') as HTMLElement
}

// バックエンドが決めた要約 (判定は ML-Provide のバックエンドの 1 か所)
const reliable: Brief = {
  decided: '40 行のうち 34 行を「四角」と判断しました。',
  verdict: 'reliable',
  reason:
    '当てになります。正解の列と比べた accuracy は 80 % (32 / 40) で、この表で最も多い答え「四角」を選んだ場合 (35 %) を上回ります。',
  next: '新しい表でも同じ accuracy になるか確認してから使ってください。',
  points: [
    'accuracy は 80 % (40 件中 32 件)。',
    'いつも「四角」と答えるだけでも 35 % になる。',
    'いつも同じ答えを選ぶより、よく当たる。',
  ],
}

// 対象を選ぶ意思決定 (40 件のうち 7 件)
const decision = {
  decision: {
    type: 'select',
    positive: '四角',
    value: 24000,
    cost: 1500,
    effect: 0.2,
    budget: 300,
  },
  summary: { rows: 40, acting: 7, amount: 10500, expected_gain: 3000 },
  sentences: ['見込みの得が正の行を上限まで選ぶと、40 件のうち 7 件 (費用の合計 10,500)'],
  notes: ['前提'],
}

describe('分類の結果の結論, 理由, 前提', () => {
  it('判定のラベル, 決めたことの 1 文, 当てにできる理由の箇条を出す', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    const label = await verdictLabel()
    expect(label).toHaveAttribute('data-verdict', 'reliable')
    expect(label).toHaveTextContent('この結果: 良い')
    const card = screen.getByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('40 行のうち 34 行を「四角」と判断しました')
    expect(card).not.toHaveTextContent('判断しました。')
    const reasons = screen.getByRole('region', { name: '当てにできる理由' })
    expect(
      within(reasons)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(reliable.points)
    // 意思決定が無い 2 つの種類の分類は, 前提を決めて試す案内
    const premise = screen.getByRole('region', { name: '何をするか' })
    expect(premise).toHaveTextContent('まだ決めていません。')
    expect(within(premise).getByRole('button', { name: '前提を決めて試す' })).toBeInTheDocument()
  })

  it('意思決定しないと答えた問題の分類の結果は、前提を決めて試すボタンを出さない', async () => {
    current = {
      ...sorting,
      brief: reliable,
      problem_info: { id: 'p1', name: '図形の仕分け', pain: null, decision: 'none' },
    }
    renderPage()
    const premise = await screen.findByRole('region', { name: '何をするか' })
    expect(premise).toHaveTextContent(
      '問題の設定で、意思決定はしないと答えました。予測を見て人が決めます。',
    )
    expect(premise).toHaveTextContent(
      '損得で決めたいときは、問題の設定で意思決定の型を選び直してください。',
    )
    expect(within(premise).queryByRole('button', { name: '前提を決めて試す' })).toBeNull()
  })

  it('当てにできない要約は失敗のラベルと, なぜ当てにできないかを出す', async () => {
    current = {
      ...sorting,
      brief: {
        ...reliable,
        verdict: 'unreliable',
        reason: '当てになりません。accuracy が基準を上回りません。',
        points: ['accuracy は 30 % (40 件中 12 件)。', 'いつも同じ答えを選ぶ場合を上回らない。'],
      },
    }
    renderPage()
    const label = await verdictLabel()
    expect(label).toHaveAttribute('data-verdict', 'unreliable')
    expect(label).toHaveTextContent('この結果: 失敗')
    // 当てにできない結論は弱めて見せる. 枠を赤にし, 見出しで当てにできないと言い, 理由をカードに入れる
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).toHaveAttribute('data-weak')
    expect(
      within(conclusion).getByRole('heading', { name: 'この結論は当てにできません' }),
    ).toBeInTheDocument()
    expect(conclusion).toHaveTextContent('いつも同じ答えを選ぶ場合を上回らない。')
    expect(screen.queryByRole('region', { name: 'なぜ当てにできないか' })).toBeNull()
    // 結論の文は隠さずに, 参考として小さく残す
    expect(conclusion.querySelector('[data-reference]')).toHaveTextContent(/^出た結論 \(参考\): /)
  })

  it('当てにできる結論は, 弱めずに大きな 1 文で出す', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    expect(await verdictLabel()).toHaveTextContent('この結果: 良い')
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion).not.toHaveAttribute('data-weak')
    expect(conclusion).toHaveTextContent('結論')
    expect(conclusion.querySelector('[data-reference]')).toBeNull()
    expect(screen.getByRole('region', { name: '当てにできる理由' })).toBeInTheDocument()
  })

  it('箇条の無い前の API は, 理由の文の続きを 1 つの箇条にする', async () => {
    current = {
      ...sorting,
      brief: {
        ...reliable,
        verdict: 'unknown',
        level: 'unknown',
        reason: '比べる行がありません。',
        points: undefined,
      },
    }
    renderPage()
    expect(await verdictLabel()).toHaveTextContent('この結果: 判定できない')
    // 理由の文の続きは結論のカードに出すので, 同じ文を箇条には重ねない
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(conclusion.querySelector('[data-caution]')).toHaveTextContent('比べる行がありません。')
    // 灰の文は灰の色で出す (黄と灰を混ぜない)
    expect(conclusion.querySelector('[data-caution]')).toHaveClass('text-ink-2')
    expect(conclusion.querySelector('[data-caution]')).not.toHaveClass('text-warning-text')
    // (たたんだ「詳しく」の中の理由の全文は数えない. 灰の理由の文は頭の言葉を持たないので同じ文になる)
    expect(
      screen.getAllByText('比べる行がありません。').filter((item) => !item.closest('details')),
    ).toHaveLength(1)
  })

  it('「この結果: 注意」の結論の下に, 何に注意するかを出す', async () => {
    current = {
      ...sorting,
      brief: {
        ...reliable,
        verdict: 'unknown',
        level: 'unclear',
        reason:
          '差がはっきりしない。答え合わせできた 16 日で損を数えると、この答えは 15、いつも傘を持っていく場合は 12 で、答えの方が損が大きい。ただし、答え合わせできた日が 16 日と少ないので、まだ判断できません。',
      },
    }
    renderPage()
    expect(await verdictLabel()).toHaveTextContent('この結果: 注意')
    // 黄はバッジのすぐ後に理由の文の頭を出す
    expect(await verdictLabel()).toHaveTextContent('差がはっきりしない')
    const conclusion = screen.getByRole('region', { name: '結論' })
    // 長い理由の文から, 何に注意するかだけを出す (頭の「ただし、」は外す)
    const caution = conclusion.querySelector('[data-caution]') as HTMLElement
    expect(caution).toHaveTextContent(
      /^答え合わせできた日が 16 日と少ないので、まだ判断できません。$/,
    )
    // 黄の文は黄の色で出す
    expect(caution).toHaveClass('text-warning-text')
    // 結論の大きな 1 文を読んだ後に読むよう, 1 文の後ろに置く
    const sentence = conclusion.querySelector('[data-sentence]') as HTMLElement
    expect(
      sentence.compareDocumentPosition(caution) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
    expect(conclusion).not.toHaveAttribute('data-weak')
  })

  it('注意の文と同じ箇条は, 理由の箇条に重ねて出さない', async () => {
    const why = '答え合わせできた日が 16 日と少ないので、まだ判断できません。'
    current = {
      ...sorting,
      brief: {
        ...reliable,
        verdict: 'unknown',
        level: 'unclear',
        reason: `差がはっきりしない。答え合わせできた 16 日で損を数えると、この答えは 15。ただし、${why}`,
        points: [why, '見逃しと空振りの損は 15。'],
      },
    }
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion.querySelector('[data-caution]')).toHaveTextContent(why)
    const reasons = screen.getByRole('region', { name: '差がはっきりしない理由' })
    expect(
      within(reasons)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(['見逃しと空振りの損は 15。'])
  })

  it('答えた比べる相手と比べていない結果は, 何を上回ったかの見出しをラベルの横に出す', async () => {
    current = {
      ...sorting,
      brief: { ...reliable, title: '常に同じ値を返すモデルを上回りました' },
    }
    renderPage()
    const label = await verdictLabel()
    // 色はこの結果の判定のまま (緑)
    expect(label).toHaveAttribute('data-verdict', 'reliable')
    expect(label).toHaveTextContent('この結果: 良い')
    expect(label.querySelector('[data-verdict-title]')).toHaveTextContent(
      '常に同じ値を返すモデルを上回りました',
    )
  })

  it('見出しの無い結果は, ラベルの横に何も添えない', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    expect((await verdictLabel()).querySelector('[data-verdict-title]')).toBeNull()
  })

  it('当てになる結果の結論には, 注意の文を出さない', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    expect(await verdictLabel()).toHaveTextContent('この結果: 良い')
    expect(screen.getByRole('region', { name: '結論' }).querySelector('[data-caution]')).toBeNull()
  })

  it('意思決定の無い結果は, 問題のガードレール指標を数えていないと言う', async () => {
    current = {
      ...sorting,
      brief: reliable,
      problem_guard: { name: '値付けのやり直し', unit: '枚', better: 'lower', line: 3 },
    } as unknown as Result
    renderPage()
    const card = await screen.findByRole('region', { name: 'ガードレール指標' })
    expect(card).toHaveTextContent(
      '「値付けのやり直し」 (しきい値は 3 枚 以下) は、この結果では数えていません。',
    )
  })

  it('意思決定があれば, 選ぶ件数の 1 文, 費用の補足, 前提のタイルを出す', async () => {
    current = { ...sorting, brief: reliable, decision } as unknown as Result
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('40 件のうち 7 件を選ぶ。')
    expect(card).toHaveTextContent('費用は合わせて 10,500、見込みの得は 3,000。')
    const premise = screen.getByRole('region', { name: '決めた前提' })
    expect(within(premise).getByText('防げる割合').nextElementSibling).toHaveTextContent('20%')
    expect(within(premise).getByText('行動する件数の上限').nextElementSibling).toHaveTextContent(
      '300',
    )
    expect(within(premise).getByRole('button', { name: '前提を直す' })).toBeInTheDocument()
  })

  it('問題の言葉 (何をするか, 何を数えるか) があれば, その言葉で書く', async () => {
    current = {
      ...sorting,
      brief: reliable,
      decision,
      problem_terms: { action: 'に連絡する', unit: '人' },
    } as unknown as Result
    renderPage()
    expect(await screen.findByRole('region', { name: '結論' })).toHaveTextContent(
      '40 人のうち 7 人に連絡する。',
    )
  })

  it('問題の言葉があれば, 行ごとの表の行動の列も行動の言い方で書く', async () => {
    tableRows = {
      total: 2,
      offset: 0,
      columns: ['index', 'status', 'prediction', 'action'],
      rows: [
        { index: 0, status: 'ok', prediction: '解約', action: true },
        { index: 1, status: 'ok', prediction: '継続', action: false },
      ],
    } as unknown as Rows
    current = {
      ...sorting,
      brief: reliable,
      decision,
      problem_terms: { action: 'に連絡する', unit: '人', verb: '連絡する', negative: '連絡しない' },
    } as unknown as Result
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    expect(within(table).getByText('連絡する')).toBeInTheDocument()
    expect(within(table).getByText('連絡しない')).toBeInTheDocument()
    tableRows = { total: 0, offset: 0, columns: [], rows: [] } as Rows
  })

  it('要約が無い結果は, 判定のラベルと理由を出さずに結論の文を出す', async () => {
    current = { ...sorting, brief: null }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('40 件のうち 40 件を予測')
    expect(card.querySelector('[data-verdict]')).toBeNull()
    expect(screen.queryByRole('region', { name: 'なぜ当てにできないか' })).toBeNull()
  })

  it('予測の表は「詳しく」に畳み, 決め直しは「調整する」に置く', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    const more = await screen.findByRole('region', { name: '詳しく' })
    expect(within(more).getByText('予測と判断の表 (40 件)')).toBeInTheDocument()
    const adjust = screen.getByRole('region', { name: '調整する' })
    expect(within(adjust).getByText('意思決定 (だから何をするか)')).toBeInTheDocument()
    for (const details of Array.from(more.querySelectorAll('details')))
      expect(details.open).toBe(false)
  })

  it('要約の常体の 1 文と補足があれば, 結論のカードに使う', async () => {
    current = {
      ...sorting,
      brief: {
        ...reliable,
        headline: '40 件のうち 34 件を「四角」と判断した',
        headline_note: '保留の 2 件は accuracy に数えない。',
      },
    }
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('40 件のうち 34 件を「四角」と判断した')
    expect(card).toHaveTextContent('保留の 2 件は accuracy に数えない。')
    expect(card).not.toHaveTextContent('判断しました')
  })

  it('意思決定のまとめに件数が無ければ, 要約の 1 文に戻す (画面を落とさない)', async () => {
    current = {
      ...sorting,
      brief: { ...reliable, headline: '40 件のうち 34 件を「四角」と判断した' },
      decision: { ...decision, summary: { amount: 10500 } },
    } as unknown as Result
    renderPage()
    const card = await screen.findByRole('region', { name: '結論' })
    expect(card).toHaveTextContent('40 件のうち 34 件を「四角」と判断した')
    expect(card).not.toHaveTextContent('費用は合わせて')
  })

  it('この結果の判定と元の学習の判定を, 何の判定かを添えて書き分ける', async () => {
    current = {
      ...sorting,
      brief: reliable,
      experiment_verdict: {
        level: 'unknown',
        title: '判定できません',
        text: null,
        chance: null,
        reason: '元の実験をたどれません',
        split: null,
        rows: null,
        p_value: null,
      },
    }
    renderPage()
    expect(await verdictLabel()).toHaveTextContent('この結果: 良い')
    const side = screen.getByRole('complementary', { name: 'この結果の補足' })
    expect(side).toHaveTextContent('学習の評価: 判定できない')
    expect(side).toHaveTextContent('この結果の判定には使っていません。')
    expect(side).not.toHaveTextContent('判定できません')
  })
})

describe('分類の結果の入力の注意', () => {
  it('何期先の予測かと, 推論に使わなかった列を結論の前に出す', async () => {
    current = {
      ...sorting,
      brief: reliable,
      horizon: 3,
      unused_columns: ['天気概況', 'prediction'],
      unused_checked: true,
      columns: ['label', 'prediction', 'decision', 'target_time'],
    }
    renderPage()
    const notes = await screen.findByRole('note', { name: '推論に渡したデータの注意' })
    expect(notes).toHaveTextContent('各行の予測は、その行の時点から 3 期先の値です。')
    expect(notes).toHaveTextContent('何の時点の予測かは target_time の列にあります。')
    expect(notes).toHaveTextContent('ファイルにある prediction は前の推論の結果の列なので')
    // 結果に関わらない列は, 結論の前に出さず, 前提の下の閉じた補足に畳む
    expect(notes).not.toHaveTextContent('推論に使わなかった列: 天気概況。')
    const unused = screen.getByRole('note', { name: '推論に使わなかった列の補足' })
    expect(unused).toHaveTextContent('補足: 推論に使わなかった列 (結果には影響しません)')
    expect(unused).toHaveTextContent('推論に使わなかった列: 天気概況。')
    // 学習のデータと照らし合わせた結果なので, 学習のデータに無い列と言い切る
    expect(unused).toHaveTextContent('学習のデータに無い列なので、モデルは使っていません。')
    expect(unused.querySelector('details[data-unused]')).not.toHaveAttribute('open')
    // 補足は結論より後ろにある
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(
      conclusion.compareDocumentPosition(unused) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('重複する行の予測が入った行の数を結論の前に出す', async () => {
    current = { ...sorting, brief: reliable, copied_rows: 3 }
    renderPage()
    const notes = await screen.findByRole('note', { name: '推論に渡したデータの注意' })
    expect(notes).toHaveTextContent('重複とみなした 3 行には、その行の予測ではなく、')
    const conclusion = screen.getByRole('region', { name: '結論' })
    expect(
      notes.compareDocumentPosition(conclusion) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('何期先でもなく, 使わなかった列も無ければ出さない', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    await verdictLabel()
    expect(screen.queryByRole('note', { name: '推論に渡したデータの注意' })).toBeNull()
  })
})

describe('結論を先に読む並び', () => {
  // 学習の評価が黄で「差がはっきりしない」にそろえた要約 (注意の文の続きは理由の箇条の先頭にある)
  const named = '問題の設定で答えた比べる相手「問い合わせが多い会員に連絡する」とは比べていません。'
  const detail = `テスト用の 12 行で、accuracy は 91.7% (11/12) でした。${named}その相手とも比べるには、「今のやり方をデータでどう書きますか」に答えて学習し直してください。`
  const head = '学習の評価で常に同じ値を返すモデルと差があるとは言えません。'
  const untested = `${named}その相手とも比べるには、学習・評価の段階で「今のやり方をデータでどう書きますか」に答えて学習し直し、推論パッケージを作り直してください。`
  const unknown: Brief = {
    ...reliable,
    verdict: 'unknown',
    level: 'unclear',
    reason: `差がはっきりしない。${head}${detail}`,
    points: [
      `学習のときの評価 (学習に使っていない行): ${detail}`,
      '同じ 12 件で、常に「no」を返すモデルの accuracy は 75% です。',
      untested,
    ],
  }
  const chosen = {
    total: 7,
    offset: 0,
    columns: ['index', 'member_id', 'gain_if_acted'],
    rows: [
      { index: 31, member_id: 'm31', gain_if_acted: 1680 },
      { index: 67, member_id: 'm67', gain_if_acted: 1576 },
    ],
    sort: 'gain_if_acted',
    descending: true,
    title_column: 'member_id',
    titles: ['m31', 'm67'],
  } as Rows

  afterEach(() => {
    tableRows = { total: 0, offset: 0, columns: [], rows: [] } as Rows
  })

  it('注意の文は頭の 1 文だけを結論に出し、同じ説明は理由の欄に 1 回だけ出す', async () => {
    current = { ...sorting, brief: unknown, decision } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion.querySelector('[data-caution]')).toHaveTextContent(new RegExp(`^${head}$`))
    expect(conclusion.querySelector('[data-caution-more]')).toHaveTextContent(
      '詳しい理由は、下の「差がはっきりしない理由」にあります。',
    )
    const reasons = screen.getByRole('region', { name: '差がはっきりしない理由' })
    const items = within(reasons)
      .getAllByRole('listitem')
      .map((item) => item.textContent)
    expect(items).toEqual([
      '学習のときの評価 (学習に使っていない行): テスト用の 12 行で、accuracy は 91.7% (11/12) でした。',
      '同じ 12 件で、常に「no」を返すモデルの accuracy は 75% です。',
      untested,
    ])
    // 結論のカードで削った続きの文は, 全て理由の欄に出ている (どちらからも消えない)
    for (const part of [
      'テスト用の 12 行で、accuracy は 91.7% (11/12) でした。',
      named,
      'その相手とも比べるには、',
    ])
      expect(reasons).toHaveTextContent(part)
    // 開かずに読む結論のカードと理由の欄では, 比べていない相手の文は 1 回だけ
    const visible = `${conclusion.textContent ?? ''}${reasons.textContent ?? ''}`
    expect(visible.split(named)).toHaveLength(2)
  })

  it('結論の判定が黄なら、理由の見出しを「差がはっきりしない理由」にする', async () => {
    current = {
      ...sorting,
      brief: { ...unknown, level: 'unclear' },
      decision,
    } as unknown as Result
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    expect(screen.getByRole('region', { name: '差がはっきりしない理由' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'なぜ判定できないか' })).toBeNull()
  })

  it('選んだ行の上位を、開かずに結論のカードと理由の欄の間に出す', async () => {
    tableRows = chosen
    current = { ...sorting, brief: unknown, decision } as unknown as Result
    renderPage()
    const list = await screen.findByRole('list', { name: '選んだ 7 件の上位' })
    expect(within(list).getAllByRole('listitem')).toHaveLength(2)
    const conclusion = screen.getByRole('region', { name: '結論' })
    const reasons = screen.getByRole('region', { name: '差がはっきりしない理由' })
    expect(conclusion.compareDocumentPosition(list) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(list.compareDocumentPosition(reasons) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    // 一覧は 1 か所だけ (③ 詳しく見る欄には重ねない)
    expect(screen.getAllByRole('region', { name: '選んだ行' })).toHaveLength(1)
  })

  it('問題の言葉に答えていなければ、答えると結論がどう変わるかを結論のカードで 1 回だけ言う', async () => {
    const problem_info = { id: 'p1', name: '会員の解約', pain: null }
    current = { ...sorting, brief: reliable, decision, problem_info } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    const hint =
      '問題の設定で行動の言い方、数え方と損得の値の単位に答えると、結論に何をするかと単位が出ます。'
    expect(conclusion.querySelector('[data-terms-hint]')).toHaveTextContent(hint)
    expect(screen.getAllByText(hint)).toHaveLength(1)
  })

  it('問題の言葉に全て答えたか、問題の設定から来ていない結果では、案内を出さない', async () => {
    const problem_info = { id: 'p1', name: '会員の解約', pain: null }
    const problem_terms = { action: 'に連絡する', unit: '人', loss_unit: '円' }
    current = {
      ...sorting,
      brief: reliable,
      decision,
      problem_info,
      problem_terms,
    } as unknown as Result
    renderPage()
    const conclusion = await screen.findByRole('region', { name: '結論' })
    expect(conclusion).toHaveTextContent('40 人のうち 7 人に連絡する。')
    expect(conclusion.querySelector('[data-terms-hint]')).toBeNull()
  })
})
