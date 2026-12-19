import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { Result } from '../../api/types'
import { ResultList } from './ResultList'

// 2 つの結果 (時刻の無い結果は id を出す)
const results: Result[] = ['r1', 'r2'].map((id) => ({
  id,
  bundle: null,
  bundle_id: null,
  source: 'new.csv',
  created_at: null,
  task: 'classification',
  summary: null,
  sentences: [],
}))

describe('結果の一覧で比べる結果を選ぶ', () => {
  it('上限まで選ぶと、選んでいない結果は選べない', () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList
            results={results}
            showBundle={false}
            selected={new Set(['r1'])}
            onToggle={() => {}}
            full
          />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(screen.getByLabelText('r1 の結果を比べる')).toBeEnabled()
    expect(screen.getByLabelText('r2 の結果を比べる')).toBeDisabled()
  })
})

describe('結果の一覧の文', () => {
  it('段をつないだ結果は、クラスの内訳でなく最終の答えと答え合わせの数を出す', () => {
    const chained: Result = {
      ...results[0]!,
      sentences: ['19 件のうち 19 件を予測。', '0 19 件 (100.0 %)。'],
      chain: { problem: '傘を持っていくか' } as unknown as Result['chain'],
      brief: {
        decided: '19 日のうち 1 日に傘を持っていく。',
        verdict: 'unknown',
        level: 'unclear',
        reason: '差がはっきりしない。',
        next: '続けて確認してください。',
        answer_check: '答え合わせできた 16 日のうち、当たり 13 日、見逃し 3 日、空振り 0 日。',
      },
    }
    const single: Result = {
      ...results[1]!,
      sentences: ['3 件のうち 3 件を予測。', '「良い」 3 件。'],
    }
    // 答え合わせを数えていない段をつないだ結果は、最終の答えの文だけ
    const unchecked: Result = {
      ...chained,
      id: 'r3',
      brief: {
        ...chained.brief!,
        decided: '20 日のうち 2 日に傘を持っていく。',
        reason:
          '差がはっきりしない。答え合わせできた 16 日で損を数えると、この答えは 15、いつも傘を持っていく場合は 12 で、答えの方が損が大きい。ただし、答え合わせできた日が 16 日と少ないので、まだ判断できません。',
        answer_check: undefined,
      },
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList results={[chained, single, unchecked]} showBundle={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(
      screen.getByText(
        '19 日のうち 1 日に傘を持っていく。 / 答え合わせできた 16 日のうち、当たり 13 日、見逃し 3 日、空振り 0 日。',
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/0 19 件/)).not.toBeInTheDocument()
    // 結論の良し悪しのラベルも出す (結果の画面の結論のカードと同じ)
    expect(screen.getAllByText('この結果: 注意')).toHaveLength(2)
    // 黄はバッジのすぐ後に理由の文の頭を出す (「注意」だけでは何に注意するかが分からないため)
    expect(document.querySelectorAll('[data-verdict-head]')).toHaveLength(2)
    // 何に注意するかを印の下に添える (理由の文の続きが無い結果は添えない)
    expect(
      screen.getByText('答え合わせできた日が 16 日と少ないので、まだ判断できません。'),
    ).toHaveAttribute('data-caution')
    expect(document.querySelectorAll('[data-caution]')).toHaveLength(1)
    // 長い理由の文の全文は出さない (2 行で切ると本当の理由が切れるため)
    expect(screen.queryByText(/損を数えると/)).not.toBeInTheDocument()
    // 要約の無い結果は、結論の文の頭の 2 つのまま
    expect(screen.getByText('3 件のうち 3 件を予測。 / 「良い」 3 件。')).toBeInTheDocument()
    expect(screen.getByText('20 日のうち 2 日に傘を持っていく。')).toBeInTheDocument()
  })

  it('灰の結果の何に注意するかの文は、灰の色で出す', () => {
    // 黄と灰を混ぜない (R33). 灰の理由の文は頭の言葉を持たない
    const gray: Result = {
      ...results[0]!,
      brief: {
        decided: '40 人のうち 7 人に連絡する。',
        verdict: 'unknown',
        level: 'unknown',
        reason: '正解の列が無いので比べられません。',
        next: '',
      },
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList results={[gray]} showBundle={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(screen.getByText('この結果: 判定できない')).toBeInTheDocument()
    expect(document.querySelector('[data-verdict-head]')).toBeNull()
    const head = document.querySelector('[data-caution]')
    expect(head).toHaveTextContent(/^正解の列が無いので比べられません。$/)
    expect(head).toHaveClass('text-ink-2')
    expect(head).not.toHaveClass('text-warning-text')
  })

  it('学習の評価にそろえた注意は、一覧では頭の 1 文だけを出す', () => {
    // 数を入れた続きの文は結果の画面で読む (各結果の下に同じ長い評価の文を並べないため)
    const aligned: Result = {
      ...results[0]!,
      brief: {
        decided: '40 人のうち 7 人に連絡する。',
        verdict: 'unknown',
        level: 'unclear',
        reason:
          '差がはっきりしない。学習の評価で比べる相手と差があるとは言えません。テスト用の 12 行で、accuracy は 91.7% (11/12) でした。',
        next: '',
      },
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList results={[aligned]} showBundle={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    const head = document.querySelector('[data-caution]')
    expect(head).toHaveTextContent(/^学習の評価で比べる相手と差があるとは言えません。$/)
    // 黄の文は黄の色で出す
    expect(head).toHaveClass('text-warning-text')
    // 全文はマウスを置くと読める
    expect(head).toHaveAttribute('title', expect.stringContaining('accuracy は 91.7%'))
  })

  it('段をつないでいない結果も、要約があれば意思決定の後の答えと結論の良し悪しを出す', () => {
    const decided: Result = {
      ...results[0]!,
      sentences: ['40 件のうち 40 件を予測。', '「継続」 33 件。'],
      brief: {
        decided: '40 人のうち 7 人に連絡する。',
        verdict: 'reliable',
        reason: '当てになる。',
        next: '確認する。',
      },
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList results={[decided]} showBundle={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(screen.getByText('40 人のうち 7 人に連絡する。')).toBeInTheDocument()
    expect(screen.queryByText(/「継続」/)).not.toBeInTheDocument()
    expect(screen.getByText('この結果: 良い')).toBeInTheDocument()
  })

  it('元の実験の判定が赤の結果は、注意の文を出さない', () => {
    const red: Result = {
      ...results[0]!,
      experiment_verdict: { level: 'bad', title: '失敗' } as Result['experiment_verdict'],
      brief: {
        decided: '19 日のうち 1 日に傘を持っていく。',
        verdict: 'unknown',
        level: 'unclear',
        reason:
          '差がはっきりしない。ただし、答え合わせできた日が 16 日と少ないので、まだ判断できません。',
        next: '続けて確認してください。',
      },
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ResultList results={[red]} showBundle={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(screen.getByText('結論はまだ出していない (学習の評価で失敗)')).toBeInTheDocument()
    expect(document.querySelector('[data-caution]')).toBeNull()
  })
})
