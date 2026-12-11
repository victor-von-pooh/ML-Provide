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
        reason: '確認できない。',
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
        reason: '確認できない。答え合わせできた日が 16 日と少ないので、まだ判断できない。',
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
    // 何に注意するかを印の下に添える (理由の文の続きが無い結果は添えない)
    expect(
      screen.getByText('答え合わせできた日が 16 日と少ないので、まだ判断できない。'),
    ).toHaveAttribute('data-caution')
    expect(document.querySelectorAll('[data-caution]')).toHaveLength(1)
    // 要約の無い結果は、結論の文の頭の 2 つのまま
    expect(screen.getByText('3 件のうち 3 件を予測。 / 「良い」 3 件。')).toBeInTheDocument()
    expect(screen.getByText('20 日のうち 2 日に傘を持っていく。')).toBeInTheDocument()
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
})
