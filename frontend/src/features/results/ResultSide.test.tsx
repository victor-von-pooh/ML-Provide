import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { Result } from '../../api/types'
import { StageContext, type StageValue } from '../../lib/stage'
import { ResultSide } from './ClassSummary'

const base = {
  id: 'r1',
  bundle_id: 'u1',
  bundle: { name: '傘が要るか', path: '/bundles/umbrella' },
  source: '/data/latest.csv',
  created_at: '2026-01-01T00:00:00',
} as unknown as Result

const info = { id: 'c0ffee000001', name: '傘を持っていくか', pain: '傘を持っていくかを毎回迷う' }

/** 右の補足の欄を描く (stage は ML-Studio とのやり取りの差し替え) */
function renderSide(data: Result, stage: Partial<StageValue> = {}) {
  const value: StageValue = {
    project: null,
    onProjectChange: () => {},
    embedded: false,
    onProgressChange: () => {},
    ...stage,
  }
  render(
    <MemoryRouter>
      <StageContext.Provider value={value}>
        <ResultSide data={data} verdict={null} bundleAlive source="latest.csv" />
      </StageContext.Provider>
    </MemoryRouter>,
  )
  return screen.getByRole('complementary', { name: 'この結果の補足' })
}

describe('右の補足の欄の「この問題」', () => {
  it('つないだ問題の名前, 課題, 行動の言い方, 数え方を出す', () => {
    const side = renderSide({
      ...base,
      problem_info: info,
      problem_terms: {
        action: 'に傘を持っていく',
        unit: '日',
        verb: '傘を持っていく',
        loss_unit: '円',
      },
    })
    const card = within(side).getByRole('heading', { name: 'この問題' }).parentElement
    expect(card).toHaveTextContent('傘を持っていくか')
    expect(card).toHaveTextContent('傘を持っていくかを毎回迷う')
    expect(card).toHaveTextContent('行動: 傘を持っていく')
    expect(card).toHaveTextContent('数え方: 日')
    expect(card).toHaveTextContent('損の単位: 円')
    // 単独では問題の設定の段階へ移れない
    expect(screen.queryByRole('button', { name: '問題の設定を開く' })).not.toBeInTheDocument()
  })

  it('問題につないでいない結果と前に保存した結果では出さない', () => {
    renderSide(base)
    expect(screen.queryByRole('heading', { name: 'この問題' })).not.toBeInTheDocument()
  })

  it('問題の値が無い段をつないだ結果は, 問題の名前だけを出す', () => {
    renderSide({
      ...base,
      chain: { problem_id: 'c0ffee000001', problem: '傘を持っていくか', final: '傘', parts: [] },
    } as unknown as Result)
    expect(screen.getByText('傘を持っていくか')).toBeInTheDocument()
  })

  it('ML-Studio の下では, 保存場所の問題なら問題の設定の段階へ移れる', () => {
    const onProjectChange = vi.fn()
    const onStageChange = vi.fn()
    renderSide({ ...base, problem_info: info }, { onProjectChange, onStageChange })
    fireEvent.click(screen.getByRole('button', { name: '問題の設定を開く' }))
    expect(onProjectChange).toHaveBeenCalledWith('c0ffee000001')
    expect(onStageChange).toHaveBeenCalledWith('problem')
  })

  it('保存場所の外の問題には, 移るボタンを出さない', () => {
    renderSide({ ...base, problem_info: { ...info, id: null } }, { onStageChange: vi.fn() })
    expect(screen.getByText('傘を持っていくか')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '問題の設定を開く' })).not.toBeInTheDocument()
  })
})
