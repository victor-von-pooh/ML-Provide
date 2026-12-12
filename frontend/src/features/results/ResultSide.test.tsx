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

describe('右の補足の欄の読み方', () => {
  it('画面で決めた読み方の結果は, 列の名前の行, データの始まる行, 列の名前を出す', () => {
    const side = renderSide({
      ...base,
      options: {
        header_row: 2,
        data_start: 5,
        columns: [0, 1, 4],
        names: ['date', 'temp_mean', 'temp_max'],
        headers: [],
        header: null,
      },
    })
    const line = within(side).getByText(/^読み方:/)
    expect(line).toHaveTextContent('列の名前は 3 行目')
    expect(line).toHaveTextContent('データは 6 行目から')
    expect(line).toHaveTextContent('使う列は date、temp_mean、temp_max')
  })

  it('読み方を決めていない結果では出さない', () => {
    const side = renderSide({ ...base, options: null })
    expect(within(side).queryByText(/読み方/)).not.toBeInTheDocument()
  })

  it('名前は title に全て置く', () => {
    const names = Array.from({ length: 7 }, (_, i) => `c${i + 1}`)
    const side = renderSide({ ...base, options: { header_row: 0, data_start: 1, names } })
    const line = within(side).getByText(/^読み方:/)
    expect(line).toHaveTextContent('使う列は c1、c2、c3、c4、c5 ほか 2 列')
    expect(line).toHaveAttribute('title', names.join('、'))
  })

  it('具体的に言えることが無い読み方では出さない', () => {
    const side = renderSide({ ...base, options: { headers: [], header: null } })
    expect(within(side).queryByText(/読み方/)).not.toBeInTheDocument()
  })

  it('前に保存した読み方の値が無い結果でも出さない', () => {
    const side = renderSide(base)
    expect(within(side).queryByText(/読み方/)).not.toBeInTheDocument()
  })
})
