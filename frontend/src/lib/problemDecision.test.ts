import { describe, expect, it } from 'vitest'

import type { LinkedProblem } from '../api/types'
import { decisionSourceText, linkedDecision } from './problemDecision'

const LINKED: LinkedProblem = {
  name: 'クーポン',
  path: '/p/problem.yaml',
  version: 'v1',
  created_at: '2026-01-01',
  role: '効果を見積もる',
  handled: false,
  decision: { type: 'treat', budget: 30 } as unknown as LinkedProblem['decision'],
  conclusion: {},
  horizon: null,
  basis: null,
  text: '意思決定: 配る (配る数の上限 30)',
  issues: [],
}

describe('つないだ問題の判断', () => {
  it('型が合う判断だけを既定にする', () => {
    expect(linkedDecision(LINKED, 'treat')).toEqual({ type: 'treat', budget: 30 })
    expect(linkedDecision(LINKED, 'triage')).toBeNull()
    expect(linkedDecision(null, 'treat')).toBeNull()
  })

  it('既定の出どころを文にする', () => {
    expect(decisionSourceText(LINKED)).toContain('問題「クーポン」の今の判断')
    expect(decisionSourceText(null)).toContain('問題をつなぐと')
    expect(decisionSourceText({ ...LINKED, decision: null, text: '合う判断が無い' })).toBe(
      '問題「クーポン」: 合う判断が無い',
    )
  })
})
