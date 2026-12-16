import type { Decision, LinkedProblem } from '../api/types'
import { STAGE_NAMES } from './stage'

/**
 * 判断だけを読む推論パッケージ (異常スコア, 効果, 値段, 需要, 検索) で,
 * つないだ問題の判断を返す (型が合わなければ null. 推論の欄の既定にする)
 */
export function linkedDecision(linked: LinkedProblem | null, type: string): Decision | null {
  const decision = linked?.decision ?? null
  return decision && String(decision.type) === type ? decision : null
}

/** 判断だけを読む推論パッケージの, 推論の欄の既定がどこから来たかの文 */
export function decisionSourceText(linked: LinkedProblem | null): string {
  if (!linked) {
    return '欄の既定は推論パッケージを作ったときの値。問題をつなぐと、問題の今の判断を既定にする。'
  }
  if (linked.decision) {
    return `欄の既定は問題「${linked.name}」の今の判断。問題を${STAGE_NAMES.problem}の段階で直すと、次にこの画面を開いたときから使う。`
  }
  return `問題「${linked.name}」: ${linked.text}`
}
