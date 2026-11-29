import type { Result } from '../api/types'
import { treatSummary, upliftSummary } from './uplift'

/** 当てになるかの 3 通り */
export type Verdict = 'reliable' | 'unreliable' | 'unknown'

/** 結果の画面の頭に置く 3 行の要約 */
export interface Brief {
  /** 何を決めたか */
  decided: string
  /** 当てになるか */
  verdict: Verdict
  /** 当てになるかの文 (判定の言葉と理由) */
  reason: string
  /** 次にすること */
  next: string
}

/** 当てになるかの判定の言葉 */
export const VERDICT_LABELS: Record<Verdict, string> = {
  reliable: '当てになります',
  unreliable: '当てになりません',
  unknown: '確かめられません',
}

/** Qini の係数の表し方 (小数 3 桁) */
function qiniText(value: number): string {
  return value.toFixed(3)
}

/** 効果の結果の要約 (判定は, テストの Qini の係数と数え直した値のどちらかが 0 以下なら当てにならない) */
function upliftBrief(result: Result): Brief | null {
  const summary = upliftSummary(result)
  if (!summary) return null
  const treat = treatSummary(result)
  const decided = treat
    ? treat.acted > 0
      ? `効果の高い ${treat.acted.toLocaleString()} 件に配る案です.`
      : '配る行はありません.'
    : `${summary.predicted.toLocaleString()} 件の効果を見積もりました. 配る件数は決めていません.`
  const test = summary.evaluations?.test?.qini ?? null
  const counted = summary.measured?.qini ?? null
  if (test === null && counted === null) {
    return {
      decided,
      verdict: 'unknown',
      reason: `${VERDICT_LABELS.unknown}. テストの結果も, 渡した表で数え直した値もありません.`,
      next: '処置と結果の列のある表を渡して確かめてください.',
    }
  }
  const bad = (test ?? 1) <= 0 || (counted ?? 1) <= 0
  const parts: string[] = []
  if (test !== null) {
    const good = test > 0
    parts.push(
      `テストで確かめると, でたらめに配るより${good ? '良く' : '良くなく'} (Qini の係数 ${qiniText(test)})`,
    )
  }
  if (counted !== null) {
    const good = counted > 0
    const same = test !== null && good === test > 0
    parts.push(
      test === null
        ? `渡した表で数え直すと, でたらめに配るより${good ? '良く' : '良くなく'} (Qini の係数 ${qiniText(counted)})`
        : same
          ? `渡した表で数え直しても同じでした (${qiniText(counted)})`
          : `渡した表で数え直すと${good ? '良く' : '良くなく'} (${qiniText(counted)})`,
    )
  }
  const verdict: Verdict = bad ? 'unreliable' : 'reliable'
  return {
    decided,
    verdict,
    reason: `${VERDICT_LABELS[verdict]}. ${parts.join(', ')}.`,
    next: bad
      ? '配る前に少数の人で試験をして効果を確かめるか, 効果の見える列を足して学び直してください.'
      : '配る前に少数の人で試験をして, 実際の効果を確かめてください.',
  }
}

/**
 * 結果の画面の頭の 3 行の要約 (何を決めたか, 当てになるか, 次にすること).
 * 判定はここだけで決める. 要約を持たない結果は null
 */
export function briefOf(result: Result): Brief | null {
  return upliftBrief(result)
}
