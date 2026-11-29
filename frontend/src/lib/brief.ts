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

/** 効果の結果の要約 (判定は, 数えられた Qini の係数 (テストと数え直し) が全て 0 より大きければ当てになり, 1 つでも 0 以下なら当てにならない. 係数は札に出さない) */
function upliftBrief(result: Result): Brief | null {
  const summary = upliftSummary(result)
  if (!summary) return null
  const treat = treatSummary(result)
  const decided = treat
    ? treat.acted > 0
      ? `効果の高い ${treat.acted.toLocaleString()} 行に配る案です.`
      : '配る行はありません.'
    : `${summary.predicted.toLocaleString()} 行の効果を見積もりました. 配る行は決めていません.`
  const test = summary.evaluations?.test?.qini ?? null
  const counted = summary.measured?.qini ?? null
  if (test === null && counted === null) {
    return {
      decided,
      verdict: 'unknown',
      reason: `${VERDICT_LABELS.unknown}. 分けて残した行の結果も, 渡した表で数え直した値もありません.`,
      next: '処置と結果の列のある表を渡して確かめてください.',
    }
  }
  const bad = (test ?? 1) <= 0 || (counted ?? 1) <= 0
  const good = (value: number) => (value > 0 ? '良い結果でした' : '良くない結果でした')
  const parts: string[] = []
  if (test !== null) parts.push(`分けて残した行で確かめると, でたらめに配るより${good(test)}`)
  if (counted !== null) {
    parts.push(
      test === null
        ? `渡した表で数え直すと, でたらめに配るより${good(counted)}`
        : counted > 0 === test > 0
          ? '渡した表で数え直しても同じでした'
          : `渡した表で数え直すと${good(counted)}`,
    )
  }
  // 片方だけ測れたときは, どちらだけで確かめたかを添える
  const only =
    test === null
      ? ' 分けて残した行の結果は無いので, 渡した表で数え直した値だけで確かめました.'
      : counted === null
        ? ' 渡した表での数え直しは無いので, 分けて残した行だけで確かめました.'
        : ''
  const verdict: Verdict = bad ? 'unreliable' : 'reliable'
  return {
    decided,
    verdict,
    reason: `${VERDICT_LABELS[verdict]}. ${parts.join(', ')}.${only}`,
    next: bad
      ? '配る前に少数の人で試験をして効果を確かめるか, 効果の見える列を足して学び直してください.'
      : '配る前に少数の人で試験をして, 実際の効果を確かめてください.',
  }
}

/**
 * 結果の画面の頭の 3 行の要約 (決めたこと, 確かさ, 次の手).
 * 判定はここだけで決める. 要約を持たない結果は null
 */
export function briefOf(result: Result): Brief | null {
  return upliftBrief(result)
}
