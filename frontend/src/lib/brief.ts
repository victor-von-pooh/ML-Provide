import type { Result } from '../api/types'
import { formatValue } from './format'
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

/** 割合を「30 %」のように % で書く */
function percentText(share: number): string {
  return `${Number((share * 100).toFixed(1))} %`
}

/** 正解の列と比べて確かめられないときの理由 */
function unknownReason(result: Result): string {
  if (result.forecast) return '何段も先まで予測した結果は, 正解の列と 1 行ずつ比べられません.'
  if (!result.has_target) return '渡した表に正解の列がありません.'
  return '正解の列と比べられる行がありません.'
}

/** 分類と量の結果の要約 (判定は, 正解の列と比べた値が基準を上回るか下回るか) */
function checkBrief(result: Result): Brief | null {
  const summary = result.summary
  const classification = result.task === 'classification'
  const amount = result.task === 'regression' || result.task === 'forecasting'
  if (!summary || result.column_output === false || (!classification && !amount)) return null
  let decided: string
  if (classification) {
    const top = (summary.decisions ?? []).find((item) => item.decision !== '予測なし')
    decided = top
      ? `${summary.predicted.toLocaleString()} 件のうち ${top.count.toLocaleString()} 件を${top.decision}と判断しました.`
      : `${summary.predicted.toLocaleString()} 件を予測しました.`
  } else {
    const mean = result.summary?.values?.mean
    decided =
      mean === undefined
        ? `${summary.predicted.toLocaleString()} 件の値を予測しました.`
        : `${summary.predicted.toLocaleString()} 件の値を予測しました (平均 ${formatValue(mean)}).`
  }
  const check = result.check
  if (!check || result.forecast) {
    return {
      decided,
      verdict: 'unknown',
      reason: `${VERDICT_LABELS.unknown}. ${unknownReason(result)}`,
      next: '正解のある表を渡して確かめてください.',
    }
  }
  if (check.metric === 'accuracy') {
    const right = Math.round(check.value * check.rows)
    const verdict: Verdict = check.value > check.baseline ? 'reliable' : 'unreliable'
    const same = `正解の列と比べた正解率は ${percentText(check.value)} (${right.toLocaleString()} / ${check.rows.toLocaleString()}) で, いつも「${check.baseline_label}」と答える場合 (${percentText(check.baseline)}) を`
    return {
      decided,
      verdict,
      reason: `${VERDICT_LABELS[verdict]}. ${same}${verdict === 'reliable' ? '上回ります' : '上回りません'}.`,
      next:
        verdict === 'reliable'
          ? '新しい表でも同じ正解率になるか確かめてから使ってください.'
          : '学習の回数を増やすか, データを足して学び直してください.',
    }
  }
  const verdict: Verdict = check.value < check.baseline ? 'reliable' : 'unreliable'
  const same = `正解の列と比べた平均絶対誤差は ${formatValue(check.value)} で, いつも平均を答える場合 (${formatValue(check.baseline)}) を`
  return {
    decided,
    verdict,
    reason: `${VERDICT_LABELS[verdict]}. ${same}${verdict === 'reliable' ? '下回ります' : '下回りません'}.`,
    next:
      verdict === 'reliable'
        ? '新しい表でも同じ誤差になるか確かめてから使ってください.'
        : '学習の回数を増やすか, データを足して学び直してください.',
  }
}

/**
 * 結果の画面の頭の 3 行の要約 (何を決めたか, 当てになるか, 次にすること).
 * 判定はここだけで決める. 要約を持たない結果は null
 */
export function briefOf(result: Result): Brief | null {
  return upliftBrief(result) ?? checkBrief(result)
}
