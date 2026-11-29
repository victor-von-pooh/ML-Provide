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

/** 割合を「30 %」のように % で書く */
function percentText(share: number): string {
  return `${Number((share * 100).toFixed(1))} %`
}

/** 保留 (結論で予測を使わない行) の判断の名前 */
const HELD = '保留'

/** 正解の列と比べて確かめられないときの理由と次の手 */
function unknownBrief(result: Result): Pick<Brief, 'reason' | 'next'> {
  const label = VERDICT_LABELS.unknown
  if (result.forecast)
    return {
      reason: `${label}. 何段も先まで予測した結果は, 正解の列と 1 行ずつ比べられません.`,
      next: '正解のある表を渡して確かめてください.',
    }
  if (!result.has_target)
    return {
      reason: `${label}. 渡した表に正解の列がありません.`,
      next: '正解のある表を渡して確かめてください.',
    }
  // 確かめを数える前に作った結果は, 正解の列があっても比べていない
  if (result.check_counted === false)
    return {
      reason: `${label}. この結果は確かめを数える前に作られました.`,
      next: '同じ表で推論し直すと確かめられます.',
    }
  return {
    reason: `${label}. 正解の列と比べられる行がありません (全て保留か, 予測できなかった行です).`,
    next: '結論の決め方で保留を減らして出し直すか, 正解のある表を渡して確かめてください.',
  }
}

/** 基準と同じ値のときに添える理由 */
const TIE_TEXT = ' 同じでは当てにしてよい差が無いためです.'

/** 学び直す前の見直しの次の手 (分類と量で同じ文) */
const RETRAIN_NEXT = '正解の付け方と使う列を見直してから, 学び直してください.'

/** 分類と量の結果の要約 (判定は, 正解の列と比べた値が, 推論した表の中の基準を上回るか下回るか) */
function checkBrief(result: Result): Brief | null {
  const summary = result.summary
  const classification = result.task === 'classification'
  const amount = result.task === 'regression' || result.task === 'forecasting'
  if (!summary || result.column_output === false || (!classification && !amount)) return null
  const rows = summary.predicted.toLocaleString()
  let decided: string
  if (classification) {
    // 最も多い判断は保留と予測なしを除き, 保留があれば行の数を添える
    const held = (summary.decisions ?? []).find((item) => item.decision === HELD)
    const top = (summary.decisions ?? []).find(
      (item) => item.decision !== '予測なし' && item.decision !== HELD,
    )
    const note = held ? ` (保留 ${held.count.toLocaleString()} 行は正解率に数えません)` : ''
    decided = top
      ? `${rows} 行のうち ${top.count.toLocaleString()} 行を${top.decision}と判断しました${note}.`
      : `${rows} 行を予測しました${note}.`
  } else {
    const mean = summary.values?.mean
    decided =
      typeof mean === 'number'
        ? `${rows} 行の値を予測しました (平均 ${formatValue(mean)}).`
        : `${rows} 行の値を予測しました.`
  }
  const check = result.check
  if (!check || result.forecast) return { decided, verdict: 'unknown', ...unknownBrief(result) }
  if (check.metric === 'accuracy') {
    const right = Math.round(check.value * check.rows)
    const verdict: Verdict = check.value > check.baseline ? 'reliable' : 'unreliable'
    const same = `正解の列と比べた正解率は ${percentText(check.value)} (${right.toLocaleString()} / ${check.rows.toLocaleString()}) で, この表で最も多い答え「${check.baseline_label}」を選んだ場合 (${percentText(check.baseline)}) を`
    const tie = check.value === check.baseline ? TIE_TEXT : ''
    return {
      decided,
      verdict,
      reason: `${VERDICT_LABELS[verdict]}. ${same}${verdict === 'reliable' ? '上回ります' : '上回りません'}.${verdict === 'reliable' ? '' : tie}`,
      next:
        verdict === 'reliable'
          ? '新しい表でも同じ正解率になるか確かめてから使ってください.'
          : RETRAIN_NEXT,
    }
  }
  const verdict: Verdict = check.value < check.baseline ? 'reliable' : 'unreliable'
  const same = `正解の列と比べたずれの平均は ${formatValue(check.value)} で, この表の正解の平均を答えた場合 (${formatValue(check.baseline)}) を`
  const tie = check.value === check.baseline ? TIE_TEXT : ''
  return {
    decided,
    verdict,
    reason: `${VERDICT_LABELS[verdict]}. ${same}${verdict === 'reliable' ? '下回ります' : '下回りません'}.${verdict === 'reliable' ? '' : tie}`,
    next:
      verdict === 'reliable'
        ? '新しい表でも同じずれになるか確かめてから使ってください.'
        : RETRAIN_NEXT,
  }
}

/**
 * 結果の画面の頭の 3 行の要約 (決めたこと, 確かさ, 次の手).
 * 判定はここだけで決める. 要約を持たない結果は null
 */
export function briefOf(result: Result): Brief | null {
  return upliftBrief(result) ?? checkBrief(result)
}
