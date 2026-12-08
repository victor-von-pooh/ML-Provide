import type { AheadTally, ChainAnswer, Decision, DecisionResult, Result } from '../api/types'
import { formatCount, formatNumber, formatPercent } from './format'

// 何期先の答えの答え合わせ (設計の「16. 何期先の答えの答え合わせ」) の画面の文

/** 答え合わせの文に使う行動の言葉 (問題の言葉が無ければ「回す」「回さない」「件」) */
export interface AheadWords {
  verb: string
  negative: string
  unit: string
}

/** 結果の問題の言葉から, 答え合わせの文の言葉を決める */
export function aheadWords(result: Pick<Result, 'problem_terms'>): AheadWords {
  const terms = result.problem_terms
  const both = Boolean(terms?.verb && terms?.negative)
  return {
    verb: both ? String(terms?.verb) : '回す',
    negative: both ? String(terms?.negative) : '回さない',
    unit: terms?.unit || '件',
  }
}

/** 答え合わせの 1 つの数 (見出し, 数, 意味) */
export interface AheadCount {
  key: string
  label: string
  count: number
  meaning: string
}

/**
 * 振り分けの答え合わせの 4 つの数 (当たり, 見逃し, 空振り, まだ分からない).
 * クラスの値と「陽性」の語は使わず, 行動の言葉で意味を書く
 */
export function outcomeCounts(tally: AheadTally, words: AheadWords): AheadCount[] {
  const outcomes = tally.outcomes
  if (!outcomes) return []
  const { verb, negative, unit } = words
  return [
    {
      key: 'hit',
      label: '当たり',
      count: outcomes.hit,
      meaning: `${verb}必要があり、${verb}と答えた${unit}`,
    },
    {
      key: 'miss',
      label: '見逃し',
      count: outcomes.miss,
      meaning: `${verb}必要があったのに、${negative}と答えた${unit}`,
    },
    {
      key: 'false_alarm',
      label: '空振り',
      count: outcomes.false_alarm,
      meaning: `${verb}必要が無かったのに、${verb}と答えた${unit}`,
    },
    {
      key: 'pending',
      label: 'まだ分からない',
      count: tally.pending,
      meaning: `答えの日付の実際の値が、入力の表にまだ無い${unit}`,
    },
  ]
}

/** 見送り (必要が無く, 行動しなかった) の 1 文 */
export function passText(tally: AheadTally, words: AheadWords): string | null {
  if (!tally.outcomes) return null
  return `必要が無く、${words.negative}と答えた${words.unit}は ${formatCount(tally.outcomes.pass)} ${words.unit}。`
}

/**
 * 4 つに分けられないときの答え合わせの文 (比べた数と, 分類は正解率, 量はずれの平均)
 */
export function checkText(result: Pick<Result, 'check' | 'ahead'>, tally: AheadTally): string {
  const horizon = result.ahead?.horizon ?? null
  const basis = horizon ? `${horizon} 期先の行の正解` : '答えの日付の正解'
  const check = result.check
  if (tally.rows === 0 || !check) {
    return `${basis}と比べられる行は、まだありません。`
  }
  if (check.metric === 'accuracy') {
    const right = Math.round(check.value * check.rows)
    return `${basis}と比べた ${formatCount(check.rows)} 件のうち、${formatCount(right)} 件が当たり (${formatPercent(check.value)})。`
  }
  return `${basis}と比べた ${formatCount(check.rows)} 件で、ずれの平均は ${formatNumber(check.value)}。`
}

/** まだ分からない行と, 実際の値が無い行の 1 文 (どちらも無ければ null) */
export function leftText(tally: AheadTally, unit: string): string | null {
  const parts = []
  if (tally.pending > 0) parts.push(`まだ分からない ${formatCount(tally.pending)} ${unit}`)
  if (tally.missing > 0)
    parts.push(`答えの日付の行か実際の値が無い ${formatCount(tally.missing)} ${unit}`)
  if (parts.length === 0) return null
  return `${parts.join('と、')}は数えていない。`
}

/** 最終の答えの一覧の「実際」の欄の文 */
export function outcomeLabel(answer: ChainAnswer): string {
  switch (answer.outcome) {
    case 'hit':
      return '必要だった (当たり)'
    case 'miss':
      return '必要だった (見逃し)'
    case 'false_alarm':
      return '必要なかった (空振り)'
    case 'pass':
      return '必要なかった'
    case 'right':
      return `当たり (${answer.actual ?? ''})`
    case 'wrong':
      return `外れ (${answer.actual ?? ''})`
    case 'known':
      return answer.actual ?? ''
    case 'pending':
      return 'まだ分からない'
    default:
      return ''
  }
}

/** 行動が必要な確率の文 (振り分ける型の分類の答え. 例: 傘を持っていく必要がある確率は 17.5%。) */
export function chanceText(chance: number, words: AheadWords): string {
  return `${words.verb}必要がある確率は ${formatPercent(chance)}。`
}

/**
 * 振り分けの決め方の 1 文. 損が数で件数の上限が無ければしきい値を出し,
 * それ以外は行ごとに決めたことだけを言う
 */
export function triageRuleText(
  decision: DecisionResult | null | undefined,
  words: AheadWords,
): string | null {
  const rules: Decision | undefined = decision?.decision
  if (!rules || rules.type !== 'triage') return null
  const summary = decision?.summary as Record<string, unknown> | undefined
  const low = summary?.threshold_min
  const high = summary?.threshold_max
  const miss = rules.miss_cost
  const alarm = rules.false_alarm_cost
  const fixed =
    typeof miss === 'number' &&
    typeof alarm === 'number' &&
    typeof low === 'number' &&
    low === high &&
    (rules.capacity === null || rules.capacity === undefined)
  if (!fixed) return '見逃しの損と空振りの損から、行ごとに決めた。'
  return `見逃しの損 ${formatNumber(miss)} と空振りの損 ${formatNumber(alarm)} から、確率が ${formatPercent(low)} 以上なら${words.verb}と決めた。`
}
