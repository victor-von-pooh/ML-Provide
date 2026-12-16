import type {
  AheadRule,
  AheadTally,
  ChainAnswer,
  Decision,
  DecisionResult,
  DecisionThreshold,
  Result,
} from '../api/types'
import { formatCount, formatNumber, formatPercent } from './format'
import { evaluationColumnName } from './labels'

// 先の日の答え合わせ (設計の「16. 先の日の答え合わせ」) の画面の文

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

/** 答えが何期先かを, ずらす間隔の言葉で書く (日, 時間, 週の間隔でなければ「3 期先」) */
export function laterText(horizon: number, freq?: string | null): string {
  const words: Record<string, string> = {
    D: '日後',
    '1D': '日後',
    H: '時間後',
    '1H': '時間後',
    W: '週間後',
    '1W': '週間後',
    '7D': '週間後',
  }
  const word = words[(freq ?? '').toUpperCase()]
  return word ? `${horizon} ${word}` : `${horizon} 期先`
}

/** 答え合わせの 1 つの数 (見出し, 数, 意味) */
export interface AheadCount {
  key: string
  label: string
  count: number
  meaning: string
}

/**
 * 振り分けの答え合わせの 5 つの数 (行動して当たり, 行動せずに当たり, 見逃し, 空振り,
 * まだ分からない). 行動しないで当たった数も同じ並びに出す (当たりが少なく見えないため).
 * クラスの値と「陽性」の語は使わず, 行動の言葉で意味を書く
 */
export function outcomeCounts(tally: AheadTally, words: AheadWords): AheadCount[] {
  const outcomes = tally.outcomes
  if (!outcomes) return []
  const { verb, negative, unit } = words
  return [
    {
      key: 'hit',
      label: `「${verb}」で当たり`,
      count: outcomes.hit,
      meaning: `${verb}必要があり、${verb}と答えた${unit}`,
    },
    {
      key: 'pass',
      label: `「${negative}」で当たり`,
      count: outcomes.pass,
      meaning: `${verb}必要が無く、${negative}と答えた${unit}`,
    },
    {
      key: 'miss',
      label: evaluationColumnName('outcomes', 'miss'),
      count: outcomes.miss,
      meaning: `${verb}必要があったのに、${negative}と答えた${unit}`,
    },
    {
      key: 'false_alarm',
      label: evaluationColumnName('outcomes', 'false_alarm'),
      count: outcomes.false_alarm,
      meaning: `${verb}必要が無かったのに、${verb}と答えた${unit}`,
    },
    {
      key: 'pending',
      label: 'まだ分からない',
      count: tally.pending,
      meaning: `答えの日の実際の値が、入力の表にまだ無い${unit}`,
    },
  ]
}

/** 小数 2 桁の値 (1,000 以上は整数) */
function twoText(value: number): string {
  return Math.abs(value) >= 1000 ? formatCount(Math.round(value)) : value.toFixed(2)
}

/**
 * 4 つに分けられないときの答え合わせの文 (どの列を何日後と比べたか, 比べた数,
 * 分類は当たった数と accuracy, 量は MAE)
 */
export function checkText(
  result: Pick<Result, 'check' | 'ahead' | 'problem_terms'>,
  tally: AheadTally,
): string {
  const rule: AheadRule | null | undefined = result.ahead
  const unit = aheadWords(result).unit
  const later = rule ? laterText(rule.horizon, rule.freq) : '答えの日'
  const head = `${rule?.target ?? '正解'} を ${later}の実際の値と比べた`
  const check = result.check
  if (tally.rows === 0 || !check) {
    return `${rule?.target ?? '正解'} を ${later}の実際の値と比べられる行は、まだありません。`
  }
  if (check.metric === 'accuracy') {
    const right = Math.round(check.value * check.rows)
    return `${head} ${formatCount(check.rows)} ${unit}のうち、${formatCount(right)} ${unit}が当たりでした (${formatPercent(check.value)})。`
  }
  return `${head} ${formatCount(check.rows)} ${unit}で、MAE は ${twoText(check.value)} でした。`
}

/** 比べなかった他の正解の列の 1 文 (無ければ null) */
export function othersText(rule: AheadRule | null | undefined): string | null {
  const others = rule?.others ?? []
  return others.length > 0 ? `${others.join('、')} は実際の値と比べていません。` : null
}

/** 答えの日の行が表に無いか, 実際の値が空の行の 1 文 (無ければ null) */
export function missingText(tally: AheadTally, unit: string): string | null {
  if (tally.missing === 0) return null
  return `答えの日の行が表に無いか、実際の値が空の ${formatCount(tally.missing)} ${unit}は数えていません。`
}

/** まだ分からない行の 1 文 (無ければ null) */
export function pendingText(tally: AheadTally, unit: string): string | null {
  if (tally.pending === 0) return null
  return `まだ分からない ${formatCount(tally.pending)} ${unit}は数えていません。`
}

/** 最終の答えの一覧の「実際」の欄の文 (クラスの値は出さない) */
export function outcomeLabel(answer: ChainAnswer): string {
  switch (answer.outcome) {
    case 'hit':
      return '必要だった (当たり)'
    case 'miss':
      return '必要だった (見逃し)'
    case 'false_alarm':
      return '必要が無かった (空振り)'
    case 'pass':
      return '必要が無かった (見送り)'
    case 'right':
      return '当たり'
    case 'wrong':
      return '外れ'
    case 'known':
      return answer.actual ?? ''
    case 'pending':
      return 'まだ分からない'
    default:
      return ''
  }
}

/**
 * 確率を, 比べる値と同じ文字にならない桁で書く. 確率としきい値が 1 桁で同じ文字に
 * なると, 「以上なら」の文と答えが食い違って読めるため, 違う文字になるまで桁を足す
 * (4 桁まで)
 */
export function percentApart(value: number, other: number | null | undefined): string {
  let digits = 1
  while (
    other != null &&
    value !== other &&
    digits < 4 &&
    formatPercent(value, digits) === formatPercent(other, digits)
  ) {
    digits += 1
  }
  return formatPercent(value, digits)
}

/**
 * 振り分けのしきい値 (損が数で, 件数の上限が無いときだけ. 他は null).
 * 値は backend が ML-Quest の decision_threshold で求めた境目で, 画面では式を持たない
 */
export function triageThreshold(
  decision: DecisionResult | null | undefined,
  threshold: DecisionThreshold | null | undefined,
): number | null {
  const rules: Decision | undefined = decision?.decision
  if (!rules || rules.type !== 'triage' || !threshold) return null
  const fixed =
    typeof rules.miss_cost === 'number' &&
    typeof rules.false_alarm_cost === 'number' &&
    threshold.measure === 'probability' &&
    (rules.capacity === null || rules.capacity === undefined)
  return fixed ? threshold.value : null
}

/** 行動が必要な確率の文 (例: 傘を持っていく必要がある確率は 17.5%。) */
export function chanceText(chance: number, words: AheadWords, threshold: number | null): string {
  return `${words.verb}必要がある確率は ${percentApart(chance, threshold)}。`
}

/**
 * 振り分けの決め方の 1 文. 損が数で件数の上限が無ければ, 2 つの損としきい値を出す.
 * それ以外は行ごとに決めたことだけを言う. しきい値は, 並べる確率と同じ文字に
 * ならない桁で書く
 */
export function triageRuleText(
  decision: DecisionResult | null | undefined,
  limit: DecisionThreshold | null | undefined,
  words: AheadWords,
  chance: number | null,
): string | null {
  const rules: Decision | undefined = decision?.decision
  if (!rules || rules.type !== 'triage') return null
  const threshold = triageThreshold(decision, limit)
  if (threshold === null) return '見逃しの損と空振りの損から、行ごとに決めた。'
  const { verb, negative } = words
  return `${verb}必要があるのに${negative}損を ${formatNumber(rules.miss_cost)}、必要が無いのに${verb}損を ${formatNumber(rules.false_alarm_cost)} としたので、確率が ${percentApart(threshold, chance)} 以上なら${verb}と決めた。`
}
