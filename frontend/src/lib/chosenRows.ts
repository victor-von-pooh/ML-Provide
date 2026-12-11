import type { Result } from '../api/types'
import { countWords, writtenAction } from './conclusion'
import { formatPercent } from './format'

/**
 * 見込みの得と量の書き方 (100 以上は整数, それより小さければ小数 2 桁まで. 細かい桁は
 * 並べて比べるときに読みにくいため)
 *
 * @param value - 値
 * @returns 文字 (数でなければ「—」)
 */
export function amountText(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toLocaleString(undefined, {
    maximumFractionDigits: Math.abs(value) >= 100 ? 0 : 2,
  })
}

/**
 * 確率の書き方 (1 未満で 99.95% 以上の値は「99.9% 以上」. 他の画面と同じ桁のままだと
 * 「100.0%」が並び, 並びの理由が読めないため)
 *
 * @param value - 確率
 * @returns 文字 (数でなければ「—」)
 */
export function probabilityText(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  if (value >= 0.9995 && value < 1) return '99.9% 以上'
  return formatPercent(value)
}

/**
 * 判断に使った値の列の名前と, 値の書き方 (見込みの得, 当たりの確率, 量)
 *
 * @param column - 並べ替えた列 (API の sort)
 * @returns 名前と書き方 (知らない列は null)
 */
export function scoreOf(
  column: string | null | undefined,
): { label: string; text: (value: unknown) => string } | null {
  if (column === 'gain_if_acted') return { label: '見込みの得', text: amountText }
  if (column === 'action') return { label: '量', text: amountText }
  if (column?.startsWith('p:'))
    return { label: `「${column.slice(2)}」の確率`, text: probabilityText }
  return null
}

/** 一覧のボタンと文の言葉 (chosenWords の結果) */
export interface ChosenWords {
  /** 選んだ側の切り替えのボタン (「読む 30 本」) */
  chosen: string
  /** 選ばなかった側の切り替えのボタン (「読まない 120 本」) */
  rest: string
  /** 選んだ側の言い方 (「読む」「選んだ」) */
  chosenWord: string
  /** 選ばなかった側の言い方 (「読まない」「選ばなかった」) */
  restWord: string
  /** 数え方 (「本」「件」) */
  unit: string
  /** 空のときの文の名詞 (問題の言葉があれば数え方, 無ければ「行」) */
  noun: string
}

/**
 * 一覧を開くボタンと切り替えのボタンの言葉 (結論と同じ課題の言葉)
 *
 * 問題の言葉があれば「読む 30 本」と「読まない 120 本」. 問題の設定に選ばない側の言い方
 * (`negative`) が無ければ「選ばなかった 120 本」. 問題の言葉が無ければ「選んだ 30 件」と
 * 「選ばなかった 120 件」(振り分ける意思決定は「回した」と「回さなかった」, 量を決める
 * 意思決定は「量を足す」と「量を足さない」)
 *
 * @param result - 結果
 * @param acting - 行動する行の数
 * @param rest - 選ばなかった行の数
 * @returns ボタンと文の言葉
 */
export function chosenWords(result: Result, acting: number, rest: number): ChosenWords {
  const type = result.decision?.decision.type
  const terms = result.problem_terms
  const [verb, unit] = countWords(type, terms)
  const written = !!writtenAction(terms) && !!terms?.unit?.trim()
  const [baseChosen, baseRest] =
    type === 'triage'
      ? ['回した', '回さなかった']
      : type === 'quantity'
        ? ['量を足す', '量を足さない']
        : ['選んだ', '選ばなかった']
  const chosenWord = written ? verb : baseChosen
  const restWord = (written ? terms?.negative?.trim() : undefined) || baseRest
  const words = {
    chosen: `${chosenWord} ${acting.toLocaleString()} ${unit}`,
    rest: `${restWord} ${rest.toLocaleString()} ${unit}`,
    chosenWord,
    restWord,
    unit,
    noun: written ? unit : '行',
  }
  return words
}
