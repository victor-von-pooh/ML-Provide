import type { Decision } from '../api/types'
import { type ConclusionTerms, premiseLabel, premiseUnit } from './conclusion'

/** スライダーで動かす項目 1 つ (画面の値は `raw * scale`) */
export interface TrialField {
  key: string
  label: string
  /** 動かす前の値 (決め方が持つ値) */
  raw: number
  /** 範囲と刻み (決め方の値のまま) */
  min: number
  max: number
  step: number
  /** 画面で書くときの倍率 (防げる割合は 100 倍して % で書く) */
  scale: number
  /** 値の後ろに付ける単位 */
  unit: string
}

/** 型ごとの動かす項目 (ML-Quest の decision_sensitivity が幅を渡せる項目と同じ) */
const TRIAL_KEYS: Record<Decision['type'], { key: string; label: string; count?: boolean }[]> = {
  quantity: [
    { key: 'under_cost', label: '1 単位足りない時の損' },
    { key: 'over_cost', label: '1 単位余った時の損' },
  ],
  select: [
    { key: 'value', label: '当たり 1 件の価値' },
    { key: 'cost', label: '1 件への行動の費用' },
    { key: 'effect', label: '行動の効果' },
    { key: 'budget', label: '行動する件数の上限', count: true },
    { key: 'budget_cost', label: '費用の上限' },
  ],
  triage: [
    { key: 'miss_cost', label: '当たりを見逃す損' },
    { key: 'false_alarm_cost', label: '外れを回す損' },
    { key: 'capacity', label: '回せる件数の上限', count: true },
  ],
}

/** 範囲の 100 分の 1 を 1, 2, 5 の 10 のべきに丸めた刻み */
export function niceStep(span: number): number {
  const raw = span / 100
  if (!(raw > 0)) return 1
  const power = 10 ** Math.floor(Math.log10(raw))
  const lead = raw / power
  return (lead <= 1 ? 1 : lead <= 2 ? 2 : lead <= 5 ? 5 : 10) * power
}

/** 刻みの小数の桁数 (浮動小数点の誤差を丸めるため) */
function decimals(step: number): number {
  return step >= 1 ? 0 : Math.ceil(-Math.log10(step) - 1e-9)
}

/** 刻みの桁で丸める */
export function roundTo(value: number, step: number): number {
  const digits = decimals(step)
  return Number(value.toFixed(digits))
}

/**
 * 動かせる項目を, 範囲と刻みを付けて並べる
 *
 * 数で書いた項目だけを動かす (値が列の名前の項目と, 書いていない項目は出さない).
 * 件数は 0 から結果の行の数 (今の値が大きければ今の値) まで 1 刻み. 効果は, 防げる割合なら
 * 0 から 1, 確率の差なら -1 から 1. 損得と費用は 0 から今の値の 3 倍まで (0 なら 100 まで)
 *
 * @param decision - 意思決定の決め方
 * @param rows - 結果の行の数
 * @param terms - 問題の設定の言葉 (あれば名前と件数の単位を前提のタイルと同じ課題の言葉にする)
 * @returns 動かせる項目 (動かせるものが無ければ空)
 */
export function trialFields(
  decision: Decision,
  rows: number,
  terms?: ConclusionTerms | null,
): TrialField[] {
  const fields: TrialField[] = []
  const counted = premiseUnit(decision.type, terms) ?? '件'
  for (const item of TRIAL_KEYS[decision.type] ?? []) {
    const raw = decision[item.key]
    if (typeof raw !== 'number' || !Number.isFinite(raw)) continue
    let min: number
    let max: number
    let step: number
    let scale = 1
    let unit = ''
    if (item.count) {
      min = 0
      max = Math.max(rows, raw)
      step = 1
      unit = ` ${counted}`
    } else if (item.key === 'effect') {
      const uplift = decision.effect_kind === 'uplift'
      min = uplift ? -1 : 0
      max = 1
      step = 0.01
      if (!uplift) {
        scale = 100
        unit = '%'
      }
    } else {
      const span = Math.abs(raw) * 3 || 100
      min = raw < 0 ? -span : 0
      max = span
      step = niceStep(max - min)
    }
    const label = premiseLabel(decision.type, item.key, item.label, terms)
    fields.push({ key: item.key, label, raw, min, max, step, scale, unit })
  }
  return fields
}

/**
 * 動かした値を決め方に重ねる
 *
 * @param decision - 動かす前の決め方
 * @param values - 項目ごとの動かした値 (決め方の値のまま)
 * @returns 動かした決め方
 */
export function trialDecision(decision: Decision, values: Record<string, number>): Decision {
  return { ...decision, ...values }
}

/** 動かした値が動かす前と違う項目があるか */
export function isMoved(fields: TrialField[], values: Record<string, number>): boolean {
  return fields.some((field) => values[field.key] !== undefined && values[field.key] !== field.raw)
}
