import type {
  EffectDistribution,
  Result,
  TreatSummary,
  UpliftInfo,
  UpliftSummary,
} from '../api/types'
import { formatNumber, formatValue } from './format'
import { effectUnit, learnerName, metricName, metricNote, outcomeName } from './labels'

/**
 * 効果の決め方の説明 (名前の前に置く). 名前 (T-learner など) は ML-Quest の表を
 * /api/names から読み, learnerName で引く
 */
const LEARNER_NOTES: Record<string, string> = {
  t_learner: '処置群と対照群の 2 つの予測の差',
  s_learner: '処置の列を入力の終わりに足した 1 つの予測の差',
}

/** 効果の決め方ごとの, 処置したときとしないときの予測の出し方 */
export const LEARNER_TEXTS: Record<string, string> = {
  t_learner:
    '処置したときの予測は処置群の行で学んだ予測、しないときの予測は対照群の行で学んだ予測。',
  s_learner:
    '処置したときの予測は処置の列を 1 に、しないときの予測は 0 にして入力の終わりに足した 1 つの予測。',
}

/** 効果の決め方の名前と予測の出し方の文 (知らない決め方は名前だけ) */
export function learnerText(learner: string): string {
  const name = learnerName(learner)
  const note = Object.hasOwn(LEARNER_NOTES, learner) ? LEARNER_NOTES[learner] : undefined
  const label = note ? `${note} (${name})` : name
  const text = LEARNER_TEXTS[learner]
  return text ? `${label}。${text}` : label
}

/** モデルの入力の幅と出力の文 (s_learner は処置の列を入力の終わりに足し, 出力は結果の予測 1 つ) */
export function modelText(uplift: UpliftInfo): string {
  const columns = uplift.features.length
  const input = uplift.input ? `${uplift.input} ` : ''
  if (uplift.learner === 's_learner') {
    const output = uplift.output ?? 'outcome'
    return `入力 ${input}の幅 ${columns + 1} (見積もりに使う列 ${columns} と処置の列 ${uplift.treatment} の 1 列。処置の列には推論パッケージが 1 と 0 を入れる)。出力は結果の予測 ${output} の 1 つで、処置の列を 1 と 0 にして 2 回予測する。`
  }
  const treated = uplift.treated ?? 'treated'
  const control = uplift.control ?? 'control'
  return `入力 ${input}の幅 ${columns} (見積もりに使う列。処置の列は入れない)。出力は処置したときの予測 ${treated} としないときの予測 ${control} の 2 つ。`
}

/**
 * 結果の種類の名前と値の範囲 (起きたかは 0 と 1). 名前は ML-Quest の表を /api/names から
 * 読み, outcomeName で引く
 */
export function outcomeText(outcome: string): string {
  const name = outcomeName(outcome)
  return outcome === 'binary' ? `${name} (0 と 1)` : name
}

/** 配る行の一覧の 1 ページの行の数 */
export const TREATED_PAGE = 100

/** 効果の説明 (結果の種類に合わせる. 画面で効果が初めて出る所に置く) */
export function effectText(outcome: string | null | undefined): string {
  const unit = effectUnit(outcome ?? '') ?? '確率の差か値の差'
  return `効果は処置したとき (クーポンを配るなど) の結果の予測から、しないときの結果の予測を引いた値 (${unit})。正なら配ると結果が増え、0 以下なら配っても増えない見込み。`
}

/** 処置の群と対照の群の説明 */
export const GROUPS_TEXT =
  '処置群は、学習の記録で処置した行 (配った顧客)。対照群は、処置しなかった行 (配らなかった顧客)。効果は、処置群と対照群の結果の違いから学んだ見積もり。'

/** 前提の文 (無作為に配った記録を前提にした見積もり) */
export const PREMISE_TEXT =
  '効果は、処置を無作為に配った記録を前提にした見積もり (配る相手を選んだ記録から学ぶと偏る)。配った効果を確認するには、配る相手を無作為に分けた試験を行う。'

/**
 * Qini 曲線と Qini 係数の説明. 曲線の読み方と図での係数の求め方は画面が持ち, 係数の意味の文は
 * ML-Quest の表から引く (名前も表から引くので, 読んだ後の名前を使うように引くたびに作る)
 */
export function qiniText(): string {
  const name = metricName('qini')
  // 英数字で終わる名前 (表を読めずキーのままの qini など) は「は」の前を空ける (backend の spaced_name と同じ決め方)
  const subject = name && name.charCodeAt(name.length - 1) < 128 ? `${name} は` : `${name}は`
  const note = metricNote('qini')
  const curve =
    'Qini 曲線は、効果の高い順に配る行を増やしたときの、配ったことで増えた結果の積み上げ (上位の処置群の結果の和 − 対照群の結果の和 × 処置群の行の数 / 対照群の行の数)。点線は、無作為に配ったときの線。'
  // 表の文が無ければ, 図での求め方を係数の説明にする
  return note
    ? `${curve}${subject}${note}図では曲線と無作為に配った線の間の面積を理想の並びの面積で割って求める。`
    : `${curve}${subject}曲線と無作為に配った線の間の面積を理想の並びの面積で割った値。`
}

/** 上位 K 割の効果の差の説明 */
export function liftText(k: number | null): string {
  return `${topText(k)} の効果の差は効果の高い${topText(k)} の行のうち、処置群の結果の平均 − 対照群の結果の平均。`
}

/** 効果の推論パッケージで使えないものの文 */
export const UPLIFT_UNSUPPORTED =
  '損得のしきい値は決めず、効果の高い順に、配る数の上限まで配る。効果が 0 以下の行は、上限の中でも配らない。判断の決め方を変えての出し直し、過去のデータで得と損を確認すること、予測誤差の測り直し、どの列が効果を動かしたかの確認は使えない。'

/** 上位 K 割を「上位 30 %」のように % で書く (K が分からなければ割合を書かずに「上位 K 割」) */
export function topText(k: number | null): string {
  return k === null ? '上位 K 割' : `上位 ${Number((k * 100).toFixed(4))} %`
}

/** 結果の評価の上位 K 割の K (推論パッケージからコピーした K. 無ければ結論の上位 K 割の K. どちらも無ければ null) */
export function resultK(result: Result, summary: UpliftSummary): number | null {
  return result.uplift?.k ?? summary.top_k?.k ?? null
}

/** 配る数の上限の上限 (API の MAX_BUDGET と同じ. JSON の整数を丸めずに渡せる大きさ) */
export const MAX_BUDGET = 100_000

/** 配る数の上限の欄のエラー (無ければ null) */
export function budgetProblem(text: string): string | null {
  const value = text.trim()
  if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > MAX_BUDGET)
    return `配る数の上限は 1 から ${MAX_BUDGET.toLocaleString()} の整数で書く。`
  return null
}

/** 効果の結果のまとめ (効果の結果でなければ null) */
export function upliftSummary(result: Result): UpliftSummary | null {
  const summary = result.summary as UpliftSummary | null
  if (result.kind !== 'uplift' || !summary || !Array.isArray(summary.top)) return null
  return summary
}

/** 配る判断のまとめ (配っていない結果は null) */
export function treatSummary(result: Result): TreatSummary | null {
  const decided = result.decision
  // (配る判断の型は意思決定の欄の型に無いので文字で比べる)
  if (!decided || String(decided.decision?.type) !== 'treat') return null
  const summary = decided.summary as unknown as TreatSummary | null
  if (!summary || typeof summary.acted !== 'number') return null
  return summary
}

/** 効果の分布の 1 行の文 */
export function distributionText(found: EffectDistribution): string {
  const rows = found.rows === undefined ? '' : `行 ${formatNumber(found.rows)}、`
  return `${rows}平均 ${formatValue(found.mean)}、最小 ${formatValue(found.min)}、10 % 点 ${formatValue(found.p10)}、中央 ${formatValue(found.p50)}、90 % 点 ${formatValue(found.p90)}、最大 ${formatValue(found.max)}、効果が正の行 ${(found.positive * 100).toFixed(1)} %`
}
