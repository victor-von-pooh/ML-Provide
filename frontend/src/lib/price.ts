import type { PriceDecisionSummary, PriceSummary, Result } from '../api/types'
import { decisionFieldName } from './labels'

/** 値段の候補の数の上限 (API の MAX_CANDIDATES と同じ. 候補ごとに全ての行を予測し直すため) */
export const MAX_CANDIDATES = 20

/** 選んだ値段の一覧の 1 ページの行の数 */
export const PRICES_PAGE = 100

/** 実験の今の値段の決め方の日本語の名前 */
export const CURRENT_LABELS: Record<string, string> = {
  median: '商品ごとの記録の値段の中央値',
  row: '行の値段',
}

/** 値段の説明 */
export const PRICE_TEXT =
  '値段は商品 1 つあたりの売り値。推論では、表の値段の列をその行の今の値段とする。'

/** 売れた数の説明 */
export const UNITS_TEXT =
  '販売数は、その値段で売れる商品の数をモデルが予測した値 (学習の記録では販売数の列)。'

/** 原価の説明 (原価の列が無ければ利益を売上で比べる) */
export function costText(column: string | null | undefined): string {
  return column
    ? `原価は商品 1 つあたりの仕入れや作る費用 (原価の列 ${column})。`
    : '原価の列が無いので、原価を 0 として利益を売上 (値段 × 販売数) で比べる。'
}

/** 利益の説明 */
export const PROFIT_TEXT =
  '利益は (値段 − 原価) × 予測した販売数。予測から数えた見込みで、売れた実績ではない。'

/** 弾力性の説明 (上げ幅を % で書く) */
export function elasticityText(step: number | null | undefined): string {
  const up = step === null || step === undefined ? '1 %' : `${percentOf(step)} %`
  return `弾力性は値段を ${up} 上げたときに予測した販売数が何 % 変わるか。負なら、値上げで売れる数が減る。今の値段で予測した数が 0 の行は数えない。`
}

/** 変える割合の説明 */
export const CHANGE_TEXT =
  '変える割合は、今の値段に対する値段の変え方。0.1 なら 10 % 上げ、-0.05 なら 5 % 下げる。値段の候補はこの割合の並びで、今の値段 (0) を含む。'

/** 値段の候補の欄の名前 (ML-Quest の表を /api/names から読むので, 読んだ後の名前を使うように引くたびに作る) */
function candidatesName(): string {
  return decisionFieldName('price', 'candidates')
}

/** 値段を変える幅の上限の欄の名前 (引くたびに作る) */
function maxChangeName(): string {
  return decisionFieldName('price', 'max_change')
}

/** 値段を変える幅の上限の説明 */
export function maxChangeText(): string {
  return `${maxChangeName()}は、選んでよい値上げと値下げの大きさの限度 (0.1 なら 10 % 上げるか 10 % 下げるまで)。値段を急に大きく変えないための決まりなので、上限を超える候補は、見込みの利益が大きくても選ばない。`
}

/** 前提の文 (試しに値段を変えた記録を前提にした予測と, 見込みの利益) */
export const PREMISE_TEXT =
  '販売数は値段を入力に入れたモデルの予測で、試しに値段を変えた記録を前提にしている (売れ行きに合わせて値段を決めた記録から学ぶと偏る)。選んだ値段の利益は見込みなので、値段を変える試験で確認する。'

/** 値段の推論パッケージで使えないものの文 */
export function priceUnsupportedText(): string {
  return `行ごとに、${candidatesName()}のうち、${maxChangeName()}の中で見込みの利益が最も大きい値段を選ぶ (同じ利益なら今の値段に近い候補)。判断の決め方を変えての出し直し、過去のデータで得と損を確認すること、予測誤差の測り直し、どの列が販売数を動かしたかの確認は使えない。`
}

/** 割合を % の数にする (浮動小数の端数を落とす) */
function percentOf(value: number): number {
  return Number((value * 100).toFixed(4))
}

/** 変える割合を「+10 %」「-5 %」「0 %」のように書く */
export function changeText(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  const percent = percentOf(value)
  return `${percent > 0 ? '+' : ''}${percent} %`
}

/** 変える幅の上限を「±10 %」のように書く */
export function limitText(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  return `±${percentOf(value)} %`
}

/** 候補の並びを % で書く */
export function candidatesText(values: number[] | null | undefined): string {
  return (values ?? []).map(changeText).join(', ')
}

/** 候補の並びを欄に書く文字にする (割合の小数) */
export function candidatesInput(values: number[] | null | undefined): string {
  return (values ?? []).map((value) => String(value)).join(', ')
}

/** 10 進の数の表記 (指数も) */
const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/

/** 値段の候補の欄を読む (カンマか空白で区切った割合の小数). エラーがあれば problem */
export function parseCandidates(text: string): { values: number[]; problem: string | null } {
  const parts = text.split(/[\s,、]+/).filter((part) => part !== '')
  if (parts.length === 0)
    return { values: [], problem: `${candidatesName()}を割合の小数で書く (例: -0.1, 0, 0.1)。` }
  const bad = parts.find((part) => !DECIMAL.test(part))
  if (bad !== undefined)
    return {
      values: [],
      problem: `${candidatesName()}の「${bad}」は数ではない。数で書き直す。`,
    }
  const values = parts.map(Number)
  if (values.some((value) => !Number.isFinite(value) || value <= -1))
    return { values, problem: `${candidatesName()}は -1 より大きい割合で書く (-1 は値段が 0)。` }
  if (new Set(values).size !== values.length)
    return { values, problem: `${candidatesName()}に同じ割合が重なっている。` }
  if (!values.includes(0))
    return { values, problem: `${candidatesName()}に今の値段 (0) を含める。` }
  if (values.length > MAX_CANDIDATES)
    return { values, problem: `${candidatesName()}は ${MAX_CANDIDATES} 個までにする。` }
  return { values, problem: null }
}

/** 値段を変える幅の上限の欄を読む (割合の小数. 省けない). エラーがあれば problem */
export function parseMaxChange(text: string): { value: number | null; problem: string | null } {
  const trimmed = text.trim()
  if (!trimmed) return { value: null, problem: `${maxChangeName()}を割合の小数で書く (省けない)。` }
  if (!DECIMAL.test(trimmed)) return { value: null, problem: `${maxChangeName()}は数で書く。` }
  const value = Number(trimmed)
  if (!Number.isFinite(value) || value < 0)
    return { value: null, problem: `${maxChangeName()}は 0 以上の割合で書く。` }
  return { value, problem: null }
}

/** 上限を超える候補 (選ばれない候補) */
export function outsideCandidates(values: number[], limit: number | null): number[] {
  if (limit === null) return []
  return values.filter((value) => Math.abs(value) > limit + 1e-12)
}

/** 値段の結果のまとめ (値段の結果でなければ null) */
export function priceSummary(result: Result): PriceSummary | null {
  const summary = result.summary as PriceSummary | null
  if (result.kind !== 'price' || !summary || !('evaluations' in summary)) return null
  return summary
}

/** 値段の判断のまとめ (値段を決めていない結果は null) */
export function priceDecisionSummary(result: Result): PriceDecisionSummary | null {
  const decided = result.decision
  // (値段の判断の型は意思決定の欄の型に無いので文字で比べる)
  if (!decided || String(decided.decision?.type) !== 'price') return null
  const summary = decided.summary as unknown as PriceDecisionSummary | null
  if (!summary || typeof summary.limited !== 'number') return null
  return summary
}
