import type { Decision } from '../api/types'
import {
  decisionFieldName,
  decisionOptionName,
  decisionTypeName,
  evaluationColumnName,
  plainDecisionFieldName,
} from './labels'

/** 選んで書く欄の選択肢 (値と, 名前と説明をつないだ文) */
export interface Choice {
  value: string
  label: string
}

/** 意思決定の欄 (名前と説明をつないだ文, 省けるか, 選んで書くなら選択肢) */
export interface DecisionField {
  key: string
  label: string
  optional?: boolean
  choices?: Choice[]
}

/**
 * 名前の後ろに括弧で説明を添えた文 (説明が無ければ名前だけ) を label に持たせる
 *
 * 名前は ML-Quest の表を /api/names から読むので, 読んだ後の名前を使うように, 文は引くたびに作る
 * (label は getter. スプレッドでコピーすると, その時の値で止まるのでコピーしない). 説明も表の名前を使う
 * ときは, 引くたびに作る関数で渡す
 */
function noted<T extends object>(
  base: T,
  name: () => string,
  note?: string | (() => string),
): T & { label: string } {
  return Object.defineProperty(base, 'label', {
    enumerable: true,
    get: () => {
      const text = typeof note === 'function' ? note() : note
      return text ? `${name()} (${text})` : name()
    },
  }) as T & { label: string }
}

/**
 * 意思決定の欄 (名前は ML-Quest の decisionFieldName で引き, 説明は画面が持つ)
 *
 * @param type - 意思決定の型
 * @param key - 欄 (意思決定の項目)
 * @param note - 名前の後ろに添える説明 (表の名前を使う説明は, 引くたびに作る関数)
 * @param rest - 省けるかと選択肢
 * @returns 意思決定の欄
 */
function decisionField(
  type: string,
  key: string,
  note?: string | (() => string),
  rest: Pick<DecisionField, 'optional' | 'choices'> = {},
): DecisionField {
  return noted({ key, ...rest }, () => decisionFieldName(type, key), note)
}

/** 選んで書く値 (名前は ML-Quest の表から引き, 説明は画面が持つ) */
function option(value: string, note: string): Choice {
  return noted({ value }, () => decisionOptionName(value), note)
}

/** 意思決定の型 (名前は ML-Quest の表から引き, 例は画面が持つ. label は引くたびに作る) */
function decisionType<T extends { fields: DecisionField[] }>(
  type: string,
  note: string,
  rest: T,
): T & { label: string } {
  return noted(rest, () => decisionTypeName(type), note)
}

/** 意思決定の型の名前と, 型ごとの欄 */
export const DECISION_TYPES: Record<Decision['type'], { label: string; fields: DecisionField[] }> =
  {
    quantity: decisionType('quantity', '補充、仕入れ、人員', {
      fields: [
        decisionField('quantity', 'under_cost', '欠品の利益など'),
        decisionField('quantity', 'over_cost', '捨てるなら原価、持ち越すなら保管の費用'),
        decisionField('quantity', 'stock', '数か列の名前', { optional: true }),
        decisionField('quantity', 'step', '箱の単位など', { optional: true }),
        {
          key: 'current',
          label: '今のやり方で足した量の列 (バックテストで比べる)',
          optional: true,
        },
      ],
    }),
    select: decisionType('select', '引き止め、営業先、点検', {
      fields: [
        decisionField('select', 'value', '数か列の名前'),
        decisionField('select', 'cost', '数か列の名前'),
        decisionField(
          'select',
          'effect_kind',
          '防げる割合か、行動したとき − しないときの当たりの確率',
          {
            optional: true,
            choices: [option('share', '仮定'), option('uplift', '効果のモデル')],
          },
        ),
        // 効果の欄は渡し方で名前が変わらないように, 欄の名前 (行動の効果) で出す
        noted(
          { key: 'effect' },
          () => plainDecisionFieldName('effect'),
          '割合は 0 から 1、確率の差は -1 から 1。数か列の名前',
        ),
        decisionField('select', 'effect_goal', '減らすなら差が負、増やすなら正が得', {
          choices: [option('reduce', '解約など'), option('raise', '成約など')],
        }),
        decisionField('select', 'budget', undefined, { optional: true }),
        decisionField('select', 'budget_cost', undefined, { optional: true }),
        {
          key: 'current',
          label: '今のやり方で行動したかの列 (バックテストで比べる)',
          optional: true,
        },
      ],
    }),
    triage: decisionType('triage', '当たりと見たものだけ行動する。再検査、傘を持つ', {
      fields: [
        decisionField('triage', 'miss_cost'),
        decisionField('triage', 'false_alarm_cost', () =>
          evaluationColumnName('outcomes', 'false_alarm'),
        ),
        decisionField('triage', 'capacity', '人手', { optional: true }),
        {
          key: 'current',
          label: '今のやり方で回したかの列 (バックテストで比べる)',
          optional: true,
        },
      ],
    }),
  }

/** 効果を確率の差 (uplift) で渡すか */
function isUplift(form: DecisionForm): boolean {
  return form.type === 'select' && form.values.effect_kind === 'uplift'
}

/** 今の書き方で使う欄 (向きは確率の差のときだけ) */
export function visibleFields(form: DecisionForm): DecisionField[] {
  if (!form.type) return []
  return DECISION_TYPES[form.type].fields.filter(
    (field) => field.key !== 'effect_goal' || isUplift(form),
  )
}

/**
 * 今のやり方の決まり (問題の設定の今のやり方. k 期前, 平均, 列).
 * 時刻の列, 系列を分ける列, 1 期の間隔も持つ (ML-Inference の決まりの形)
 */
export interface Baseline {
  type: 'lag' | 'mean' | 'column'
  periods?: number
  column?: string
  [key: string]: unknown
}

/** 画面で編集する意思決定 (欄は文字で持つ. 決まりの今のやり方は別に持つ) */
export interface DecisionForm {
  type: Decision['type'] | ''
  positive: string
  values: Record<string, string>
  baseline?: Baseline | null
}

/** 今のやり方の決まりを短い言葉にする */
export function baselineText(baseline: Baseline): string {
  if (baseline.type === 'lag') return `${baseline.periods} 期前の値と同じ量`
  if (baseline.type === 'mean') return `直前の ${baseline.periods} 期の値の平均の量`
  return `列 ${baseline.column} の値`
}

/** 決まりを使える型か (k 期前と平均は量だけ. 列の決まりは量だけで使う) */
function usesBaseline(form: DecisionForm): boolean {
  return form.type === 'quantity' && !!form.baseline
}

/** 意思決定を編集の形にする */
export function toDecisionForm(decision: Decision | null | undefined): DecisionForm {
  // 欄の無い型 (効果の推論パッケージの配る判断 treat など) は意思決定しない欄
  if (!decision || !Object.hasOwn(DECISION_TYPES, decision.type))
    return { type: '', positive: '', values: {} }
  const values: Record<string, string> = {}
  let baseline: Baseline | null = null
  for (const [key, value] of Object.entries(decision)) {
    if (key === 'current' && value !== null && typeof value === 'object') {
      const rule = value as Baseline
      // 量の決まりは決まりのまま. 他の型の列の決まりは列の名前の欄に
      if (decision.type === 'quantity') baseline = rule
      else if (rule.type === 'column' && rule.column) values.current = rule.column
      continue
    }
    if (key !== 'type' && key !== 'positive' && value != null) values[key] = String(value)
  }
  return { type: decision.type, positive: String(decision.positive ?? ''), values, baseline }
}

/** 今のやり方の欄が空のときに使う決まり (無ければ null) */
export function activeBaseline(form: DecisionForm): Baseline | null {
  return usesBaseline(form) && !(form.values.current ?? '').trim() ? (form.baseline ?? null) : null
}

/** 数なら数, それ以外は列の名前として渡す (全角の数字やカンマもそろえる) */
function parseValue(text: string): number | string {
  const normal = text.normalize('NFKC').trim()
  const value = Number(normal.replace(/,/g, ''))
  return normal !== '' && Number.isFinite(value) ? value : normal
}

/** 列の名前を書けない欄 (件数と刻みと上限) */
export const NUMBER_ONLY = new Set(['step', 'budget', 'budget_cost', 'capacity'])

/** 整数だけの欄 (件数) */
const INTEGER_ONLY = new Set(['budget', 'capacity'])

/** 列の名前だけを書く欄 */
const COLUMN_ONLY = new Set(['current'])

/**
 * 編集の形を API の意思決定にし, 画面で分かるエラーを返す
 *
 * 細かな確認 (列の有無, 推論パッケージの予測誤差など) はライブラリが行い, エラーメッセージを返す
 */
export function fromDecisionForm(
  form: DecisionForm,
  classes: string[],
): { decision: Decision | null; problems: string[] } {
  if (!form.type) return { decision: null, problems: [] }
  const problems: string[] = []
  const decision: Decision = { type: form.type }
  if (form.type !== 'quantity') {
    if (!classes.includes(form.positive))
      problems.push(`${decisionFieldName(form.type, 'positive')}を選ぶ。`)
    decision.positive = form.positive
  }
  const uplift = isUplift(form)
  for (const field of visibleFields(form)) {
    const text = (form.values[field.key] ?? '').trim()
    if (!text) {
      if (!field.optional) problems.push(`「${field.label}」を書く。`)
      continue
    }
    if (field.choices) {
      if (!field.choices.some((choice) => choice.value === text))
        problems.push(`「${field.label}」は選択肢から選ぶ。`)
      decision[field.key] = text
      continue
    }
    const value = COLUMN_ONLY.has(field.key) ? text : parseValue(text)
    if (NUMBER_ONLY.has(field.key) && typeof value !== 'number')
      problems.push(`「${field.label}」は数で書く。`)
    if (typeof value === 'number' && field.key === 'effect' && uplift) {
      if (Math.abs(value) > 1)
        problems.push(`「${field.label}」は確率の差なので -1 から 1 にする。`)
    } else if (typeof value === 'number') {
      if (value < 0) problems.push(`「${field.label}」は 0 以上にする。`)
      if (field.key === 'effect' && value > 1)
        problems.push(`「${field.label}」は 0 から 1 にする。`)
      if (INTEGER_ONLY.has(field.key) && !Number.isInteger(value))
        problems.push(`「${field.label}」は件数なので整数にする。`)
    }
    decision[field.key] = value
  }
  // 今のやり方の列を書かなければ, 問題の設定の決まりで比べる
  const baseline = activeBaseline(form)
  if (baseline) decision.current = baseline
  return { decision, problems }
}
