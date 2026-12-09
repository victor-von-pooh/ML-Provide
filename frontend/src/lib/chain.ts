import type { ChainAnswer, ChainPart, ResultChain } from '../api/types'
import { laterText } from './ahead'
import { formatNumber } from './format'

// 段をつないだ推論の画面の文と値

/** 段が前の段から受け取る列の文 (前の段ごとにまとめる. 1 段目は利用者のファイルだけ) */
export function inputsText(part: ChainPart): string {
  if (part.inputs.length === 0) return '推論するファイルの列だけを使います。'
  const byPart = new Map<string, string[]>()
  for (const item of part.inputs) {
    const name =
      item.output === item.column ? item.output : `${item.output} (この段の ${item.column})`
    byPart.set(item.part, [...(byPart.get(item.part) ?? []), name])
  }
  const items = [...byPart].map(([name, columns]) => `「${name}」の段の ${columns.join('、')}`)
  return `前の段の予測を受け取ります: ${items.join('。')}。`
}

/** 答えの行の見出し (日付が無ければ行の番号) */
export function answerLabel(answer: ChainAnswer): string {
  return answer.time ?? `${answer.row + 1} 行目`
}

/** 最も新しい答え (予測できた行のうち最後の行. 無ければ null) */
export function latestAnswer(answers: ChainAnswer[]): ChainAnswer | null {
  return [...answers].reverse().find((answer) => answer.answer !== null) ?? null
}

/**
 * 日付がどの段の何期先かの文 (何期先を当てる段が無ければ null). ずらす間隔が分かれば
 * 「3 日後」のように書く
 */
export function timeNote(chain: ResultChain, freq?: string | null): string | null {
  const ahead = chain.parts.find((part) => part.horizon)
  if (!ahead?.horizon) return null
  return `日付は、${ahead.id}が予測した時点 (各行の ${laterText(ahead.horizon, freq)}) です。`
}

/** 前の段の予測を受け取る段の注意 (学習のときより悪くなりうる) */
export function receivedNote(chain: ResultChain): string | null {
  const names = chain.parts.filter((part) => part.inputs.length > 0).map((part) => `「${part.id}」`)
  if (names.length === 0) return null
  return `${names.join('、')}の段は、学習では本当の観測で学び、推論では前の段の予測を受け取ります。予測には外れがあるので、結果は学習のときより悪くなることがあります。`
}

/** 途中の段の予測の表で, 推論が足した列の見出し (予測の列とクラスの確率の列は名前から作る) */
const PART_HEADINGS: Record<string, string> = {
  prediction: '予測',
  confidence: '信頼度',
  decision: '判断',
  action: '行動',
  status: '状態',
  reason: '予測しなかった理由',
}

/** 推論が足した列か (入力の列でない列) */
function added(column: string): boolean {
  return (
    column in PART_HEADINGS ||
    column === 'target_time' ||
    column.startsWith('prediction:') ||
    column.startsWith('p:')
  )
}

/**
 * 途中の段の予測の表の列の並び. 入力の先頭の列 (日付など) の次に, 推論が足した列 (予測した
 * 時点, 予測, 状態など) を並べ, その後に残りの入力の列を並べる (予測が表の右の端に隠れないため).
 * 正解の列が複数ある段では, 最初の列の予測と同じ値の prediction を出さない. 理由と判断は,
 * 中身のある行が無ければ出さない (途中の段は意思決定しないので, 判断は予測しなかった行の
 * 「予測なし」だけになり, 状態と同じことを繰り返すため)
 */
export function partColumns(columns: string[], rows: Record<string, string>[]): string[] {
  const many = columns.some((column) => column.startsWith('prediction:'))
  const filled = (column: string, empty: string[]) =>
    rows.some((row) => !empty.includes((row[column] ?? '').trim()))
  const shown = columns.filter(
    (column) =>
      !(many && column === 'prediction') &&
      !(column === 'reason' && !filled(column, [''])) &&
      !(column === 'decision' && !filled(column, ['', '予測なし'])),
  )
  const inputs = shown.filter((column) => !added(column))
  const order = [
    'target_time',
    'prediction',
    'confidence',
    'status',
    'reason',
    'decision',
    'action',
  ]
  const rank = (column: string) => {
    if (column.startsWith('prediction:')) return order.indexOf('prediction') + 0.5
    if (column.startsWith('p:')) return order.indexOf('confidence') - 0.5
    return order.indexOf(column)
  }
  const outputs = shown.filter(added).sort((a, b) => rank(a) - rank(b))
  return [...inputs.slice(0, 1), ...outputs, ...inputs.slice(1)]
}

/** 途中の段の予測の表の見出し (入力の列はそのままの名前. later は「3 日後」など何期先かの言葉) */
export function partHeading(column: string, later: string | null): string {
  if (column === 'target_time') return later ? `予測した時点 (各行の ${later})` : '予測した時点'
  if (column.startsWith('prediction:')) return `${column.slice('prediction:'.length)} の予測`
  if (column.startsWith('p:')) return `${column.slice('p:'.length)} の確率`
  return PART_HEADINGS[column] ?? column
}

/** 途中の段の予測の表の値 (状態は日本語に, 予測と確率の数は 4 桁までに丸める. 入力の値はそのまま) */
export function partValue(column: string, value: string | undefined): string {
  const text = value ?? ''
  if (column === 'status') return { ok: '予測した', skipped: '予測なし' }[text] ?? text
  const numeric =
    column === 'prediction' ||
    column === 'confidence' ||
    column.startsWith('prediction:') ||
    column.startsWith('p:')
  if (!numeric || text.trim() === '') return text
  const number = Number(text)
  return Number.isFinite(number) ? formatNumber(number) : text
}
