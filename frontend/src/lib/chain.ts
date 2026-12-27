import type { ChainAnswer, ChainPart, Result, ResultChain } from '../api/types'
import { laterText } from './ahead'

// 段をつないだ推論の画面の文と値

/**
 * 段のカードの題 (「<段の順> 段目「<段の名前>」」. 名前が既定の「<段の順> 段目」なら名前を付けない.
 * 「1 段目「1 段目」」と番号が 2 つ並ぶのを避けるため. ML-Studio の段の欄と同じ形)
 */
export function partTitle(part: Pick<ChainPart, 'index' | 'id'>): string {
  const order = `${part.index + 1} 段目`
  return part.id === order ? order : `${order}「${part.id}」`
}

/**
 * 名前で指した段の呼び方. 段の並びに名前があれば partTitle の形 (「2 段目「傘」」), 無ければ
 * 並びが分からないので今まで通り「「傘」の段」
 *
 * @param parts - 段の並び (段の名前と段の順)
 * @param name - 段の名前
 */
export function partTitleOf(parts: Pick<ChainPart, 'index' | 'id'>[], name: string): string {
  const found = parts.find((part) => part.id === name)
  return found ? partTitle(found) : `「${name}」の段`
}

/**
 * 重複とみなして, 重複する行の予測を入れた行の数. 段をつないだ結果は, 前の段の予測も最終の答えに関わる
 * ので, 入れた段ごとに段の呼び方と一緒に返す
 */
export function copiedRows(
  result: Pick<Result, 'chain' | 'copied_rows'>,
): { part: string | null; rows: number }[] {
  const counts = result.chain
    ? result.chain.parts.map((part) => ({ part: partTitle(part), rows: part.copied_rows ?? 0 }))
    : [{ part: null, rows: result.copied_rows ?? 0 }]
  return counts.filter(({ rows }) => rows > 0)
}

/**
 * 段が前の段から受け取る列の文 (前の段ごとにまとめる. 1 段目はユーザーのファイルだけ).
 * 前の段は parts があれば「1 段目「天気」」の形で呼ぶ
 */
export function inputsText(part: ChainPart, parts: Pick<ChainPart, 'index' | 'id'>[] = []): string {
  if (part.inputs.length === 0) return '推論するファイルの列だけを使います。'
  const byPart = new Map<string, string[]>()
  for (const item of part.inputs) {
    const name =
      item.output === item.column ? item.output : `${item.output} (この段の ${item.column})`
    byPart.set(item.part, [...(byPart.get(item.part) ?? []), name])
  }
  const items = [...byPart].map(
    ([name, columns]) => `${partTitleOf(parts, name)}の ${columns.join('、')}`,
  )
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
 * 予測していない行の数の文 (無ければ null). 最終の答えの一覧は新しい行からの一部で, 予測していない
 * 行が見える所に無いことがあるので, 数を先に伝え, 理由は全ての行がある予測の表で見てもらう
 */
export function skippedNote({ summary: counts }: Pick<Result, 'summary'>): string | null {
  if (!counts?.skipped) return null
  const [rows, skipped] = [counts.rows, counts.skipped].map((count) => count.toLocaleString())
  return `${rows} 行のうち ${skipped} 行は予測していません。行ごとの理由は「詳しく見る」の予測の表にあります。`
}

/**
 * 日付がどの段の何期先かの文 (何期先を当てる段が無ければ null). ずらす間隔が分かれば
 * 「3 日後」のように書く
 */
export function timeNote(chain: ResultChain, freq?: string | null): string | null {
  const ahead = chain.parts.find((part) => part.horizon)
  if (!ahead?.horizon) return null
  return `日付は、${partTitle(ahead)}が予測した時点 (各行の ${laterText(ahead.horizon, freq)}) です。`
}

/** 前の段の予測を受け取る段の注意 (学習のときより悪くなりうる) */
export function receivedNote(chain: ResultChain): string | null {
  const names = chain.parts.filter((part) => part.inputs.length > 0).map(partTitle)
  if (names.length === 0) return null
  return `${names.join('、')}は、学習では本当の観測で学び、推論では前の段の予測を受け取ります。予測には外れがあるので、結果は学習のときより悪くなることがあります。`
}

/**
 * 途中の段の予測の表で, 推論が足した列の見出し (予測の列とクラスの確率の列は名前から作る).
 * 入力に同じ名前の列があれば, ML-Inference が「<名前> (入力)」に変えて残すので取り違えない.
 * action は途中の段では足さない (意思決定しない) ので, 入力の列として扱う
 */
const PART_HEADINGS: Record<string, string> = {
  prediction: '予測',
  confidence: '信頼度',
  decision: '結論の判断',
  status: '予測の状態',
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
 * 途中の段の予測の表の列の並び. 入力の先頭の列 (日付など) の次に, 推論が足した列 (予測の対象日,
 * 予測, 状態など) を並べ, その後に残りの入力の列を並べる (予測が表の右の端に隠れないため).
 * 正解の列が複数ある段では, 最初の列の予測と同じ値の prediction を出さない. 理由と結論の判断は,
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
  // 予測の対象日, 予測, 列ごとの予測, クラスの確率, 信頼度, 状態, 理由, 判断の順
  const rank = (column: string) => {
    if (column === 'target_time') return 0
    if (column === 'prediction') return 1
    if (column.startsWith('prediction:')) return 2
    if (column.startsWith('p:')) return 3
    return 4 + ['confidence', 'status', 'reason', 'decision'].indexOf(column)
  }
  const outputs = shown.filter(added).sort((a, b) => rank(a) - rank(b))
  return [...inputs.slice(0, 1), ...outputs, ...inputs.slice(1)]
}

/** 名前に「の」を付ける (英字や数で終わる名前だけ空白を挟む. 例: temp_mean の予測, 降水量の予測) */
function withNo(name: string, word: string): string {
  return /[\x21-\x7e]$/.test(name) ? `${name} の${word}` : `${name}の${word}`
}

/**
 * 途中の段の予測の表の見出し (入力の列はそのままの名前). later は「3 日後」など何期先かの言葉.
 * 日や週の間隔なら「予測の対象日」, それ以外 (時間や期) は「予測の対象」と書く
 */
export function partHeading(column: string, later: string | null): string {
  if (column === 'target_time') {
    if (!later) return '予測の対象日'
    const daily = later.endsWith('日後') || later.endsWith('週間後')
    return `${daily ? '予測の対象日' : '予測の対象'} (各行の ${later})`
  }
  if (column.startsWith('prediction:')) return withNo(column.slice('prediction:'.length), '予測')
  if (column.startsWith('p:')) {
    // 数のクラスは「クラス 1 の確率」, それ以外は名前の切れ目が分かるようにカギ括弧で囲む
    const name = column.slice('p:'.length)
    return /^-?[0-9.]+$/.test(name) ? `クラス ${name} の確率` : `クラス「${name}」の確率`
  }
  return PART_HEADINGS[column] ?? column
}

/** 予測と確率の数を有効数字 4 桁の普通の数にする (指数の形にしない) */
function significant(value: number): string {
  return value.toLocaleString(undefined, {
    maximumSignificantDigits: 4,
    useGrouping: Math.abs(value) >= 10000,
  })
}

/**
 * 途中の段の予測の表の値 (状態と判断の「予測なし」は日本語の言い方に, 予測と確率の数は有効数字
 * 4 桁に丸める. 分類の段 (classified. p: の列がある段) の予測と, 数でない予測と入力の値はそのまま)
 */
export function partValue(column: string, value: string | undefined, classified = false): string {
  const text = value ?? ''
  if (column === 'status') return { ok: '予測した', skipped: '予測しなかった' }[text] ?? text
  if (column === 'decision' && text === '予測なし') return '予測しなかった'
  // 分類の段の予測はクラスの名前なので丸めない (12345 のような数のクラスも名前のまま出す)
  const numeric =
    (column === 'prediction' && !classified) ||
    column === 'confidence' ||
    column.startsWith('prediction:') ||
    column.startsWith('p:')
  if (!numeric || text.trim() === '') return text
  const number = Number(text)
  return Number.isFinite(number) ? significant(number) : text
}

/**
 * 段に分けた問題の行に出す段の並び (「段: 1 段目 → 2 段目「傘」」. 段の名前は段のカードの題と同じ形)
 *
 * @param parts - 段の名前 (段の順)
 */
export function partsText(parts: string[]): string {
  return `段: ${parts.map((id, index) => partTitle({ id, index })).join(' → ')}`
}
