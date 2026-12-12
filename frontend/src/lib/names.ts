import type { Result, ShapeOptions } from '../api/types'
import { formatSeconds, formatTime } from './format'

// 結果の名前と, 段をつないだ結果どうしの比べの文 (設計の「17. 結果の名前と条件の比べ」)

/** 結果に付ける名前の長さの上限 (API の MAX_TITLE と同じ) */
export const TITLE_LIMIT = 60

// 空白とみなす制御文字 (改行やタブ. 除かずに空白にまとめる. API の CONTROL_SPACES と同じ並び)
// oxlint-disable-next-line no-control-regex -- 空白とみなす制御文字をわざと拾う
const CONTROL_SPACES = /[\t\n\v\f\r\u001c-\u001f\u0085]/g

// 名前から除く見えない文字 (Unicode の Cc と Cf. ゼロ幅の空白, BOM, 書く向きの制御など)
const INVISIBLE = /[\p{Cc}\p{Cf}]/gu

/**
 * 名前の見えない文字を除き, 続いた空白を 1 つにまとめ, 前後の空白を除く (API の clean_title と
 * 同じ整え方. 改行とタブは空白にする)
 */
export function cleanTitle(title: string): string {
  return title.replace(CONTROL_SPACES, ' ').replace(INVISIBLE, '').replace(/\s+/g, ' ').trim()
}

/** 名前の長さ (API の len と同じく, UTF-16 の単位でなく文字 (コードポイント) で数える) */
export function titleLength(title: string): number {
  return [...title].length
}

/** 推論した時刻の文 (無ければ id) */
export function resultTime(
  result: Pick<Result, 'created_at' | 'id'>,
  seconds: boolean = false,
): string {
  if (!result.created_at) return result.id
  return seconds ? formatSeconds(result.created_at) : formatTime(result.created_at)
}

/**
 * 一覧に並べる結果の時刻. 同じ分の時刻が 2 つ以上あれば, その結果だけ秒まで出す (同じ名前の推論
 * パッケージの結果が同じ時刻で並ぶと見分けられないため)
 *
 * @param results - 並べる結果
 * @returns 結果の id から時刻の文への対応
 */
export function listTimes(results: Pick<Result, 'created_at' | 'id'>[]): Map<string, string> {
  const counts = new Map<string, number>()
  for (const result of results) {
    const time = resultTime(result)
    counts.set(time, (counts.get(time) ?? 0) + 1)
  }
  return new Map(
    results.map((result) => {
      const time = resultTime(result)
      return [result.id, (counts.get(time) ?? 0) > 1 ? resultTime(result, true) : time]
    }),
  )
}

/** 結果の呼び名 (名前, 案に「(名前の案)」, どちらも無ければ fallback) */
export function resultName(
  result: Pick<Result, 'title' | 'title_hint'>,
  fallback: string,
): { text: string; hint: boolean } {
  if (result.title) return { text: result.title, hint: false }
  if (result.title_hint) return { text: result.title_hint, hint: true }
  return { text: fallback, hint: false }
}

/**
 * 画面で決めた読み方の文 (行の番号は 1 から数える). 決めていなければ学習のときと同じ.
 * 使う列は推論で使う名前で書き, 名前が無ければ列の数で書く. 設定の名前と 0 から数えた
 * 番号は出さない. 結果どうしの比べの「読み方」の行と, 結果の画面の補足の欄で使う
 */
export function readingText(options: ShapeOptions | null | undefined): string {
  if (!options) return '学習のときと同じ'
  const parts: string[] = []
  if (options.header_row != null) parts.push(`列の名前は ${options.header_row + 1} 行目`)
  if (options.data_start != null) parts.push(`データは ${options.data_start + 1} 行目から`)
  if (options.names && options.names.length > 0) parts.push(`使う列は ${options.names.join('、')}`)
  else if (options.columns) parts.push(`${options.columns.length} 列を使う`)
  return parts.length > 0 ? `${parts.join('、')}` : '画面で決めた読み方'
}
