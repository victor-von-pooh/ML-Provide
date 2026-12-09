import type { Result, ShapeOptions } from '../api/types'
import { formatTime } from './format'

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
export function resultTime(result: Pick<Result, 'created_at' | 'id'>): string {
  return result.created_at ? formatTime(result.created_at) : result.id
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
 * 設定の名前と 0 から数えた番号は出さない
 */
export function readingText(options: ShapeOptions | null | undefined): string {
  if (!options) return '学習のときと同じ'
  const parts: string[] = []
  if (options.header_row != null) parts.push(`列の名前は ${options.header_row + 1} 行目`)
  if (options.data_start != null) parts.push(`データは ${options.data_start + 1} 行目から`)
  if (options.columns) parts.push(`${options.columns.length} 列を使う`)
  return parts.length > 0 ? `${parts.join('、')}` : '画面で決めた読み方'
}
