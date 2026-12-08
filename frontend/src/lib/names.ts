import type { Result, ShapeOptions } from '../api/types'

// 結果の名前と, 段をつないだ結果どうしの比べの文 (設計の「17. 結果の名前と条件の比べ」)

/** 結果に付ける名前の長さの上限 (API の MAX_TITLE と同じ) */
export const TITLE_LIMIT = 60

/** 名前の続いた空白を 1 つにまとめ, 前後の空白を除く (API と同じ整え方) */
export function cleanTitle(title: string): string {
  return title.replace(/\s+/g, ' ').trim()
}

/** 推論した時刻の文 (無ければ id) */
export function resultTime(result: Pick<Result, 'created_at' | 'id'>): string {
  return result.created_at ? new Date(result.created_at).toLocaleString() : result.id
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
