import type { Result, WrittenInfo } from '../api/types'
import { roughTime } from './askedTexts'

/** 言語モデルの結果の, 長さの上限で途中で切れたかの列 */
export const CUT_COLUMN = 'cut'

/** 会話の role から, 誰の発言かの画面の言葉 */
export const SPEAKERS: Record<string, string> = {
  system: 'system',
  user: 'ユーザー',
  assistant: 'モデル',
}

/** 渡した文と正解の文の列が分からない結果 (前に保存したもの) は, 書いた文だけを見せる */
const UNKNOWN: WrittenInfo = {
  given: null,
  file: false,
  truth: null,
  way: null,
  limit: null,
  cut: null,
}

/** 文を書いた結果の, 並べる列 (ほかの結果は null) */
export function writtenOf(result: Pick<Result, 'output_form' | 'written'>): WrittenInfo | null {
  if (result.output_form !== 'text') return null
  return result.written ?? UNKNOWN
}

/** モデルが書いた文の呼び方 */
export function writtenName(written: WrittenInfo): string {
  if (written.way === 'reply') return '返事'
  return written.way === 'continue' ? '続き' : '書いた文'
}

/** 渡した文を並べて読めるか (音声のファイルなどを渡したときは, 並べる文が無い) */
export function hasGiven({ given, parts, file }: WrittenInfo): boolean {
  return (given !== null && !file) || (parts ?? []).length > 0
}

/** カードの題 */
export function writtenTitle(written: WrittenInfo): string {
  const name = writtenName(written)
  return hasGiven(written) ? `渡した文と${name}` : name
}

/** 言語モデルが書いた文の中身を確かめていないことの文 (言語モデルでなければ null) */
export function uncheckedText({ way }: WrittenInfo): string | null {
  if (way === null) return null
  return `${way === 'reply' ? '返事' : '書いた文'}の中身 (値段、日付、在庫など) が正しいかは、確かめていません。学習したデータにも渡した文にも無いことを、本当のように書くことがあります。人に渡す前に、読んで確かめてください。`
}

/** 言語モデルをどのデバイスで計算したかの文 (言語モデルでなければ null) */
export function deviceText(written: WrittenInfo): string | null {
  const { device, switched } = written
  if (!device) return null
  if (device !== 'cpu') return `GPU (${device}) で計算した。`
  // 半分の精度の重みは, デバイスごとの丸めの差で, 同じ文を渡しても途中から違う文になることがある
  return `${switched ?? 'CPU で計算した。'}GPU で計算したときとは、${writtenName(written)}が途中から変わることがある。`
}

/** 先頭だけか, 途中で止めて一部だけに書かせた結果の, 書いた件の数と全ての件の数 (ほかは null) */
export function writtenPart({
  written,
  summary,
}: Pick<Result, 'written' | 'summary'>): { done: number; total: number } | null {
  if (written?.first && written.total) return { done: written.first, total: written.total }
  if (!written?.stopped || !summary) return null
  return { done: summary.predicted, total: summary.rows }
}

/** 一部だけに書かせた結果の, 全ての件にかかる時間の見込み (測った秒が無ければ残りの件の数) */
export function partText(done: number, total: number, seconds?: number | null): string {
  return seconds
    ? `全ての ${total.toLocaleString()} 件に書かせると、${roughTime(total * seconds)}かかる。`
    : `残りの ${(total - done).toLocaleString()} 件には、まだ書かせていない。`
}
