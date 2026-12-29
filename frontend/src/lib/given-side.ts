import type { GivenSide } from '../api/types'
import { sideText, sideWord, WORDS } from './beside'

/**
 * 組で学習し, 片方だけを使う式の, 推論するデータの欄の題 (ほかは null). 写真と組にした .npy は, 1 つの
 * ファイルでは渡せないので, フォルダだけを言う
 */
export function sideLabel(side: GivenSide | null | undefined): string | null {
  if (!side) return null
  const word = WORDS[side.kind] ?? 'ファイル'
  const file = side.kind === 'array' ? '' : `のファイルか、${word}`
  return `推論するデータ (${sideWord(side)}${file}を並べたフォルダ)`
}

/** 組で学習し, 片方だけを使う式に, 何を渡すか (ほかは null) */
export function sideHint(side: GivenSide | null | undefined): string | null {
  if (!side) return null
  return `${sideText(side)}学習のときと同じ置き方のフォルダも渡せる。読めない件は、理由を付けて飛ばす。`
}
