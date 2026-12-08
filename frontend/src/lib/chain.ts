import type { ChainAnswer, ChainPart, ResultChain } from '../api/types'
import { laterText } from './ahead'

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
