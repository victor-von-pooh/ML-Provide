import type { ArrayChoices, Brief, NamedArray } from '../api/types'

/** 選んだ配列の名前 (選んでいなければ空) */
export interface PickedArrays {
  input: string
  target: string
}

/** 正解に選べる配列 (入力に使う配列は除く) */
export function truthArrays(choices: ArrayChoices, input: string): NamedArray[] {
  return choices.targets.filter((item) => item.name !== input)
}

/** 配列の名前と, 1 件の形 (分かるときだけ) */
export function namedShape(item: NamedArray): string {
  return item.shape?.length ? `${item.name} (${item.shape.join(' × ')})` : item.name
}

/** 推論に渡す読み込みの設定 (選んだ名前と, その置き方を読むための設定) */
export function pickedOptions(
  choices: ArrayChoices,
  { input, target }: PickedArrays,
): Record<string, string> {
  return {
    ...choices.options,
    ...(input ? { input } : {}),
    ...(target ? { target } : {}),
  }
}

/** 結果の画面で, 正解の配列を選んで推論し直すカードの見出し */
export const TRUTH_CHOICE_TITLE = '正解の配列を選んで比べる'

/** 正解と比べていない理由の文の, 比べるための直し方の始まり (ML-Inference の文) */
const COMPARE_ADVICE = '比べるときは、'

/**
 * 正解の配列を画面で選べる結果の要約. 名前を変えて保存し直す直し方を, 選ぶカードの案内に替える (保存し直さなく
 * てよいのに, 理由の欄で保存し直すように言わないため)
 *
 * @param brief - この結果の要約
 * @param reason - 正解と比べていない理由
 * @returns 直し方を替えた要約
 */
export function choosableBrief(brief: Brief, reason: string | null | undefined): Brief {
  const at = reason?.indexOf(COMPARE_ADVICE) ?? -1
  if (!reason || at < 0) return brief
  const swap = (text: string) =>
    text
      .split(reason.slice(at))
      .join(`${COMPARE_ADVICE}「${TRUTH_CHOICE_TITLE}」で、どの配列が正解かを選んでください。`)
  return { ...brief, reason: swap(brief.reason), points: brief.points?.map(swap) }
}
