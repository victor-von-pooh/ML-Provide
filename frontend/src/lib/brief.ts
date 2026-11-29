import type { Verdict } from '../api/types'

export type { Brief, Verdict } from '../api/types'

/** 当てになるかの判定の言葉 (バックエンドの理由の文の頭と同じ. 札は言葉にだけ色を付ける) */
export const VERDICT_LABELS: Record<Verdict, string> = {
  reliable: '当てになります',
  unreliable: '当てになりません',
  unknown: '確かめられません',
}
