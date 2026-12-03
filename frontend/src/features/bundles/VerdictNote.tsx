import { CircleX, TriangleAlert } from 'lucide-react'

import type { RunVerdict } from '../../api/types'

/**
 * 登録するか作る前に添える, 元の実験の判定. 赤は見出しと数を入れた文と偶然で起きる見込み,
 * 黄は注意の見出しと数を入れた文. 緑と判定できない場合は出さない (判定できないだけで
 * 悪いと分かったわけではないため). 実験の一覧, 場所で登録, 学習の結果から生成で同じ見た目にする
 */
export function VerdictNote({ verdict }: { verdict: RunVerdict | null | undefined }) {
  if (verdict?.level === 'bad') {
    return (
      <span className="mt-1.5 block font-sans">
        <span className="flex items-center gap-1 text-sm font-medium text-critical-text">
          <CircleX className="size-4 shrink-0" aria-hidden />
          {verdict.title}
        </span>
        {verdict.text && <span className="block text-xs text-ink">{verdict.text}</span>}
        {verdict.chance && <span className="block text-xs text-ink-2">{verdict.chance}</span>}
      </span>
    )
  }
  if (verdict?.level === 'unclear') {
    return (
      <span className="mt-1.5 block font-sans">
        <span className="flex items-center gap-1 text-xs text-warning-text">
          <TriangleAlert className="size-3.5 shrink-0" aria-hidden />
          注意: {verdict.title}
        </span>
        {verdict.text && <span className="block text-xs text-ink-2">{verdict.text}</span>}
      </span>
    )
  }
  return null
}
