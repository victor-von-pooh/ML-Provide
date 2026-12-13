import type { RunVerdict } from '../../api/types'
import { smallColumnsText } from '../../lib/conclusion'

/**
 * 狭い幅で, 結論のカードの次に出す差が小さい列の 1 行. 広い幅では右の補足の欄の「元の学習」に同じ 1 行が
 * 結論と並んで見えるので出さない. 狭い幅では補足の欄が「詳しく」の下 (ページの一番下) に回り, 弱い列に
 * 結論を信じた後で気付くことになるため. 広いかは結果の画面の本文の幅 (@container) で決め, 補足の欄を
 * 横に並べる幅と同じにする
 */
export function SmallColumnsNote({ verdict }: { verdict: RunVerdict | null }) {
  const text = smallColumnsText(verdict)
  if (!text) return null
  return (
    <aside
      aria-label="元の学習の差が小さい列"
      data-small-columns
      className="rounded-xl border border-line bg-surface px-4 py-3 text-[15px] @min-[52.75rem]:hidden"
    >
      <p>
        <span className="mr-2 text-sm font-bold">元の学習</span>
        <span className="text-ink-2">{text}</span>
      </p>
    </aside>
  )
}
