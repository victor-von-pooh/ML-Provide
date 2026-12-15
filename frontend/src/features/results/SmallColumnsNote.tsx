import type { RunVerdict } from '../../api/types'
import { smallColumnsText } from '../../lib/conclusion'

/**
 * 結論のカードの次に出す差が小さい列の 1 行. 補足の欄の「元の学習」にも同じ 1 行があるが, 補足の欄は
 * ③ 詳しく見る欄にたたんでいて, 弱い列に結論を信じた後で気付くことになるため, 結論の次にも出す
 */
export function SmallColumnsNote({ verdict }: { verdict: RunVerdict | null }) {
  const text = smallColumnsText(verdict)
  if (!text) return null
  return (
    <aside
      aria-label="元の学習の差が小さい列"
      data-small-columns
      className="rounded-xl border border-line bg-surface px-4 py-3 text-[15px]"
    >
      {/* 見出しの語と文を「: 」でつなぎ, 読み上げとコピーでも 1 つの文として読めるようにする */}
      <p>
        <span className="text-sm font-bold">元の学習の判定: </span>
        <span className="text-ink-2">{text}</span>
      </p>
    </aside>
  )
}
