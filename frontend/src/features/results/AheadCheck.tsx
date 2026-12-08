import type { Result } from '../../api/types'
import { Card } from '../../components/common'
import { aheadWords, checkText, leftText, outcomeCounts, passText } from '../../lib/ahead'
import { formatCount } from '../../lib/format'

/**
 * 何期先の答えの答え合わせ. 振り分ける型の分類は, 当たり, 見逃し, 空振り, まだ分からない
 * の 4 つの数を行動の言葉で並べる. それ以外は比べた数と正解率かずれの平均を出す.
 * 段をつないだ結果は最終の答えのカードの中 (`framed` が偽), 単独の結果はカードで出す
 */
export function AheadCheck({ result, framed = false }: { result: Result; framed?: boolean }) {
  const tally = result.ahead_tally
  if (!tally) return null
  const words = aheadWords(result)
  const counts = outcomeCounts(tally, words)
  const passed = passText(tally, words)
  const left = leftText(tally, words.unit)
  const body = (
    <div>
      <p className="text-sm text-ink-2">
        {`各行の答えを、答えの日付の実際の値と比べた。答え合わせできた${words.unit}は ${formatCount(tally.rows)} ${words.unit}。`}
      </p>
      {counts.length > 0 ? (
        <>
          <ul className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4" aria-label="答え合わせの数">
            {counts.map((item) => (
              <li
                key={item.key}
                className="rounded-xl border border-line bg-surface px-3 py-2"
                data-outcome={item.key}
              >
                <p className="text-xs font-medium text-ink-3">{item.label}</p>
                <p className="tabular-nums text-xl font-semibold">{`${formatCount(item.count)} ${words.unit}`}</p>
                <p className="mt-0.5 text-xs text-ink-2">{item.meaning}</p>
              </li>
            ))}
          </ul>
          {passed && <p className="mt-2 text-sm text-ink-2">{passed}</p>}
        </>
      ) : (
        <p className="mt-2 text-[15px]">{checkText(result, tally)}</p>
      )}
      {counts.length === 0 && left && <p className="mt-1 text-sm text-ink-2">{left}</p>}
      {counts.length > 0 && tally.missing > 0 && (
        <p className="mt-1 text-sm text-ink-2">
          {`答えの日付の行か実際の値が無い ${formatCount(tally.missing)} ${words.unit}は数えていない。`}
        </p>
      )}
    </div>
  )
  if (framed) return <Card title="答え合わせ">{body}</Card>
  return (
    <section className="mt-4" aria-label="答え合わせ">
      <h3 className="text-sm font-semibold">答え合わせ</h3>
      <div className="mt-1">{body}</div>
    </section>
  )
}
