import { metricBetterText, metricName, metricNote } from '../../lib/labels'

/**
 * 指標の名前と意味の文の並び (文は ML-Quest の表から引き, 画面は持たない). 表を読み込む前と,
 * 表に文の無い指標は並べない. どの指標にも文が無ければ何も出さない
 *
 * @param metrics - 並べる指標 (表のキー)
 */
export function MetricNotes({ metrics }: { metrics: string[] }) {
  const lines = metrics.flatMap((metric) => {
    const note = metricNote(metric)
    return note ? [{ metric, note }] : []
  })
  if (lines.length === 0) return null
  return (
    <dl
      role="group"
      aria-label="指標の意味"
      className="mt-2 grid gap-x-3 gap-y-0.5 text-xs text-ink-3 sm:grid-cols-[auto_1fr]"
    >
      {lines.map(({ metric, note }) => (
        <div key={metric} className="contents">
          <dt className="font-medium text-ink-2">
            {metricName(metric)}
            <BetterMark metric={metric} />
          </dt>
          <dd>{note}</dd>
        </div>
      ))}
    </dl>
  )
}

/** 指標の名前の横に添える向き (「(大きいほど良い)」. 表に向きの無い指標は何も出さない) */
export function BetterMark({ metric }: { metric: string }) {
  const text = metricBetterText(metric)
  return text ? <span className="font-normal text-ink-3">{` (${text})`}</span> : null
}
