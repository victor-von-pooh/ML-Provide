import { keepPreviousData, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { ChevronDown, ListOrdered } from 'lucide-react'
import { useId, useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { Button, ErrorBox, Spinner } from '../../components/common'
import { chosenWords, scoreOf } from '../../lib/chosenRows'

// 切り替えるボタンで, 選んでいる側の見た目. 緑の主なボタンは画面に 1 つだけなので, 枠と背景の色で
// 示す. 背景と枠の色がぶつからないように, 背景の無い ghost に足す
const PRESSED = 'border border-accent bg-accent-soft font-bold text-ink hover:bg-accent-soft'

// 1 回に読む行の数 (「もっと見る」で同じ数ずつ足す. API の上限は 500)
const PAGE = 30
const MAX = 500

// 行動する件数に上限を持つ意思決定の欄 (予算, 費用の上限, 人の確認の件数の上限)
const LIMIT_FIELDS = ['budget', 'budget_cost', 'capacity']

/**
 * 結論が選んだ行の一覧 (結論のすぐ下). 「読む 30 本を見る」で開き, 題と判断に使った値を
 * 値の大きい順に出す. 選ばなかった行にも切り替えられる. 何をするかを決めていない結果と,
 * 選んだ行が無い結果では出さない
 */
export function ChosenRowsCard({ result }: { result: Result }) {
  const api = useApi()
  const listId = useId()
  const [open, setOpen] = useState(false)
  const [side, setSide] = useState(true)
  const [limit, setLimit] = useState(PAGE)
  const decided = result.decision
  const rows = Number(decided?.summary.rows)
  const acting = Number(decided?.summary.acting)
  const usable =
    !!decided &&
    result.column_output !== false &&
    Number.isFinite(rows) &&
    Number.isFinite(acting) &&
    acting > 0
  // 鍵は行の表と同じ ['rows', id] から始める (決め直すと, 行の表と一緒に取り直すため)
  const query = useQuery({
    queryKey: ['rows', result.id, 'chosen', side, limit],
    queryFn: () => api.rows(result.id, { offset: 0, limit, action: side }),
    enabled: usable && open,
    // 「もっと見る」の間だけ前の行を残す (切り替えた直後に, 前の側の行を新しい側の名前で出さない)
    placeholderData: (previous, before) =>
      before?.queryKey[3] === side ? keepPreviousData(previous) : undefined,
  })
  if (!usable || !decided) return null
  const words = chosenWords(result, acting, Math.max(0, rows - acting))
  const data = query.data
  const type = decided.decision.type
  // 量を決める意思決定で選ばなかった行は, 量が全て 0 なので並びに意味が無い
  const ranked = !(type === 'quantity' && !side)
  const score = ranked ? scoreOf(data?.sort) : null
  // 件数に上限がある意思決定は, 選ばなかった行の上の方が選んだ行の下の方と同じほどの値になり,
  // 境目に近いとは言えない
  const limited = LIMIT_FIELDS.some((field) => decided.decision[field] != null)
  const choose = (value: boolean) => {
    setSide(value)
    setLimit(PAGE)
  }
  const sideWord = side ? words.chosenWord : words.restWord
  return (
    <section
      aria-label="選んだ行"
      className="flex flex-col gap-3 rounded-xl border border-line bg-surface px-7 py-5"
    >
      <div>
        <Button
          icon={ListOrdered}
          aria-expanded={open}
          aria-controls={listId}
          onClick={() => setOpen(!open)}
        >
          {words.chosen}を見る
          <ChevronDown
            className={clsx('size-4 transition-transform', open && 'rotate-180')}
            aria-hidden
          />
        </Button>
      </div>
      {open && (
        <div id={listId} className="flex flex-col gap-3">
          <div role="group" aria-label="見る行" className="flex flex-wrap gap-2">
            <Button
              variant={side ? 'ghost' : 'secondary'}
              aria-pressed={side}
              className={clsx(side && PRESSED)}
              onClick={() => choose(true)}
            >
              {words.chosen}
            </Button>
            <Button
              variant={side ? 'secondary' : 'ghost'}
              aria-pressed={!side}
              className={clsx(!side && PRESSED)}
              onClick={() => choose(false)}
            >
              {words.rest}
            </Button>
          </div>
          {score && (
            <p className="text-[15px] text-ink-2">
              {side
                ? `${score.label}が大きい順に並べた。`
                : `${words.restWord}方も、${score.label}が大きい順に並べた。`}
              {!side && !limited && '上の方ほど、選ぶかどうかの境目に近い。'}
            </p>
          )}
          {query.error && <ErrorBox error={query.error} />}
          {!data && query.isLoading && <Spinner />}
          {data && data.rows.length === 0 && (
            <p className="text-[15px] text-ink-2">
              {sideWord}
              {words.noun}が無い。
            </p>
          )}
          {data && data.rows.length > 0 && (
            // 表の見出しに列の名前を出す (題が ID の列なら, 数だけでは何か分からないため)
            <div aria-hidden className="flex gap-3 text-sm text-ink-3">
              <span className="w-8 shrink-0" />
              <span className="flex-1">{data.title_column ?? '行の番号'}</span>
              {score && <span className="shrink-0">{score.label}</span>}
            </div>
          )}
          {data && data.rows.length > 0 && (
            <ol aria-label={side ? words.chosen : words.rest} className="flex flex-col">
              {data.rows.map((row, position) => {
                const index = Number(row.index)
                const title = data.titles?.[position] ?? null
                return (
                  <li
                    key={index}
                    className="flex items-baseline gap-3 border-t border-line py-2 first:border-t-0"
                  >
                    <span className="w-8 shrink-0 text-right text-sm text-ink-3 tabular-nums">
                      {position + 1}
                    </span>
                    <span className="min-w-0 flex-1 text-[15px] break-words">
                      <span className="sr-only">{data.title_column ?? '行の番号'} </span>
                      {title ?? `行 #${index}`}
                    </span>
                    {score && data.sort && (
                      <span className="shrink-0 text-sm text-ink-2 tabular-nums">
                        <span className="sr-only">{score.label} </span>
                        {score.text(row[data.sort])}
                      </span>
                    )}
                  </li>
                )
              })}
            </ol>
          )}
          {data && data.rows.length < data.total && limit < MAX && (
            <div>
              <Button onClick={() => setLimit(Math.min(MAX, limit + PAGE))}>
                もっと見る (残り {(data.total - data.rows.length).toLocaleString()} {words.unit})
              </Button>
            </div>
          )}
          {data && data.rows.length < data.total && limit >= MAX && (
            <p className="text-[15px] text-ink-2">
              先頭の {MAX.toLocaleString()} {words.unit}だけ出している。
            </p>
          )}
        </div>
      )}
    </section>
  )
}
