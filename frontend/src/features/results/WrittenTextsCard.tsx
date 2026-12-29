import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useState, type ReactNode } from 'react'

import { useApi } from '../../api/client'
import type { Result, Rows, Turn } from '../../api/types'
import { Badge, Button, Card, ErrorBox } from '../../components/common'
import {
  deviceText,
  hasGiven,
  partText,
  SPEAKERS,
  uncheckedText,
  writtenName,
  writtenOf,
  writtenPart,
  writtenTitle,
} from '../../lib/writtenTexts'

/** 1 度に並べる件の数 (読み比べやすく, 結論から理由までが遠くなり過ぎない数) */
const PAGE = 5

/** この文字の数より長い文は, 初めは先頭だけを見せる */
const LONG = 600

/** 長い文を, 初めは先頭だけ見せる */
function LongText({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const long = text.length > LONG
  return (
    <>
      <p className="text-[15px] break-words whitespace-pre-wrap">
        {long && !open ? `${text.slice(0, LONG)}…` : text}
      </p>
      {long && (
        <button
          type="button"
          className="mt-1 text-xs text-accent-text underline"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          {open ? '先頭だけを見せる' : `全て読む (${text.length.toLocaleString()} 文字)`}
        </button>
      )}
    </>
  )
}

/** 渡した文 (会話を渡した件は, 発言ごと) */
export function GivenText({ value, turns }: { value: unknown; turns?: Turn[] | null }) {
  if (!turns) {
    const text = String(value ?? '')
    return text.trim() ? <LongText text={text} /> : <p className="text-sm text-ink-3">(空)</p>
  }
  return (
    <ul className="flex flex-col gap-1">
      {turns.map((turn, index) => (
        <li key={index}>
          <span className="text-xs text-ink-3">{SPEAKERS[turn.role] ?? turn.role}</span>
          <LongText text={turn.content} />
        </li>
      ))}
    </ul>
  )
}

/** 2 つ以上の列をつないで渡した文を, 列ごとに見せる */
function GivenParts({
  parts,
  row,
}: {
  parts: { name: string; column: string }[]
  row: Rows['rows'][number]
}) {
  return (
    <ul className="flex flex-col gap-2">
      {parts.map(({ name, column }) => (
        <li key={name}>
          <span className="text-xs break-all text-ink-3">{name}</span>
          <GivenText value={row[column]} />
        </li>
      ))}
    </ul>
  )
}

/** 名前を付けた 1 つの文 */
function Part({ name, mark, children }: { name: string; mark?: ReactNode; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="mb-1 flex min-h-6 items-center gap-2 text-xs font-medium text-ink-2">
        {name}
        {mark}
      </dt>
      <dd>{children}</dd>
    </div>
  )
}

/** モデルが書いた文 (書かなかった件は理由) */
function WrittenText({ row }: { row: Rows['rows'][number] }) {
  if (row.status === 'skipped') {
    return <p className="text-sm text-ink-2">{`書かなかった。${String(row.reason ?? '')}`}</p>
  }
  const text = String(row.prediction ?? '')
  return text.trim() ? (
    <LongText text={text} />
  ) : (
    <p className="text-sm text-ink-2">空の文を書いた。</p>
  )
}

/**
 * モデルが書いた文を, 渡した文と並べて読むカード (結論のすぐ下). 書いた文は, 人が読んで初めて使えるかが
 * 分かるので, 欄を開かなくても順に読めるようにする. 途中で切れたことと書かなかった理由も, その件に出す
 */
export function WrittenTextsCard({
  result,
  onAll,
}: {
  result: Result
  /** ファイルの全ての件に書かせる画面へ移る (一部だけに書かせた結果で, 移れるときだけ) */
  onAll?: () => void
}) {
  const api = useApi()
  const [page, setPage] = useState(0)
  const written = writtenOf(result)
  // 鍵は行の表と同じ ['rows', id] から始める (結果を変えると, 行の表と一緒に取り直すため)
  const query = useQuery({
    queryKey: ['rows', result.id, 'written', page],
    queryFn: () => api.rows(result.id, { offset: page * PAGE, limit: PAGE }),
    enabled: written !== null,
    placeholderData: keepPreviousData,
  })
  if (!written) return null
  if (query.error) return <ErrorBox error={query.error} />
  if (!query.data) return null
  const { rows, total, talks, offset } = query.data
  const { given, truth } = written
  const name = writtenName(written)
  const device = deviceText(written)
  const unchecked = uncheckedText(written)
  // ファイルを渡した件の, ファイルの場所か名前
  const fileOf = (row: Rows['rows'][number]) =>
    given !== null && written.file ? String(row[given] ?? '') : ''
  const part = writtenPart(result)
  const compared = truth !== null && rows.some((row) => row[truth] != null)
  return (
    <Card title={writtenTitle(written)}>
      {unchecked && <p className="mb-4 text-sm">{unchecked}</p>}
      {part && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface-2 px-4 py-3 text-sm">
          <p>{partText(part.done, part.total, written.seconds)}</p>
          {onAll && <Button onClick={onAll}>全ての件に書かせる</Button>}
        </div>
      )}
      {device && <p className="mb-4 text-sm text-ink-2">{device}</p>}
      <ol className="flex flex-col gap-5">
        {rows.map((row, index) => (
          <li key={String(row.index)} className="border-b border-line pb-5 last:border-0 last:pb-0">
            {(total > 1 || fileOf(row)) && (
              <p className="mb-1 text-xs break-all text-ink-3">
                {[...(total > 1 ? [`#${String(row.index)}`] : []), fileOf(row)].join(' ')}
              </p>
            )}
            <dl className="grid items-start gap-x-6 gap-y-3 md:grid-cols-2">
              {hasGiven(written) && (
                <Part name="渡した文">
                  {written.parts ? (
                    <GivenParts parts={written.parts} row={row} />
                  ) : (
                    given !== null && <GivenText value={row[given]} turns={talks?.[index]} />
                  )}
                </Part>
              )}
              <Part
                name={name}
                mark={written.way && row.cut === true && <Badge tone="warn">途中で切れた</Badge>}
              >
                <WrittenText row={row} />
              </Part>
              {compared && (
                <Part name="正解の文">
                  <LongText text={String(row[truth] ?? '')} />
                </Part>
              )}
            </dl>
          </li>
        ))}
      </ol>
      {total > PAGE && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
          <p className="text-xs text-ink-2">
            {`${total.toLocaleString()} 件中 ${(offset + 1).toLocaleString()}–${(offset + rows.length).toLocaleString()} 件目`}
          </p>
          <span className="flex gap-2">
            <Button disabled={page === 0} onClick={() => setPage(page - 1)}>
              {`前の ${PAGE} 件`}
            </Button>
            <Button disabled={(page + 1) * PAGE >= total} onClick={() => setPage(page + 1)}>
              {`次の ${PAGE} 件`}
            </Button>
          </span>
        </div>
      )}
    </Card>
  )
}
