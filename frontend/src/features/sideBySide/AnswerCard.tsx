import { useMutation } from '@tanstack/react-query'
import clsx from 'clsx'
import { useCallback, useEffect, useState } from 'react'

import { useApi } from '../../api/client'
import type { Side, SideBySide, SideChoice } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { CHOICE_LABELS, keyAction } from '../../lib/sideBySide'
import { SideOutput, TextOutput } from './SideOutput'

/** 左右の呼び名 */
const SIDES: [Side, string][] = [
  ['left', '左'],
  ['right', '右'],
]

/** ボタンの並び (画面の左右と同じ) */
const CHOICES: SideChoice[] = ['left', 'same', 'right']

/** 1 組の入力の文 (あれば) と左右の出力. 全てを見られるようになったら onReady を呼ぶ */
function PairView({
  view,
  number,
  hidden,
  onReady,
}: {
  view: SideBySide
  number: number
  hidden: boolean
  onReady: (number: number) => void
}) {
  const api = useApi()
  const [shown, setShown] = useState<ReadonlySet<Side | 'input'>>(new Set())
  const parts = SIDES.length + (view.data ? 1 : 0)
  // (もう見られる部分なら同じ値を返す. 変えると, 文の部品が描くたびに呼んで止まらなくなる)
  const show = (part: Side | 'input') =>
    setShown((now) => (now.has(part) ? now : new Set(now).add(part)))
  useEffect(() => {
    if (shown.size === parts) onReady(number)
  }, [shown, parts, number, onReady])
  return (
    <div hidden={hidden} className={clsx(!hidden && 'grid grid-cols-2 items-start gap-4')}>
      {view.data && (
        <figure className="col-span-2 min-w-0">
          <figcaption className="mb-1 text-sm font-medium text-ink-2">
            2 つのモデルに渡した文
          </figcaption>
          <TextOutput
            url={api.sideUrl(view, number, 'input')}
            label={`${number + 1} 組目の渡した文`}
            onReady={() => show('input')}
          />
        </figure>
      )}
      {SIDES.map(([side, name]) => (
        <figure key={side} className="min-w-0">
          <figcaption className="mb-1 text-center text-sm font-medium text-ink-2">
            {name}
          </figcaption>
          <SideOutput
            kind={view.kind}
            url={api.sideUrl(view, number, side)}
            label={`${number + 1} 組目の${name}`}
            onReady={() => show(side)}
          />
        </figure>
      ))}
    </div>
  )
}

/** 組を 1 つずつ見せて, どちらが良いかを答える欄 */
export function AnswerCard({
  view,
  onChange,
}: {
  view: SideBySide
  /** 答えか数えた結果で, 記録が変わったら呼ぶ */
  onChange: (view: SideBySide) => void
}) {
  const api = useApi()
  const total = view.pairs.length
  const rest = view.pairs.findIndex((pair) => pair.choice === null)
  const next = rest < 0 ? total : rest
  // 前に戻って見直している組 (答え直したら, まだ答えていない組へ進む)
  const [back, setBack] = useState<number | null>(null)
  const number = back ?? next
  const [ready, setReady] = useState<ReadonlySet<number>>(new Set())
  const onReady = useCallback((shown: number) => setReady((now) => new Set(now).add(shown)), [])

  const answer = useMutation({
    mutationFn: (choice: SideChoice) => api.answerSide(view.id, number, choice),
    onSuccess: (changed) => {
      setBack(null)
      onChange(changed)
    },
  })
  const count = useMutation({
    mutationFn: () => api.countSideBySide(view.id),
    onSuccess: onChange,
  })

  const busy = answer.isPending || count.isPending
  // 2 つとも見られるまで答えられない (見ずに答えないように)
  const open = number < total && ready.has(number) && !busy
  const written = view.kind === 'text'
  // 数え終えた組には戻れない
  const canBack = number > view.counted && !busy

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const action = keyAction(event, written)
      if (!action) return
      // 矢印で画面が動かないように, 答えられない間も受け止める
      event.preventDefault()
      if (action === 'back') {
        if (canBack) setBack(number - 1)
      } else if (open) answer.mutate(action)
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  })

  const goBack = (
    <Button variant="ghost" disabled={!canBack} onClick={() => setBack(number - 1)}>
      1 つ前に戻る
    </Button>
  )
  const error = answer.error ?? count.error
  if (number >= total) {
    return (
      <Card title={`${total} 組に答えました`}>
        <p className="text-sm text-ink-2">
          結果を見ると、どちらが良いと言えるかが分かります。見た後は、答えを変えられません。
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          <Button variant="primary" disabled={busy} onClick={() => count.mutate()}>
            結果を見る
          </Button>
          {goBack}
        </div>
        {error && (
          <div className="mt-3">
            <ErrorBox error={error} />
          </div>
        )}
      </Card>
    )
  }
  const chosen = view.pairs[number]?.choice ?? null
  // 次の組の出力も先に読んでおく (答えたら待たずに見られるように)
  const drawn = [number, number + 1].filter((each) => each < total)
  return (
    <Card
      name="どちらが良いか"
      title={
        <>
          {number + 1} 組目{' '}
          <span className="text-sm font-normal text-ink-3">(全部で {total} 組)</span>
        </>
      }
      actions={goBack}
    >
      <p role="status" className="sr-only">
        {number + 1} 組目を出しています。
      </p>
      <p className="mb-4 text-sm text-ink-2">
        {written && '渡した文に対して、'}
        良いと思うほうを選びます。どちらがどのモデルかは、見終わると分かります。
      </p>
      <div className="mx-auto max-w-3xl">
        {drawn.map((each) => (
          <PairView
            key={each}
            view={view}
            number={each}
            hidden={each !== number}
            onReady={onReady}
          />
        ))}
        <div className="mt-4 grid grid-cols-3 gap-2">
          {CHOICES.map((choice) => (
            <Button
              key={choice}
              disabled={!open}
              aria-pressed={chosen === choice}
              onClick={() => answer.mutate(choice)}
              className={clsx('h-11 px-1', chosen === choice && 'border-accent! bg-accent-soft!')}
            >
              {CHOICE_LABELS[choice]}
            </Button>
          ))}
        </div>
        <p className="mt-3 text-xs text-ink-3">
          {written
            ? 'キーボードでは、← と → で選びます。'
            : 'キーボードでは、← と → で選び、↓ で「同じくらい」、↑ で 1 つ前に戻ります。'}
          答えはその場で残るので、途中でやめても続きから始められます。
        </p>
        {view.notes.map((note) => (
          <p key={note} className="mt-2 text-xs text-ink-3">
            {note}
          </p>
        ))}
        {error && (
          <div className="mt-3">
            <ErrorBox error={error} />
          </div>
        )}
      </div>
    </Card>
  )
}
