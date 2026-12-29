import { useMutation } from '@tanstack/react-query'

import { useApi } from '../../api/client'
import type { Writing } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { progressText, stoppedEarly, wroteText } from '../../lib/askedTexts'
import { useStage } from '../../lib/stage'

/**
 * ファイルの全ての件を裏で書かせている間の進みと, 書き終えた後の知らせ. 件数が多いと長くかかるので, 画面を
 * 離れてもよいことと, 止めても書いた分は読めることを, 待っている間に伝える
 */
export function WritingCard({
  bundle,
  name,
  view,
  onChange,
  onOpen,
}: {
  /** 推論パッケージの id */
  bundle: string
  /** モデルが書く文の呼び方 (返事か続き) */
  name: string
  view: Writing
  /** 止めるか閉じた後の, 新しい進み */
  onChange: (view: Writing | null) => void
  /** 残した結果を開く */
  onOpen: (result: string) => void
}) {
  const api = useApi()
  const { embedded } = useStage()
  const stop = useMutation({
    mutationFn: () => api.stopWriting(bundle),
    onSuccess: onChange,
  })
  const close = useMutation({
    mutationFn: () => api.closeWriting(bundle),
    onSuccess: () => onChange(null),
  })
  const { running, stopping, count, total, result, error } = view
  if (!running) {
    const title = error
      ? `${name}を書けなかった`
      : `${name}を${stoppedEarly(view) ? '書くのを途中で止めた' : '書き終えた'}`
    return (
      <Card title={title}>
        <div className="flex flex-col gap-3">
          {error ? <ErrorBox error={error} /> : <p>{wroteText(view, name)}</p>}
          {close.error && <ErrorBox error={close.error} />}
          <div className="flex flex-wrap justify-end gap-2">
            <Button onClick={() => close.mutate()} disabled={close.isPending}>
              閉じる
            </Button>
            {result && <Button onClick={() => onOpen(result)}>{`${name}を読む`}</Button>}
          </div>
        </div>
      </Card>
    )
  }
  return (
    <Card title={`${name}を書いている`}>
      <div className="flex flex-col gap-3">
        <p role="status">{progressText(view, name)}</p>
        <div
          role="progressbar"
          aria-label="書き終えた件"
          aria-valuemin={0}
          aria-valuemax={total ?? undefined}
          aria-valuenow={total === null ? undefined : count}
          className="h-2 w-full overflow-hidden rounded-full bg-surface-2"
        >
          <div className="h-full bg-accent" style={{ width: `${(count / (total || 1)) * 100}%` }} />
        </div>
        <p className="text-sm text-ink-2">
          {stopping
            ? `書いている 1 件が終わったら止まる。それまでに書いた${name}は、結果に残る。`
            : `この画面を離れても、続けて書く。途中で止めると、それまでに書いた${name}だけが結果に残る。${embedded ? 'ML-Studio' : 'ML-Provide'} を止めると、何も残らない。`}
        </p>
        {stop.error && <ErrorBox error={stop.error} />}
        <div className="flex justify-end">
          <Button onClick={() => stop.mutate()} disabled={stopping || stop.isPending}>
            途中で止める
          </Button>
        </div>
      </div>
    </Card>
  )
}
