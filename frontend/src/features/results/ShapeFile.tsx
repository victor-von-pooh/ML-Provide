import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { ErrorBox, Spinner } from '../../components/common'
import { SolidView } from './SolidView'

/**
 * 見ている件の答えから取り出した立体か平面の形を, 設計や加工のソフトで開けるファイルで受け取る欄.
 * 大きさと, 使う前に知っておくこと (いくつに分かれているかなど) を, 受け取る前に読めるように添える.
 * 立体は, 受け取る前に回して見られる
 */
export function ShapeFile({ result, row }: { result: Result; row: number }) {
  const api = useApi()
  const form = result.formula?.shape?.form
  const told = useQuery({
    queryKey: ['shape', result.id, row],
    queryFn: () => api.shape(result.id, row),
    enabled: !!form,
    retry: false,
  })
  if (!form) return null
  const word = form === 'surface' ? '立体' : '平面の形'
  const solid = told.data?.solid
  return (
    <section aria-label={`この件の${word}`} className="flex flex-col items-start gap-1.5 text-sm">
      {told.isPending && <Spinner label={`${word}を取り出しています`} />}
      {solid && (
        <div className="w-full">
          <SolidView solid={solid} label="立体の図" />
          {solid.coarse && (
            <p className="mt-1 text-xs text-ink-3">
              細かい立体なので、図では三角形を減らしています。.stl は減らしていません。
            </p>
          )}
        </div>
      )}
      {told.data?.made && (
        <a
          href={api.shapeUrl(result.id, row)}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
        >
          <Download className="size-4" aria-hidden />
          {word}の {told.data.suffix}
          {form === 'outline' && ' (図面)'}
        </a>
      )}
      {told.data?.sentences.map((text) => (
        <p key={text} className="text-ink-2">
          {text}
        </p>
      ))}
      {told.error && <ErrorBox error={told.error} live={false} />}
    </section>
  )
}
