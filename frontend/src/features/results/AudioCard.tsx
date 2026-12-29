import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { Card, ErrorBox, Spinner } from '../../components/common'
import { formatNumber } from '../../lib/format'

/**
 * 鳴らせなかったときの文. 読めないファイル (動かした, 消した) とブラウザーが読めない形式 (AIFF など) は,
 * audio の要素のエラーでは見分けられないので, どちらにも当てはまる言い方にする
 */
export const AUDIO_UNPLAYABLE =
  'この音声を鳴らせませんでした。ファイルを動かしたか消したか、ブラウザーが読めない形式の可能性があります。'

/** 1 つの音声の再生の欄 (鳴らせなかったときは文を出す. 場所が変われば部品ごと作り直す) */
function Player({
  label,
  src,
  caption,
  note,
}: {
  label: string
  src: string | null
  caption?: string | null
  note?: string | null
}) {
  const [failed, setFailed] = useState(false)
  return (
    <figure className="m-0 flex flex-col gap-1">
      <figcaption className="text-xs text-ink-2">
        {label}
        {caption ? ` (${caption})` : ''}
      </figcaption>
      {src && (
        <audio
          controls
          preload="metadata"
          src={src}
          aria-label={label}
          onError={() => setFailed(true)}
          className="w-full max-w-md"
        />
      )}
      {failed && (
        <p role="status" className="text-xs text-warning-text">
          {AUDIO_UNPLAYABLE}
        </p>
      )}
      {note && <p className="text-xs text-ink-2">{note}</p>}
    </figure>
  )
}

/**
 * 音声の出力の結果の, 選んだ行の入力の音声と出力の音声. 2 つを並べて聞き比べる.
 * 出力は結果の wav を, 入力は推論したデータの場所の中のファイルを, ブラウザーの audio の要素で鳴らす
 */
export function AudioCard({
  result,
  row,
  onRow,
}: {
  result: Result
  row: number | null
  onRow: (row: number) => void
}) {
  const api = useApi()
  // 行を選んでいなければ, 推論した最初の行
  const first = useQuery({
    queryKey: ['rows', result.id, 'first-ok'],
    queryFn: () => api.rows(result.id, { offset: 0, limit: 1, status: 'ok' }),
    enabled: row === null,
  })
  const firstRow = first.data?.rows[0]?.index
  const shown = row ?? (typeof firstRow === 'number' ? firstRow : null)
  // 形と秒と入力の場所 (wav の頭だけを読む)
  const preview = useQuery({
    queryKey: ['artifact', result.id, shown],
    queryFn: () => api.artifact(result.id, shown ?? 0),
    enabled: shown !== null,
    retry: false,
  })
  const total = result.summary?.rows ?? 0
  const data = preview.data
  // (推論しなかった行は見本が読めないので, 出力の場所と落とす先も出さない)
  const output = shown === null || !data ? null : api.artifactUrl(result.id, shown)
  const input = shown === null || !data?.input ? null : api.inputUrl(result.id, shown)
  return (
    <Card
      title="1 件の入力と出力 (音声)"
      actions={
        output && (
          <a
            href={output}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Download className="size-4" aria-hidden />
            .wav
          </a>
        )
      }
    >
      <div className="mb-3 flex items-center gap-2 text-sm">
        <label htmlFor="artifact-row">行 (#)</label>
        <input
          id="artifact-row"
          type="number"
          min={0}
          max={Math.max(0, total - 1)}
          value={shown ?? ''}
          onChange={(event) => {
            // 空にした途中は 0 に飛ばさない
            if (event.target.value === '') return
            const value = Number(event.target.value)
            if (Number.isInteger(value) && value >= 0) onRow(value)
          }}
          className="h-8 w-24 rounded-lg border border-line bg-surface px-2"
        />
        {total > 1 && (
          <span className="text-xs text-ink-3">
            0 から {(total - 1).toLocaleString()}{' '}
            の番号で件を選ぶ。「詳しく見る」にある表の「見る」でも選べる。
          </span>
        )}
      </div>
      {first.isPending && row === null && <Spinner />}
      {first.error && row === null && <ErrorBox error={first.error} live={false} />}
      {shown === null && first.isSuccess && (
        <p className="text-sm text-ink-2">推論した行がない。</p>
      )}
      {preview.isPending && shown !== null && <Spinner />}
      {preview.error && <ErrorBox error={preview.error} live={false} />}
      {data && output && shown !== null && (
        <div className="flex flex-col gap-3 text-sm">
          <Player
            key={input ?? `none:${shown}`}
            label="入力の音声"
            src={input}
            caption={data.input}
            note={data.input_note}
          />
          <Player key={output} label="出力の音声" src={output} />
          <p className="text-xs text-ink-2">
            出力は {formatNumber(data.seconds)} 秒、{formatNumber(data.rate)} Hz、
            {formatNumber(data.shape[0])} チャンネル。入力は推論のときにそろえる前の元のファイル。
          </p>
        </div>
      )}
    </Card>
  )
}
