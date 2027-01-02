import { useQueries, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { Download } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { ArrayPanel, type ArraySelection } from '../../components/array-view'
import { type ArrayViewData, sharedRanges } from '../../components/array-view-utils'
import { Card, ErrorBox, Spinner } from '../../components/common'
import { formatNumber } from '../../lib/format'

/**
 * 鳴らせなかったときの文. 読めないファイル (動かした, 消した) とブラウザーが読めない形式 (AIFF など) は,
 * audio の要素のエラーでは見分けられないので, どちらにも当てはまる言い方にする
 */
export const AUDIO_UNPLAYABLE =
  'この音声を鳴らせませんでした。ファイルを動かしたか消したか、ブラウザーが読めない形式の可能性があります。'

/** 1 つずつ聞く欄を並べるチャンネルの数の上限 */
export const SHOWN_PARTS = 8

/** 初めに見せる入力のチャンネルと切り口 */
const FIRST: ArraySelection = { channel: 0, slice: [] }

/**
 * 1 つの音声の再生の欄 (鳴らせなかったときは文を出す. 場所が変われば部品ごと作り直す). inCell は表の
 * セルに入れる形で, 名前は読み上げだけにし (同じ行に件の情報が並ぶため), 押すまで音声を読まない (行の数だけ
 * 並ぶため)
 */
export function Player({
  label,
  src,
  caption,
  inCell = false,
}: {
  label: string
  src: string
  caption?: string | null
  inCell?: boolean
}) {
  const [failed, setFailed] = useState(false)
  return (
    <figure className={clsx('m-0 flex flex-col gap-1', inCell && 'w-64')}>
      {!inCell && (
        <figcaption className="text-sm font-medium break-all">
          {label}
          {caption ? ` (${caption})` : ''}
        </figcaption>
      )}
      <audio
        controls
        preload={inCell ? 'none' : 'metadata'}
        src={src}
        aria-label={label}
        onError={() => setFailed(true)}
        className={inCell ? 'h-9 w-full' : 'w-full max-w-md'}
      />
      {failed && (
        <p role="status" className="text-xs text-warning-text">
          {AUDIO_UNPLAYABLE}
        </p>
      )}
    </figure>
  )
}

/** 並べる 1 つの音 (図の無い音は聞くだけ. 入力が画像などなら, 図だけ) */
interface Sound {
  key: string
  label: string
  src: string | null
  caption?: string | null
  data?: ArrayViewData
  channel: number
  onSelect?: (next: ArraySelection) => void
  /** 1 つずつも聞くチャンネル (左右の音だけ) */
  alone?: { label: string; src: string }[]
}

/**
 * 音声の出力の結果の, 選んだ行の入力と出力. 並べて聞き比べ, 波形でも見比べる. 出力は結果の wav を,
 * 入力は推論したデータの場所の中のファイルを, ブラウザーの audio の要素で鳴らす. チャンネルが 2 つ以上
 * ある出力は 1 つずつも聞ける (1 つの音を 2 つに分けた出力は一緒に鳴らすと分かれたかを聞けない).
 * 左右の音は 1 つの枠にまとめ, 別々の音は枠を分ける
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
  const [selected, setSelected] = useState<ArraySelection>(FIRST)
  // 左右の音の, 波形を見るチャンネル
  const [side, setSide] = useState(0)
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
  const parts = data?.parts ?? []
  const apart = data?.apart ?? false
  const listed = parts.slice(0, SHOWN_PARTS)
  // 入力の図 (画像から音を作る式では, その画像) と, 出力のチャンネルごとの波形
  const given = useQuery({
    queryKey: ['arrays', result.id, shown, 'input', selected.channel, selected.slice.join(',')],
    queryFn: () => api.resultArrays(result.id, shown ?? 0, { side: 'input', ...selected }),
    enabled: !!data,
    retry: false,
    // 同じ行のチャンネルを選び直す間だけ, 前の図を出したままにする
    placeholderData: (previous) => (previous?.row === shown ? previous : undefined),
  })
  const waves = useQueries({
    queries: (data ? (listed.length > 0 ? listed : ['']) : []).map((_, channel) => ({
      queryKey: ['arrays', result.id, shown, 'output', channel, ''],
      queryFn: () =>
        api.resultArrays(result.id, shown ?? 0, { side: 'output', channel, slice: [] }),
      retry: false,
    })),
  })
  // (推論しなかった行は見本が読めないので, 出力の場所と落とす先も出さない)
  const output = shown === null || !data ? null : api.artifactUrl(result.id, shown)
  const input = shown === null || !data?.input ? null : api.inputUrl(result.id, shown)
  const name = result.formula?.name ?? '出力の音声'
  const views = waves.map((wave) => wave.data?.panels.prediction)
  const sounds: Sound[] = []
  // 件の名前のファイルを計算に使わない式では, 使った側の名前と場所を出す
  const from = given.data?.given
  if (input || given.data?.panels.input) {
    sounds.push({
      key: input ?? `given:${shown}`,
      label: from ? `入力「${from.name}」` : result.kind === 'audio' ? '入力の音声' : '入力',
      src: input,
      caption: input ? data?.input : from ? from.place : given.data?.name,
      data: given.data?.panels.input,
      channel: selected.channel,
      onSelect: setSelected,
    })
  }
  if (output && shown !== null) {
    const alone = listed.map((part, channel) => ({
      label: `${name} (${part})`,
      src: api.artifactUrl(result.id, shown, channel),
    }))
    if (apart) {
      alone.forEach((one, channel) =>
        sounds.push({ key: one.src, ...one, data: views[channel], channel }),
      )
    } else {
      sounds.push({
        key: output,
        label: name,
        src: output,
        data: views[side] ?? views[0],
        channel: views[side] ? side : 0,
        onSelect: (next) => setSide(next.channel),
        alone,
      })
    }
  }
  // 波形は入力と出力の音の大きさを見比べられるように, 同じ範囲で描く (見ていないチャンネルも含める)
  const drawn = [given.data?.panels.input, ...views].flatMap((view) =>
    view ? [{ data: view, group: view.view === 'line' ? 'sound' : undefined }] : [],
  )
  const shared = sharedRanges(drawn)
  const ranges = new Map(drawn.map((view, at) => [view.data, shared[at]]))
  // 入力を読めない理由は直し方も入る図の側の文を先に使う
  const silent = !input && result.kind === 'audio' && !given.isPending && !given.data?.note
  const told = [silent ? data?.input_note : null, given.data?.note, waves[0]?.data?.note].filter(
    (text): text is string => !!text,
  )
  // 前の文に含まれる文はもう一度は出さない
  const notes = told.filter((text, at) => !told.slice(0, at).some((seen) => seen.includes(text)))
  const wrong = waves.find((wave) => wave.error)?.error ?? given.error
  return (
    <Card
      title={result.output_runs ? '区間ごとの入力と出力 (音声)' : '1 件の入力と出力 (音声)'}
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
      {data && output && (
        <div className="flex flex-col gap-3 text-sm">
          <div className="grid grid-cols-[repeat(auto-fit,minmax(16rem,1fr))] gap-x-6 gap-y-5">
            {sounds.map((sound) => (
              <div key={sound.key} className="flex min-w-0 flex-col gap-2">
                {sound.src && (
                  <Player label={sound.label} src={sound.src} caption={sound.caption} />
                )}
                {sound.data && (
                  <ArrayPanel
                    title={sound.src ? `${sound.label}の波形` : sound.label}
                    data={sound.data}
                    channel={sound.channel}
                    onSelect={sound.onSelect}
                    range={ranges.get(sound.data)}
                    note={sound.src ? undefined : (sound.caption ?? undefined)}
                  />
                )}
                {sound.alone?.map((one) => (
                  <Player key={one.src} label={one.label} src={one.src} />
                ))}
              </div>
            ))}
          </div>
          {wrong && <ErrorBox error={wrong} live={false} />}
          <div className="space-y-1 text-xs text-ink-2">
            {notes.map((text) => (
              <p key={text}>{text}</p>
            ))}
            {data.gain && (
              <p>
                この音は大きい値で割れるので、{formatNumber(data.gain)}{' '}
                倍に小さくして書き出しています。
              </p>
            )}
            {parts.length > listed.length && (
              <p>
                ここには初めの {listed.length} つを並べています。残りの{' '}
                {parts.length - listed.length} つは .wav のファイルに入っています。
              </p>
            )}
            <p>
              出力は {formatNumber(data.seconds)} 秒、{formatNumber(data.rate)} Hz、
              {formatNumber(data.shape[0])} チャンネル。
              {apart && '別々の音を、1 つの .wav のチャンネルに分けて入れています。'}
              {input && '入力は推論のときにそろえる前の元のファイル。'}
            </p>
          </div>
        </div>
      )}
    </Card>
  )
}
