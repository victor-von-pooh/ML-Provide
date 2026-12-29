import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { Card } from '../../components/common'
import { formatNumber } from '../../lib/format'
import { Player, SHOWN_PARTS } from './AudioCard'

/**
 * 長い録音を区間に分けて推論した結果の, 渡した録音と, 録音ごとに 1 本につなげた出力. 並べて聞き比べる. 別々の
 * 音を 1 つの .wav のチャンネルに入れた出力は, 1 つずつ聞く (区間に分けていない結果では, 何も出さない)
 */
export function RecordingCard({ result }: { result: Result }) {
  const api = useApi()
  const [chosen, setChosen] = useState(0)
  const runs = result.output_runs ?? []
  // チャンネルの分け方は, どの区間でも同じ (下のカードが初めに読むものと同じ区間を見る)
  const first = useQuery({
    queryKey: ['rows', result.id, 'first-ok'],
    queryFn: () => api.rows(result.id, { offset: 0, limit: 1, status: 'ok' }),
    enabled: runs.length > 0,
  })
  const row = first.data?.rows[0]?.index
  const known = typeof row === 'number'
  const preview = useQuery({
    queryKey: ['artifact', result.id, known ? row : null],
    queryFn: () => api.artifact(result.id, known ? row : 0),
    enabled: known,
    retry: false,
  })
  const run = runs[chosen]
  if (!run) return null
  const made = run.steps - run.empty
  const name = result.formula?.name ?? '出力の音声'
  const parts = preview.data?.apart ? (preview.data.parts ?? []).slice(0, SHOWN_PARTS) : []
  const outputs =
    parts.length > 0
      ? parts.map((part, channel) => ({
          label: `${name} (${part}、録音の全体)`,
          src: api.runUrl(result.id, chosen, channel),
        }))
      : [{ label: `${name} (録音の全体)`, src: api.runUrl(result.id, chosen) }]
  const input = api.runInputUrl(result.id, chosen)
  return (
    <Card
      title="録音ごとの入力と出力"
      actions={
        made > 0 && (
          <a
            href={api.runUrl(result.id, chosen)}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Download className="size-4" aria-hidden />
            録音と同じ長さの .wav
          </a>
        )
      }
    >
      <div className="mb-3 flex min-w-0 flex-wrap items-center gap-2 text-sm">
        <label htmlFor="recording">録音</label>
        <select
          id="recording"
          value={chosen}
          onChange={(event) => setChosen(Number(event.target.value))}
          className="h-8 max-w-full min-w-0 rounded-lg border border-line bg-surface px-2"
        >
          {runs.map((item, index) => (
            <option key={item.name} value={index}>
              {item.name} ({formatNumber(item.seconds)} 秒)
            </option>
          ))}
        </select>
      </div>
      <div className="flex flex-col gap-3 text-sm">
        <div className="grid grid-cols-[repeat(auto-fit,minmax(16rem,1fr))] gap-x-6 gap-y-5">
          <Player key={input} label="渡した録音" src={input} caption={run.name} />
          {made > 0 &&
            outputs.map((output) => (
              <Player key={output.src} label={output.label} src={output.src} />
            ))}
        </div>
        <p className="text-xs text-ink-2">
          {made > 0
            ? `${run.steps} 件の区間に分けて推論した出力を、渡した録音と同じ長さの 1 本につなげています。`
            : 'この録音には、推論できた区間がありません。'}
          {made > 0 &&
            run.empty > 0 &&
            `推論できなかった区間が ${run.empty} 件あります。その所は無音です。`}
        </p>
      </div>
    </Card>
  )
}
