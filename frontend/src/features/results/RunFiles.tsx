import { Download } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'

/**
 * 1 回の計算の全ての時刻を 1 つの .npy に並べて渡した結果の, 計算ごとの予測のファイル. 時刻ごとに
 * 分かれた予測を, 渡したファイルと同じ並びの 1 つの .npy に戻して渡す
 */
export function RunFiles({ result }: { result: Result }) {
  const api = useApi()
  const [chosen, setChosen] = useState(0)
  const runs = result.output_runs ?? []
  const run = runs[chosen]
  if (!run) return null
  const made = run.steps - run.empty
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <label htmlFor="run-file">計算ごとの予測</label>
      <select
        id="run-file"
        value={chosen}
        onChange={(event) => setChosen(Number(event.target.value))}
        className="h-8 max-w-full min-w-0 rounded-lg border border-line bg-surface px-2"
      >
        {runs.map((item, index) => (
          <option key={item.name} value={index}>
            {item.name} ({item.steps} 時刻)
          </option>
        ))}
      </select>
      {made > 0 && (
        <a
          href={api.runUrl(result.id, chosen)}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
        >
          <Download className="size-4" aria-hidden />
          時刻の順に並べた .npy
        </a>
      )}
      {run.empty > 0 && (
        <p className="text-ink-2">
          {made > 0
            ? `推論できなかった時刻が ${run.empty} つあります。その時刻の値は NaN です。`
            : 'この計算には、推論できた時刻がありません。'}
        </p>
      )}
    </div>
  )
}
