import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { PickedArrays } from '../../lib/arrayChoice'
import { pickedOptions } from '../../lib/arrayChoice'
import { ArrayChoiceFields } from '../arrays/ArrayChoiceFields'

/**
 * 数値の配列の推論が止まった後に, 入力と正解の配列を選ぶ欄. 配列の名前が学習のときと違って止まったデータを,
 * 名前を変えて保存し直さずに推論するため. 選ぶ配列が無ければ何も出さない
 */
export function ArrayPicks({
  bundleId,
  source,
  onOptions,
}: {
  bundleId: string
  source: string
  /** 選んだ配列を推論に渡す, 読み込みの設定 */
  onOptions: (options: Record<string, string>) => void
}) {
  const api = useApi()
  const [picked, setPicked] = useState<PickedArrays | null>(null)
  // 読めない場所では欄を出さない (読めない理由は, 推論のエラーに出ている)
  const { data } = useQuery({
    queryKey: ['bundles', bundleId, 'arrays', source],
    queryFn: () => api.arrays(bundleId, { source }),
    retry: false,
    // 件の多いフォルダは調べるのに数秒かかるので, ウィンドウに戻るたびに調べ直さない
    staleTime: 60_000,
  })
  // 入力が 1 つに決まっているデータでは, 名前のほかの理由で止まっている
  if (!data || (data.input !== null && data.inputs.length < 2)) return null
  if (data.inputs.length === 0 && data.others.length === 0) return null
  return (
    <fieldset className="rounded-lg border border-line p-3">
      <legend className="px-1 text-xs font-medium text-ink-2">データの中の、使う配列</legend>
      <ArrayChoiceFields
        id="predict-array"
        choices={data}
        picked={picked ?? { input: data.input ?? '', target: '' }}
        noTarget="選ばない (正解と比べない)"
        onChange={(next) => {
          setPicked(next)
          onOptions(pickedOptions(data, next))
        }}
      />
    </fieldset>
  )
}
