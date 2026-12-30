import { useQuery } from '@tanstack/react-query'

import { useApi } from '../../api/client'
import type { ArrayChoices, Result } from '../../api/types'
import { truthArrays } from '../../lib/arrayChoice'
import { ARRAY_FORM, isUnscaled } from '../../lib/arrays'

/**
 * 正解と比べていない数値の配列の結果で, 渡したデータの中の, 正解に選べる配列 (無ければ null). 正解の無い
 * データは普通に使うので, 選べる配列が無ければ画面は何も言わない
 *
 * @param result - 結果 (読み込む前は undefined)
 * @returns 入力と正解に選べる配列
 */
export function useTruthChoices(result: Result | undefined): ArrayChoices | null {
  const api = useApi()
  const bundleId = result?.bundle_id ?? ''
  const source = result?.source ?? ''
  const options = result?.options ?? undefined
  // 元の単位の値でない予測は, 正解を選んでも誤差を出せない. 書いた式で求めた値は, 正解の選び方が別になる
  const needed =
    result?.output_form === ARRAY_FORM &&
    result.summary?.predicted !== 0 &&
    !!result.truth_metric &&
    typeof result.truth_metric.value !== 'number' &&
    !isUnscaled(result.value_unit) &&
    !result.formula &&
    !result.split &&
    bundleId !== '' &&
    source !== ''
  const { data } = useQuery({
    queryKey: ['bundles', bundleId, 'arrays', source, options],
    queryFn: () => api.arrays(bundleId, { source, options }),
    enabled: needed,
    retry: false,
    // 件の多いフォルダは調べるのに数秒かかるので, ウィンドウに戻るたびに調べ直さない
    staleTime: 60_000,
  })
  if (!needed || !data) return null
  // 前に選んで比べられなかった配列は, もう一度選んでも同じ結果になる
  const targets = data.targets.filter((item) => item.name !== options?.target)
  const choices = { ...data, targets }
  return truthArrays(choices, data.input ?? '').length > 0 ? choices : null
}
