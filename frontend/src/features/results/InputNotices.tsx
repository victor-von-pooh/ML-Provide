import { Card } from '../../components/common'
import { laterText } from '../../lib/ahead'

/**
 * 推論の入力の注意 (何期先の予測か, 推論に使わなかった列).
 * 前の推論の結果をそのまま渡したときに, 使われた列を読み違えないため
 */
export function InputNotices({
  horizon,
  freq,
  unused,
  columns,
}: {
  horizon: number | null | undefined
  /** ずらす間隔 (答え合わせのある結果だけ. 「3 日後」のように答え合わせの文とそろえる) */
  freq?: string | null
  unused: string[] | null | undefined
  columns: string[]
}) {
  const ahead = typeof horizon === 'number' && horizon > 0
  if (!ahead && !unused?.length) return null
  const timed = columns.includes('target_time')
  return (
    <div role="note" aria-label="推論の入力の注意" className="flex flex-col gap-1">
      {ahead && (
        <Card tone="accent" landmark={false}>
          <p className="text-sm">
            {`各行の予測は、その行の時点から ${laterText(horizon, freq)}の値。`}
            {timed && '何の時点の予測かは target_time の列にある。'}
          </p>
        </Card>
      )}
      {!!unused?.length && (
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">
            {`推論に使わなかった列がある: ${unused.join('、')}。`}
            学習のデータに無かった列か、学習で削除した列。前の推論の結果をつなぐ場合は、その予測の列が使われていないことに気を付ける。
          </p>
        </Card>
      )}
    </div>
  )
}
