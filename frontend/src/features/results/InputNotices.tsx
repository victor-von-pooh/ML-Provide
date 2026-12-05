import { Card } from '../../components/common'

/**
 * 推論の入力の注意 (何期先の予測か, 推論に使わなかった列).
 * 前の推論の結果をそのまま渡したときに, 使われた列を読み違えないため
 */
export function InputNotices({
  horizon,
  unused,
  columns,
}: {
  horizon: number | null | undefined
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
            {`各行の予測は、その行の時点から ${horizon} 期先の値です。`}
            {timed && '何の時点の予測かは target_time の列にあります。'}
          </p>
        </Card>
      )}
      {!!unused?.length && (
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">
            {`推論に使わなかった列があります: ${unused.join('、')}。`}
            学習のデータに無かった列か、学習で削除した列です。前の推論の結果をつなぐ場合は、その予測の列が使われていないことに気を付けてください。
          </p>
        </Card>
      )}
    </div>
  )
}
