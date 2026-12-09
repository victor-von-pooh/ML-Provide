import { Card } from '../../components/common'
import { laterText } from '../../lib/ahead'

/** 推論の結果の表にだけある列 (前の推論の結果をそのまま渡したかを見分けるため) */
const RESULT_COLUMNS = new Set(['status', 'reason', 'decision', 'action', 'confidence'])

/** 前の推論の結果の列か (予測, クラスごとの確率, 状態や理由など) */
function fromResult(column: string): boolean {
  return (
    column === 'prediction' ||
    column.startsWith('prediction:') ||
    column.startsWith('p:') ||
    RESULT_COLUMNS.has(column)
  )
}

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
      {!!unused?.length &&
        // 学習のデータに無い列は推論に関わらないので, 目立たない文で出す. 前の推論の結果の列が
        // あれば, 予測を使ったと読み違えると結果を誤って信じるので, 注意の枠で直し方を書く
        (unused.some(fromResult) ? (
          <Card tone="warning" landmark={false}>
            <p className="text-sm text-warning-text">
              {`推論に使わなかった列: ${unused.join('、')}。`}
              前の推論の結果の列は、推論に使っていません。予測の値ではなく、同じ表の元の列の値で推論しました。前の段の予測を入力に使うには、段をつないで推論してください。
            </p>
          </Card>
        ) : (
          <p className="text-sm text-ink-2">
            {`推論に使わなかった列: ${unused.join('、')}。`}
            学習のデータに無い列なので、推論には使いませんでした。結果には影響しないので、そのままで問題ありません。
          </p>
        ))}
    </div>
  )
}
