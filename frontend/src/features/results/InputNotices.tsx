import { Card } from '../../components/common'
import { laterText } from '../../lib/ahead'

/**
 * 前の推論の結果の列か (予測と, クラスごとの確率の列). status や reason のような名前は業務の
 * CSV にもよくあるので, 見分けに使わない
 */
function fromResult(column: string): boolean {
  return column === 'prediction' || column.startsWith('prediction:') || column.startsWith('p:')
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
  const results = (unused ?? []).filter(fromResult)
  const others = (unused ?? []).filter((column) => !fromResult(column))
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
      {results.length > 0 && (
        // 予測を使ったと読み違えると結果を誤って信じるので, 注意の枠で直し方を書く
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">
            {`ファイルにある ${results.join('、')} は前の推論の結果の列なので、推論には使っていません。`}
            予測ではなく、ファイルの元の列の値で推論しました。前の段の予測を使いたいときは、段をつないで推論してください。
          </p>
        </Card>
      )}
      {others.length > 0 && (
        // モデルが使わない列は結果に関わらないので, 目立たない文で出す (保存済みの結果には
        // 学習で削除した列も入っているので, 学習のデータに無いとは言い切らない)
        <p className="text-sm text-ink-2">
          {`推論に使わなかった列: ${others.join('、')}。`}
          モデルが使わない列なので、推論には使いませんでした。結果には影響しないので、そのままで問題ありません。
        </p>
      )}
    </div>
  )
}
