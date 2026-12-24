import type { Result } from '../../api/types'
import { Card } from '../../components/common'
import { SEGMENTS_UNSUPPORTED, segmentsRuleText } from '../../lib/segments'

/**
 * 時間の区間の結果の, クラスごとの区間の秒の合計と区間に戻した決め方. クラスは推論パッケージの
 * クラスの順 (結果に残したクラス. 無い前の結果は結論の秒の合計の順)
 */
export function SegmentsCard({ result }: { result: Result }) {
  // (音声の結果の秒の合計は数 1 つなので, クラスごとの表としては読まない)
  const total = result.summary?.seconds
  const seconds = total && typeof total === 'object' ? total : {}
  const classes = result.segments?.classes ?? Object.keys(seconds)
  const found = result.summary?.segments ?? 0
  // 区間の無い件の数は結論の数 (ML-Inference の conclude_segments). 数を持たない結果では言わない
  const empty = result.summary?.empty
  const emptyText =
    empty == null
      ? ''
      : `区間が 1 つも無かった件は ${empty.toLocaleString()} 件 (表のラベルの列に「区間なし」と出る)。`
  // 文は 1 つの文字にする (JSX の改行で文の途中に空白が入らないように)
  const counts = `見つけた区間は ${found.toLocaleString()} 個。${emptyText}同じクラスの重なる区間は 1 つにつないで秒を数える。`
  const rule = result.segments
    ? `${segmentsRuleText(result.segments, true)}。確率の境目と除く秒は、推論パッケージを作るときに決めたもの。`
    : null
  return (
    <Card title="クラスごとの区間">
      <div className="flex flex-col gap-3">
        <p className="text-sm text-ink-2">{SEGMENTS_UNSUPPORTED}</p>
        <table className="w-full max-w-md text-sm">
          <caption className="sr-only">クラスごとの区間の秒の合計</caption>
          <thead className="text-ink-3">
            <tr className="border-b border-line">
              <th scope="col" className="py-1 pr-3 text-left font-normal">
                クラス
              </th>
              <th scope="col" className="py-1 text-right font-normal">
                区間の秒の合計
              </th>
            </tr>
          </thead>
          <tbody>
            {classes.map((name) => (
              <tr key={name} className="border-b border-line last:border-0">
                <th scope="row" className="py-1 pr-3 text-left font-normal">
                  {name}
                </th>
                <td className="py-1 text-right tabular-nums">
                  {(seconds[name] ?? 0).toFixed(2)} 秒
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-sm text-ink-2">{counts}</p>
        {rule && <p className="text-xs text-ink-3">{rule}</p>}
      </div>
    </Card>
  )
}
