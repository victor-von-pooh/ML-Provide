import type { WeightLicense } from '../../api/types'
import { Card } from '../../components/common'
import { licenseViews } from '../../lib/ready'

/**
 * 学習済みの重みのライセンス (重みごとの分類, 分からない理由と確認する手順, 表示の義務, クレジット).
 * 1 つの公開のモデルから 2 つの部分を使うときのように, 文が同じものは 1 回だけ出す.
 * 推論パッケージの画面と結果の画面で使う. 注意するものがあれば「ライセンスの警告」として黄色で出す
 */
export function WeightLicenses({ licenses }: { licenses: WeightLicense[] | undefined }) {
  const views = licenseViews(licenses)
  if (views.length === 0) return null
  const warn = views.some((view) => view.warn)
  return (
    <div role="note" aria-label={warn ? 'ライセンスの警告' : '重みのライセンス'}>
      <Card tone={warn ? 'warning' : 'default'} landmark={false}>
        <p className={`text-sm font-semibold ${warn ? 'text-warning-text' : ''}`}>
          {warn ? 'ライセンスの警告' : '重みのライセンス'}
        </p>
        <ul aria-label="学習済みの重みのライセンス" className="mt-1 flex flex-col gap-2">
          {views.map((view, i) => (
            <li key={`${i}:${view.title}`} className="text-sm">
              <p>{view.title}</p>
              {view.lines.map((line) => (
                <p key={line} className="text-xs text-ink-2 [overflow-wrap:anywhere]">
                  {line}
                </p>
              ))}
            </li>
          ))}
        </ul>
      </Card>
    </div>
  )
}
