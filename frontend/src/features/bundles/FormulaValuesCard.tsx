import { Link } from 'react-router'
import type { FormulaInfo, FormulaValue } from '../../api/types'
import { Card } from '../../components/common'

/**
 * 書いた式で求める値と, 同じ学習から求められるほかの値. 1 回の学習から値の数だけ推論パッケージが
 * できるので, どの値の画面を開いていても, ほかの値へ移れるようにする
 */
export function FormulaValuesCard({
  formula,
  values,
  noise,
}: {
  formula: FormulaInfo
  /** データを受け取らず, 乱数から新しく作るか */
  noise: boolean
  /** 同じ学習の使う値 (設定に書いた順. 開いている値も入る) */
  values: FormulaValue[]
}) {
  const others = values.filter((value) => !value.current)
  return (
    <Card title={`求める値: ${formula.name}`}>
      <p className="text-sm text-ink-2">
        {noise ? '乱数' : formula.points ? '渡した座標' : '渡したデータ'}から、学習したモデルで{' '}
        <code className="font-mono">{formula.formula}</code> を計算します。
      </p>
      {/* 先頭の文は値の名前と式なので, 上の文と重なる */}
      {formula.sentences.slice(1).map((sentence) => (
        <p key={sentence} className="mt-1 text-xs text-ink-2">
          {sentence}
        </p>
      ))}
      {others.length > 0 && (
        <>
          <h3 className="mt-3 text-sm text-ink-3">同じ学習のほかの値</h3>
          <ul aria-label="同じ学習のほかの値" className="mt-1 flex flex-col gap-1 text-sm">
            {others.map((value) => (
              <li key={value.name}>
                {value.bundle_id ? (
                  <Link
                    to={`/bundles/${value.bundle_id}`}
                    className="text-accent-text hover:underline"
                  >
                    {value.name}
                  </Link>
                ) : (
                  <span>{value.name}</span>
                )}{' '}
                <code className="font-mono text-xs text-ink-3">{value.formula}</code>
                {!value.bundle_id && (
                  <p className="text-xs text-ink-2">
                    {value.reason
                      ? `推論パッケージを作れませんでした。${value.reason}`
                      : 'まだ登録していません。推論パッケージの一覧の「推論パッケージを足す」→「実験の一覧から登録」で登録すると使えます。'}
                  </p>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
    </Card>
  )
}
