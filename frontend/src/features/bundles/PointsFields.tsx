import type { FormulaPoint } from '../../api/types'
import { pointRange } from '../../lib/points'

/**
 * 座標から値を求める推論パッケージで, 渡す表のどの列を座標に使うかを選ぶ欄. 列の名前が座標の名前と
 * 同じなら, 何も書かなくてよい
 */
export function PointsFields({
  points,
  chosen,
  onChange,
}: {
  /** 表の列から受け取る座標 (式が値を決めている座標は入らない) */
  points: FormulaPoint[]
  /** 元の列の名前から, 代わりに使う列の名前 */
  chosen: Record<string, string>
  onChange: (chosen: Record<string, string>) => void
}) {
  return (
    <fieldset className="grid gap-3 md:grid-cols-2">
      <legend className="mb-1 text-xs font-medium text-ink-2">座標に使う列</legend>
      {points.flatMap((point) =>
        point.columns.map((column) => (
          <div key={column}>
            <label
              htmlFor={`predict-point-${column}`}
              className="mb-1 block text-xs font-medium text-ink-2"
            >
              {column} (学習した範囲 {pointRange(point)})
            </label>
            <input
              id={`predict-point-${column}`}
              type="text"
              value={chosen[column] ?? ''}
              placeholder={column}
              onChange={(event) => onChange({ ...chosen, [column]: event.target.value })}
              className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
            />
          </div>
        )),
      )}
      <p className="text-xs text-ink-3 md:col-span-2">
        列の名前が座標の名前と違うときだけ、使う列の名前を書く。学習した範囲の外の座標も計算し、結果の
        outside の列に座標の名前を出す。
      </p>
    </fieldset>
  )
}
