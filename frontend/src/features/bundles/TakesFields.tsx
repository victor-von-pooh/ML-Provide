import type { FormulaTake } from '../../api/types'
import { FieldError } from '../../components/common'
import { columnsProblem, columnsText } from '../../lib/takes'

/** 列の欄の説明 */
const COLUMNS_HINT =
  '表の列の名前が上と違うときだけ、使う列の名前を上の順に、カンマか改行で区切って書く。順が違うと、エラーにならずに違う答えになる。'

/** 1 件の中の列の並べ方 (列が 1 つなら空. 軸が 2 つ以上なら, どの軸から進むかも言う) */
function orderText(take: FormulaTake): string {
  if (take.columns.length === 1) return ''
  return take.shape.length > 1
    ? ` (この順。${take.shape.join(' × ')} を、後ろの軸から先に進む)`
    : ' (この順)'
}

/**
 * 測ったデータを表で渡すときの, 1 件の中の列の順と, 名前の違う列を使うための欄. 順を間違えても
 * 値からは分からず, 違う答えになるので, 順は書かなくても見えるようにする
 */
export function TakesFields({
  takes,
  chosen,
  onChange,
}: {
  /** 表の列から受け取れる値 (列が多すぎる値は入らない) */
  takes: FormulaTake[]
  /** 渡す名前から, 代わりに使う列の名前を書いた文 */
  chosen: Record<string, string>
  onChange: (chosen: Record<string, string>) => void
}) {
  return (
    <fieldset className="grid gap-3">
      <legend className="mb-1 text-xs font-medium text-ink-2">表で渡すときの列</legend>
      {takes.map((take) => {
        const id = `predict-take-${take.name}`
        const problem = columnsProblem(take, chosen[take.name] ?? '')
        return (
          <div key={take.name}>
            <p className="text-xs text-ink-2">
              {`${take.name} の ${take.columns.length} 列${orderText(take)}: ${columnsText(take.columns)}`}
            </p>
            <label htmlFor={id} className="mt-1 mb-1 block text-xs font-medium text-ink-2">
              代わりに使う {take.name} の列
            </label>
            <textarea
              id={id}
              rows={2}
              value={chosen[take.name] ?? ''}
              onChange={(event) => onChange({ ...chosen, [take.name]: event.target.value })}
              aria-invalid={problem ? true : undefined}
              aria-describedby={problem ? `${id}-problem` : undefined}
              className="w-full rounded-lg border border-line bg-surface p-2 text-sm"
            />
            {problem && <FieldError id={`${id}-problem`}>{problem}</FieldError>}
          </div>
        )
      })}
      <p className="text-xs text-ink-3">{COLUMNS_HINT}</p>
    </fieldset>
  )
}
