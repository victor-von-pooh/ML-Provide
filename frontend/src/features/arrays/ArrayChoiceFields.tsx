import type { ArrayChoices, NamedArray } from '../../api/types'
import { namedShape, type PickedArrays, truthArrays } from '../../lib/arrayChoice'
import { optionName } from '../../lib/labels'

/** 配列を 1 つ選ぶ欄 */
function Choice({
  id,
  side,
  items,
  value,
  empty,
  onChange,
}: {
  id: string
  side: 'input' | 'target'
  items: NamedArray[]
  value: string
  /** 選んでいないときの文 */
  empty: string
  onChange: (value: string) => void
}) {
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-ink-2">
        {optionName(side)}
      </label>
      <select
        id={id}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="h-9 w-full rounded-lg border border-line bg-surface px-2 text-sm"
      >
        <option value="">{empty}</option>
        {items.map((item) => (
          <option key={item.name} value={item.name}>
            {namedShape(item)}
          </option>
        ))}
      </select>
    </div>
  )
}

/**
 * 推論するデータの中の, どの配列が入力と正解かを選ぶ欄. 学習のときと同じ形の配列だけを選べて, 形が違う配列は
 * 選べない理由と一緒に名前を並べる (入れたはずの配列が欄に無いと, データの方を疑うため)
 */
export function ArrayChoiceFields({
  id,
  choices,
  picked,
  noTarget,
  onChange,
}: {
  /** 欄の id の始まり */
  id: string
  choices: ArrayChoices
  picked: PickedArrays
  /** 正解を選んでいないときの文 */
  noTarget: string
  onChange: (picked: PickedArrays) => void
}) {
  const targets = truthArrays(choices, picked.input)
  return (
    <div className="flex flex-col gap-2">
      <div className="grid gap-3 md:grid-cols-2">
        {choices.inputs.length > 0 && (
          <Choice
            id={`${id}-input`}
            side="input"
            items={choices.inputs}
            value={picked.input}
            empty="選んでください"
            onChange={(input) =>
              // 同じ配列を入力と正解の両方にはしない
              onChange({ input, target: picked.target === input ? '' : picked.target })
            }
          />
        )}
        {targets.length > 0 && (
          <Choice
            id={`${id}-target`}
            side="target"
            items={targets}
            value={picked.target}
            empty={noTarget}
            onChange={(target) => onChange({ ...picked, target })}
          />
        )}
      </div>
      {choices.others.length > 0 && (
        <p className="text-xs text-ink-2">
          {`1 件の形が学習のときと違うので選べない配列: ${choices.others.map(namedShape).join('、')}`}
        </p>
      )}
    </div>
  )
}
