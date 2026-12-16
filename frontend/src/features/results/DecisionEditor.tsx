import type { DecisionForm } from '../../lib/decision'
import {
  DECISION_TYPES,
  NUMBER_ONLY,
  activeBaseline,
  baselineText,
  visibleFields,
} from '../../lib/decision'
import { decisionFieldName } from '../../lib/labels'

const field = 'h-8 rounded-lg border border-line bg-surface px-2 text-sm'

/** 意思決定の型と損得の欄 (回帰は量, 2 クラスの分類は選ぶか振り分け) */
export function DecisionEditor({
  form,
  onChange,
  task,
  classes,
  idBase,
}: {
  form: DecisionForm
  onChange: (form: DecisionForm) => void
  task: string
  classes: string[]
  idBase: string
}) {
  const classify = task === 'classification'
  const types = (Object.keys(DECISION_TYPES) as (keyof typeof DECISION_TYPES)[]).filter((type) =>
    type === 'quantity' ? !classify : classify && classes.length === 2,
  )
  if (types.length === 0) {
    return (
      <p className="text-xs text-ink-3">
        この推論パッケージに使える意思決定の型はない (量は回帰と予測、選ぶと振り分けは 2
        クラスの分類)。
      </p>
    )
  }
  const spec = form.type ? DECISION_TYPES[form.type] : null
  return (
    <div className="flex flex-col gap-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={`${idBase}-type`} className="text-xs font-medium text-ink-2">
          型
        </label>
        <select
          id={`${idBase}-type`}
          value={form.type}
          aria-describedby={form.type ? undefined : `${idBase}-type-hint`}
          onChange={(event) =>
            onChange({ ...form, type: event.target.value as DecisionForm['type'] })
          }
          className={field}
        >
          <option value="">-</option>
          {types.map((type) => (
            <option key={type} value={type}>
              {DECISION_TYPES[type].label}
            </option>
          ))}
        </select>
        {!form.type && (
          <span id={`${idBase}-type-hint`} className="text-xs text-ink-3">
            意思決定せず、予測と結論だけを出す。
          </span>
        )}
      </div>
      {spec && (
        <div className="grid gap-3 md:grid-cols-2">
          {form.type !== 'quantity' && (
            <div>
              <label
                htmlFor={`${idBase}-positive`}
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                {decisionFieldName(form.type, 'positive')} (行動の対象)
              </label>
              <select
                id={`${idBase}-positive`}
                value={form.positive}
                aria-describedby={form.positive ? undefined : `${idBase}-positive-hint`}
                onChange={(event) => onChange({ ...form, positive: event.target.value })}
                className={field}
              >
                <option value="">-</option>
                {classes.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
              {!form.positive && (
                <p id={`${idBase}-positive-hint`} className="mt-1 text-xs text-ink-3">
                  行動の対象にするクラスを選ぶ。
                </p>
              )}
            </div>
          )}
          {visibleFields(form).map((item) => (
            <div key={item.key}>
              <label
                htmlFor={`${idBase}-${item.key}`}
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                {item.label}
                {item.optional && ' (任意)'}
              </label>
              {item.choices ? (
                <select
                  id={`${idBase}-${item.key}`}
                  value={form.values[item.key] ?? ''}
                  aria-describedby={
                    item.optional || form.values[item.key]
                      ? undefined
                      : `${idBase}-${item.key}-hint`
                  }
                  onChange={(event) =>
                    onChange({
                      ...form,
                      values: { ...form.values, [item.key]: event.target.value },
                    })
                  }
                  className={`${field} w-56`}
                >
                  <option value="">
                    {item.optional ? `既定 (${item.choices[0]?.label ?? ''})` : '-'}
                  </option>
                  {/* 既定値などの選択肢に無い値も出す (選び直せるように) */}
                  {form.values[item.key] &&
                    !item.choices.some((choice) => choice.value === form.values[item.key]) && (
                      <option value={form.values[item.key]}>
                        {form.values[item.key]} (知らない値)
                      </option>
                    )}
                  {item.choices.map((choice) => (
                    <option key={choice.value} value={choice.value}>
                      {choice.label}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id={`${idBase}-${item.key}`}
                  inputMode={NUMBER_ONLY.has(item.key) ? 'decimal' : undefined}
                  value={form.values[item.key] ?? ''}
                  onChange={(event) =>
                    onChange({
                      ...form,
                      values: { ...form.values, [item.key]: event.target.value },
                    })
                  }
                  aria-describedby={
                    item.key === 'current' && form.type === 'quantity' && form.baseline
                      ? `${idBase}-baseline`
                      : undefined
                  }
                  className={`${field} w-56`}
                />
              )}
              {item.choices && !item.optional && !form.values[item.key] && (
                <p id={`${idBase}-${item.key}-hint`} className="mt-1 max-w-56 text-xs text-ink-3">
                  選択肢から 1 つ選ぶ (必須)。
                </p>
              )}
              {item.key === 'current' && form.type === 'quantity' && form.baseline && (
                <p id={`${idBase}-baseline`} className="mt-1 max-w-56 text-xs text-ink-3">
                  {activeBaseline(form)
                    ? `空なので、問題の今のやり方 (${baselineText(form.baseline)}) で比べる。`
                    : `列を書いたので、問題の今のやり方 (${baselineText(form.baseline)}) は使わない。`}
                  {activeBaseline(form) && (
                    <button
                      type="button"
                      className="underline"
                      aria-label="問題の今のやり方を使わない"
                      onClick={() => onChange({ ...form, baseline: null })}
                    >
                      使わない
                    </button>
                  )}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
