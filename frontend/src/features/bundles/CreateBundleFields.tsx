import { Plus, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import type { LearnedScale, ProcedureEntry } from '../../api/types'
import { ARRAY_FORM } from '../../lib/arrays'
import {
  ARRAY_FORMS,
  newInputRow,
  NOISE_SOURCES,
  PREPEND_SOURCES,
  SOURCE_LABELS,
  TRAINED_ONLY_FORMS,
  type ArrayUnit,
  type ArrayUnitPlan,
  type InputRow,
  type OutputForm,
  type ProcedureForm,
} from '../../lib/bundleForm'
import { formatMetric } from '../../lib/format'
import { FORM_KEYS, formName, ROLE_KEYS, roleName } from '../../lib/labels'

const field = 'h-8 rounded-lg border border-line bg-surface px-2 text-sm'

/** 繰り返しの手順の欄 (名前, 回数, 種, 手順ごとの設定) */
export function ProcedureFields({
  form,
  onChange,
  procedures,
  noData,
  maxSteps,
}: {
  form: ProcedureForm
  onChange: (form: ProcedureForm) => void
  procedures: ProcedureEntry[]
  noData: boolean
  maxSteps: number
}) {
  // 雑音だけの推論パッケージは雑音から始まる手順だけ
  const choices = noData ? procedures.filter((entry) => entry.start === 'noise') : procedures
  const entry = procedures.find((item) => item.name === form.name)
  return (
    <div className="grid gap-3 md:grid-cols-3">
      <div className="md:col-span-3">
        <label htmlFor="bundle-procedure" className="mb-1 block text-xs text-ink-2">
          手順 (登録簿の名前{noData ? '。ノイズから始まる手順' : ''})
        </label>
        <select
          id="bundle-procedure"
          value={form.name}
          aria-describedby={form.name ? undefined : 'bundle-procedure-hint'}
          onChange={(event) => onChange({ ...form, name: event.target.value, options: {} })}
          className={`${field} w-full`}
        >
          <option value="">-</option>
          {choices.map((item) => (
            <option key={item.name} value={item.name}>
              {item.name} ({item.description}
              {item.builtin ? '' : '。自作'})
            </option>
          ))}
        </select>
        {!form.name && (
          <p id="bundle-procedure-hint" className="mt-1 text-xs text-ink-3">
            {noData
              ? 'ノイズから始まる手順を選んでください'
              : '手順を使わず、モデルを 1 回呼びます'}
          </p>
        )}
        {entry && (
          <p className="mt-1 text-xs text-ink-3">
            始まり: {entry.start === 'noise' ? 'ノイズ' : '渡した番号の並び'}
            {entry.time
              ? '。モデルに時刻も渡します (入力の出どころに「手順の時刻」が必要です)'
              : ''}
          </p>
        )}
      </div>
      {entry && (
        <>
          <div>
            <label htmlFor="bundle-steps" className="mb-1 block text-xs text-ink-2">
              回数 (必要です。{maxSteps.toLocaleString()} 回まで。文の生成は足す番号の数の上限)
            </label>
            <input
              id="bundle-steps"
              type="number"
              min={1}
              max={maxSteps}
              value={form.steps}
              onChange={(event) => onChange({ ...form, steps: event.target.value })}
              className={`${field} w-full`}
            />
          </div>
          <div>
            <label htmlFor="bundle-procedure-seed" className="mb-1 block text-xs text-ink-2">
              乱数の種 (空なら 0。推論で変えられる)
            </label>
            <input
              id="bundle-procedure-seed"
              type="number"
              value={form.seed}
              onChange={(event) => onChange({ ...form, seed: event.target.value })}
              className={`${field} w-full`}
            />
          </div>
          {(entry.options ?? []).map((name) => (
            <div key={name}>
              <label
                htmlFor={`bundle-option-${name}`}
                className="mb-1 block font-mono text-xs text-ink-2"
              >
                {name}
              </label>
              <input
                id={`bundle-option-${name}`}
                value={form.options[name] ?? ''}
                placeholder={
                  entry.defaults && name in entry.defaults
                    ? `空なら既定 ${String(entry.defaults[name])}`
                    : '空なら既定値'
                }
                onChange={(event) =>
                  onChange({ ...form, options: { ...form.options, [name]: event.target.value } })
                }
                className={`${field} w-full font-mono`}
              />
            </div>
          ))}
          {entry.options === null && (
            <div className="md:col-span-3">
              <label htmlFor="bundle-option-extra" className="mb-1 block text-xs text-ink-2">
                手順の設定 (1 行に 名前=値)
              </label>
              <textarea
                id="bundle-option-extra"
                value={form.extra}
                rows={3}
                onChange={(event) => onChange({ ...form, extra: event.target.value })}
                className="w-full rounded-lg border border-line bg-surface p-2 font-mono text-sm"
              />
            </div>
          )}
        </>
      )}
    </div>
  )
}

/** 役割, 出力の形, 出力の形ごとの欄 */
export function OutputFields({
  role,
  onRole,
  form,
  onForm,
  fields,
  onFields,
  noData,
  arrayTarget,
}: {
  role: string
  onRole: (role: string) => void
  form: string
  onForm: (form: string) => void
  fields: OutputForm
  onFields: (fields: OutputForm) => void
  noData: boolean
  /** 正解が数値の配列のデータセットか (タスクからは決まらない) */
  arrayTarget: boolean
}) {
  // 雑音だけの推論パッケージは配列の出力の形だけ (省くとタスクから決められない). 表は学習から作るパッケージだけ
  // 選択肢の値は名前と別に持つ (名前の表を読めなくても, キーのまま選べるように)
  const forms = FORM_KEYS.filter(
    (value) =>
      !TRAINED_ONLY_FORMS.includes(value) &&
      (!noData || ARRAY_FORMS.includes(value)) &&
      // 既定の選択肢と同じ名前を 2 つ並べない (選んだ後に既定になったときは, 選んだ値として残す)
      !(arrayTarget && value === ARRAY_FORM && form !== ARRAY_FORM),
  )
  return (
    <div className="grid gap-3 md:grid-cols-2">
      <div>
        <label htmlFor="bundle-role" className="mb-1 block text-xs text-ink-2">
          役割
        </label>
        <select
          id="bundle-role"
          value={role}
          onChange={(event) => onRole(event.target.value)}
          className={`${field} w-full`}
        >
          <option value="">{`${roleName(noData ? 'generate' : 'predict')} (既定)`}</option>
          {ROLE_KEYS.filter((value) => value !== (noData ? 'generate' : 'predict')).map((value) => (
            <option key={value} value={value}>
              {roleName(value)}
            </option>
          ))}
        </select>
      </div>
      <div>
        <label htmlFor="bundle-form" className="mb-1 block text-xs text-ink-2">
          {noData ? '出力の形 (必要です)' : '出力の形 (正解の無いデータセットでは選ぶ)'}
        </label>
        <select
          id="bundle-form"
          value={form}
          onChange={(event) => onForm(event.target.value)}
          className={`${field} w-full`}
        >
          <option value="">
            {noData ? '-' : arrayTarget ? `${formName(ARRAY_FORM)} (既定)` : 'タスクから決める'}
          </option>
          {forms.map((value) => (
            <option key={value} value={value}>
              {formName(value)}
            </option>
          ))}
        </select>
      </div>
      {form === 'distribution' && (
        <div className="md:col-span-2">
          <label htmlFor="bundle-quantiles" className="mb-1 block text-xs text-ink-2">
            分布の水準 (分位点。小さい順にカンマ区切り)
          </label>
          <input
            id="bundle-quantiles"
            value={fields.quantiles}
            placeholder="0.1, 0.5, 0.9"
            onChange={(event) => onFields({ ...fields, quantiles: event.target.value })}
            className={`${field} w-full font-mono`}
          />
        </div>
      )}
      {form === 'mask' && (
        <div className="md:col-span-2">
          <label htmlFor="bundle-classes" className="mb-1 block text-xs text-ink-2">
            領域のクラスの名前 (番号の順にカンマ区切り。空なら番号)
          </label>
          <input
            id="bundle-classes"
            value={fields.classes}
            placeholder="background, cell"
            onChange={(event) => onFields({ ...fields, classes: event.target.value })}
            className={`${field} w-full`}
          />
        </div>
      )}
      {ARRAY_FORMS.includes(form) && (
        <div className="md:col-span-2">
          <label htmlFor="bundle-shape" className="mb-1 block text-xs text-ink-2">
            1 件の形 (ノイズから始まる手順では必要です。カンマ区切り)
          </label>
          <input
            id="bundle-shape"
            value={fields.shape}
            placeholder="1, 32, 32"
            onChange={(event) => onFields({ ...fields, shape: event.target.value })}
            className={`${field} w-full font-mono`}
          />
        </div>
      )}
    </div>
  )
}

/** 記録の値を並べて書くチャンネルの数の上限 (多いと読めないので, 数だけを書く) */
const SHOWN_CHANNELS = 4

/** 学習の記録から分かった標準化の説明 */
const UNIT_STATES: Record<LearnedScale['state'], string> = {
  scaled: '学習の記録によると、正解を標準化して学習したモデルです。',
  plain:
    '学習の記録によると、正解を標準化せずに学習したモデルです。予測は元の単位の値で出るので、戻しません。',
  unstated:
    '学習のコードが作った推論パッケージには、元の単位に戻す値がありません。標準化せずに学習したモデルとみて「戻さない」にしています。標準化して学習したモデルなら、戻す方を選んでください。',
  unknown:
    '標準化して学習したモデルかは、学習の記録からは分かりません。学習のコードか、学習した人に確認して選んでください。違う方を選ぶと、予測が元の単位と違う値になります。',
}

/** 戻さないと決めたときに出る値の注意 (標準化せずに学習したモデルとみて選んであるときは出さない) */
const RAW_NOTES: Partial<Record<LearnedScale['state'], string>> = {
  scaled: '標準化されたままの値が出ます。元の単位の正解とは比べられず、RMSE も使えません。',
  unknown:
    '標準化して学習したモデルでは、標準化されたままの値が出ます。元の単位の正解とは比べられず、RMSE も使えません。',
}

/** 学習の記録にある, 引いた値と割った値の説明 */
function recordNote(learned: LearnedScale | null, channels: string[]): string {
  const head = '学習のコードが正解から引いた値と、割った値を使います'
  const { center, scale } = learned ?? {}
  if (!center || !scale) return `${head}。`
  const pairs = center.map(
    (value, at) =>
      `${channels.length > 1 ? `${channels[at]} は ` : ''}${formatMetric(value)} と ${formatMetric(scale[at])}`,
  )
  if (pairs.length > SHOWN_CHANNELS) return `${head} (${pairs.length} チャンネルの値)。`
  return `${head} (${pairs.join('、')})。`
}

/**
 * 数値の配列の予測の値の単位 (正解が数値の配列のデータセットだけ).
 * 標準化して学習したモデルの値を戻さないことと, 標準化せずに学習したモデルの値を戻すことは, どちらも
 * 間違った値になり, 結果を見ても気付きにくい. 選んだ重みの学習の記録から初めの選び方を決め, 畳まずに出す
 */
export function ArrayUnitFields({
  plan,
  reading,
  learned,
  onUnit,
  centers,
  onCenters,
  scales,
  onScales,
  channels,
}: {
  /** 学習の記録から決めた選び方 (重みを選ぶ前と, 記録を読んでいる間は null) */
  plan: ArrayUnitPlan | null
  /** 学習の記録を読んでいる間か */
  reading: boolean
  learned: LearnedScale | null
  onUnit: (unit: ArrayUnit) => void
  centers: string
  onCenters: (centers: string) => void
  scales: string
  onScales: (scales: string) => void
  channels: string[]
}) {
  const many = channels.length > 1
  const order = many ? ` (${channels.join(', ')} の順にカンマ区切り)` : ''
  const texts: Record<ArrayUnit, { label: string; note: string }> = {
    record: {
      label: '学習の記録にある値で、元の単位に戻す',
      note: recordNote(learned, channels),
    },
    train: {
      label: '学習用の正解の平均と標準偏差で、元の単位に戻す',
      note: `${many ? 'チャンネルごとに' : ''}平均と標準偏差を求めて戻します。標準化せずに学習したモデルでは、元の単位と違う値になるので選ばないでください。`,
    },
    given: {
      label: '学習のコードで使った値を書いて、元の単位に戻す',
      note: '正解から引いた値と、その後に割った値を書きます。',
    },
    none: { label: '戻さない', note: '標準化せずに学習したモデルで選びます。' },
  }
  const rawNote = plan?.unit === 'none' ? RAW_NOTES[plan.state] : undefined
  return (
    <fieldset className="flex flex-col gap-2 rounded-lg border border-line p-3">
      <legend className="px-1 text-xs font-semibold text-ink-2">予測の値の単位</legend>
      <p id="bundle-unit-state" role="status" className="text-xs text-ink-2">
        {plan
          ? UNIT_STATES[plan.state]
          : reading
            ? '学習の記録を確認しています。'
            : '実験のフォルダか重みのファイルを選ぶと、標準化して学習したモデルかを学習の記録で確認します。'}
      </p>
      {/* 選ぶものが 1 つだけなら, 上の説明だけにする */}
      {(plan && plan.choices.length > 1 ? plan.choices : []).map((value) => (
        <div key={value} className="flex items-start gap-2 text-sm">
          <input
            id={`bundle-unit-${value}`}
            type="radio"
            name="bundle-unit"
            className="mt-1"
            checked={plan?.unit === value}
            aria-describedby={`bundle-unit-${value}-note`}
            onChange={() => onUnit(value)}
          />
          <div className="min-w-0 flex-1">
            <label htmlFor={`bundle-unit-${value}`}>{texts[value].label}</label>
            <p id={`bundle-unit-${value}-note`} className="text-xs break-words text-ink-3">
              {texts[value].note}
            </p>
            {value === 'given' && plan?.unit === 'given' && (
              <div className="mt-2 grid gap-2 md:grid-cols-2">
                <div>
                  <label htmlFor="bundle-unit-centers" className="mb-1 block text-xs text-ink-2">
                    引いた値{order}
                  </label>
                  <input
                    id="bundle-unit-centers"
                    value={centers}
                    placeholder={many ? '300, 0' : '300'}
                    onChange={(event) => onCenters(event.target.value)}
                    className={`${field} w-full font-mono`}
                  />
                </div>
                <div>
                  <label htmlFor="bundle-unit-scales" className="mb-1 block text-xs text-ink-2">
                    割った値{order}
                  </label>
                  <input
                    id="bundle-unit-scales"
                    value={scales}
                    placeholder={many ? '8, 0.01' : '8'}
                    onChange={(event) => onScales(event.target.value)}
                    className={`${field} w-full font-mono`}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      ))}
      {rawNote && (
        <p id="bundle-unit-raw" role="status" className="text-xs text-warning-text">
          {rawNote}
        </p>
      )}
    </fieldset>
  )
}

/** モデルの入力ごとの出どころ (入力が複数のモデル, 先頭に番号を足した入力, 手順の中身と時刻) */
export function InputFields({
  rows,
  onChange,
  noData,
}: {
  rows: InputRow[]
  onChange: (rows: InputRow[]) => void
  noData: boolean
}) {
  const sources = Object.entries(SOURCE_LABELS).filter(
    ([value]) => !noData || NOISE_SOURCES.includes(value),
  )
  // 書き換えた行は自動で足した行として扱わない (外すときに消さない)
  const update = (index: number, row: InputRow) =>
    onChange(rows.map((item, at) => (at === index ? { ...row, auto: false } : item)))
  return (
    <div className="flex flex-col gap-2">
      <p className="text-xs text-ink-3">
        モデルの定義の入力の名前ごとに、何を渡すかを選びます。入力が 1
        つのモデルは空のままでよく、表なら表の列、他は中身 (ノイズだけの推論パッケージは手順の中身)
        を渡します。
      </p>
      {rows.map((row, index) => (
        <fieldset
          key={row.id}
          aria-label={`入力 ${index + 1}`}
          className={`grid items-end gap-2 ${noData ? 'md:grid-cols-[1fr_1.5fr_auto]' : 'md:grid-cols-[1fr_1.5fr_1fr_auto]'}`}
        >
          <div>
            <label htmlFor={`bundle-input-${index}`} className="mb-1 block text-xs text-ink-2">
              入力の名前
            </label>
            <input
              id={`bundle-input-${index}`}
              value={row.name}
              placeholder={noData ? (row.source === 'time' ? '例: t' : '例: x') : '例: ids'}
              onChange={(event) => update(index, { ...row, name: event.target.value })}
              className={`${field} w-full font-mono`}
            />
          </div>
          <div>
            <label
              htmlFor={`bundle-input-source-${index}`}
              className="mb-1 block text-xs text-ink-2"
            >
              出どころ
            </label>
            <select
              id={`bundle-input-source-${index}`}
              value={row.source}
              onChange={(event) => update(index, { ...row, source: event.target.value })}
              className={`${field} w-full`}
            >
              {sources.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
              {/* 雑音だけに切り替える前の出どころも, 選んでいる値として見せる (問題として通知する) */}
              {!sources.some(([value]) => value === row.source) && (
                <option value={row.source}>
                  {SOURCE_LABELS[row.source] ?? row.source} (この推論パッケージでは使えない)
                </option>
              )}
            </select>
          </div>
          {/* 雑音だけの推論パッケージは番号の並びを渡さないので, 先頭の番号の欄を出さない */}
          {!noData && (
            <div>
              <label
                htmlFor={`bundle-input-prepend-${index}`}
                className="mb-1 block text-xs text-ink-2"
              >
                先頭に足した番号 ([CLS] など)
              </label>
              <input
                id={`bundle-input-prepend-${index}`}
                value={row.prepend}
                disabled={!PREPEND_SOURCES.includes(row.source)}
                placeholder="2001"
                onChange={(event) => update(index, { ...row, prepend: event.target.value })}
                className={`${field} w-full font-mono`}
              />
            </div>
          )}
          <button
            type="button"
            aria-label={`入力 ${index + 1} を除く`}
            className="mb-1 rounded p-1 text-ink-3 hover:text-ink"
            onClick={() => onChange(rows.filter((_, at) => at !== index))}
          >
            <X size={16} aria-hidden />
          </button>
        </fieldset>
      ))}
      <div>
        <button
          type="button"
          className="flex items-center gap-1 text-xs text-accent-text underline"
          onClick={() => onChange([...rows, newInputRow(noData ? 'state' : 'features')])}
        >
          <Plus size={14} aria-hidden />
          入力を足す
        </button>
      </div>
    </div>
  )
}

/**
 * 畳める欄. 開き閉じはユーザーの操作を反映して持ち, 自動では閉じない.
 * wantOpen が偽から真になったとき (雑音だけを選んだ) と, エラーの数が 0 から 1 以上に
 * なったときだけ自動で開く (打っている途中にエラーが消えても, 開いた欄を閉じないため)
 */
export function AutoDetails({
  summary,
  wantOpen,
  problems,
  children,
}: {
  summary: string
  wantOpen: boolean
  problems: number
  children: ReactNode
}) {
  const [open, setOpen] = useState(wantOpen || problems > 0)
  const failing = problems > 0
  const [seen, setSeen] = useState({ wantOpen, failing })
  if (seen.wantOpen !== wantOpen || seen.failing !== failing) {
    setSeen({ wantOpen, failing })
    if ((wantOpen && !seen.wantOpen) || (failing && !seen.failing)) setOpen(true)
  }
  return (
    <details
      className="rounded-lg border border-line p-3"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary className="cursor-pointer text-xs font-semibold text-ink-2">{summary}</summary>
      <div className="mt-3">{children}</div>
    </details>
  )
}
