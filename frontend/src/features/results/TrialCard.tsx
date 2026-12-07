import { RotateCcw } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'

import { useApi } from '../../api/client'
import type { Decision, DecisionResult } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { formatNumber } from '../../lib/format'
import { isMoved, roundTo, trialDecision, type TrialField } from '../../lib/trial'
import { Panel } from './ClassSummary'

/** スライダーを止めてから決め直すまでの待ち (ミリ秒) */
const WAIT = 300

/** 画面の値の書き方 (倍率を掛け, 単位を付ける) */
function shown(field: TrialField, raw: number): string {
  return `${formatNumber(roundTo(raw * field.scale, field.step * field.scale))}${field.unit}`
}

/** 数の欄. 範囲の中の数を書いたときだけ値を替え, 欄を離れたら今の値に戻す */
function NumberBox({
  field,
  value,
  onChange,
}: {
  field: TrialField
  value: number
  onChange: (raw: number) => void
}) {
  const [text, setText] = useState<string | null>(null)
  const display = String(roundTo(value * field.scale, field.step * field.scale))
  return (
    <input
      type="text"
      inputMode="decimal"
      aria-label={`${field.label} (数)`}
      value={text ?? display}
      onChange={(event) => {
        setText(event.target.value)
        const typed = Number(event.target.value.replace(/,/g, ''))
        if (event.target.value.trim() === '' || !Number.isFinite(typed)) return
        const raw = typed / field.scale
        if (raw >= field.min && raw <= field.max) onChange(roundTo(raw, field.step))
      }}
      onBlur={() => setText(null)}
      className="h-8 w-28 rounded-lg border border-line bg-surface px-2 text-right text-sm tabular-nums"
    />
  )
}

/**
 * 前提を変えて試すカード. 損得と上限をスライダーで動かすと, 動かした値で意思決定を決め直し,
 * その結論を `onTrial` で渡す (結果にも問題にも保存しない)
 */
export function TrialCard({
  resultId,
  decision,
  fields,
  onTrial,
}: {
  resultId: string
  /** 動かす前の決め方 (結果が持つ値) */
  decision: Decision
  fields: TrialField[]
  /** 試した結論 (動かす前に戻したら null) */
  onTrial: (decided: DecisionResult | null) => void
}) {
  const api = useApi()
  const base = useId()
  const initial = () => Object.fromEntries(fields.map((field) => [field.key, field.raw]))
  const [values, setValues] = useState<Record<string, number>>(initial)
  // 最後に動かした値 (続けて動かしても取りこぼさない)
  const current = useRef(values)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<unknown>(null)
  // 新しい呼び出しを数え, 古い呼び出しの答えを捨てる
  const latest = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const moved = isMoved(fields, values)
  // 外すとき, 待っている決め直しと古い答えを捨てる
  useEffect(
    () => () => {
      clearTimeout(timer.current)
      latest.current += 1
    },
    [],
  )
  // 値を替え, 少し待ってから決め直す (動かす前に戻したら決め直さず, 試しを外す)
  const change = (next: Record<string, number>) => {
    current.current = next
    setValues(next)
    clearTimeout(timer.current)
    const mine = ++latest.current
    if (!isMoved(fields, next)) {
      setPending(false)
      setError(null)
      onTrial(null)
      return
    }
    timer.current = setTimeout(() => {
      setPending(true)
      api.decideTrial(resultId, trialDecision(decision, next)).then(
        (trial) => {
          if (latest.current !== mine) return
          setPending(false)
          setError(null)
          onTrial(trial.decision)
        },
        (failure: unknown) => {
          if (latest.current !== mine) return
          setPending(false)
          setError(failure)
          // 前の試しの結論を残さない (値と結論がずれるため)
          onTrial(null)
        },
      )
    }, WAIT)
  }
  const set = (name: string, raw: number) => change({ ...current.current, [name]: raw })
  return (
    <Panel
      title="前提を変えて試す"
      actions={
        <Button icon={RotateCcw} disabled={!moved} onClick={() => change(initial())}>
          元に戻す
        </Button>
      }
    >
      <p className="text-[15px] text-ink-2">動かすと、上の結論が替わる。結果と問題は変わらない。</p>
      <div className="flex flex-col gap-4">
        {fields.map((field) => {
          const value = values[field.key] ?? field.raw
          const id = `${base}-${field.key}`
          return (
            <div key={field.key} className="flex flex-col gap-1.5">
              <label htmlFor={id} className="text-[15px] font-medium">
                {field.label}
              </label>
              <div className="flex flex-wrap items-center gap-3">
                <input
                  id={id}
                  type="range"
                  min={field.min}
                  max={field.max}
                  step={field.step}
                  value={value}
                  aria-valuetext={shown(field, value)}
                  onChange={(event) =>
                    set(field.key, roundTo(Number(event.target.value), field.step))
                  }
                  className="min-w-40 flex-1 accent-accent"
                />
                <NumberBox field={field} value={value} onChange={(raw) => set(field.key, raw)} />
                {field.unit && <span className="text-sm text-ink-3">{field.unit.trim()}</span>}
              </div>
              <p className="text-[13px] text-ink-3">
                動かす前は {shown(field, field.raw)}。範囲は {shown(field, field.min)} から{' '}
                {shown(field, field.max)}。
              </p>
            </div>
          )
        })}
      </div>
      {pending && (
        <p role="status" className="text-[13px] text-ink-3">
          決め直している…
        </p>
      )}
      {error !== null && (
        <ErrorBox error={error}>
          <p>試せなかった。上の結論は、動かす前の前提のまま。</p>
        </ErrorBox>
      )}
    </Panel>
  )
}
