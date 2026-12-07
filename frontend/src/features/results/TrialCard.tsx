import { RotateCcw } from 'lucide-react'
import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useId, useRef, useState } from 'react'

import { useApi } from '../../api/client'
import type { Decision, DecisionResult } from '../../api/types'
import { Button, Dialog, ErrorBox } from '../../components/common'
import { formatNumber } from '../../lib/format'
import { useStage } from '../../lib/stage'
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
  problemId,
}: {
  resultId: string
  /** 動かす前の決め方 (結果が持つ値) */
  decision: Decision
  fields: TrialField[]
  /** 試した結論 (動かす前に戻したら null) */
  onTrial: (decided: DecisionResult | null) => void
  /** 結果がつないでいる保存場所の問題の識別子 (無ければ反映しない) */
  problemId?: string | null
}) {
  const api = useApi()
  const client = useQueryClient()
  const { canReflect, onProgressChange } = useStage()
  const [asking, setAsking] = useState(false)
  const [reflecting, setReflecting] = useState(false)
  const [reflected, setReflected] = useState(false)
  const [reflectError, setReflectError] = useState<unknown>(null)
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
    // 前の反映の知らせとエラーは, 値を動かしたら消す
    setReflected(false)
    setReflectError(null)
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
  // 動かした項目だけを問題の意思決定に書く (型が違えば書き換えずに知らせる)
  const reflect = async () => {
    if (!problemId) return
    setReflecting(true)
    setReflectError(null)
    try {
      const problem = await api.problemDecision(problemId)
      const saved = problem.questions.find((question) => question.id === 'action.decision')?.value
      if (!saved || typeof saved !== 'object' || (saved as Decision).type !== decision.type) {
        throw new Error('問題の意思決定が、この結果の型と違う。問題の設定の段階で直す。')
      }
      const moved = Object.fromEntries(
        fields
          .filter((field) => values[field.key] !== field.raw)
          .map((field) => [field.key, values[field.key]]),
      )
      await api.answerProblemDecision(problemId, { ...(saved as Decision), ...moved })
      setReflected(true)
      setAsking(false)
      // 問題の値が替わったので, 結果の問題の欄と推論パッケージの問題の読みを読み直す
      await Promise.all([
        client.invalidateQueries({ queryKey: ['results'] }),
        client.invalidateQueries({ queryKey: ['bundles'] }),
      ])
      onProgressChange()
    } catch (failure) {
      setReflectError(failure)
    } finally {
      setReflecting(false)
    }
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
      {canReflect && problemId && moved && (
        <div>
          <Button
            onClick={() => {
              setReflected(false)
              setReflectError(null)
              setAsking(true)
            }}
          >
            この値を問題に反映する
          </Button>
        </div>
      )}
      {reflected && (
        <p role="status" className="text-[15px] text-ink-2">
          問題に反映した。次の推論から、この値を使う。この結果は変わらない。
        </p>
      )}
      {asking && (
        <Dialog title="この値を問題に反映する" onClose={() => setAsking(false)} busy={reflecting}>
          <div className="flex flex-col gap-3 text-[15px]">
            <p>問題の設定のうち、動かした値だけを書き換える。</p>
            <ul className="list-disc pl-5">
              {fields
                .filter((field) => values[field.key] !== field.raw)
                .map((field) => (
                  <li key={field.key}>
                    {field.label}: {shown(field, field.raw)} から{' '}
                    {shown(field, values[field.key] ?? field.raw)}
                  </li>
                ))}
            </ul>
            <p className="text-ink-2">次の推論から、この値を使う。この結果は変わらない。</p>
            {reflectError !== null && <ErrorBox error={reflectError} />}
            <div className="flex justify-end gap-2">
              <Button disabled={reflecting} onClick={() => setAsking(false)}>
                やめる
              </Button>
              <Button variant="primary" disabled={reflecting} onClick={() => void reflect()}>
                {reflecting ? '書き換えている…' : '書き換える'}
              </Button>
            </div>
          </div>
        </Dialog>
      )}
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
