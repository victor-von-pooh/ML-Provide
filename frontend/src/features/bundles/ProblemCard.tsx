import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ClipboardList, Link2, Unlink } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { ProblemState } from '../../api/types'
import { PathField } from '../../components/PathPicker'
import { Button, Card, ErrorBox } from '../../components/common'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { useShortPath } from '../../lib/useShortPath'

/**
 * 推論パッケージにつないだ問題 (損得, 根拠, パッケージとの食い違い) を出し, つなぐか外す.
 * つないだ推論パッケージは, 推論の意思決定と結論の決め方の既定が問題の値になる
 * (既製のモデルの推論パッケージは結論の決め方だけ. 意思決定を使えないため)
 */
export function ProblemCard({
  bundleId,
  state,
  readyModel = false,
}: {
  bundleId: string
  state: ProblemState
  readyModel?: boolean
}) {
  const short = useShortPath()
  const api = useApi()
  const client = useQueryClient()
  const { project, onProjectChange, onProgressChange } = useStage()
  const [path, setPath] = useState('')
  const link = useMutation({
    // 外した後の候補にも ML-Studio での選択を使う
    mutationFn: (target: string | null) => api.linkProblem(bundleId, target, project),
    onSuccess: (next) => {
      setPath('')
      // 他の ML-Studio での選択で読んだコピーは古いので, 次に使うときに読み直す
      client.invalidateQueries({ queryKey: ['bundle-problem', bundleId], refetchType: 'none' })
      client.setQueryData(['bundle-problem', bundleId, project], next)
      // ML-Studio での選択が替わった後の値も同じ (つないだ推論パッケージは ML-Studio での選択で変わらない)
      if (next.problem_id !== null)
        client.setQueryData(['bundle-problem', bundleId, next.problem_id], next)
      client.invalidateQueries({ queryKey: ['bundles'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      // 保存場所の別の問題をつないだら, ML-Studio での選択をそれにする (同じ識別子と,
      // 保存場所の外の問題では通知しない)
      if (next.problem_id !== null && next.problem_id !== project) {
        onProjectChange(next.problem_id)
      }
      onProgressChange()
    },
  })
  const linked = state.linked
  const hint = state.hint
  return (
    <Card
      title={
        <span className="flex items-center gap-1.5">
          <ClipboardList className="size-4 text-accent" aria-hidden />
          問題{linked ? `: ${linked.name}` : ''}
        </span>
      }
      name="問題"
    >
      {linked ? (
        <div className="space-y-2 text-sm">
          {linked.handled ? (
            <p className="text-xs text-ink-3">
              推論の{readyModel ? '' : '意思決定と'}
              結論の決め方はこの問題の今の値が既定。問題を{STAGE_NAMES.problem}
              の段階で直すと、次にこの画面を開いたときから使う。
            </p>
          ) : linked.decision ? (
            // 判断だけを読む推論パッケージ (異常スコア, 効果, 値段, 需要, 検索) は判断だけ
            <p className="text-xs text-ink-3">
              推論の判断はこの問題の今の値が既定。問題を{STAGE_NAMES.problem}
              の段階で直すと、次にこの画面を開いたときから使う。
            </p>
          ) : (
            <p className="text-xs text-ink-2">役割: {linked.role}</p>
          )}
          <p className={linked.handled || linked.decision ? undefined : 'text-warning-text'}>
            {linked.text}
          </p>
          {linked.basis ? (
            <p className="text-xs text-ink-2">損得の根拠: {linked.basis}</p>
          ) : (
            linked.decision && (
              <p className="text-xs text-warning-text">
                損得の根拠が書かれていない。根拠の無い値では、意思決定はもっともらしいだけになる
              </p>
            )
          )}
          {linked.guard_note && <p className="text-xs text-ink-2">{linked.guard_note}</p>}
          {linked.issues.length > 0 && (
            <ul
              aria-label="推論パッケージとの食い違い"
              className="list-disc pl-5 text-xs text-warning-text"
            >
              {linked.issues.map((text) => (
                <li key={text}>{text}</li>
              ))}
            </ul>
          )}
          <p className="truncate font-mono text-xs text-ink-3" title={linked.path}>
            {short(linked.path)}
          </p>
        </div>
      ) : state.path ? (
        <div className="space-y-2">
          <ErrorBox
            live={false}
            error={`${(state.error ?? '問題を読めない').replace(/。$/, '')}。問題のファイルを確認する。推論の既定は、この推論パッケージの既定値に戻した。`}
          />
          <p className="truncate font-mono text-xs text-ink-3" title={state.path}>
            {short(state.path)}
          </p>
        </div>
      ) : (
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault()
            if (path.trim()) link.mutate(path.trim())
          }}
        >
          <p className="text-xs text-ink-3">
            {readyModel
              ? '問題 (作り方が既製のモデルをそのままの問題) をつなぐと、結論の決め方を問題の今の値で既定にし、決めておいた出どころ、モデル、重み、重みのハッシュ値と推論パッケージとの食い違いを出す (意思決定は使えない)。'
              : `問題 (${STAGE_NAMES.problem}の段階で作ったもの) をつなぐと、損得と結論の決め方を問題の今の値で既定にし、損得の根拠と推論パッケージとの食い違いを出す。`}{' '}
            つなぐまでは、問題の設定を直しても{STAGE_NAMES.infer}の段階が古いと判定されない。
          </p>
          {hint && (
            <div className="rounded-lg border border-line p-3 text-xs">
              <p className="text-ink-2">
                {state.hint_project
                  ? '推論パッケージの上のフォルダに問題が無いので、選んだ問題を候補にした。'
                  : '推論パッケージの上のフォルダに問題があった。'}
              </p>
              {state.hint_note && <p className="mt-1 text-ink-2">{state.hint_note}</p>}
              <p id="problem-hint" className="mt-1 truncate font-mono text-ink-3" title={hint}>
                {hint}
              </p>
              <Button
                className="mt-2"
                icon={Link2}
                aria-describedby="problem-hint"
                disabled={link.isPending}
                onClick={() => link.mutate(hint)}
              >
                これをつなぐ
              </Button>
            </div>
          )}
          <PathField
            id="problem-path"
            label="問題 (problem.yaml か、それが入ったフォルダ)"
            value={path}
            onChange={setPath}
            pickDirs
            pickFiles
          />
          <div className="flex justify-end">
            <Button type="submit" icon={Link2} disabled={!path.trim() || link.isPending}>
              {link.isPending ? 'つないでいます…' : 'つなぐ'}
            </Button>
          </div>
        </form>
      )}
      {state.path && (
        <div className="mt-3 flex justify-end">
          <Button icon={Unlink} disabled={link.isPending} onClick={() => link.mutate(null)}>
            つなぎを外す
          </Button>
        </div>
      )}
      {link.error && (
        <div className="mt-3">
          <ErrorBox error={link.error} />
        </div>
      )}
      <p role="status" className="mt-3 text-xs text-good-text empty:hidden">
        {link.isSuccess && !link.isPending
          ? `${link.variables === null ? 'つなぎを外した' : 'つないだ'}。推論の意思決定と結論の決め方の既定を読み込み直した。`
          : ''}
      </p>
    </Card>
  )
}
