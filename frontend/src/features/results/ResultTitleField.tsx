import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Pencil } from 'lucide-react'
import { useId, useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { cleanTitle, TITLE_LIMIT, titleLength } from '../../lib/names'
import { STAGE_NAMES } from '../../lib/stage'

/**
 * 結果に名前 (例: 湿度と雨の量) を付ける欄
 *
 * 条件を変えた結果を, 一覧と比べの画面で何を変えたかの名前で見分けるため. 学習・評価の段階の
 * 実験の名前の欄と同じ動き. 付けていなければ名前の案を出し, 押せばそのまま付けられる. 案は,
 * 元の実験に学習・評価の段階で付けた名前か, 同じ問題の前の結果との違いから作ったもので,
 * どちらかを案の横に書く. 結果を移るときは呼ぶ側で key を変え, 書きかけの名前を別の
 * 結果に持ち込まない
 */
export function ResultTitleField({ result }: { result: Result }) {
  const api = useApi()
  const client = useQueryClient()
  const inputId = useId()
  const lengthId = useId()
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState('')
  const saved = result.title ?? ''
  const suggestion = result.title_hint ?? null
  const save = useMutation({
    mutationFn: (title: string) => api.setTitle(result.id, cleanTitle(title)),
    // 保存できてから閉じる (失敗したら書いた名前を残して, もう一度保存できるように)
    onSuccess: () => {
      setEditing(false)
      client.invalidateQueries({ queryKey: ['results'] })
    },
  })

  // 長さは整えた後の文字の数 (API と同じ数え方. 入力の maxLength は UTF-16 の単位で数えるので使わない)
  const tooLong = titleLength(cleanTitle(text)) > TITLE_LIMIT
  if (editing) {
    return (
      <form
        className="-mt-4 mb-4 flex flex-wrap items-center gap-2 text-sm"
        onSubmit={(event) => {
          event.preventDefault()
          if (!save.isPending && !tooLong) save.mutate(text)
        }}
      >
        <label htmlFor={inputId} className="text-ink-3">
          名前
        </label>
        <input
          id={inputId}
          value={text}
          aria-invalid={tooLong}
          aria-describedby={tooLong ? lengthId : undefined}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              save.reset()
              setEditing(false)
            }
          }}
          placeholder={suggestion ?? '例: 湿度と雨の量'}
          className="w-72 rounded-md border border-line bg-surface px-2 py-1 text-sm"
          autoFocus
        />
        <Button type="submit" disabled={save.isPending || tooLong}>
          保存
        </Button>
        <Button
          type="button"
          onClick={() => {
            save.reset()
            setEditing(false)
          }}
        >
          やめる
        </Button>
        {tooLong && (
          <p
            id={lengthId}
            className="w-full text-xs text-critical-text"
          >{`名前は ${TITLE_LIMIT} 文字までにしてください。`}</p>
        )}
        {save.error && <ErrorBox error={save.error} />}
      </form>
    )
  }
  return (
    <div className="-mt-4 mb-4 flex flex-wrap items-center gap-2 text-sm">
      <span className="text-ink-3">名前:</span>
      {saved ? (
        <span className="font-medium">{saved}</span>
      ) : suggestion ? (
        <>
          <span className="text-ink-2">{suggestion}</span>
          <span className="text-xs text-ink-3">
            {result.title_hint_source === 'experiment'
              ? `(${STAGE_NAMES.train}の段階で実験に付けた名前)`
              : '(前の結果との違いから作った案)'}
          </span>
          <Button type="button" onClick={() => save.mutate(suggestion)} disabled={save.isPending}>
            この名前にする
          </Button>
        </>
      ) : (
        <span className="text-ink-3">まだ付けていません</span>
      )}
      <button
        type="button"
        onClick={() => {
          setText(saved || suggestion || '')
          setEditing(true)
        }}
        className="inline-flex items-center gap-1 text-accent-text hover:underline"
      >
        <Pencil className="size-3.5" aria-hidden />
        {saved ? '名前を変える' : '名前を付ける'}
      </button>
      {save.error && <ErrorBox error={save.error} />}
    </div>
  )
}
