import { keepPreviousData, useMutation, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { ArrowUp, File, Folder, Home, Package } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { useApi } from '../api/client'
import type { FinderKind } from '../api/types'
import { formatBytes } from '../lib/format'
import { Button, Dialog, ErrorBox, Spinner } from './common'
import { FinderButtons } from './finder-buttons'

/**
 * 手元のファイルかディレクトリを選ぶダイアログ (推論パッケージのディレクトリには目印).
 * macOS では Finder のダイアログでも選べる
 */
export function PathPicker({
  title,
  description,
  pickDirs = true,
  pickFiles = true,
  start = '~',
  onClose,
  onPick,
}: {
  title: string
  description?: string
  pickDirs?: boolean
  pickFiles?: boolean
  start?: string
  onClose: () => void
  onPick: (path: string) => void
}) {
  const api = useApi()
  const [dir, setDir] = useState(start)
  const [typed, setTyped] = useState('')
  // 開けないディレクトリの後も, 前の一覧と「上へ」を使えるように
  const listing = useQuery({
    queryKey: ['browse', dir],
    queryFn: () => api.browse(dir),
    placeholderData: keepPreviousData,
  })
  const [picked, setPicked] = useState<string | null>(null)
  const [missing, setMissing] = useState('')
  // 開いたらパスを打つ欄に focus を置く (打って移るのが最初の操作のため)
  const pathInput = useRef<HTMLInputElement>(null)
  // Finder のダイアログ (使えるかは起動の間は変わらないので 1 度だけ聞く. 聞けなければ出さない).
  // ボタンはこのダイアログで選べる種類だけを出す
  const finder = useQuery({ queryKey: ['finder'], queryFn: api.finder, staleTime: Infinity })
  const choose = useMutation({ mutationFn: (kind: FinderKind) => api.chooseInFinder(kind) })
  const stopFinder = useMutation({ mutationFn: () => api.stopFinder() })
  const kinds: FinderKind[] = [
    ...(pickFiles ? ['file' as const] : []),
    ...(pickDirs ? ['folder' as const] : []),
  ]
  const waiting = choose.isPending
  // 待っている間にダイアログを閉じたら, Finder のダイアログも閉じる (外した後は結果を使わない)
  const waitingNow = useRef(false)
  useLayoutEffect(() => {
    waitingNow.current = waiting
  }, [waiting])
  useEffect(
    () => () => {
      if (waitingNow.current) void api.stopFinder().catch(() => undefined)
    },
    [api],
  )
  // 打ったパスがディレクトリなら開き, ファイルならそれを選ぶ. ダイアログは外側のフォーム
  // (推論のフォームなど) の中に描かれ, form の入れ子は submit が外まで届かず画面が
  // 読み直されるので, ダイアログの中は form にせず, ボタンと Enter のキーで動かす
  const go = () => {
    const value = typed.trim()
    if (!value) return
    setMissing('')
    api.browse(value).then(
      () => setDir(value),
      () =>
        pickFiles ? setPicked(value) : setMissing(`${value} はフォルダではないか、開けません`),
    )
  }
  return (
    <Dialog title={title} onClose={onClose} initialFocus={pathInput}>
      {description && <p className="mb-3 text-xs text-ink-2">{description}</p>}
      <div className="mb-3 flex gap-2">
        <label className="sr-only" htmlFor="picker-path">
          パス
        </label>
        <input
          ref={pathInput}
          id="picker-path"
          value={typed}
          aria-invalid={missing ? true : undefined}
          aria-describedby={missing ? 'picker-path-error' : undefined}
          onChange={(event) => setTyped(event.target.value)}
          onKeyDown={(event) => {
            // 変換の確定の Enter では移らない. 欄の form (外側のフォーム) の送信も止める
            if (
              event.key !== 'Enter' ||
              event.nativeEvent.isComposing ||
              // Safari は確定の Enter を isComposing 偽, keyCode 229 で送ることがある
              event.keyCode === 229
            )
              return
            event.preventDefault()
            go()
          }}
          placeholder={listing.data?.path ?? '~/'}
          className="h-8 flex-1 rounded-lg border border-line bg-surface px-2 font-mono text-sm"
        />
        <Button type="button" onClick={go}>
          移動
        </Button>
      </div>
      {missing && (
        <div className="mb-2">
          <ErrorBox id="picker-path-error" error={missing} live={false} />
        </div>
      )}
      {finder.data?.available && kinds.length > 0 && (
        <FinderButtons
          kinds={kinds}
          waiting={waiting}
          error={choose.error ?? stopFinder.error}
          onChoose={(kind) =>
            // 結果は呼び出しの callback で使う (ダイアログを外した後は呼ばれない)
            choose.mutate(kind, {
              onSuccess: (result) => {
                // 選び終えたので, この後に閉じても Finder を止めに行かない
                waitingNow.current = false
                // 「選ぶ」を押したのと同じに使う (選ばずに閉じたら何もしない)
                if (result.path) onPick(result.path)
              },
            })
          }
          onStop={() => stopFinder.mutate()}
        />
      )}
      <div className="mb-2 flex items-center gap-2 text-xs text-ink-3">
        <Button
          variant="ghost"
          icon={ArrowUp}
          disabled={!listing.data?.parent}
          onClick={() => listing.data?.parent && setDir(listing.data.parent)}
        >
          上へ
        </Button>
        <Button variant="ghost" icon={Home} onClick={() => setDir('~')}>
          ホーム
        </Button>
        <span className="truncate font-mono">{listing.data?.path}</span>
        {pickDirs && listing.data && (
          <Button variant="ghost" className="ml-auto" onClick={() => setPicked(listing.data.path)}>
            このフォルダを選ぶ
          </Button>
        )}
      </div>
      {listing.isPending && <Spinner />}
      {listing.error && <ErrorBox error={listing.error} />}
      <ul
        aria-label="フォルダの中身"
        className="mb-4 max-h-72 relative overflow-auto rounded-lg border border-line"
      >
        {listing.data?.entries.map((entry) => {
          const selectable = entry.is_dir ? pickDirs : pickFiles
          return (
            <li key={entry.path} className="flex items-center">
              <button
                type="button"
                disabled={!selectable && !entry.is_dir}
                onClick={() => (selectable ? setPicked(entry.path) : setDir(entry.path))}
                onDoubleClick={() => entry.is_dir && setDir(entry.path)}
                className={clsx(
                  'flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm hover:bg-surface-2 disabled:opacity-50',
                  picked === entry.path && 'bg-accent-soft',
                )}
              >
                {entry.bundle ? (
                  <Package size={14} className="text-accent" aria-hidden />
                ) : entry.is_dir ? (
                  <Folder size={14} className="text-accent" aria-hidden />
                ) : (
                  <File size={14} className="text-ink-3" aria-hidden />
                )}
                <span className="flex-1 truncate font-mono">{entry.name}</span>
                {entry.bundle && <span className="text-xs text-accent-text">推論パッケージ</span>}
                {!entry.is_dir && (
                  <span className="text-xs text-ink-3">{formatBytes(entry.size)}</span>
                )}
              </button>
              {entry.is_dir && (
                <Button
                  variant="ghost"
                  className="mr-1 shrink-0"
                  aria-label={`${entry.name} を開く`}
                  onClick={() => setDir(entry.path)}
                >
                  開く
                </Button>
              )}
            </li>
          )
        })}
        {listing.data?.truncated && (
          <li className="px-3 py-2 text-xs text-ink-3">
            多いので先頭の 1000 件だけを出しています。
          </li>
        )}
        {listing.data?.entries.length === 0 && (
          <li className="px-3 py-2 text-sm text-ink-3">空のフォルダです。</li>
        )}
      </ul>
      <div className="flex items-center gap-2">
        <span className="flex-1 truncate font-mono text-sm" aria-live="polite">
          {picked ?? '選んでいません'}
        </span>
        {/* Finder のダイアログを待つ間は押せない (後から返った場所と食い違わないため) */}
        <Button
          variant="primary"
          disabled={!picked || waiting}
          onClick={() => picked && onPick(picked)}
        >
          選ぶ
        </Button>
      </div>
    </Dialog>
  )
}

/** パスの欄と, ダイアログで選ぶボタン */
export function PathField({
  id,
  label,
  value,
  onChange,
  pickDirs,
  pickFiles,
  hint,
}: {
  id: string
  label: string
  value: string
  onChange: (value: string) => void
  pickDirs?: boolean
  pickFiles?: boolean
  hint?: string
}) {
  const [open, setOpen] = useState(false)
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-ink-2">
        {label}
      </label>
      <div className="flex gap-2">
        <input
          id={id}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          className="h-8 min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 font-mono text-sm"
        />
        <Button onClick={() => setOpen(true)} data-return={id}>
          選ぶ
        </Button>
      </div>
      {hint && <p className="mt-1 text-xs text-ink-3">{hint}</p>}
      {open && (
        <PathPicker
          title={label}
          pickDirs={pickDirs}
          pickFiles={pickFiles}
          onClose={() => setOpen(false)}
          onPick={(path) => {
            onChange(path)
            setOpen(false)
          }}
        />
      )}
    </div>
  )
}
