import clsx from 'clsx'

import type { Result } from '../../api/types'

/**
 * 件の名前が, 計算に使っていないファイルのものになる結果で, そのことを名前のそばで伝える文 (ほかの結果で
 * は何も出さない). 名前だけを見ると, 名前のファイルの答えだと受け取ってしまうため
 */
export function NameNote({ result, className }: { result: Result; className?: string }) {
  if (!result.name_note) return null
  return <p className={clsx('w-full text-sm text-ink-2', className)}>{result.name_note}</p>
}
