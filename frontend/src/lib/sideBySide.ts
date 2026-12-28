import type { Bundle, SideBySide, SideChoice } from '../api/types'
import { formatSeconds, formatTime } from './format'
import { bundleLabel } from './headings'
import { outsideStage } from './stage'

/** 名前と登録した時刻を持つもの (推論パッケージと, 見比べの記録のモデル) */
interface Named {
  name: string
  added_at: string | null
}

/**
 * モデルの画面に出す名前. 名前が重なるものは, 登録した時刻を添えて見分ける
 *
 * @param models - 並べて出すモデル
 * @returns models と同じ順の名前
 */
export function modelNames(models: Named[]): string[] {
  const labels = models.map((model) => bundleLabel(model.name))
  // 時刻は分まで. 同じ分に登録したものがあるときだけ秒まで
  for (const format of [formatTime, formatSeconds]) {
    const names = models.map((model, index) => {
      const label = labels[index] ?? ''
      const same = labels.filter((other) => other === label).length > 1
      return same && model.added_at ? `${label} (${format(model.added_at)} に登録)` : label
    })
    if (format === formatSeconds || new Set(names).size === names.length) return names
  }
  return labels
}

/**
 * 人が見比べられる出力の種類. ノイズから画像を作るものは image, 文を渡すと文を作るものは text,
 * どちらでもなければ null
 *
 * @param bundle - 推論パッケージ
 */
export function sideKind(bundle: Bundle): 'image' | 'text' | null {
  const { kind, output } = bundle.description ?? {}
  if (kind === 'noise' && output?.form === 'image') return 'image'
  return kind === 'text' && output?.form === 'text' ? 'text' : null
}

/** 見比べを始めた後に, 推論パッケージが作り直されたか */
export function isRebuilt(view: SideBySide): boolean {
  return view.models.some((model) => model.bundle_now === 'changed')
}

/** 見比べを始めた後に, 推論パッケージか入力のデータの中身が変わったか (同じ条件では組を足せない) */
export function isOutdated(view: SideBySide): boolean {
  return isRebuilt(view) || view.data?.now === 'changed'
}

/** 組への答えの言い方 */
export const CHOICE_LABELS: Record<SideChoice, string> = {
  left: '左が良い',
  same: '同じくらい',
  right: '右が良い',
}

/** キーと答え */
const CHOICE_KEYS: Record<string, SideChoice> = {
  ArrowLeft: 'left',
  ArrowDown: 'same',
  ArrowRight: 'right',
}

/**
 * 押したキーでする操作 (答えか, 1 つ前に戻る. 関係の無いキーは null)
 *
 * 押したままのキーで何組も答えてしまわないように, 繰り返しは見ない. 入力の欄とメニューの中,
 * 段階の画面の外で押したキーも見ない
 *
 * @param event - キーを押した event
 * @param sidesOnly - 左右のキーだけを見るか. 長い文は ↑ と ↓ で画面を動かして読むので, 答えに使わない
 */
export function keyAction(event: KeyboardEvent, sidesOnly = false): SideChoice | 'back' | null {
  if (event.defaultPrevented || event.repeat) return null
  if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return null
  const { target } = event
  if (outsideStage(target)) return null
  if (target instanceof Element && target.closest('input, select, textarea, [role=menu]'))
    return null
  if (sidesOnly && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) return null
  return event.key === 'ArrowUp' ? 'back' : (CHOICE_KEYS[event.key] ?? null)
}

/**
 * 見比べの進みか答えの短い文 (一覧に出す)
 *
 * @param view - 見比べの記録
 * @returns 文 (句点は付けない)
 */
export function sideBySideStatus(view: SideBySide): string {
  if (view.state === 'making') return '見比べるものを作っている途中'
  if (view.state === 'stopped') return '見比べるものを作れずに止まっている'
  if (view.result) {
    const index = view.models.findIndex((model) => model.bundle === view.result?.chosen)
    const name = modelNames(view.models)[index]
    return name ? `「${name}」のほうが良い` : 'どちらが良いか分からなかった'
  }
  const answered = view.pairs.filter((pair) => pair.choice !== null).length
  return `${view.pairs.length} 組のうち ${answered} 組に答えた`
}
