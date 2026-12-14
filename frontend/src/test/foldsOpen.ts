// テストで, たたむ欄 (Fold) を開いた形で描く差し替え. 欄の中身を確かめるテストのため.
// たたんだ形と ① 決める欄の並びは, 差し替えないテスト (*.folds.test.tsx) で確かめる
import { createElement, type ComponentProps } from 'react'

type Common = typeof import('../components/common')

/**
 * components/common の `Fold` を, 初めから開いた形にしたモジュールを返す
 *
 * @param importOriginal - vi.mock が渡す元のモジュールの読み込み
 */
export async function foldsOpen(importOriginal: () => Promise<unknown>): Promise<Common> {
  const actual = (await importOriginal()) as Common
  return {
    ...actual,
    Fold: (props: ComponentProps<Common['Fold']>) =>
      createElement(actual.Fold, { ...props, defaultOpen: true }),
  }
}
