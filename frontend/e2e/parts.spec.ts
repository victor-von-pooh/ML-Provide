import { expect, test } from '@playwright/test'

import { addWay } from './addWays.ts'
import { autoOpenFolds } from './folds.ts'

// 欄の中身を確かめるので, たたむ欄は出たときに開く (たたんだ形は three-columns.spec.ts で確かめる)
test.beforeEach(async ({ page }) => {
  await autoOpenFolds(page)
})

// ML-Studio の共通の部品 (R12): 見出し, 欄の区域, ダイアログの focus と閉じ方, 開けない物, 知らないパス
test('画面の頭の見出しは段階の名前で, ダイアログは欄に focus を置いて閉じると戻る', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('推論')
  await expect(page.getByRole('region', { name: '推論パッケージ' })).toBeVisible()

  // 開くとパスの欄に focus があり, Esc で閉じると押したボタンに戻る
  const byPath = await addWay(page, '場所で登録')
  await byPath.click()
  const picker = page.getByRole('dialog', { name: '推論パッケージを場所で登録' })
  await expect(picker.getByLabel('パス', { exact: true })).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(picker).toHaveCount(0)
  await expect(byPath).toBeFocused()

  // 推論パッケージを作るダイアログは名前の欄に focus を置き, 枠の外 (背景) を押しても閉じる
  const create = await addWay(page, '学習の結果から作る')
  await create.click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await expect(dialog.getByLabel('名前', { exact: true })).toBeFocused()
  await page.mouse.click(5, 5)
  await expect(dialog).toHaveCount(0)
  await expect(create).toBeFocused()

  // 下の画面はパンくずの頭に段階の名前のリンクを置く
  await page.goto('/results')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('結果')
  const crumbs = page.getByRole('navigation', { name: 'パンくず' })
  await crumbs.getByRole('link', { name: '推論' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('推論')

  // 開けない推論パッケージは「推論パッケージを開けません」と, API の見つからない物の文
  await page.goto('/bundles/000000000000')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('推論パッケージを開けません')
  await expect(page.getByText('推論パッケージ 000000000000 が見つかりません')).toBeVisible()

  // 知らないパスは「ページが見つかりません」と段階の頭へのリンク
  await page.goto('/nowhere')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('推論')
  await expect(page.getByRole('heading', { name: 'ページが見つかりません' })).toBeVisible()
  await page.getByRole('link', { name: '推論パッケージの一覧へ戻る' }).click()
  await expect(page.getByRole('region', { name: '推論パッケージ' })).toBeVisible()
})
