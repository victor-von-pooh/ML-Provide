import { expect, test } from '@playwright/test'

// md (768px) より狭い画面. 左の欄を隠し, 上部のバーの移動のメニューで移る
test.use({ viewport: { width: 390, height: 844 } })

test('狭い画面では左の欄を畳んで本文を幅いっぱいに使い, 移動のメニューで移れる', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1, name: '推論' })).toBeVisible()
  // 左の欄は隠れ, 移動の navigation は閉じたメニューの中なので見えない
  await expect(page.getByRole('navigation', { name: '移動' })).toBeHidden()
  // 本文は画面の幅をほぼ全て使う (左の欄を出したままだと main は 166px で, 余白を除くと 100px ほどしか残らない)
  const main = await page.getByRole('main').boundingBox()
  expect(main?.width).toBeGreaterThanOrEqual(380)

  // キーボードで開くと最初の項目へフォーカスが移り, Tab で次の項目へ移る
  const button = page.getByRole('button', { name: '移動のメニューを開く' })
  await button.focus()
  await page.keyboard.press('Enter')
  const menu = page.getByRole('navigation', { name: '移動' })
  await expect(menu).toBeVisible()
  await expect(menu.getByRole('link', { name: '推論パッケージ' })).toHaveAttribute(
    'aria-current',
    'page',
  )
  await expect(menu.getByRole('link', { name: '推論パッケージ' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(menu.getByRole('link', { name: '結果' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/\/results$/)
  await expect(menu).toBeHidden()
  // 選んで閉じたら本文へフォーカスが移る
  await expect(page.getByRole('main')).toBeFocused()

  // マウスで開いても Esc で閉じてボタンへ戻る
  await page.getByRole('button', { name: '移動のメニューを開く' }).click()
  await expect(menu).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(menu).toBeHidden()
  await expect(page.getByRole('button', { name: '移動のメニューを開く' })).toBeFocused()

  // 戻ると閉じる
  await page.getByRole('button', { name: '移動のメニューを開く' }).click()
  await expect(menu).toBeVisible()
  await page.goBack()
  await expect(page).toHaveURL(/127\.0\.0\.1:\d+\/$/)
  await expect(menu).toBeHidden()
})
