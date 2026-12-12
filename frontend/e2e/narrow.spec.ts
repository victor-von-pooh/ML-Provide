import fs from 'node:fs'
import path from 'node:path'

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

test('狭い画面でも段をつないだ結果の一覧は答えの列が潰れず, 枠の中で横にスクロールする', async ({
  page,
}) => {
  // e2e/make_chain_result.py が作った結果を, 推論の結果を置く場所にコピーして開く
  // (他のテストが見る結果の一覧を変えないよう, 終わったら消す)
  const work = path.resolve(import.meta.dirname, '.work')
  const id = fs.readdirSync(path.join(work, 'chain-result'))[0]
  const place = path.join(work, 'home', 'results', id)
  fs.cpSync(path.join(work, 'chain-result', id), place, { recursive: true })
  try {
    await page.goto(`/results/${id}`)
    const table = page
      .getByRole('table')
      .filter({ has: page.getByRole('columnheader', { name: '実際' }) })
    await expect(table).toBeVisible({ timeout: 30_000 })
    // 答えの列は「傘を持っていかない」が 1 行に収まる幅になり, 行が高くならない
    const row = table.locator('tbody tr').first()
    const date = await row.locator('td').nth(0).boundingBox()
    const answer = await row.locator('td').nth(1).boundingBox()
    expect(answer?.width).toBeGreaterThan(100)
    expect(date?.height).toBeLessThan(40)
    // 収まらない列は枠の中で横にスクロールして見る (本文は横にはみ出さない)
    const frame = table.locator('..')
    const sizes = await frame.evaluate((element) => [element.scrollWidth, element.clientWidth])
    expect(sizes[0]).toBeGreaterThan(sizes[1])
    const pageWidth = await page.evaluate(() => document.documentElement.scrollWidth)
    expect(pageWidth).toBeLessThanOrEqual(390)
    // 広い画面では全ての列が枠に収まり, 横にスクロールしない
    await page.setViewportSize({ width: 1280, height: 900 })
    await expect
      .poll(() => frame.evaluate((element) => element.scrollWidth <= element.clientWidth))
      .toBe(true)
  } finally {
    fs.rmSync(place, { recursive: true, force: true })
  }
})
