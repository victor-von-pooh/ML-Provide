import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { addWay } from './addWays.ts'
import { autoOpenFolds } from './folds.ts'

// 欄の中身を確かめるので, たたむ欄は出たときに開く (たたんだ形は three-columns.spec.ts で確かめる)
test.beforeEach(async ({ page }) => {
  await autoOpenFolds(page)
})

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

test('差が小さい列を言う 1 行は, 狭い画面でも広い画面でも結論のカードの次に見え, 補足の欄にも出る', async ({
  page,
}) => {
  // e2e/make_chain_result.py が作った結果を開き, 元の学習の判定に差が小さい列 (pressure) を足して返す
  // (列ごとの判定のある実験を e2e で学習すると時間がかかるため, 応答だけを差し替える)
  const work = path.resolve(import.meta.dirname, '.work')
  const id = fs.readdirSync(path.join(work, 'chain-result'))[0]
  const place = path.join(work, 'home', 'results', id)
  fs.cpSync(path.join(work, 'chain-result', id), place, { recursive: true })
  const column = {
    metric: 'mae',
    metric_name: 'MAE',
    trivial_name: 'いつも平均を返す場合',
    level: 'good',
    p_value: 0.001,
    rows: 547,
  }
  await page.route(`**/api/results/${id}`, async (route) => {
    const response = await route.fetch()
    const body = await response.json()
    body.experiment_verdict = {
      level: 'good',
      title: '比べる相手を上回りました',
      text: 'テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。列ごとの結果は次のとおりです。',
      chance: null,
      reason: null,
      split: 'test',
      rows: 547,
      p_value: 0.001,
      columns: [
        {
          ...column,
          column: 'humidity',
          value: 9.474,
          trivial_value: 12.18,
          skill: 0.222,
          small: false,
          label: '上回る',
        },
        {
          ...column,
          column: 'pressure',
          value: 4.865,
          trivial_value: 5.352,
          skill: 0.091,
          small: true,
          label: '差が小さい (9%)',
        },
      ],
    }
    await route.fulfill({ response, json: body })
  })
  try {
    await page.goto(`/results/${id}`)
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toBeVisible({ timeout: 30_000 })
    const note = page.getByRole('complementary', { name: '元の学習の差が小さい列' })
    await expect(note).toBeVisible()
    await expect(note).toHaveText('元の学習の判定: pressure は比べる相手をわずかに上回るだけです。')
    // 結論のカードのすぐ下に並ぶ (補足の欄はページの下に回る)
    // 上の欄 (最終の答えなど) が読み終わると両方が下にずれるので, 2 つの位置は同じ時点で測る
    const gap = () =>
      page.evaluate(() => {
        const card = document.querySelector('section[aria-label="結論"]')!.getBoundingClientRect()
        const line = document.querySelector('[data-small-columns]')!.getBoundingClientRect()
        return line.top - card.bottom
      })
    await expect
      .poll(async () => {
        const value = await gap()
        return value > 0 && value < 40
      })
      .toBe(true)
    // 広い画面でも, 補足の欄は詳しく見る欄の中なので, 結論の下の 1 行を出す. 補足の欄にも同じ 1 行がある
    await page.setViewportSize({ width: 1280, height: 900 })
    await expect(note).toBeVisible()
    await expect(page.getByRole('complementary', { name: 'この結果の補足' })).toContainText(
      'pressure は比べる相手をわずかに上回るだけです。',
    )
  } finally {
    fs.rmSync(place, { recursive: true, force: true })
  }
})

test('狭い画面でも実験の一覧のダイアログの表がはみ出さず, 「登録」のボタンがダイアログの中に見える', async ({
  page,
}) => {
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toBeVisible()
  // 時刻の列は出さず, 時刻は実験の場所の下に出す
  await expect(table.getByRole('columnheader', { name: '推論パッケージを作った時刻' })).toBeHidden()
  await expect(table.getByText(/^推論パッケージを作った時刻: /).first()).toBeVisible()
  // 表の幅はダイアログの中に収まる
  const box = await dialog.boundingBox()
  const tableBox = await table.boundingBox()
  expect(tableBox!.x + tableBox!.width).toBeLessThanOrEqual(box!.x + box!.width)
  // どの行の登録のボタンも, 横にはみ出さずダイアログの中にある
  const buttons = table.getByRole('button', { name: /を(登録|承知の上で登録する)$/ })
  expect(await buttons.count()).toBeGreaterThan(0)
  for (const button of await buttons.all()) {
    const place = await button.boundingBox()
    expect(place!.x + place!.width).toBeLessThanOrEqual(box!.x + box!.width)
  }
  await buttons.first().scrollIntoViewIfNeeded()
  await expect(buttons.first()).toBeInViewport()
})
