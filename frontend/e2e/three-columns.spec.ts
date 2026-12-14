import { expect, test, type Page } from '@playwright/test'

import { addWay } from './addWays.ts'
import { openFold } from './folds.ts'

// 推論パッケージの画面と結果の画面の 3 つの欄 (docs/DESIGN.md の「3 つの欄」).
// ② 調整する欄と ③ 詳しく見る欄を開かずに, ① 決める欄の操作だけで推論して結論を読めるかを確かめる
test.describe.configure({ mode: 'serial' })

const CHURN = '見本: 解約の予測 (表の分類)'

/** 解約の見本の推論パッケージを開く (無ければ見本を入れる) */
async function openChurn(page: Page) {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1, name: '推論' })).toBeVisible()
  const churn = page.getByRole('link', { name: CHURN })
  // 一覧を読み終えてから, 見本が無ければ入れる
  await expect(page.getByRole('button', { name: '推論パッケージを足す' })).toBeVisible()
  if ((await churn.count()) === 0) {
    await (await addWay(page, '見本の推論パッケージを入れる')).click()
  }
  await expect(churn).toBeVisible({ timeout: 120_000 })
  await churn.click()
  await expect(page.getByRole('heading', { level: 1 })).toContainText('解約')
}

/** 2 つのたたむ欄が, たたんだ形で出ているか */
async function expectFolded(page: Page) {
  const adjust = page.getByRole('button', { name: /^調整する/ })
  const more = page.getByRole('button', { name: /^詳しく見る/ })
  await expect(adjust).toHaveAttribute('aria-expanded', 'false')
  await expect(more).toHaveAttribute('aria-expanded', 'false')
  await expect(adjust).toContainText('既定のまま')
}

for (const width of [1600, 390]) {
  test(`幅 ${width} で、調整と詳しい欄を開かずに推論して結論を読める`, async ({ page }) => {
    test.setTimeout(180_000)
    await page.setViewportSize({ width, height: width === 390 ? 844 : 900 })
    await openChurn(page)
    // 推論パッケージの画面: ① に推論するデータと「推論する」. 説明と結果の一覧はたたんだ ③ の中
    const run = page.getByRole('region', { name: '推論する' })
    await expect(run).toBeVisible({ timeout: 30_000 })
    await expectFolded(page)
    await expect(page.getByText('この推論パッケージでの評価')).toHaveCount(0)
    await expect(page.getByRole('region', { name: '結論の決め方' })).toHaveCount(0)
    // 緑のボタンは ① の「推論する」だけ
    const greens = page.locator('button.bg-primary-bg')
    await expect(greens).toHaveCount(1)
    await expect(greens).toHaveText('推論する')
    await run.getByRole('button', { name: /見本の新しいデータ/ }).click()
    const submit = run.getByRole('button', { name: '推論する' })
    await expect(submit).toBeEnabled()
    // 狭い画面でも押せる所が画面の幅に収まる
    const box = await submit.boundingBox()
    expect(box && box.x >= 0 && box.x + box.width <= width).toBeTruthy()
    await submit.click()

    // 結果の画面: 結論と理由が ① に出て, 前提と表はたたんだ欄の中
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toBeVisible({ timeout: 60_000 })
    await expect(conclusion.locator('[data-verdict]')).toBeVisible()
    await expectFolded(page)
    await expect(page.getByRole('region', { name: '詳しく', exact: true })).toHaveCount(0)
    await expect(page.locator('button.bg-primary-bg')).toHaveCount(0)
    const conclusionBox = await conclusion.boundingBox()
    expect(conclusionBox && conclusionBox.x + conclusionBox.width <= width).toBeTruthy()

    // 開くと, ② に前提と決め直し, ③ に表と補足の欄が出る
    await openFold(page, '調整する')
    await expect(page.getByRole('region', { name: '意思決定 (だから何をするか)' })).toBeVisible()
    await openFold(page, '詳しく見る')
    await expect(page.getByRole('region', { name: '詳しく', exact: true })).toBeVisible()
    await expect(page.getByRole('complementary', { name: 'この結果の補足' })).toBeVisible()
  })
}

test('調整する欄で変えた項目の数をたたんだ行に出し、変えた値で推論する', async ({ page }) => {
  test.setTimeout(120_000)
  await openChurn(page)
  await openFold(page, '調整する')
  const adjust = page.getByRole('button', { name: /^調整する/ })
  await expect(adjust).toContainText('既定のまま')
  // 結論の決め方の陽性のクラスを外すと 1 項目を変えた形になる
  await page.getByLabel('陽性のクラス').selectOption('')
  await expect(adjust).toContainText('1 項目を変えた')
  // たたんでも値は残り, 数も出たまま
  await adjust.click()
  await expect(adjust).toHaveAttribute('aria-expanded', 'false')
  await expect(adjust).toContainText('1 項目を変えた')
  await page.getByRole('button', { name: /見本の新しいデータ/ }).click()
  await page
    .getByRole('region', { name: '推論する' })
    .getByRole('button', { name: '推論する' })
    .click()
  await expect(page.getByRole('region', { name: '結論', exact: true })).toBeVisible({
    timeout: 60_000,
  })
  // 陽性のクラスを外したので, 結論は最も多いクラスの判断
  await expect(page.getByRole('region', { name: '結論', exact: true })).not.toContainText(
    '「解約」と判断した',
  )
})
