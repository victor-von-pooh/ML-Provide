import fs from 'node:fs'
import path from 'node:path'

import { expect, test, type APIRequestContext, type Page } from '@playwright/test'

import { addWay } from './addWays.ts'
import { autoOpenFolds } from './folds.ts'

// 欄の中身を確かめるので, たたむ欄は出たときに開く (たたんだ形は three-columns.spec.ts で確かめる)
test.beforeEach(async ({ page }) => {
  await autoOpenFolds(page)
})

test.describe.configure({ mode: 'serial' })

/**
 * 分類の結果の画面の「詳しく」に畳んだ項目を全て開く (予測の内訳, 予測と判断の表, 決め直し,
 * 結論の決め方など. 結果が届くまで待つ)
 */
async function openMore(page: Page) {
  const more = page.getByRole('region', { name: '詳しく', exact: true })
  await expect(more).toBeVisible({ timeout: 30_000 })
  for (const item of await more.locator(':scope > details').all()) {
    if (!(await item.evaluate((element) => (element as HTMLDetailsElement).open)))
      await item.locator(':scope > summary').click()
  }
}

test('一覧は足すボタンが 1 つで, 空なら足し方を説明と並べ, 入れた後は行の全体で推論パッケージを開く', async ({
  page,
}) => {
  test.setTimeout(150_000)
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1, name: '推論' })).toBeVisible()
  // 推論パッケージが無いので, 足し方を開いて並べ, 作るボタンだけが緑
  await expect(page.getByRole('heading', { name: '推論パッケージがありません' })).toBeVisible()
  const toggle = page.getByRole('button', { name: '推論パッケージを足す' })
  await expect(toggle).toHaveCount(1)
  await expect(toggle).toHaveAttribute('aria-expanded', 'true')
  const ways = page.getByRole('list', { name: '推論パッケージの足し方' }).getByRole('button')
  await expect(ways).toHaveCount(4)
  const greens = page.locator('button.bg-primary-bg')
  await expect(greens).toHaveCount(1)
  await expect(greens).toHaveText('学習の結果から作る')
  await expect(greens).toHaveAccessibleDescription(
    'モデルの定義、データセット、学習した実験を選んで作る。',
  )
  await expect(page.getByRole('complementary', { name: 'この画面の補足' })).toBeVisible()
  // 見本を入れると行を選ぶ段になり, 緑のボタンは無い
  await (await addWay(page, '見本の推論パッケージを入れる')).click()
  await expect(page.getByText(/^登録した推論パッケージは \d+ 個。$/)).toBeVisible({
    timeout: 120_000,
  })
  await expect(page.getByText('全て読める')).toBeVisible()
  await expect(greens).toHaveCount(0)
  // 開き直すと, 一覧があるので足し方は閉じている
  await page.reload()
  const churn = page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' })
  await expect(churn).toBeVisible()
  await expect(toggle).toHaveAttribute('aria-expanded', 'false')
  await expect(page.getByRole('list', { name: '推論パッケージの足し方' })).toHaveCount(0)
  // 幅 390 でも名前は 1 行目に出て, 2 行目 (種類など) を押しても推論パッケージの画面が開く
  await page.setViewportSize({ width: 390, height: 844 })
  const name = churn.locator('span').first()
  const detail = churn.locator('span').nth(1)
  await expect(name).toHaveText('見本: 解約の予測 (表の分類)')
  await expect(churn).toHaveAccessibleDescription(/ ・ .* に登録$/)
  const nameBox = await name.boundingBox()
  const detailBox = await detail.boundingBox()
  expect(nameBox && detailBox && nameBox.y < detailBox.y).toBeTruthy()
  await detail.click()
  await expect(page.getByText('この推論パッケージでの評価')).toBeVisible()
  await page.setViewportSize({ width: 1600, height: 900 })
})

test('見本の推論パッケージを入れ, 見本の新しいデータを推論して結論を出し直す', async ({ page }) => {
  // 見本はその場で学習するので, 遅い CI でも足りるように長めに待つ
  test.setTimeout(150_000)
  await page.goto('/')
  await (await addWay(page, '見本の推論パッケージを入れる')).click()
  const churn = page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' })
  await expect(churn).toBeVisible({ timeout: 120_000 })

  // 推論パッケージの説明と, 見本の新しいデータでの推論
  await churn.click()
  await expect(page.getByText('この推論パッケージでの評価')).toBeVisible()
  await page.getByRole('button', { name: /見本の新しいデータ/ }).click()
  // 既定の決め方は陽性のクラス (解約) と確率 0.4
  await expect(page.getByLabel('陽性のクラス')).toHaveValue('解約')
  await page.getByRole('button', { name: '推論する' }).click()

  // 結論の文と内訳 (分類の結果は「詳しく」の中)
  await openMore(page)
  await expect(page.getByText('50 件のうち 50 件を予測')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByRole('list', { name: '判断の内訳' })).toContainText('解約')
  // 問題につないでいない結果の「この問題」は無し
  await expect(page.getByRole('heading', { name: 'この問題' })).toHaveCount(0)

  // 確信の下限に変えて出し直すと, 保留が出る
  await page.getByLabel('陽性のクラス').selectOption('')
  await page.getByLabel(/信頼度の下限/).fill('0.99')
  await page.getByRole('button', { name: '出し直す' }).click()
  await expect(page.getByRole('list', { name: '判断の内訳' })).toContainText('保留')
  await expect(page.getByRole('heading', { name: '結論の決め方' })).toHaveCount(1)

  // 判断で絞った表
  await page.getByLabel('判断で絞る').selectOption('保留')
  await expect(page.getByRole('table', { name: '予測と判断の表' })).toContainText('保留')

  // 列の重要度 (前処理で落とす id は 0)
  await page.getByRole('button', { name: '求める', exact: true }).click()
  const effects = page.getByRole('list', { name: '列の重要度' })
  await expect(effects).toContainText('months', { timeout: 30_000 })
  await expect(effects.getByRole('listitem').filter({ hasText: /^id/ })).toContainText('0.000')

  // 表で選んだ 1 行の理由 (前処理で落とす id は効かない)
  await page.getByLabel('判断で絞る').selectOption('')
  await page.getByRole('button', { name: '0 行目の予測の理由', exact: true }).click()
  const reason = page.getByRole('list', { name: '列ごとの重要度' })
  await expect(reason).toContainText('months', { timeout: 30_000 })
  await expect(reason.getByRole('listitem').filter({ hasText: /^id/ })).toContainText('0.000')
  await expect(page.getByLabel('行の番号')).toHaveValue('0')
})

test('推論するデータのダイアログで, パスを打って移動と Enter を押してもダイアログが閉じず, 外の推論のフォームが送られず, そのディレクトリが開く', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  await expect(page.getByText('この推論パッケージでの評価')).toBeVisible()
  // 画面が読み直されたか (目印が消える) と, 推論の要求が出たかを見る
  await page.evaluate(() => Object.assign(window, { marker: 1 }))
  // POST とページ移動の要求
  const posts: string[] = []
  page.on('request', (request) => {
    if (request.method() === 'POST' || request.isNavigationRequest()) posts.push(request.url())
  })
  const url = page.url()
  await page.getByRole('button', { name: '選ぶ' }).first().click()
  const dialog = page.getByRole('dialog')
  const field = dialog.getByLabel('パス', { exact: true })
  const here = path.resolve('e2e')

  // 移動のボタン
  await field.fill(here)
  await dialog.getByRole('button', { name: '移動' }).click()
  await expect(dialog.getByRole('list', { name: 'フォルダの中身' })).toContainText(
    'provide.spec.ts',
  )
  await expect(dialog.getByText(here, { exact: true })).toBeVisible()

  // Enter. 別のディレクトリ (上) を打つと, 一覧が替わる
  await field.fill(path.dirname(here))
  await field.press('Enter')
  await expect(dialog.getByRole('list', { name: 'フォルダの中身' })).toContainText('e2e')
  await expect(dialog.getByText(path.dirname(here), { exact: true })).toBeVisible()

  // 否定: ダイアログは閉じず, 画面は読み直されず, 外のフォームは送られていない
  await expect(dialog).toBeVisible()
  expect(page.url()).toBe(url)
  expect(await page.evaluate(() => (window as unknown as { marker?: number }).marker)).toBe(1)
  expect(posts).toEqual([])
})

test('文の見本に文を書いて推論する', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: レビューの分類 (文)' }).click()
  await page.getByLabel('文を書く').check()
  await page.getByLabel('推論する文 (1 行に 1 つ)').fill('本体は最高でした。\n配送はひどい。')
  await page.getByRole('button', { name: '推論する' }).click()
  await openMore(page)
  await expect(page.getByText('2 件のうち 2 件を予測')).toBeVisible({ timeout: 30_000 })
  const table = page.getByRole('table', { name: '予測と判断の表' })
  await expect(table).toContainText('本体は最高でした。')
  await expect(table.getByRole('row').nth(1)).toContainText('良い')
  await expect(table.getByRole('row').nth(2)).toContainText('悪い')
})

test('図形の領域の見本で, 見本の新しい画像の領域を値の名前で見る', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 図形の領域 (画像の領域の分割)' }).click()
  await expect(page.getByText(/値ごとの名前 0: 背景, 1: 円, 2: 四角/)).toBeVisible()
  await expect(
    page.getByText(/この推論パッケージの出力は領域なので、結論は推論した件数だけ。/),
  ).toBeVisible()
  await expect(page.getByRole('button', { name: /見本の過去のデータ/ })).toHaveCount(0)
  await page
    .getByRole('button', { name: '見本の新しいデータ (画像を並べたフォルダ) を使う' })
    .click()
  await page.getByRole('button', { name: '推論する' }).click()
  // 結果の内訳, 表, 種類のカードは「詳しく」の中
  await openMore(page)
  await expect(page.getByText('6 件のうち 6 件を推論')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByRole('heading', { name: '1 件の出力 (領域)' })).toBeVisible()
  await expect(page.getByRole('img', { name: /^領域/ })).toBeVisible()
  await expect(page.getByRole('list', { name: '領域の番号ごとの画素' })).toContainText(
    /\((背景|円|四角)\)/,
  )
})

test('回帰の見本は値の区分と店ごとにまとめる', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 来店数の予測 (表の回帰)' }).click()
  await page.getByRole('button', { name: /見本の新しいデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  // 量の結果も, 内訳とまとめる列の表は「詳しく」の中
  await expect(page.getByText(/^予測の平均は /)).toBeVisible({ timeout: 30_000 })
  await openMore(page)
  await expect(page.getByText(/予測の合計/)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'shop ごと' })).toBeVisible()
  await expect(page.getByRole('table', { name: /まとめる列の値ごと/ })).toContainText('本店')
})

test('時系列の見本で何期も先まで予測する', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' }).click()
  await page.getByRole('button', { name: /見本の新しいデータ/ }).click()
  await page.getByLabel(/何期も先まで予測する/).check()
  await page.getByRole('button', { name: '推論する' }).click()
  await openMore(page)
  await expect(page.getByText('14 件のうち 14 件を予測')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/何期も先の予測/)).toBeVisible()
  const table = page.getByRole('table', { name: '予測と判断の表' })
  await expect(table.getByRole('columnheader', { name: '何期先' })).toBeVisible()
})

test('解約の見本で, 過去のデータを既定の意思決定で推論しかバックテストする', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  // 既定の意思決定 (対象を選ぶ) が入っている
  await expect(page.getByLabel('型', { exact: true })).toHaveValue('select')
  await page.getByRole('button', { name: /見本の過去のデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  // 結論のカードは選ぶ件数の 1 文. 意思決定の文と前提は「詳しく」の決め直しの中
  await expect(page.getByText('300 件のうち 10 件を選ぶ。', { exact: true })).toBeVisible({
    timeout: 30_000,
  })
  // 前提を変えて試す: 件数の上限を絞ると結論の 1 文が替わり, 戻すと元の文に戻る
  const trial = page.getByRole('region', { name: '前提を変えて試す' })
  await trial.getByRole('slider', { name: '行動する件数の上限' }).fill('4')
  const conclusion = page.getByRole('region', { name: '結論', exact: true })
  await expect(conclusion).toContainText('300 件のうち 4 件を選ぶ。')
  await expect(conclusion).toContainText(
    '前提を変えて試した結論。試しただけで、問題の設定はまだ変えていない。',
  )
  // 書き出した 1 枚に, 試した結論と根拠と前提が入る
  const sheetTab = page.waitForEvent('popup')
  await page.getByRole('button', { name: '1 枚に書き出す' }).click()
  const sheet = await sheetTab
  await expect(sheet.locator('[data-conclusion]')).toHaveText('300 件のうち 4 件を選ぶ。')
  await expect(sheet.getByRole('region', { name: '根拠' })).toBeVisible()
  await expect(sheet.getByRole('region', { name: '前提' })).toContainText('試した値')
  await sheet.close()
  await trial.getByRole('button', { name: '元に戻す' }).click()
  await expect(conclusion).toContainText('300 件のうち 10 件を選ぶ。')
  await expect(conclusion).not.toContainText('前提を変えて試した結論')
  await openMore(page)
  await expect(page.getByText(/効果が当たりの確率に比例することは仮定/)).toBeVisible()

  // たどり直すと, 方針ごとの実際の得が出る
  await page.getByRole('button', { name: '過去のデータでバックテストする' }).click()
  await expect(page.getByRole('region', { name: 'バックテスト' })).toContainText('この方針', {
    timeout: 30_000,
  })

  // 振り分けに決め直すと, たどり直しは消える
  await page.getByLabel('型', { exact: true }).selectOption('triage')
  await page.getByLabel('陽性クラス (行動の対象)').selectOption('解約')
  await page.getByLabel('当たりを見逃す損').fill('9')
  await page.getByLabel('外れを回す損 (空振り)').fill('1')
  await page.getByRole('button', { name: '決め直す' }).click()
  await expect(page.getByText(/以上を回すこと/)).toBeVisible({ timeout: 30_000 })
  await expect(page.getByRole('region', { name: 'バックテスト' })).toHaveCount(0)
})

test('同じ入力の結果を結果と推論パッケージの画面で選んで比べ, 違う意思決定を目立たせ, 比べられない組は理由を出す', async ({
  page,
}) => {
  // 前のテストで振り分けに決め直した結果と, 既定の意思決定 (対象を選ぶ) の結果
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  await page.getByRole('button', { name: /見本の過去のデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  await expect(page.getByText('300 件のうち 10 件を選ぶ。', { exact: true })).toBeVisible({
    timeout: 30_000,
  })
  await openMore(page)

  const toResults = () =>
    page.getByRole('navigation', { name: '移動' }).getByRole('link', { name: '結果' }).click()
  const compare = page.getByRole('button', { name: /選んだ結果を比べる/ })
  await toResults()
  const past = page
    .getByRole('listitem')
    .filter({ hasText: '解約の予測' })
    .filter({ hasText: 'past.csv' })
  await expect(past).toHaveCount(2)
  await expect(compare).toBeDisabled()
  for (const item of await past.all()) await item.getByRole('checkbox').check()
  await compare.click()
  await expect(page.getByRole('heading', { name: '結果どうしの比べ' })).toBeVisible()
  const kind = page.getByRole('row').filter({ has: page.getByRole('rowheader', { name: /^型/ }) })
  await expect(kind).toContainText('違う')
  await expect(kind).toContainText('対象を選ぶ')
  await expect(kind).toContainText('振り分ける')

  // 違う行だけに絞ると, 同じ推論パッケージの行は消える
  await page.getByLabel('違う行だけを出す').check()
  await expect(page.getByRole('rowheader', { name: '推論パッケージ', exact: true })).toHaveCount(0)
  await expect(kind).toBeVisible()

  // 推論パッケージの画面の結果の一覧からも, 同じく選んで比べる
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  const own = page.getByRole('listitem').filter({ hasText: 'past.csv' })
  await expect(own).toHaveCount(2)
  await expect(compare).toBeDisabled()
  for (const item of await own.all()) await item.getByRole('checkbox').check()
  await compare.click()
  await expect(page.getByRole('heading', { name: '結果どうしの比べ' })).toBeVisible()
  await expect(kind).toContainText('違う')

  // 推論パッケージも入力も違う組は理由を出す
  await toResults()
  await past.first().getByRole('checkbox').check()
  await page
    .getByRole('listitem')
    .filter({ hasText: '来店数の予測' })
    .first()
    .getByRole('checkbox')
    .check()
  await compare.click()
  await expect(page.getByText(/推論パッケージも入力も違う結果は比べられません/)).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('解約の見本の過去のデータで, 予測誤差を確かめて推論パッケージに反映し, 元に戻す', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  await expect(page.getByText(/検証用の分割 の [\d,]+ 行で測った/)).toBeVisible()
  await page.getByRole('button', { name: /見本の過去のデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  await expect(page.getByText('300 件のうち 10 件を選ぶ。', { exact: true })).toBeVisible({
    timeout: 30_000,
  })
  await openMore(page)

  // 分類の推論パッケージは予測誤差を種類ごとに分けない (確率の当たり具合だけ)
  await expect(page.getByLabel(/予測誤差を分ける列/)).toHaveCount(0)

  // 確かめるだけでは推論パッケージは変わらない
  const status = page.getByRole('status', { name: '予測誤差の確認の状態' })
  await page.getByRole('button', { name: '確認する' }).click()
  const found = page.getByRole('list', { name: '予測誤差の確認の結果' })
  await expect(found).toContainText(
    /300 行で、確率と実際に当たった割合のずれは平均 [\d.]+ ポイント/,
    {
      timeout: 30_000,
    },
  )
  await expect(status).toContainText('推論パッケージは変えていない')

  // 確認して反映すると, もう一度確かめた結果に替わる
  page.once('dialog', (dialog) => dialog.accept())
  await page.getByRole('button', { name: '推論パッケージに反映する' }).click()
  await expect(status).toContainText('推論パッケージに反映した', { timeout: 30_000 })
  await page.getByRole('button', { name: '確認する' }).click()
  await expect(status).toContainText('推論パッケージは変えていない', { timeout: 30_000 })
  await expect(found).toContainText('記録したときは')

  // 推論パッケージの画面で, 作ったときの記録に戻す
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).first().click()
  await expect(page.getByText(/測り直した実績 \(.+\) の 300 行で測った/)).toBeVisible()
  page.once('dialog', (dialog) => dialog.accept())
  await page.getByRole('button', { name: '予測誤差を作ったときの記録に戻す' }).click()
  await expect(page.getByText(/検証用の分割 の [\d,]+ 行で測った/)).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByRole('button', { name: '予測誤差を作ったときの記録に戻す' })).toHaveCount(
    0,
  )
})

test('日々の売上の見本の過去のデータで, 7 期先までの予測誤差を確かめる', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' }).click()
  await page.getByRole('button', { name: /見本の過去のデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  await openMore(page)
  await expect(page.getByRole('heading', { name: /予測誤差の確認/ })).toBeVisible({
    timeout: 30_000,
  })

  // 段の数だけ書いて時刻の列を外すと, 確かめられない
  await page.getByLabel(/何期先まで/).fill('7')
  await expect(page.getByLabel('予測を始める時刻の列')).toHaveValue('date')
  await page.getByLabel('予測を始める時刻の列').selectOption('')
  await expect(page.getByText('何期も先の予測誤差には、時刻の列を選ぶ。')).toBeVisible()
  await page.getByLabel('予測を始める時刻の列').selectOption('date')
  await page.getByRole('button', { name: '確認する' }).click()
  // 結果の文は ML-Inference が決めるのでコピーせず, 結果の項目が出たことを見る
  await expect(
    page.getByRole('list', { name: '予測誤差の確認の結果' }).getByRole('listitem').first(),
  ).toBeVisible({ timeout: 60_000 })

  // 時刻の列を変えると前の結果は消え, 保存できない. 日時に読めない列はエラー
  await page.getByLabel('予測を始める時刻の列').selectOption('shop')
  await expect(page.getByRole('list', { name: '予測誤差の確認の結果' })).toHaveCount(0)
  await expect(page.getByRole('button', { name: '推論パッケージに反映する' })).toHaveCount(0)
  await page.getByRole('button', { name: '確認する' }).click()
  await expect(page.getByRole('alert').first()).toBeVisible({ timeout: 60_000 })
  await page.getByLabel('予測を始める時刻の列').selectOption('date')
  await page.getByRole('button', { name: '確認する' }).click()
  await expect(
    page.getByRole('list', { name: '予測誤差の確認の結果' }).getByRole('listitem').first(),
  ).toBeVisible({ timeout: 60_000 })

  // 反映すると, 推論パッケージの画面に段ごとに測ったことが出る
  page.once('dialog', (dialog) => dialog.accept())
  await page.getByRole('button', { name: '推論パッケージに反映する' }).click()
  await expect(page.getByRole('status', { name: '予測誤差の確認の状態' })).toContainText(
    '推論パッケージに反映した',
    { timeout: 60_000 },
  )
  await page
    .getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' })
    .first()
    .click()
  await expect(page.getByText(/何期も先の予測誤差は 7 期先まで期ごと/)).toBeVisible()
})

test('日々の売上の見本に問題の設定をつなぐと, 損得, 根拠, 今のやり方が既定になり, ガードレール指標を数える', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' }).click()
  // 推論パッケージの既定値 (欠品 3, 余り 1)
  const under = page.getByLabel('1 単位足りないときの損 (欠品の利益など)')
  await expect(under).toHaveValue('3')

  // つなぐと, 問題の設定の損得と根拠
  await page
    .getByLabel('問題 (problem.yaml か、それが入ったフォルダ)')
    .fill(path.resolve(import.meta.dirname, '.work', 'problem'))
  await page.getByRole('button', { name: 'つなぐ', exact: true }).click()
  await expect(page.getByRole('heading', { name: '問題: 総菜の問題' })).toBeVisible()
  await expect(page.getByText('損得の根拠: 欠品は粗利 200 円、廃棄は原価 150 円')).toBeVisible()
  await expect(under).toHaveValue('200')
  await expect(page.getByText(/問題「総菜の問題」の損得/)).toBeVisible()
  // 今のやり方は列を足さずに, 問題の設定の決まり (7 期前) で比べる
  await expect(
    page.getByText('空なので、問題の今のやり方 (7 期前の値と同じ量) で比べる。'),
  ).toBeVisible()

  // その値で推論し, 今のやり方の列の無い過去のデータでたどり直せる
  await page.getByRole('button', { name: /見本の過去のデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  // 店ごとに先を予測する問題なので, 結論の頭は店ごとの最も新しい日の答え
  await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
    'shop ごとに最も新しい行の答え',
    { timeout: 30_000 },
  )
  // つないだ問題は右の補足の欄の「この問題」に表示 (単独では問題の設定の段階へ移るボタンは無し)
  const side = page.getByRole('complementary', { name: 'この結果の補足' })
  await expect(side.getByRole('heading', { name: 'この問題' })).toBeVisible()
  await expect(side).toContainText('総菜の問題')
  await expect(side.getByRole('button', { name: '問題の設定を開く' })).toHaveCount(0)
  await openMore(page)
  await page.getByRole('button', { name: '過去のデータでバックテストする' }).click()
  const replay = page.getByRole('region', { name: 'バックテスト' })
  await expect(replay).toContainText('今のやり方', { timeout: 30_000 })
  await expect(replay).toContainText('7 期前の値と同じ量')
  // 問題の設定の守る指標 (欠品の率を 1 割以下) を, この方針の行動で数えて % で並べる
  const guard = replay.getByRole('group', { name: 'ガードレール指標' })
  await expect(guard).toContainText('ガードレール指標「欠品の率」 (足りなかった行の割合)')
  await expect(guard).toContainText('10 % 以下')
  await expect(guard).toContainText(/達成|未達/)
  await expect(guard).not.toContainText('shortage_rate')
  await expect(replay).toContainText(
    /ガードレール指標「欠品の率」\(足りなかった行の割合\) はこの方針で [\d.]+ %/,
  )

  // 外すと推論パッケージの既定値に戻る
  await page
    .getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' })
    .first()
    .click()
  await page.getByRole('button', { name: 'つなぎを外す' }).click()
  await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()
  await expect(under).toHaveValue('3')
})

test('役割が列の予測でない問題の設定はつなぐとまだ扱わないと出し, 既定は推論パッケージのまま', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 日々の売上の予測 (時系列、先の予測)' }).click()
  // 前のテストがつないだままでも, 外してから始める (テストの順に依らない)
  const unlink = page.getByRole('button', { name: 'つなぎを外す' })
  const field = page.getByLabel('問題 (problem.yaml か、それが入ったフォルダ)')
  await expect(unlink.or(field)).toBeVisible()
  if (await unlink.isVisible()) await unlink.click()
  const under = page.getByLabel('1 単位足りないときの損 (欠品の利益など)')
  await expect(under).toHaveValue('3')

  await field.fill(path.resolve(import.meta.dirname, '.work', 'problem-generate'))
  await page.getByRole('button', { name: 'つなぐ', exact: true }).click()
  await expect(page.getByRole('heading', { name: '問題: 総菜の問題' })).toBeVisible()
  await expect(page.getByText('役割: 生成する、正解の種類は画像')).toBeVisible()
  await expect(page.getByText(/推論の結論はまだ扱いません/).first()).toBeVisible()
  await expect(under).toHaveValue('3')

  await page.getByRole('button', { name: 'つなぎを外す' }).click()
  await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()
})

test('効果を確率の差で渡すと, 向きの欄が出て, 無作為の試験で確かめると書く', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: '見本: 解約の予測 (表の分類)' }).click()
  await expect(page.getByLabel(/効果の向き/)).toHaveCount(0)
  await page.getByLabel(/効果の渡し方/).selectOption('uplift')
  await page.getByLabel(/^行動の効果 \(/).fill('-0.1')
  await page.getByLabel(/効果の向き/).selectOption('reduce')
  await page.getByRole('button', { name: /見本の新しいデータ/ }).click()
  await page.getByRole('button', { name: '推論する' }).click()
  await openMore(page)
  await expect(page.getByText(/しないときの当たりの確率の見積もり/)).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByText(/行動を無作為に割り当てた試験で確認する/)).toBeVisible()
})

test('バージョン 3 の領域の推論パッケージは, 結論の決め方を出さずに件数と 1 件の領域を見せる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'v3')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'mask')) }
  try {
    // 推論パッケージの画面: 役割と出力, 正解の出どころの注意, 決め方と意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/番号ごとの名前 0: 背景, 1: 物/)).toBeVisible()
    await expect(page.getByText('今ある処理の出力 (今の判定)', { exact: false })).toBeVisible()
    await expect(page.getByRole('note', { name: '推論パッケージの注意' })).toContainText(
      'その処理を超えられません',
    )
    await expect(
      page.getByText(/この推論パッケージの出力は領域なので、結論は推論した件数だけ。/),
    ).toBeVisible()
    await expect(page.getByRole('region', { name: '結論の決め方' })).toHaveCount(0)
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)

    // 推論すると件数だけの結論と, 1 件の領域
    await page.getByLabel(/推論するデータ/).fill(path.join(root, 'new.csv'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('6 件のうち 5 件を推論 (1 件は推論できず)')).toBeVisible({
      timeout: 30_000,
    })
    await expect(page.getByRole('note', { name: '推論パッケージの注意' })).toContainText(
      '今の判定 の出力',
    )
    await expect(page.getByRole('heading', { name: '結論の決め方' })).toHaveCount(0)
    await expect(page.getByRole('heading', { name: '意思決定' })).toHaveCount(0)
    await expect(page.getByRole('heading', { name: '1 件の出力 (領域)' })).toBeVisible()
    await expect(page.getByRole('img', { name: /^領域/ })).toBeVisible()
    await expect(page.getByRole('list', { name: '領域の番号ごとの画素' })).toContainText('(物)')
    await expect(page.getByLabel('行 (#)')).toHaveValue('0')

    // 表の「見る」で行を選ぶ (推論しなかった行には無い)
    const table = page.getByRole('table', { name: '予測と判断の表' })
    await expect(table.getByRole('row').nth(3).getByRole('button', { name: '見る' })).toHaveCount(0)
    await table.getByRole('row').nth(4).getByRole('button', { name: '見る' }).click()
    await expect(page.getByLabel('行 (#)')).toHaveValue('3')
    await expect(page.getByRole('link', { name: '.npy' })).toHaveAttribute(
      'href',
      /artifacts\/3\/file$/,
    )
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('バージョン 3 のベクトルの推論パッケージは最初の値を見せ, 登録簿に無い手順は起動の設定を案内する', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'v3')
  const id = await registerFresh(page.request, path.join(root, 'vector'))
  const file = path.join(root, 'later', 'inference.yaml')
  const original = fs.readFileSync(file)
  let laterId = ''
  try {
    await page.goto(`/bundles/${id}`)
    await expect(page.getByText('クラスタリング', { exact: true })).toBeVisible()
    await page.getByLabel(/推論するデータ/).fill(path.join(root, 'new.csv'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByRole('heading', { name: '1 件の出力 (ベクトル)' })).toBeVisible({
      timeout: 30_000,
    })
    await expect(page.getByText(/形 \(5\)/)).toBeVisible()
    await expect(page.getByLabel('最初の値')).toBeVisible()

    // 登録した後に手順が登録簿に無いものに変わった推論パッケージ
    laterId = await registerFresh(page.request, path.join(root, 'later'))
    fs.copyFileSync(path.join(root, 'later-inference.yaml'), file)
    await page.goto(`/bundles/${laterId}`)
    await expect(page.getByText(/手順 my_sampler は登録簿にありません/)).toBeVisible()
    await expect(page.getByText(/ML_PROVIDE_PROCEDURES/)).toBeVisible()
  } finally {
    // 書き換えた inference.yaml と登録を元に戻す (やり直しても同じに動くように)
    fs.writeFileSync(file, original)
    await page.request.delete(`/api/bundles/${id}`)
    if (laterId) await page.request.delete(`/api/bundles/${laterId}`)
  }
})

test('起動の設定で読んだ自作の部品の推論パッケージを推論し, 登録されていない部品は起動の設定を案内する', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'v3')

  // 起動の設定 (ML_PROVIDE_UNITS) で読んだモジュールと部品
  const info = (await (await page.request.get('/api/info')).json()) as {
    unit_modules: { name: string; units: string[] }[]
  }
  expect(info.unit_modules).toEqual([
    { name: 'e2e_units', units: ['e2e.Twice'] },
    { name: 'e2e_ready', units: ['e2e.ReadyColors'] },
  ])

  const id = await registerFresh(page.request, path.join(root, 'unit'))
  const file = path.join(root, 'unit', 'model_spec.yaml')
  const original = fs.readFileSync(file)
  try {
    await page.goto(`/bundles/${id}`)
    await page.getByLabel(/推論するデータ/).fill(path.join(root, 'new.csv'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByRole('heading', { name: '1 件の出力 (ベクトル)' })).toBeVisible({
      timeout: 30_000,
    })
    await expect(page.getByText(/形 \(4\)/)).toBeVisible()

    // 部品を登録されていない名前に書き換えると, 推論パッケージの画面に名前と起動の設定が出る
    fs.copyFileSync(path.join(root, 'unit-missing-spec.yaml'), file)
    await page.goto(`/bundles/${id}`)
    await expect(page.getByText(/e2e_missing\.Block/)).toBeVisible()
    await expect(page.getByText(/ML_PROVIDE_UNITS/)).toBeVisible()

    // 場所での登録も同じ案内で断る
    const response = await page.request.post('/api/bundles', {
      data: { path: path.join(root, 'unit'), name: 'もう一度' },
    })
    expect(response.status()).toBe(400)
    expect(((await response.json()) as { detail: string }).detail).toContain('--units')
  } finally {
    // 書き換えた定義と登録を元に戻す (やり直しても同じに動くように)
    fs.writeFileSync(file, original)
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('一覧の URL の add=experiments で実験の一覧のダイアログが開き, 閉じて読み直しても開かない', async ({
  page,
}) => {
  // 進捗の次にすることと段をつなぐ画面のリンクの行き先
  await page.goto('/?add=experiments')
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  await expect(dialog).toBeVisible()
  await expect(page.getByRole('button', { name: '推論パッケージを足す' })).toHaveAttribute(
    'aria-expanded',
    'true',
  )
  // 開いたら URL から add を外す
  await expect(page).toHaveURL(/\/$/)
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  await page.reload()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('推論')
  await expect(dialog).toHaveCount(0)
})

test('判定が赤の実験は実験の一覧で判定と「承知の上で登録する」を出す', async ({ page }) => {
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  const row = table.getByRole('row').filter({ hasText: 'sales/2026-01-01/09-00-00' })
  await expect(row).toContainText('比べる相手を明らかに下回りました')
  await expect(row).toContainText(
    'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも 75.0% 当たります。',
  )
  await expect(row).toContainText('この差が偶然で起きる見込み: 50 回に 1 回ほど')
  await expect(
    row.getByRole('button', {
      name: '総菜の問題 (sales/2026-01-01/09-00-00) を承知の上で登録する',
    }),
  ).toBeVisible()
  await expect(row.getByRole('button', { name: /を登録$/ })).toHaveCount(0)
})

test('判定が赤の実験の推論パッケージを場所で登録するときは, 判定と「承知の上で登録する」を出してから登録する', async ({
  page,
}) => {
  const place = path.resolve(import.meta.dirname, '.work', 'red-run', 'inference')
  await page.goto('/')
  await (await addWay(page, '場所で登録')).click()
  const picker = page.getByRole('dialog', { name: '推論パッケージを場所で登録' })
  await picker.getByLabel('パス').fill(place)
  await picker.getByLabel('パス').press('Enter')
  await picker.getByRole('button', { name: 'このフォルダを選ぶ' }).click()
  await picker.getByRole('button', { name: '選ぶ', exact: true }).click()

  // 登録せずに, 判定と「承知の上で登録する」を出す
  const dialog = page.getByRole('dialog', { name: '推論パッケージを場所で登録' })
  await expect(dialog).toContainText('比べる相手を明らかに下回りました')
  await expect(dialog).toContainText(
    'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも 75.0% 当たります。',
  )
  await expect(dialog).toContainText('この差が偶然で起きる見込み: 50 回に 1 回ほど')
  await expect(dialog.getByRole('button', { name: '登録', exact: true })).toHaveCount(0)
  try {
    await dialog.getByRole('button', { name: '承知の上で登録する' }).click()
    await expect(page).toHaveURL(/\/bundles\/[^/]+$/)
  } finally {
    // 次のテストが同じ場所を登録するので, 登録した推論パッケージを場所で探して消す
    const listed = (await (await page.request.get('/api/bundles')).json()) as {
      id: string
      path: string
    }[]
    for (const bundle of listed.filter((item) => item.path === place))
      await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('学習の結果から作るときに判定が赤の実験を選ぶと, 判定と「承知の上で作る」を出す', async ({
  page,
}) => {
  const run = path.resolve(import.meta.dirname, '.work', 'red-weights')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(run, 'final_model.pt'))
  await expect(dialog).toContainText('比べる相手を明らかに下回りました')
  await expect(dialog).toContainText('常に「no」を返すモデルでも 75.0% 当たります。')
  await expect(dialog).toContainText('この差が偶然で起きる見込み: 50 回に 1 回ほど')
  await expect(dialog.getByRole('button', { name: '承知の上で作る' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: '作る', exact: true })).toHaveCount(0)
  // 実験の外の重みに替えると, 判定を消していつもの「作る」に戻す
  const loose = page.waitForResponse(
    (response) =>
      response.url().includes('/api/experiments/verdict') && response.url().includes('loose.pt'),
  )
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(run, '..', 'loose.pt'))
  await loose
  await expect(dialog.getByRole('button', { name: '作る', exact: true })).toBeVisible()
  await expect(dialog).not.toContainText('比べる相手を明らかに下回りました')
})

test('学習・評価の段階で実験に付けた名前を, その実験の推論パッケージの結果の名前の案に出す', async ({
  page,
}) => {
  const work = path.resolve(import.meta.dirname, '.work')
  const added = await page.request.post('/api/bundles', {
    data: { path: path.join(work, 'named-run', 'inference'), name: '名前を付けた実験の売上' },
  })
  expect(added.status()).toBe(201)
  const bundle = (await added.json()) as { id: string }
  let resultId = ''
  try {
    const predicted = await page.request.post(`/api/bundles/${bundle.id}/predict`, {
      data: { source: fs.readFileSync(path.join(work, 'red-new.txt'), 'utf-8') },
    })
    expect(predicted.status()).toBe(201)
    resultId = ((await predicted.json()) as { id: string }).id

    // 結果の画面の名前の欄に, 実験の名前と, それが実験に付けた名前だと分かる文を出す
    await page.goto(`/results/${resultId}`)
    await expect(page.getByText('rain の列を足した', { exact: true })).toBeVisible()
    await expect(page.getByText('(学習・評価の段階で実験に付けた名前)')).toBeVisible()
    await expect(page.getByText('(前の結果との違いから作った案)')).toHaveCount(0)

    // 推論パッケージの画面の結果の一覧も, 時刻の代わりに案を出す
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText('rain の列を足した')).toBeVisible()

    // 「この名前にする」で, 実験と同じ名前を結果に付けられる
    await page.goto(`/results/${resultId}`)
    await page.getByRole('button', { name: 'この名前にする' }).click()
    await expect(page.getByRole('button', { name: '名前を変える' })).toBeVisible()
    await expect(page.getByText('(学習・評価の段階で実験に付けた名前)')).toHaveCount(0)
  } finally {
    if (resultId) await page.request.delete(`/api/results/${resultId}`)
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('判定が赤の実験の推論パッケージの推論の結果は, 結論を出さずに判定を出し, 承知の上で見ると注意付きで結論を出す', async ({
  page,
}) => {
  const work = path.resolve(import.meta.dirname, '.work')
  const added = await page.request.post('/api/bundles', {
    data: { path: path.join(work, 'red-run', 'inference'), name: '赤の実験の売上' },
  })
  expect(added.status()).toBe(201)
  const bundle = (await added.json()) as { id: string }
  let resultId = ''
  try {
    const predicted = await page.request.post(`/api/bundles/${bundle.id}/predict`, {
      data: { source: fs.readFileSync(path.join(work, 'red-new.txt'), 'utf-8') },
    })
    expect(predicted.status()).toBe(201)
    resultId = ((await predicted.json()) as { id: string }).id

    await page.goto(`/results/${resultId}`)
    const held = page.getByRole('region', { name: '結論はまだ出していません' })
    await expect(held).toContainText('比べる相手を明らかに下回りました')
    await expect(held).toContainText(
      'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも 75.0% 当たります。',
    )
    await expect(held).toContainText('この差が偶然で起きる見込み: 50 回に 1 回ほど')
    await expect(page.getByRole('region', { name: '要約' })).toHaveCount(0)
    await expect(page.getByRole('region', { name: '結論', exact: true })).toHaveCount(0)

    // 承知の上で見ると, 判定にそろえた失敗のラベルと, 理由の先頭に判定に使った数 (学習のときの
    // 評価の文) を出す. 学習の評価の判定は右の補足の欄に書き分ける
    await held.getByRole('button', { name: '承知の上で結論を見る' }).click()
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toBeVisible()
    await expect(conclusion.locator('[data-verdict]')).toHaveAttribute('data-verdict', 'unreliable')
    await expect(page.getByRole('region', { name: 'なぜ当てにできないか' })).toContainText(
      '学習のときの評価 (学習に使っていない行): テスト用の 12 行で、accuracy は 41.7% (5/12) でした。',
    )
    await expect(page.getByRole('complementary', { name: 'この結果の補足' })).toContainText(
      '学習の評価: 失敗',
    )

    // 書き出した 1 枚には, 赤のラベルと理由だけが入り, 結論の文は入らない
    const sheetTab = page.waitForEvent('popup')
    await page.getByRole('button', { name: '1 枚に書き出す' }).click()
    const sheet = await sheetTab
    await expect(sheet.locator('[data-verdict]')).toHaveClass(/red/)
    await expect(sheet.getByRole('region', { name: '根拠' })).toContainText(
      '比べる相手を明らかに下回りました',
    )
    await expect(sheet.locator('[data-conclusion]')).toHaveCount(0)
    await sheet.close()

    // 結果の一覧も結論の文の代わりに, まだ出していないことを出す
    await page.goto(`/bundles/${bundle.id}`)
    await expect(
      page.getByText('結論はまだ出していない (学習の評価で比べる相手を明らかに下回りました)'),
    ).toBeVisible()
  } finally {
    if (resultId) await page.request.delete(`/api/results/${resultId}`)
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('実験の一覧から推論パッケージを登録し, コピーが指す元の問題の設定をつなぐと, 元を直した損得が既定になる', async ({
  page,
}) => {
  const work = path.resolve(import.meta.dirname, '.work')
  const run = path.join(work, 'project', 'outputs', 'sales', '2026-01-02', '09-00-00')
  const original = path.join(work, 'pathfinder', 'problems', 'p1', 'problem.yaml')
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toContainText('sales/2026-01-02/09-00-00')
  await expect(table).toContainText(path.join(run, 'inference'))
  await dialog
    .getByRole('button', { name: '総菜の問題 (sales/2026-01-02/09-00-00) を登録' })
    .click()

  // 推論パッケージの画面に移り, 候補は実験のコピーでなく ML-Pathfinder の保存場所の元
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (sales/2026-01-02/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  // 一覧の出どころの識別子 (つなぐ前から, 実験を記録した問題 p1 の推論パッケージとして絞りに合う)
  const registered = new URL(page.url()).pathname.split('/').pop()
  const listed = (await (await page.request.get('/api/bundles')).json()) as Array<{
    id: string
    problem_ids: string[]
  }>
  expect(listed.find((row) => row.id === registered)?.problem_ids).toContain('p1')
  await expect(page.locator('#problem-hint')).toHaveText(original)
  await expect(page.getByText(/が指す元の問題です/)).toBeVisible()
  await page.getByRole('button', { name: 'これをつなぐ' }).click()
  await expect(page.getByRole('heading', { name: '問題: 総菜の問題' })).toBeVisible()
  const under = page.getByLabel('1 単位足りないときの損 (欠品の利益など)')
  await expect(under).toHaveValue('200')

  // 元を直すと (ML-Pathfinder で損得を変えたように), 開き直したときの既定に入る
  const before = fs.readFileSync(original, 'utf-8')
  try {
    fs.writeFileSync(original, before.replace('under_cost: 200', 'under_cost: 260'))
    await page.reload()
    await expect(under).toHaveValue('260')
  } finally {
    fs.writeFileSync(original, before)
  }

  // 一覧では登録済みと出る
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  await expect(
    page
      .getByRole('dialog', { name: '実験の一覧から登録' })
      .getByRole('link', { name: '登録済み' }),
  ).toBeVisible()
})

test('領域の値が飛ぶ (0, 3, 7) データセットの推論パッケージで, 凡例の名前が値と合う', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'items')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill('値の飛ぶ領域')
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'mask_spec.yaml'))
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'runs', 'mask'))
  await dialog.getByLabel(/^データセット/).fill(path.join(root, 'masks_gap'))
  const summary = dialog.getByRole('note', { name: 'バージョン 2 のデータセット' })
  await expect(summary).toContainText('3: circle')
  await expect(summary).toContainText('7: square')
  await dialog.getByRole('button', { name: '作る' }).click()

  await expect(page.getByRole('heading', { name: '値の飛ぶ領域' })).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/値ごとの名前 0: background, 3: circle, 7: square/)).toBeVisible()
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    await page
      .getByLabel(/推論するデータ \(画像のファイル/)
      .fill(path.join(root, 'raw_gap', 'images'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('8 件のうち 8 件を推論')).toBeVisible({ timeout: 30_000 })
    // 凡例の値は 0, 3, 7 のどれかで, 名前はその値のもの (番号 1, 2 の名前でない)
    const legend = page.getByRole('list', { name: '領域の番号ごとの画素' }).getByRole('listitem')
    await expect(legend.first()).toBeVisible()
    for (const text of await legend.allTextContents())
      expect(text).toMatch(/^(0 \(background\)|3 \(circle\)|7 \(square\)): /)
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('バージョン 2 の画像と領域のデータセットと実験から推論パッケージを作り, 新しい画像の領域を値の名前で見る', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'items')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill('バージョン 2 の領域')
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'mask_spec.yaml'))
  await dialog.getByLabel(/^データセット/).fill(path.join(root, 'masks'))
  // バージョン 2 のデータセットは項目と値の名前を見せ, 列のデータセットの欄は出さない
  const summary = dialog.getByRole('note', { name: 'バージョン 2 のデータセット' })
  await expect(summary).toContainText('image (画像, 入力)')
  await expect(summary).toContainText('1: circle')
  await expect(dialog.getByLabel('入力から選ぶ点の数 (必須)')).toHaveCount(0)
  await dialog.getByText('出力が複数のモデル (あれば)').click()
  await expect(dialog.getByLabel('役割')).toHaveCount(0)
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'runs', 'mask'))
  await dialog.getByRole('button', { name: '作る' }).click()

  // 推論パッケージの画面: バージョン 4, 1 件の扱い, 値ごとの名前, IoU
  await expect(page.getByRole('heading', { name: 'バージョン 2 の領域' })).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByText('画素を 0 から 1 にする')).toBeVisible()
  await expect(page.getByText(/値ごとの名前 0: background, 1: circle, 2: square/)).toBeVisible()
  await expect(page.getByText(/IoU \(背景を除くクラスの平均\)/)).toBeVisible()
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    // 新しい画像のディレクトリを推論すると, 件数と 1 件の領域 (凡例は値の名前)
    await page
      .getByLabel(/推論するデータ \(画像のファイル/)
      .fill(path.join(root, 'raw_m', 'images'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('8 件のうち 8 件を推論')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('heading', { name: '1 件の出力 (領域)' })).toBeVisible()
    await expect(page.getByRole('img', { name: /^領域/ })).toBeVisible()
    await expect(page.getByRole('list', { name: '領域の番号ごとの画素' })).toContainText(
      /\((background|circle|square)\)/,
    )
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('作るときに渡した問題の識別子を作った推論パッケージにつなぎ, 単独の起動では一覧を絞らず, つなぐ欄も出さない', async ({
  page,
}) => {
  // ML-Studio で選んだ問題の代わりに, 画面と同じ要求で識別子を渡す (単独の起動は問題を選ばない)
  const root = path.resolve(import.meta.dirname, '.work', 'items')
  // 領域の推論パッケージなので, 出力の形が同じ領域の問題 (p3) をつなぐ
  const original = path.join(import.meta.dirname, '.work', 'pathfinder', 'problems', 'p3')
  const body = {
    spec: path.join(root, 'mask_spec.yaml'),
    dataset: path.join(root, 'masks'),
    weights: path.join(root, 'runs', 'mask'),
    copy_weights: true,
  }
  const ids: string[] = []
  try {
    // 保存場所の問題 (p3) はつなぎ, 保存場所に無い識別子はつながずに作る
    for (const [name, problem] of [
      ['問題をつないだ領域', 'p3'],
      ['問題をつながない領域', 'missing'],
    ]) {
      const response = await page.request.post('/api/bundles/create', {
        data: { ...body, name, problem },
      })
      expect(response.status(), await response.text()).toBe(201)
      const made = (await response.json()) as { id: string; problem_note: string | null }
      ids.push(made.id)
      // つなげなかった識別子には理由が付く
      if (problem === 'p3') expect(made.problem_note).toBeNull()
      else expect(made.problem_note).toContain('ありません')
    }
    const rows = (await (await page.request.get('/api/bundles')).json()) as Array<{
      id: string
      problem?: string
      problem_id: string | null
    }>
    const [linked, plain] = ids.map((id) => rows.find((row) => row.id === id))
    expect(linked?.problem).toBe(fs.realpathSync(path.join(original, 'problem.yaml')))
    expect(linked?.problem_id).toBe('p3')
    expect(plain?.problem).toBeUndefined()
    expect(plain?.problem_id).toBeNull()

    // 単独の起動: 一覧は全ての推論パッケージを出し, 絞りの欄も作るときのつなぐ欄も出さない
    await page.goto('/')
    await expect(page.getByRole('link', { name: '問題をつないだ領域' })).toBeVisible()
    await expect(page.getByRole('link', { name: '問題をつながない領域' })).toBeVisible()
    await expect(page.getByRole('checkbox', { name: /全ての推論パッケージを出す/ })).toHaveCount(0)
    await (await addWay(page, '学習の結果から作る')).click()
    const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
    await expect(dialog.getByLabel('名前', { exact: true })).toBeVisible()
    await expect(dialog.getByRole('checkbox', { name: /をつなぐ/ })).toHaveCount(0)
  } finally {
    for (const id of ids) await page.request.delete(`/api/bundles/${id}`)
  }
})

test('バージョン 2 の撮影と点群のデータセットは選ぶ点の数を求め, 新しい撮影の点群を元の座標で見る', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'items')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill('バージョン 2 の点群')
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'cloud_spec.yaml'))
  await dialog.getByLabel(/^データセット/).fill(path.join(root, 'clouds'))
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'runs', 'cloud'))
  await expect(dialog.getByRole('note', { name: 'バージョン 2 のデータセット' })).toContainText(
    'capture (多視点の撮影, 入力)',
  )

  // 選ぶ点の数が無いと作れない
  await expect(dialog.getByText(/選ぶ点の数 \(学習と同じ数\)/)).toBeVisible()
  await expect(dialog.getByRole('button', { name: '作る' })).toBeDisabled()
  await dialog.getByLabel('入力から選ぶ点の数 (必須)').fill('512')
  await dialog.getByLabel(/確認で正解から選ぶ点の数/).fill('64')
  await dialog.getByRole('button', { name: '作る' }).click()

  // 推論パッケージの画面: 1 件の扱いと元の座標, Chamfer 距離
  await expect(page.getByRole('heading', { name: 'バージョン 2 の点群' })).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByText(/深度から点に戻して決まった数を選ぶ/)).toBeVisible()
  await expect(page.getByText(/points: 512, target_points: 64/)).toBeVisible()
  await expect(page.getByText(/^元の座標/)).toBeVisible()
  await expect(page.getByText(/Chamfer 距離/)).toBeVisible()
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    // 新しい撮影のディレクトリを推論すると, 1 件の点群の散布図 (元の座標)
    await page
      .getByLabel(/推論するデータ \(撮影のフォルダ/)
      .fill(path.join(root, 'raw_c', 'captures'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('6 件のうち 6 件を推論')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('heading', { name: '1 件の出力 (点群)' })).toBeVisible()
    const plot = page.getByRole('img', { name: /点群の散布図 \(256 点\)/ })
    await expect(plot).toBeVisible()
    await expect(page.getByText(/点は元の座標/)).toBeVisible()

    // 矢印キーで回すと図が変わり, 0 で元の図に戻る. 平面の散布図にも切り替えられる
    const picture = () => plot.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL())
    await plot.focus()
    const start = await picture()
    await page.keyboard.press('ArrowRight')
    await expect.poll(picture).not.toBe(start)
    await page.keyboard.press('0')
    await expect.poll(picture).toBe(start)
    await page.getByRole('radio', { name: '平面' }).check()
    await expect(page.getByLabel('縦の次元')).toBeVisible()
    await expect(plot).toBeVisible()
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})
test('バージョン 3 のデータセットは 1 件ごとの前処理を見せ, 大きさの違う画像も手順をかけて推論する', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'items')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill('バージョン 3 の領域')
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'mask_spec.yaml'))
  await dialog.getByLabel(/^データセット/).fill(path.join(root, 'masks_v3'))
  // バージョン 2 と同じ要約に, 書き出しでかけた中身の手順
  const summary = dialog.getByRole('note', { name: 'バージョン 3 のデータセット' })
  await expect(summary).toContainText('image (画像, 入力)')
  await expect(summary).toContainText('1 件ごとの前処理 (image): resize (width 16, height 16)')
  await expect(summary).toContainText('1 件ごとの前処理 (mask): resize_mask')
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'runs', 'mask'))
  await dialog.getByRole('button', { name: '作る' }).click()

  await expect(page.getByRole('heading', { name: 'バージョン 3 の領域' })).toBeVisible({
    timeout: 30_000,
  })
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    // 24 x 24 の元の画像は, 推論パッケージが手順をかけて推論する
    await page
      .getByLabel(/推論するデータ \(画像のファイル/)
      .fill(path.join(root, 'raw_m3', 'images'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('8 件のうち 8 件を推論')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('img', { name: /^領域/ })).toBeVisible()
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('拡散のモデルの実験から, データセットを使わずにノイズだけの推論パッケージを画面で作り, 件数と種で生成する', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'noise')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill('拡散の生成')
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'denoiser.yaml'))
  // データセットを使わないと, データセットの欄が消え, 手順, 出力の形, 入力の欄が開く
  // 選んでからやめると, 自動で足した入力の行を残さない
  const noData = dialog.getByLabel('ノイズだけから作る (データセットを使わない)')
  await noData.check()
  await expect(dialog.getByLabel('入力の名前')).toHaveCount(2)
  await noData.uncheck()
  await expect(dialog.getByLabel('入力の名前')).toHaveCount(0)
  await noData.check()
  await expect(dialog.getByLabel(/^データセット \(/)).toHaveCount(0)
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'runs', 'diffusion'))
  await expect(dialog.getByRole('button', { name: '作る' })).toBeDisabled()
  const procedure = dialog.getByLabel(/^手順 \(登録簿の名前/)
  // 雑音から始まる手順だけを選べる
  await expect(procedure.locator('option', { hasText: 'greedy' })).toHaveCount(0)
  await procedure.selectOption('ddim')
  await dialog.getByLabel(/^回数/).fill('20')
  await dialog.getByLabel('eta', { exact: true }).fill('0')
  await dialog.getByLabel('出力の形 (必要です)').selectOption('vector')
  await dialog.getByLabel(/^1 件の形/).fill('16')
  // 入力の名前が空なら送らずに通知し, 手順の設定は既定値を見せる
  await expect(
    dialog.getByText(/^「モデルの入力ごとの出どころ」: モデルの入力の名前 \(モデルの定義/),
  ).toBeVisible()
  await expect(dialog.getByLabel('train_steps', { exact: true })).toHaveAttribute(
    'placeholder',
    '空なら既定 1000',
  )
  await dialog.getByLabel('入力の名前').nth(0).fill('x')
  await dialog.getByLabel('入力の名前').nth(1).fill('t')
  await expect(dialog.getByLabel('出どころ').nth(1)).toHaveValue('time')
  await dialog.getByRole('button', { name: '作る' }).click()

  // 推論パッケージの画面: 雑音だけ, 手順, 推論は件数と種
  await expect(page.getByRole('heading', { name: '拡散の生成' })).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/ノイズだけ \(データセットなし/)).toBeVisible()
  await expect(page.getByText(/t ← 手順の時刻, x ← 手順の中身/)).toBeVisible()
  // 手順の設定は読める文で, 雑音だけの推論パッケージには問題の設定の欄を出さない
  await expect(page.getByText('(設定: eta 0)')).toBeVisible()
  await expect(page.getByRole('heading', { name: /^問題(: |$)/ })).toHaveCount(0)
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    await expect(page.getByLabel(/^推論するデータ/)).toHaveCount(0)
    await page.getByLabel(/^作る件数/).fill('0')
    await expect(page.getByRole('button', { name: '推論する' })).toBeDisabled()
    await page.getByLabel(/^作る件数/).fill('5')
    await page.getByLabel(/^乱数の種/).fill('7')
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('5 件のうち 5 件を推論')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('件数 5、種 7')).toBeVisible()
    await expect(page.getByRole('heading', { name: '1 件の出力 (ベクトル)' })).toBeVisible()
    await expect(page.getByLabel('最初の値')).toBeVisible()
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('ノイズだけをやめても手順の中身の入力が残れば, 分かる言葉で止める', async ({ page }) => {
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  const noData = dialog.getByLabel('ノイズだけから作る (データセットを使わない)')
  await noData.check()
  // 雑音だけの行には先頭の番号の欄が無い
  await expect(dialog.getByLabel(/^先頭に足した番号/)).toHaveCount(0)
  await dialog.getByLabel('入力の名前').nth(0).fill('x')
  await noData.uncheck()
  // 書いた行は残り, 手順の無い推論パッケージでは手順の中身を使えないと出る
  await expect(dialog.getByLabel('入力の名前')).toHaveCount(1)
  await expect(dialog.getByText(/繰り返しの手順を選んだ推論パッケージだけで使えます/)).toBeVisible()
  await expect(dialog.getByRole('button', { name: '作る' })).toBeDisabled()

  // 畳んだ欄のエラーは欄の名前を添え, エラーが出ると欄を開く
  await dialog.getByLabel('入力の名前').nth(0).fill('toString')
  await dialog.getByRole('button', { name: '入力を足す' }).click()
  await dialog.getByLabel('入力の名前').nth(1).fill('toString')
  await expect(
    dialog.getByText('「モデルの入力ごとの出どころ」: 入力の名前 toString が重なっています'),
  ).toBeVisible()
})

test('テンプレートの学習が実験の中に作ったバージョン 4 の推論パッケージを, 実験の一覧から登録する', async ({
  page,
}) => {
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toContainText('masks/2026-01-03/09-00-00')
  await dialog
    .getByRole('button', { name: '総菜の問題 (masks/2026-01-03/09-00-00) を登録' })
    .click()
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (masks/2026-01-03/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/値ごとの名前 0: background/)).toBeVisible()
  await expect(page.getByText('画素を 0 から 1 にする')).toBeVisible()
})

test('実験の一覧から登録した推論パッケージで, 元のデータセットのテスト用の分割を選んで推論し, 測り直す', async ({
  page,
}) => {
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  await dialog
    .getByRole('button', { name: '総菜の問題 (split/2026-01-04/09-00-00) を登録' })
    .click()
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (split/2026-01-04/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })

  // 場所を入れずに, 推論パッケージの実験から見つけたテスト用の分割を選ぶ
  await page.getByRole('radio', { name: '元のデータセットのテスト用の分割' }).check()
  const section = page.getByRole('region', { name: 'テスト用の分割' })
  await expect(section).toContainText('(30 行)')
  await expect(section).toContainText('data/split-dataset')
  await page.getByRole('button', { name: '推論する', exact: true }).click()
  await expect(page).toHaveURL(/\/results\/[^/]+$/, { timeout: 30_000 })
  await openMore(page)
  await expect(page.getByText('30 件のうち 30 件を予測')).toBeVisible()
  await expect(
    page.getByText(/元のデータセットのテスト用の分割 \(.*split-dataset の test\)/),
  ).toBeVisible()

  // 目的の列があるので測り直せ, 前処理の前の列が要る列の重要度は出さない
  await expect(page.getByRole('button', { name: '求める', exact: true })).toHaveCount(0)
  await page.getByRole('button', { name: '確認する' }).click()
  await expect(page.getByText(/30 行で/).first()).toBeVisible({ timeout: 30_000 })
})

test('表の生成のテンプレートが実験の中に作った表の出力の推論パッケージを, 実験の一覧から登録して表を作り, CSV で書き出す', async ({
  page,
}) => {
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toContainText('rows/2026-01-05/09-00-00')
  await dialog.getByRole('button', { name: '総菜の問題 (rows/2026-01-05/09-00-00) を登録' }).click()

  // 推論パッケージの画面: 雑音だけ, 出力の形は表で, 列の名前と型と種類の数
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (rows/2026-01-05/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    await expect(page.getByText(/ノイズだけ \(データセットなし/)).toBeVisible()
    await expect(page.getByText('(列 3、1 件の幅 5)')).toBeVisible()
    const columns = page.getByRole('list', { name: '表の列の名前と型' })
    await expect(columns).toContainText('price: 数 (平均 300、標準偏差 50)')
    await expect(columns).toContainText('count: 整数 (平均 12、標準偏差 4)')
    await expect(columns).toContainText('shop: 種類 (3 種類: east, north, west)')

    // 件数と種で作ると, 配列の出力でなく, 件ごとの列の値の表
    await page.getByLabel(/^作る件数/).fill('6')
    await page.getByLabel(/^乱数の種/).fill('2')
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('6 件のうち 6 件を推論')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('件数 6、種 2')).toBeVisible()
    await expect(page.getByRole('heading', { name: /^1 件の出力/ })).toHaveCount(0)
    const rows = page.getByRole('table', { name: '作った表 (件ごとの列の値)' })
    await expect(rows.locator('thead th')).toHaveText([
      '#',
      '件の番号',
      '種',
      '状態',
      '理由',
      'price',
      'count',
      'shop',
    ])
    await expect(rows.locator('tbody tr')).toHaveCount(6)
    const shop = await rows.locator('tbody tr').first().locator('td').nth(7).textContent()
    expect(['east', 'north', 'west']).toContain(shop)
    const count = await rows.locator('tbody tr').first().locator('td').nth(6).textContent()
    expect(count).toMatch(/^-?[\d,]+$/)

    // CSV は件の番号, 種, 状態, 理由と列の符号化の順の列
    const href = await page.getByRole('link', { name: 'CSV' }).getAttribute('href')
    const csv = await (await page.request.get(href ?? '')).text()
    expect(csv.replace(/^\uFEFF/, '').split(/\r?\n/)[0]).toMatch(
      /^sample,seed,status,reason,price,count,shop/,
    )
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('ランキングのテンプレートの実験の中に作ったランキングの推論パッケージを, 実験の一覧から登録してユーザーごとに並べる', async ({
  page,
}) => {
  const tables = path.resolve(import.meta.dirname, '.work', 'rank')
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toContainText('shop/2026-01-06/09-00-00')
  await dialog.getByRole('button', { name: '総菜の問題 (shop/2026-01-06/09-00-00) を登録' }).click()

  // 推論パッケージの画面: 番号の表の大きさ, 件数の既定, 反応の表の列. 問題の設定と意思決定の欄は無い
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (shop/2026-01-06/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    await expect(page.getByText(/ユーザー 4 人とアイテム 6 件/)).toBeVisible()
    await expect(page.getByText('3 件 (問題の件数)')).toBeVisible()
    await expect(page.getByLabel(/^並べる件数 K/)).toHaveValue('3')
    await expect(page.getByRole('heading', { name: /^問題(: |$)/ })).toHaveCount(0)
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)

    // ユーザーの表のファイルを 2 件ずつ, 前に反応した品物を除き, 後の反応で数える
    await page.getByLabel('ユーザーの表のファイル').check()
    await page
      .getByLabel(/^ユーザーの表 \(ユーザー列 member/)
      .fill(path.join(tables, 'members.csv'))
    await page.getByLabel(/^並べる件数 K/).fill('2')
    await page.getByLabel('前に反応したアイテムを除く').check()
    await page.getByLabel(/^前に反応したアイテムの表/).fill(path.join(tables, 'seen.csv'))
    await page.getByLabel(/^正解の反応の表/).fill(path.join(tables, 'later.csv'))
    await page.getByRole('button', { name: '並べる', exact: true }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)

    // 結果: ユーザーの人数の結論, 評価, ユーザーごとの上位 2 件と並べられなかった理由
    const head = 'ユーザー 3 人のうち 2 人に、上位 2 件のアイテムを並べた (1 人は並べられず)。'
    await expect(page.getByText(head)).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('Recall@K (上位 2 件)')).toBeVisible()
    await expect(page.getByText('NDCG (上位 2 件)')).toBeVisible()
    // 指標の意味の文は ML-Quest の表の文
    await expect(page.getByLabel('指標の意味')).toContainText(
      '正解のアイテムのうち、上位 K 件に入った割合。',
    )
    await expect(page.getByRole('heading', { name: '結論の決め方' })).toHaveCount(0)
    const rows = page.getByRole('table', {
      name: '並べたアイテム (ユーザーごとの上位のアイテムと点数)',
    })
    await expect(rows.locator('thead th')).toHaveText([
      '#',
      'ユーザー',
      '順位',
      'アイテム',
      '点数',
      '状態',
      '理由',
    ])
    await expect(rows.locator('tbody tr')).toHaveCount(5)
    await expect(rows.locator('tbody tr').nth(2)).toContainText('007')
    // 並べられなかった理由 (文は ML-Inference が返すのでコピーせず, 理由があることを確かめる)
    await expect(rows.locator('tbody tr').nth(4).locator('td').last()).not.toBeEmpty()
    // 前に反応した品物 (u0 の i0 と i1) は並ばない
    const first = await rows.locator('tbody tr').nth(0).locator('td').nth(3).textContent()
    expect(['i2', 'i3', 'i4', 'i5']).toContain(first)

    // CSV はユーザーと順位ごとの行のまま
    const href = await page.getByRole('link', { name: 'CSV' }).getAttribute('href')
    const csv = await (await page.request.get(href ?? '')).text()
    expect(csv.replace(/^﻿/, '').split(/\r?\n/)[0]).toBe(
      'user,status,reason,rank,item,score,decision',
    )
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('クラスタリングのテンプレートの実験の中に作ったグループ分けの推論パッケージを, 実験の一覧から登録して行をグループに割り当てる', async ({
  page,
}) => {
  const tables = path.resolve(import.meta.dirname, '.work', 'group')
  await page.goto('/')
  await (await addWay(page, '実験の一覧から登録')).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '推論パッケージがある実験' })
  await expect(table).toContainText('customers/2026-01-07/09-00-00')
  await dialog
    .getByRole('button', { name: '総菜の問題 (customers/2026-01-07/09-00-00) を登録' })
    .click()

  // 推論パッケージの画面: 群を作る列, 群の数, 学習の群の安定性と群の要約. 問題の設定と意思決定の欄は無い
  await expect(
    page.getByRole('heading', { name: '総菜の問題 (customers/2026-01-07/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  const id = new URL(page.url()).pathname.split('/').pop() ?? ''
  try {
    await expect(page.getByText('spend, visits, region', { exact: true })).toBeVisible()
    await expect(page.getByText(/3 個 \(学習で 60 行を分けた/)).toBeVisible()
    await expect(
      page.getByRole('table', { name: '学習のグループの安定性 (モデル、比べる相手、差)' }),
    ).toContainText('0.970')
    // 指標の意味の文は ML-Quest の表の文 (ARI の平均と最も低い値は同じ文で, 違いは名前が言う)
    await expect(
      page.getByRole('table', { name: '学習のグループの安定性 (モデル、比べる相手、差)' }),
    ).toContainText('グループのまとまりの良さ。-1 から 1。')
    // 向きは表の向きから 3 つの指標の名前に添える (ARI は表に行が無く, METRIC_EXTRA_BETTER の向き)
    const stabilityRows = page
      .getByRole('table', { name: '学習のグループの安定性 (モデル、比べる相手、差)' })
      .locator('tbody tr')
    await expect(stabilityRows.nth(0)).toContainText('調整ランド指数 (ARI) の平均 (大きいほど良い)')
    await expect(stabilityRows.nth(1)).toContainText('(大きいほど良い)')
    await expect(stabilityRows.nth(2)).toContainText('シルエット係数 (大きいほど良い)')
    await expect(page.getByRole('heading', { name: /^問題(: |$)/ })).toHaveCount(0)
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)

    // 新しい行の表を群に割り当てる
    await page.getByLabel(/^グループに割り当てる行の表/).fill(path.join(tables, 'customers.csv'))
    await page.getByRole('button', { name: '推論する' }).click()

    // 結果: 結論のカードにグループの数, 「詳しく」に件数の文, 群の要約, 群の安定性, 行ごとの群
    await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
      '16 件のうち 15 件を 3 個のグループに分けた',
      { timeout: 30_000 },
    )
    await openMore(page)
    await expect(
      page.getByText('16 行のうち 15 行を 3 個のグループに割り当てた (1 行は割り当てられず)'),
    ).toBeVisible()
    const summary = page.getByRole('table', {
      name: 'グループの要約 (グループごとの件数、割合、安定性、列の特徴と全体)',
    })
    await expect(summary.locator('thead th')).toHaveText([
      'グループ',
      '件数',
      '割合',
      '学習のときの割合',
      '安定性',
      'spend (平均)',
      'visits (平均)',
      'region (最も多い値)',
      '行を見る',
    ])
    await expect(summary.locator('tbody tr')).toHaveCount(4)
    await expect(summary.locator('tbody tr').nth(1)).toContainText('south (100 %)')
    await expect(summary.locator('tbody tr').nth(3)).toContainText('全体')
    const stability = page.getByRole('table', {
      name: '学習のグループの安定性 (モデル、比べる相手、差)',
    })
    await expect(stability.locator('tbody tr').nth(2)).toContainText('+0.070')
    // 学習の表を渡さずに作った推論パッケージ (バージョン 9) は, 群の中心から遠い行の欄と絞る欄を持たない
    await expect(page.getByText('グループの中心から遠い行', { exact: true })).toHaveCount(0)
    await expect(page.getByLabel('遠さで絞る')).toHaveCount(0)
    await expect(page.getByRole('heading', { name: '結論の決め方' })).toHaveCount(0)

    // 群の代表の行: 群ごとに中心に近い 3 件 (結論のまま) と, 件数を変えて 5 件
    const representatives = page.getByRole('table', {
      name: 'グループの代表の行 (グループごとに中心に近い順の行、距離、グループの要約の列の値)',
    })
    await expect(representatives.locator('thead th')).toHaveText([
      'グループ',
      '順位',
      '#',
      '距離',
      'spend',
      'visits',
      'region',
      '行を見る',
    ])
    await expect(representatives.locator('tbody tr')).toHaveCount(9)
    await page.getByLabel('代表の行の件数').selectOption('5')
    await expect(representatives.locator('tbody tr')).toHaveCount(15)
    await expect(representatives.locator('tbody tr').nth(5)).toContainText('south')

    // 代表の行の「行を見る」で, 割り当てた行の表をその行だけにする
    const rows = page.getByRole('table', {
      name: 'グループに割り当てた行 (行ごとのグループと距離)',
    })
    await page
      .getByRole('button', { name: /^行を見る \(グループ 1 の代表の行 #\d+\)$/ })
      .first()
      .click()
    await expect(page.getByLabel('グループで絞る')).toHaveValue('1')
    await expect(page.getByText(/^グループの代表の行 #\d+ だけを見ています/)).toBeVisible()
    await expect(rows.locator('tbody tr')).toHaveCount(1)
    await expect(rows.locator('tbody tr').first()).toContainText('グループ 1')
    await page.getByRole('button', { name: '1 行の絞りを外す' }).click()

    // 群の要約から群 1 の行だけを見る
    await page.getByRole('button', { name: 'グループ 1 の行を見る' }).click()
    await expect(page.getByLabel('グループで絞る')).toHaveValue('1')
    await expect(rows.locator('tbody tr')).toHaveCount(5)
    await expect(rows.locator('tbody tr').first()).toContainText('グループ 1')
    await expect(rows.locator('tbody tr').first()).toContainText('south')
    // 割り当てられなかった行は理由を出す
    await page.getByLabel('グループで絞る').selectOption('')
    await page.getByLabel('状態で絞る').selectOption('skipped')
    await expect(rows.locator('tbody tr')).toHaveCount(1)
    await expect(rows.locator('tbody tr').first()).toContainText('割り当て不可')
    await expect(rows.locator('tbody tr').first()).toContainText(
      "列 spend の値 '?' を数にできません",
    )

    // 別の時期の新しいデータの代わりに先頭の 8 行を推論し, 同じ推論パッケージの 2 つの結果を比べる
    const lines = fs.readFileSync(path.join(tables, 'customers.csv'), 'utf8').split(/\r?\n/)
    const later = path.join(tables, 'later.csv')
    fs.writeFileSync(later, `${lines.slice(0, 9).join('\n')}\n`)
    await page.goto(`/bundles/${id}`)
    await page.getByLabel(/^グループに割り当てる行の表/).fill(later)
    await page.getByRole('button', { name: '推論する' }).click()
    await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
      '8 件を 3 個のグループに分けた',
      { timeout: 30_000 },
    )
    await openMore(page)
    await expect(page.getByText(/^8 行のうち 8 行を 3 個のグループに割り当てた/)).toBeVisible({
      timeout: 30_000,
    })
    await page.goto(`/bundles/${id}`)
    const own = page.getByRole('listitem').filter({ hasText: /customers\.csv|later\.csv/ })
    await expect(own).toHaveCount(2)
    for (const item of await own.all()) await item.getByRole('checkbox').check()
    await page.getByRole('button', { name: /選んだ結果を比べる/ }).click()
    await expect(page.getByRole('heading', { name: '結果どうしの比べ' })).toBeVisible()
    const compared = page.getByRole('table')
    await expect(
      compared.getByRole('columnheader', {
        name: 'グループの大きさ (件数、割合、学習のときの割合との差)',
      }),
    ).toBeVisible()
    await expect(
      compared.getByRole('rowheader', { name: /^グループ 0 \(学習のとき / }),
    ).toBeVisible()
    await expect(compared).toContainText('増えた')
    await expect(compared).toContainText('減った')
    await expect(
      compared.getByRole('columnheader', { name: '結果 1 からの割合の差' }),
    ).toBeVisible()
    await expect(
      compared.getByRole('rowheader', { name: /^spend \(平均\) \(学習のとき / }).first(),
    ).toBeVisible()
    await expect(compared.getByRole('columnheader', { name: '全体の列の特徴' })).toBeVisible()
    await expect(compared.getByRole('columnheader', { name: '判断の内訳' })).toHaveCount(0)
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('テンプレートの学習が実験の中に書き出した方策パッケージを, 実験の一覧から登録して行動を決める', async ({
  page,
}) => {
  const run = path.resolve(
    import.meta.dirname,
    '.work',
    'policy-project',
    'outputs',
    'cartpole',
    '2026-01-04',
    '09-00-00',
  )
  await page.goto('/policies')
  await page.getByRole('button', { name: '実験の一覧から登録' }).click()
  const dialog = page.getByRole('dialog', { name: '実験の一覧から登録' })
  const table = dialog.getByRole('table', { name: '方策パッケージがある実験' })
  await expect(table).toContainText('cartpole/2026-01-04/09-00-00')
  await expect(table).toContainText(path.join(run, 'policy'))
  // 推論パッケージの実験は並べない
  await expect(table).not.toContainText('sales/2026-01-02/09-00-00')
  await dialog
    .getByRole('button', { name: '棒を立てる制御 (cartpole/2026-01-04/09-00-00) を登録' })
    .click()

  // 方策の画面に移り, 推論パッケージにコピーした定義から組み立てた方策で行動を決める
  await expect(
    page.getByRole('heading', { name: '棒を立てる制御 (cartpole/2026-01-04/09-00-00)' }),
  ).toBeVisible({ timeout: 30_000 })
  await page
    .getByLabel(/^観測 \(/)
    .fill('0.5478467492858172, -0.9208531449445188, -0.18361059042552214, -1.9338894578858836')
  await page.getByRole('button', { name: '行動を決める' }).click()
  const result = page.getByRole('status').filter({ hasText: '行動' })
  await expect(result).toContainText('1')
  await expect(result).toContainText('通過')

  // 観測の CSV でまとめて決め, 結果の一覧から開き直す (範囲の外の 1 件は元の制御に戻す)
  const observations = path.resolve(import.meta.dirname, '.work', 'observations.csv')
  fs.writeFileSync(
    observations,
    'x,v,theta,omega\n0.5478467492858172,-0.9208531449445188,-0.18361059042552214,-1.9338894578858836\n2.5,0,0,0\n',
  )
  await page.getByLabel(/^観測のファイル \(/).fill(observations)
  await page.getByRole('button', { name: 'まとめて決める' }).click()
  const bars = page.getByRole('list', { name: '安全上の制約の結果ごとの件数' })
  await expect(bars).toContainText('通過1 件', { timeout: 30_000 })
  await expect(bars).toContainText('元の制御に戻す1 件')
  await page.goto('/results')
  await page
    .locator('section', { has: page.getByRole('heading', { name: '方策の結果' }) })
    .getByRole('link')
    .first()
    .click()
  await expect(
    page.getByRole('table', { name: '観測ごとの行動と安全上の制約の結果の表' }),
  ).toContainText('元の制御に戻す')

  // 一覧では登録済みと出る
  await page.goto('/policies')
  await page.getByRole('button', { name: '実験の一覧から登録' }).click()
  await expect(
    page
      .getByRole('dialog', { name: '実験の一覧から登録' })
      .getByRole('link', { name: '登録済み' }),
  ).toBeVisible()
})

/** 同じ場所の登録を外してから, 場所で推論パッケージを登録して id を返す */
async function registerFresh(request: APIRequestContext, place: string): Promise<string> {
  const listed = (await (await request.get('/api/bundles')).json()) as {
    id: string
    path: string
  }[]
  for (const bundle of listed.filter((item) => item.path === place)) {
    await request.delete(`/api/bundles/${bundle.id}`)
  }
  const response = await request.post('/api/bundles', { data: { path: place } })
  expect(response.status()).toBe(201)
  return ((await response.json()) as { id: string }).id
}

test('異常スコアの推論パッケージを場所で登録して推論し, 人の確認に回した行に 1 件ずつ判断を付けて記録を見る', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'anomaly')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 度合いの決め方, 件数の上限, 実験の評価. 問題の設定と意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText('学習用の正常の行の中心からの距離')).toBeVisible()
    await expect(page.getByText(/1 回に 3 件/)).toBeVisible()
    await expect(
      page.getByRole('table', { name: '実験の評価 (分割ごとの Precision@K と PR-AUC)' }),
    ).toContainText('0.333')
    // 指標の意味の文は ML-Quest の表の文
    await expect(page.getByLabel('指標の意味')).toContainText(
      '異常スコアの高い順の上位 K 件のうち、本当に異常だった行の割合。',
    )
    // 向きは表の better から名前の横に添える
    await expect(page.getByLabel('指標の意味')).toContainText('PR-AUC (大きいほど良い)')
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    // 問題の欄を出す (つなぐと, 問題の判断を推論の欄の既定にする)
    await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()

    // 新しい行の度合いを出し, 上位 2 件を人の確認に回す
    await page.getByLabel(/^異常スコアを出す行の表/).fill(path.join(root, 'readings.csv'))
    await page.getByLabel(/^回せる件数の上限/).fill('2')
    await page.getByRole('button', { name: '推論する' }).click()
    // 結論のカードに人の確認に回す件数と判定のラベル. 分布, 上位の行, 人の確認は「詳しく」の中
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toContainText('2 件を人の確認に回す', { timeout: 30_000 })
    // (黄はバッジのすぐ後に理由の文の頭「差がはっきりしない」が続く)
    await expect(conclusion.locator('[data-verdict]')).toHaveText(
      /^この結果: (良い|失敗|判定できない|注意差がはっきりしない)$/,
    )
    await expect(page.getByRole('region', { name: '決めた前提' })).toContainText('2 件')
    await openMore(page)
    await expect(page.getByText(/^14 行のうち 13 行の異常スコア/)).toBeVisible()
    await expect(page.getByText(/^異常スコアの高い順に 2 件を人の確認に回す/)).toBeVisible()
    await expect(
      page
        .getByRole('table', { name: /^異常スコアの分布/ })
        .getByRole('row')
        .nth(1),
    ).toContainText('新しい行 (13 行)')
    const top = page.getByRole('table', { name: /^異常スコアの上位の行/ })
    await expect(top.getByRole('row')).toHaveCount(4)
    await expect(top.getByRole('row').nth(1)).toContainText('vibration')

    // 名前を書いて 1 件ずつ判断を付けると, 待ち行列の今の判断と記録が変わる
    const queue = page.getByRole('table', { name: /^人の確認に回した行/ })
    await expect(queue.getByRole('row')).toHaveCount(3)
    await page.getByLabel(/^確認した人の名前/).fill('佐藤')
    const first = queue.getByRole('row').nth(1)
    await first.getByRole('button', { name: /を異常とする$/ }).click()
    await expect(first).toContainText('異常')
    await expect(first).toContainText('佐藤')
    await queue
      .getByRole('row')
      .nth(2)
      .getByRole('button', { name: /を正常とする$/ })
      .click()
    const log = page.getByRole('table', { name: /^確認の記録/ })
    await expect(log.getByRole('row')).toHaveCount(3)
    await expect(log.getByRole('row').nth(1)).toContainText('異常')
    await expect(log.getByRole('row').nth(2)).toContainText('正常')
    await expect(page.getByText('2 件のうち 2 件を確認した', { exact: false })).toBeVisible()
    await expect(page.getByRole('heading', { name: /^意思決定/ })).toHaveCount(0)

    // 狭い幅で畳んだ所を全て開いても, 表の中の読み上げ用の文が枠からはみ出さず, ページの横幅は広がらない
    // (スクロールする枠に relative が無いと, 669px まで広がっていた)
    await page.setViewportSize({ width: 390, height: 844 })
    await page.evaluate(() =>
      document.querySelectorAll('details').forEach((element) => {
        element.open = true
      }),
    )
    await expect(queue).toBeVisible()
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('雑音の除去の推論パッケージを場所で登録して推論し, 1 件ごとに入力と出力の音声を鳴らして聞き比べる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'audio')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 出力の形は音声で, 結論は件数と出力の秒の合計. 意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/結論は件数と出力の音声の秒の合計です/)).toBeVisible()
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)

    // 正解の表のあるフォルダを推論すると, 件で数えた結論と, 正解と比べた SI-SDR が出る
    await page.getByLabel(/推論するデータ/).fill(path.join(root, 'fresh'))
    await page.getByRole('button', { name: '推論する' }).click()
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toContainText('3 件を推論し、出力の音声を 3 件書き出した', {
      timeout: 30_000,
    })
    await expect(conclusion).toContainText('出力の音声は合計 1.50 秒。')
    await expect(
      page.getByText(/^渡したデータの、学習に使っていない 3 件で測った SI-SDR は /).first(),
    ).toBeVisible()

    // 1 件目の入力と出力の音声を, ブラウザーが読めて鳴らせる
    await openMore(page)
    const input = page.getByLabel('入力の音声', { exact: true })
    const output = page.getByLabel('出力の音声', { exact: true })
    await expect(page.getByText('入力の音声 (noisy/00.wav)')).toBeVisible()
    for (const player of [input, output]) {
      await expect
        .poll(() => player.evaluate((element) => (element as HTMLAudioElement).duration))
        .toBeCloseTo(0.5, 1)
    }
    // 出力の音声は最後まで鳴る (画面を押した後なので, ブラウザーは再生を止めない)
    await page.getByText('1 件の入力と出力 (音声)').click()
    await output.evaluate((element) => (element as HTMLAudioElement).play())
    await expect
      .poll(() => output.evaluate((element) => (element as HTMLAudioElement).ended), {
        timeout: 10_000,
      })
      .toBe(true)

    // 表の「見る」で選んだ行の音声に替わる
    await page.getByRole('button', { name: '2 行目の出力を見る' }).click()
    await expect(page.getByText('入力の音声 (noisy/02.wav)')).toBeVisible()
    await expect(output).toHaveAttribute('src', /\/artifacts\/2\/file$/)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

/** 標準化して学習した配列の実験から, 学習の結果から作る画面で推論パッケージを作り, 識別子を返す */
async function createArrayBundle(page: Page, name: string, restore: boolean) {
  const root = path.resolve(import.meta.dirname, '.work', 'array')
  await page.goto('/')
  await (await addWay(page, '学習の結果から作る')).click()
  const dialog = page.getByRole('dialog', { name: '学習の結果から推論パッケージを作る' })
  await dialog.getByLabel('名前', { exact: true }).fill(name)
  await dialog.getByLabel('モデルの定義 (YAML か JSON)').fill(path.join(root, 'model.yaml'))
  await dialog.getByLabel(/^データセット/).fill(path.join(root, 'dataset'))
  await dialog.getByLabel(/^実験のフォルダ/).fill(path.join(root, 'run'))
  // 何も選ばなければ, 学習の記録にある値で元の単位に戻す
  const units = dialog.getByRole('group', { name: '予測の値の単位' })
  await expect(
    units.getByRole('radio', { name: '学習の記録にある値で、元の単位に戻す' }),
  ).toBeChecked()
  if (!restore) {
    await units.getByRole('radio', { name: '戻さない' }).check()
    await expect(units.getByText(/^標準化されたままの値が出ます/)).toBeVisible()
  }
  await dialog.getByRole('button', { name: '作る' }).click()
  await expect(page.getByRole('heading', { name })).toBeVisible({ timeout: 30_000 })
  return new URL(page.url()).pathname.split('/').pop() ?? ''
}

test('標準化して学習した配列の実験から推論パッケージを作ると, 何も選ばなくても予測が元の単位で出て, 外れの大きい件から図で見られる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'array')
  const id = await createArrayBundle(page, '温度と速さ', true)
  try {
    const note = page.getByRole('note', { name: '推論パッケージの注意' })
    await expect(note).toHaveCount(0)
    await page.getByLabel(/^推論するデータ \(数値の配列の/).fill(path.join(root, 'fresh.npz'))
    await page.getByRole('button', { name: '推論する' }).click()
    // 標準化されたままなら, 300 前後の正解と比べた RMSE は 200 を超える
    await expect(
      page
        .getByRole('listitem')
        .filter({ hasText: /4 件で測った RMSE は 6\.6/ })
        .first(),
    ).toBeVisible({ timeout: 30_000 })
    await expect(note).toHaveCount(0)

    // 初めは 1 つ目のチャンネル (y0) の RMSE が最も大きい件 3 の, 4 つの図
    const card = page.getByRole('region', { name: '1 件ごとの入力、正解、予測' })
    await expect(card.getByRole('figure')).toHaveCount(4)
    await expect(card.getByLabel('件 (#)')).toHaveValue('3')
    // 元の単位の差 (幅 20 の 3/4). 標準化されたままなら 300 近くになる
    await expect(card.getByText(/^この件の誤差 \(y0\): RMSE 1[45]\.?/)).toBeVisible()
    await expect(
      card.getByText(/^差が最も大きい所 \(y0\): 縦 \d+、横 \d+ \(正解 .+、予測 .+、差 -1[45]/),
    ).toBeVisible()
    // 正解と予測は同じ色の範囲で, 差は 0 を中心にする (図の横の色の目盛りの, 上と下の端の値)
    const figure = (name: string) => card.getByRole('figure', { name, exact: true })
    const ends = (name: string) => figure(name).locator('span.absolute').allTextContents()
    expect(await ends('正解')).toHaveLength(2)
    expect(await ends('正解')).toEqual(await ends('予測'))
    const [top, middle, bottom] = await ends('差 (予測 − 正解)')
    expect([middle, bottom]).toEqual(['0', `-${top}`])
    // 図の下の説明は, 図ごとの範囲
    const range = (name: string) => figure(name).getByText(/^(値|差)の範囲/)
    expect(await range('正解').textContent()).not.toBe(await range('予測').textContent())

    // 2 つ目のチャンネル (y1) では件 0 が最も外れる. その件へ替える
    await card
      .getByRole('figure', { name: '正解', exact: true })
      .getByRole('button', { name: 'y1' })
      .click()
    const worst = card.getByRole('group', { name: '外れの大きい件 (y1 の RMSE の大きい順)' })
    await expect(worst.getByRole('button').first()).toContainText('#0')
    await worst.getByRole('button').first().click()
    await expect(card.getByLabel('件 (#)')).toHaveValue('0')
    await expect(card.getByText(/^この件の誤差 \(y1\): RMSE 0\.007/)).toBeVisible()

    // 件の一覧を y1 の誤差の大きい順に並べ替え, 見出しに列のキーを出さない. 「見る」で図に移る
    await openMore(page)
    await page.getByLabel('並べ替え').selectOption({ label: 'y1 の RMSE の大きい順' })
    const table = page.getByRole('table', { name: /^件の一覧/ })
    await expect(table.getByRole('row').nth(1)).toContainText('x[0]')
    for (const text of await table.getByRole('columnheader').allTextContents())
      expect(text).not.toMatch(/target_|rmse|:/)
    await table.getByRole('button', { name: '2 行目の出力を見る' }).click()
    await expect(card.getByLabel('件 (#)')).toHaveValue('2')
    await expect(card.getByLabel('件 (#)')).toBeFocused()

    // 幅 390 でも横にはみ出さない
    await page.setViewportSize({ width: 390, height: 844 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('配列の名前が学習のときと違うデータでも, 入力と正解の配列を選んで, 正解と比べた誤差を見られる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'array')
  const id = await createArrayBundle(page, '名前の違う配列', true)
  try {
    await page.getByLabel(/^推論するデータ \(数値の配列の/).fill(path.join(root, 'renamed.npz'))
    await page.getByRole('button', { name: '推論する' }).click()
    await expect(page.getByRole('alert')).toContainText('配列 x がありません')
    await page.getByLabel('入力の配列').selectOption('measured')
    await page.getByRole('button', { name: '推論する' }).click()

    // 正解を選ばなかった結果から, 残りの 1 つを正解にして推論し直す
    const card = page.getByRole('region', { name: '正解の配列を選んで比べる' })
    await expect(card.getByLabel('正解の配列')).toHaveValue('answer', { timeout: 30_000 })
    await expect(page.getByText(/保存し直してください/)).toHaveCount(0)
    await card.getByRole('button', { name: '正解と比べて推論し直す' }).click()
    await expect(
      page
        .getByRole('listitem')
        .filter({ hasText: /4 件で測った RMSE は 6\.6/ })
        .first(),
    ).toBeVisible({ timeout: 30_000 })
    await expect(card).toHaveCount(0)
    await expect(
      page.getByRole('region', { name: '1 件ごとの入力、正解、予測' }).getByRole('figure'),
    ).toHaveCount(4)
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('元の単位に戻さずに作った配列の推論パッケージと結果には, 標準化されたままの値だという注意と直し方を出し, 正解との差は出さない', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'array')
  const id = await createArrayBundle(page, '戻さない配列', false)
  try {
    const note = page.getByRole('note', { name: '推論パッケージの注意' })
    await expect(note).toContainText('予測は標準化されたままの値です。')
    await page.getByLabel(/^推論するデータ \(数値の配列の/).fill(path.join(root, 'fresh.npz'))
    await page.getByRole('button', { name: '推論する' }).click()
    await expect(page.getByText('この結果: 判定できない')).toBeVisible({ timeout: 30_000 })
    await expect(note).toContainText('予測は標準化されたままの値です。')
    // 直し方が指すボタンと欄は上で推論パッケージを作ったときのもの
    for (const name of ['推論パッケージを足す', '学習の結果から作る', '予測の値の単位'])
      await expect(note).toContainText(`「${name}」`)
    await expect(page.getByText(/測った RMSE は/)).toHaveCount(0)

    // 正解と予測は並べても, 差と誤差は図にも件の一覧にも出さない
    const card = page.getByRole('region', { name: /^1 件ごとの入力/ })
    await expect(card.getByRole('figure')).toHaveCount(3)
    await expect(card.getByRole('figure', { name: '予測 (元の単位でない値)' })).toBeVisible()
    await expect(card.getByText(/^(この件の誤差|差が最も大きい所)/)).toHaveCount(0)
    await openMore(page)
    const table = page.getByRole('table', { name: /^件の一覧/ })
    await expect(table.getByRole('columnheader', { name: '入力の最小' })).toBeVisible()
    await expect(table.getByRole('columnheader', { name: /RMSE|MAE|誤差/ })).toHaveCount(0)
    await expect(page.getByLabel('並べ替え')).toHaveCount(0)

    // 幅 390 でも横にはみ出さない
    await page.setViewportSize({ width: 390, height: 844 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('効果の推論パッケージを場所で登録して推論し, 効果の上位から配る行と Qini 曲線を見て, 上限を変えると配る行が変わる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'uplift')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 効果の決め方, 配る数の上限, 実験の評価と曲線. 問題の設定と意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/2 つの予測の差 \(T-learner\)/)).toBeVisible()
    await expect(page.getByText(/8 件 \(実験の評価は上位 30 %\)/)).toBeVisible()
    await expect(
      page.getByRole('table', { name: /^実験の評価 \(分割ごとの Qini 係数/ }),
    ).toContainText('検証用')
    await expect(page.getByRole('img', { name: /^検証用の Qini 曲線/ })).toBeVisible()
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    // 問題の欄を出す (つなぐと, 問題の判断を推論の欄の既定にする)
    await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()

    // 新しい顧客の効果を見積もり, 上位 5 件に配る
    const customers = path.join(root, 'customers.csv')
    await page.getByLabel(/^効果を見積もる行の表/).fill(customers)
    await page.getByLabel(/^配る数の上限/).fill('5')
    await page.getByRole('button', { name: '推論する' }).click()
    // 結論のカードに配る件数と判定のラベルが出て, 内訳と表は「詳しく」に畳んである
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toContainText('効果の高い 5 件に配る', { timeout: 30_000 })
    // (黄はバッジのすぐ後に理由の文の頭「差がはっきりしない」が続く)
    await expect(conclusion.locator('[data-verdict]')).toHaveText(
      /^この結果: (良い|失敗|判定できない|注意差がはっきりしない)$/,
    )
    await expect(page.getByRole('region', { name: '決めた前提' })).toContainText('5 件')
    await expect(page.getByText(/^40 行のうち 39 行の効果/)).toBeHidden()
    await openMore(page)
    await expect(page.getByText(/^40 行のうち 39 行の効果/)).toBeVisible()
    await expect(page.getByText(/^効果の高い順に 5 件に配る/)).toBeVisible()
    await expect(page.getByLabel('言葉の説明')).toContainText('処置群は')
    await expect(page.getByLabel('言葉の説明')).toContainText('Qini 曲線は')
    await expect(page.getByText(/^効果の高い上位 30 % \(11 行\):/)).toBeVisible()
    await expect(
      page
        .getByRole('table', { name: /^効果の分布/ })
        .getByRole('row')
        .nth(1),
    ).toContainText('新しい行 (39 行)')
    await expect(page.getByRole('img', { name: /^テスト用の Qini 曲線/ })).toBeVisible()
    const list = page.getByRole('table', { name: /^配る行/ })
    await expect(list.getByRole('row')).toHaveCount(6)
    const first = (await list.getByRole('row').nth(1).textContent()) ?? ''
    await expect(
      page
        .getByRole('table', { name: /^効果の上位の行/ })
        .getByRole('row')
        .nth(1),
    ).toContainText(first.match(/c\d+/)?.[0] ?? '-')

    // 上限を 2 件に変えて推論し直すと, 配る行が上位 2 件になる
    await page.goto(`/bundles/${bundle.id}`)
    await page.getByLabel(/^効果を見積もる行の表/).fill(customers)
    await page.getByLabel(/^配る数の上限/).fill('2')
    await page.getByRole('button', { name: '推論する' }).click()
    await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
      '効果の高い 2 件に配る',
      { timeout: 30_000 },
    )
    await openMore(page)
    await expect(page.getByText(/^効果の高い順に 2 件に配る/)).toBeVisible()
    const fewer = page.getByRole('table', { name: /^配る行/ })
    await expect(fewer.getByRole('row')).toHaveCount(3)
    await expect(fewer.getByRole('row').nth(1)).toHaveText(first)
    await expect(page.getByRole('heading', { name: /^意思決定/ })).toHaveCount(0)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('値段の推論パッケージを場所で登録して推論し, 選んだ値段と利益の比べと弾力性を見て, 上限を変えると選ぶ値段が上限の中に収まる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'price')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 列と言葉の説明, 値段の候補と上限, 実験の評価. 問題の設定と意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/^値段の決め方と前処理のレシピ/)).toBeVisible()
    await expect(page.getByText('-10 %, 0 %, +10 %, +20 %').first()).toBeVisible()
    await expect(page.getByRole('table', { name: /^実験の評価/ })).toContainText('検証用')
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    // 問題の欄を出す (つなぐと, 問題の判断を推論の欄の既定にする)
    await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()
    await expect(page.getByLabel(/^値段の候補/)).toHaveValue('-0.1, 0, 0.1, 0.2')
    await expect(page.getByLabel(/^値段を変える幅の上限/)).toHaveValue('0.1')

    // 新しい商品の値段を既定の候補と上限 (10 %) で選ぶ
    const products = path.join(root, 'products.csv')
    await page.getByLabel(/^値段を選ぶ商品の表/).fill(products)
    await page.getByRole('button', { name: '推論する' }).click()
    // 結論は値段を変える件数で, 判定はいつも灰 (判定できない). 内訳と表は「詳しく」の中
    const conclusion = page.getByRole('region', { name: '結論', exact: true })
    await expect(conclusion).toContainText(/件の値段を変える|値段を変える行はない/, {
      timeout: 30_000,
    })
    await expect(conclusion.locator('[data-verdict]')).toHaveText('この結果: 判定できない')
    await expect(page.getByRole('region', { name: '決めた前提' })).toContainText('±10%')
    await openMore(page)
    await expect(page.getByText(/^7 行のうち 6 行の販売数/)).toBeVisible()
    await expect(page.getByLabel('言葉の説明')).toContainText('弾力性は値段を 1 % 上げたとき')
    await expect(page.getByLabel('言葉の説明')).toContainText('値段を変える幅の上限は')
    await expect(
      page
        .getByRole('table', { name: /^弾力性の分布/ })
        .getByRole('row')
        .nth(1),
    ).toContainText('予測した行 (6 行)')
    await expect(page.getByRole('table', { name: /^実験の評価/ })).toContainText('テスト用')
    const limited = page.getByText('上限を超える候補の方が利益の大きい行').locator('xpath=..')
    await expect(limited).toBeVisible()
    const list = page.getByRole('table', { name: /^選んだ値段/ })
    await expect(list.getByRole('row')).toHaveCount(7)
    const changes = await list
      .getByRole('row')
      .evaluateAll((rows) => rows.slice(1).map((row) => row.children[5]?.textContent ?? ''))
    for (const change of changes) expect(['-10 %', '0 %', '+10 %']).toContain(change)
    await expect(list).not.toContainText('p99')

    // 上限を 20 % に広げて推論し直すと, 選ぶ割合は 20 % の中で, 上限を超える候補の方が良い行は 0
    await page.goto(`/bundles/${bundle.id}`)
    await page.getByLabel(/^値段を選ぶ商品の表/).fill(products)
    await page.getByLabel(/^値段を変える幅の上限/).fill('0.2')
    await expect(page.getByText(/^% では ±20 %/)).toBeVisible()
    await page.getByRole('button', { name: '推論する' }).click()
    await openMore(page)
    await expect(page.getByText(/変える幅の上限 0\.2\)/)).toBeVisible({ timeout: 30_000 })
    await expect(
      page
        .getByText('上限を超える候補の方が利益の大きい行')
        .locator('xpath=following-sibling::dd[1]'),
    ).toContainText('0 行')
    const wide = page.getByRole('table', { name: /^選んだ値段/ })
    await expect(wide.getByRole('row')).toHaveCount(7)
    const wider = await wide
      .getByRole('row')
      .evaluateAll((rows) => rows.slice(1).map((row) => row.children[5]?.textContent ?? ''))
    for (const change of wider) expect(['-10 %', '0 %', '+10 %', '+20 %']).toContain(change)
    await expect(page.getByRole('heading', { name: /^意思決定/ })).toHaveCount(0)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('需要の推論パッケージを場所で登録して推論し, 発注の数と見込みの損の比べと上限に到達した商品を見て, 損と上限を変えると発注の数が変わる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'demand')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  /** 発注の数の一覧の, 商品の id ごとの発注の数 */
  const ordersOf = async () => {
    const list = page.getByRole('table', { name: /^発注の数/ })
    await expect(list.getByRole('row')).toHaveCount(5)
    const cells = await list
      .getByRole('row')
      .evaluateAll((rows) =>
        rows
          .slice(1)
          .map((row) => [row.children[2]?.textContent ?? '', row.children[8]?.textContent ?? '']),
      )
    return Object.fromEntries(cells.map(([product, order]) => [product, Number(order)]))
  }
  try {
    // 推論パッケージの画面: 列と言葉の説明, 学んだ水準と損と上限, 実験の評価. 問題の設定と意思決定の欄は無い
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/^需要の決め方と前処理のレシピ/)).toBeVisible()
    await expect(page.getByText('0.1, 0.25, 0.5, 0.75, 0.9').first()).toBeVisible()
    await expect(page.getByRole('table', { name: /^実験の評価/ })).toContainText('検証用')
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    // 問題の欄を出す (つなぐと, 問題の判断を推論の欄の既定にする)
    await expect(page.getByRole('heading', { name: '問題', exact: true })).toBeVisible()
    await expect(page.getByLabel(/^品切れの損/)).toHaveValue('3')
    await expect(page.getByLabel(/^売れ残りの損/)).toHaveValue('1')
    await expect(page.getByLabel(/^発注の数の上限/)).toHaveValue('60')
    await expect(page.getByText(/^水準 τ = 0.75/)).toBeVisible()

    // 新しい記録の発注の数を既定の損と上限で決める
    const daily = path.join(root, 'daily.csv')
    await page.getByLabel(/^発注の数を決める日ごとの記録の表/).fill(daily)
    await page.getByRole('button', { name: '推論する' }).click()
    // 結論は発注する商品の件数. 内訳と表は「詳しく」の中
    await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
      /件の商品を発注する|発注する商品はない/,
      { timeout: 30_000 },
    )
    await expect(page.getByRole('region', { name: '決めた前提' })).toContainText('60 個')
    await openMore(page)
    await expect(page.getByText(/^5 商品のうち 4 商品の先の 7 日の需要/)).toBeVisible()
    await expect(page.getByLabel('言葉の説明')).toContainText('水準 τ は 品切れの損')
    await expect(page.getByLabel('言葉の説明')).toContainText('発注の数の上限は')
    await expect(
      page
        .getByText('前の期間と同じ数の発注の見込みの損')
        .locator('xpath=following-sibling::dd[1]'),
    ).toContainText('この決め方なら')
    await expect(
      page
        .getByRole('table', { name: /^需要の分位点の幅/ })
        .getByRole('row')
        .nth(1),
    ).toContainText('水準 0.1 から 0.9 まで')
    await expect(page.getByRole('table', { name: /^実験の評価/ })).toContainText('テスト用')
    const before = await ordersOf()
    expect(Object.keys(before)).not.toContain('p99')

    // 品切れの損を 9 にすると水準 τ が 0.9 に上がり, 発注の数は減らずに増える
    await page.goto(`/bundles/${bundle.id}`)
    await page.getByLabel(/^発注の数を決める日ごとの記録の表/).fill(daily)
    await page.getByLabel(/^品切れの損/).fill('9')
    await expect(page.getByText(/^水準 τ = 0.9/)).toBeVisible()
    await page.getByRole('button', { name: '推論する' }).click()
    await openMore(page)
    await expect(page.getByText(/水準 0\.9、上限 60\)/)).toBeVisible({ timeout: 30_000 })
    const after = await ordersOf()
    for (const key of Object.keys(before)) expect(after[key]).toBeGreaterThanOrEqual(before[key]!)
    const sum = (orders: Record<string, number>) =>
      Object.values(orders).reduce((total, value) => total + value, 0)
    expect(sum(after)).toBeGreaterThan(sum(before))

    // 上限を 1 にすると, 上限を超える商品は 1 で切り, 上限に到達した商品として数える
    await page.goto(`/bundles/${bundle.id}`)
    await page.getByLabel(/^発注の数を決める日ごとの記録の表/).fill(daily)
    await page.getByLabel(/^品切れの損/).fill('9')
    await page.getByLabel(/^発注の数の上限/).fill('1')
    await page.getByRole('button', { name: '推論する' }).click()
    await openMore(page)
    await expect(page.getByText(/水準 0\.9、上限 1\)/)).toBeVisible({ timeout: 30_000 })
    const capped = Object.values(after).filter((value) => value > 1).length
    expect(capped).toBeGreaterThan(0)
    await expect(
      page
        .getByText('上限に到達した商品', { exact: true })
        .locator('xpath=following-sibling::dd[1]'),
    ).toContainText(`${capped} 商品`)
    const limited = await ordersOf()
    for (const value of Object.values(limited)) expect(value).toBeLessThanOrEqual(1)
    await expect(
      page.getByRole('table', { name: /^発注の数/ }).getByText('上限に到達', { exact: true }),
    ).toHaveCount(capped)
    await expect(page.getByRole('heading', { name: /^意思決定/ })).toHaveCount(0)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('前に作った学習済みのモデルの推論パッケージを場所で登録し, ライセンスの警告と重みの保存場所を見て, 画像の種類を推論する', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'ready')
  const images = path.join(root, 'images')
  // 足し方には学習済みのモデルから作る入口が無い
  await page.goto('/')
  await expect(await addWay(page, '学習の結果から作る')).toBeVisible()
  await expect(await addWay(page, '学習済みのモデルから作る')).toHaveCount(0)

  // 推論パッケージの画面: ライセンスの警告, 出どころ, 重みの保存場所. 意思決定の欄と
  // 問題の欄は出さない (合う問題の設定が無い)
  const id = await registerFresh(page.request, path.join(root, 'bundle'))
  try {
    await page.goto(`/bundles/${id}`)
    await expect(page.getByRole('heading', { name: '色の分類' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('note', { name: 'ライセンスの警告' })).toBeVisible()
    // (ライセンスの警告の 1 文も同じ名前で始まるので, 出どころの行だけを見る)
    await expect(page.getByText('e2e の colors (重み V1)', { exact: true })).toBeVisible()
    await expect(page.getByText(/e2e-colors-0123abcd\.pth/)).toBeVisible()
    await expect(page.getByText(/保存場所にない/)).toBeVisible()
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    await expect(page.getByText(/をつなぐと、損得と結論の決め方/)).toHaveCount(0)

    // 画像のディレクトリを推論し, 種類の名前と確信度を見る (読めない画像は飛ばす)
    await page.getByLabel(/推論する画像/).fill(images)
    await page.getByRole('button', { name: '推論する' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText('4 件のうち 3 件を予測')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText(/意思決定、過去のデータでのバックテスト/)).toBeVisible()
    await expect(page.getByRole('heading', { name: /^意思決定/ })).toHaveCount(0)
    const table = page.getByRole('table', { name: '予測と判断の表' })
    await expect(table.getByRole('row').filter({ hasText: 'a_red.png' })).toContainText('赤いもの')
    await expect(table.getByRole('row').filter({ hasText: 'c_blue.png' })).toContainText('青いもの')
    await expect(table.getByRole('columnheader', { name: '信頼度' })).toBeVisible()
  } finally {
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('検索の推論パッケージを場所で登録してクエリの写真を推論し, 近い順の写真と待ち時間と評価を見て, 件数を変えると並ぶ写真の数が変わる', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'search')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 学習済みのモデルの出どころと, 索引, 返す件数, 待ち時間の上限, 骨組みの評価
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByText(/^登録した写真 9 枚の埋め込み/)).toBeVisible()
    await expect(page.getByText('5,000 ms (ガードレール指標。1 件のクエリあたり)')).toBeVisible()
    await expect(page.getByText(/Recall@K 1\.000、NDCG@K 1\.000/)).toBeVisible()
    await expect(page.getByLabel(/^返す件数 K/)).toHaveValue('3')
    // 問題の欄は出さず, 返す件数の既定が推論パッケージの値であることを書く
    await expect(page.getByText(/返す件数の既定は推論パッケージを作ったときの値。/)).toBeVisible()
    await expect(page.getByRole('heading', { name: '問題', exact: true })).toHaveCount(0)

    // 問いの写真を推論して, 問いごとの近い写真を見る
    await page.getByLabel(/^クエリの写真/).fill(path.join(root, 'queries'))
    await page.getByRole('button', { name: '探す' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(
      page.getByText(/^クエリの写真 3 枚のうち 2 枚に、索引の写真 9 枚から近い順に上位 3 件/),
    ).toBeVisible({ timeout: 30_000 })
    const list = page.getByRole('list', { name: 'クエリごとの似た写真' })
    await expect(list.getByRole('img', { name: /^1 位の写真 red\// })).toBeVisible()
    await expect(list.getByRole('img', { name: /^1 位の写真 blue\// })).toBeVisible()
    await expect(list.getByRole('img')).toHaveCount(2 * 4)
    await expect(list.getByText(/^並べられなかった: \S/)).toBeVisible()
    // 縮小画像が読めて, 画面に出る (読み終わるまで待つ)
    const first = list.getByRole('img').first()
    await expect
      .poll(() => first.evaluate((image) => (image as HTMLImageElement).naturalWidth))
      .toBeGreaterThan(0)
    await expect(page.getByText(/^中央値 [\d.]+ ms、最大 [\d.]+ ms$/)).toBeVisible()
    await expect(page.getByText('5,000 ms。超えたクエリ 0 枚')).toBeVisible()

    // 件数を 1 にすると問いごとに 1 枚
    await page.goto(`/bundles/${bundle.id}`)
    await page.getByLabel(/^クエリの写真/).fill(path.join(root, 'queries'))
    await page.getByLabel(/^返す件数 K/).fill('1')
    await page.getByRole('button', { name: '探す' }).click()
    // 結果の内訳, 表, 種類のカードは「詳しく」の中
    await openMore(page)
    await expect(page.getByText(/近い順に上位 1 件/)).toBeVisible({ timeout: 30_000 })
    await expect(
      page.getByRole('list', { name: 'クエリごとの似た写真' }).getByRole('img'),
    ).toHaveCount(2 * 2)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

test('学習済みの埋め込みのグループ分けの推論パッケージを場所で登録して商品の写真をグループに分け, グループの要約とグループの安定性と代表の写真とグループの中心から遠い写真を見る', async ({
  page,
}) => {
  const root = path.resolve(import.meta.dirname, '.work', 'group-ready')
  const bundle = { id: await registerFresh(page.request, path.join(root, 'bundle')) }
  try {
    // 推論パッケージの画面: 学習済みのモデルの出どころと前処理, 群の要約の列, 群の数, 学習の群の安定性
    await page.goto(`/bundles/${bundle.id}`)
    await expect(page.getByRole('heading', { name: '商品の写真のグループ' })).toBeVisible()
    // (ライセンスの警告の 1 文も同じ名前で始まるので, 出どころの行だけを見る)
    await expect(page.getByText('e2e の colors (重み V1)', { exact: true })).toBeVisible()
    await expect(page.getByText('グループの要約の列 (2)')).toBeVisible()
    await expect(page.getByText(/^3 個 \(学習で 12 行を分けた。埋め込みの幅 3\)/)).toBeVisible()
    await expect(
      page.getByRole('table', { name: '学習のグループの安定性 (モデル、比べる相手、差)' }),
    ).toContainText('0.960')
    await expect(page.getByRole('region', { name: '意思決定' })).toHaveCount(0)
    await expect(page.getByText(/テンプレートの成果物からコピーした/)).toBeVisible()
    // 群に分けた写真を渡して作った推論パッケージ (バージョン 17) は遠い行の上限を持つ
    await expect(page.getByText('遠い行の上限')).toBeVisible()
    await expect(
      page.getByText(/^学習の 12 行のグループの中心までの距離の 99 % 点 \(グループ 0 /),
    ).toBeVisible()

    // 一覧にも学習済みのモデルの出どころを添える
    await page.goto('/')
    await expect(page.getByText(/グループ分け \(e2e\)/).first()).toBeVisible()
    await page.goto(`/bundles/${bundle.id}`)

    // 新しい商品の写真のディレクトリを群に分ける
    await page.getByLabel(/^グループに分ける写真/).fill(path.join(root, 'new'))
    await page.getByRole('button', { name: '推論する' }).click()

    // 結果: 結論のカードにグループの数, 「詳しく」に件数の文, 群の要約 (写真の幅と高さ), 群の安定性
    await expect(page.getByRole('region', { name: '結論', exact: true })).toContainText(
      '7 件のうち 6 件を 3 個のグループに分けた',
      { timeout: 30_000 },
    )
    await openMore(page)
    await expect(
      page.getByText('7 行のうち 6 行を 3 個のグループに割り当てた (1 行は割り当てられず)'),
    ).toBeVisible()
    await expect(
      page.getByText(/^学習のグループの安定性 \(種を変えて作り直す、5 回\)/),
    ).toBeVisible()
    const summary = page.getByRole('table', {
      name: 'グループの要約 (グループごとの件数、割合、安定性、列の特徴と全体)',
    })
    await expect(summary.locator('thead th')).toHaveText([
      'グループ',
      '件数',
      '割合',
      '学習のときの割合',
      '安定性',
      'width (平均)',
      'height (平均)',
      '行を見る',
    ])
    await expect(summary.locator('tbody tr')).toHaveCount(4)
    await expect(summary.locator('tbody tr').nth(1)).toContainText('16.7%')
    await expect(summary.locator('tbody tr').nth(3)).toContainText('全体')
    const stability = page.getByRole('table', {
      name: '学習のグループの安定性 (モデル、比べる相手、差)',
    })
    await expect(stability.locator('tbody tr').nth(2)).toContainText('+0.230')
    await expect(
      page.getByText(/写真を縮めた画素をそのまま k-means で分けたグループ/).first(),
    ).toBeVisible()

    // 群の代表の行は写真の縮小画像と場所を持つ
    const representatives = page.getByRole('table', {
      name: 'グループの代表の行 (グループごとに中心に近い順の行、距離、グループの要約の列の値)',
    })
    await expect(representatives.locator('thead th')).toHaveText([
      'グループ',
      '写真',
      '順位',
      '#',
      '距離',
      'path',
      'width',
      'height',
      '行を見る',
    ])
    await expect(representatives).toContainText('n2_green.png')
    // 赤 3 枚, 緑 1 枚, 青 2 枚の縮小画像が読めて, 画面に出る (読み終わるまで待つ)
    await representatives.scrollIntoViewIfNeeded()
    const photos = representatives.getByRole('img')
    await expect(photos).toHaveCount(6)
    await expect(
      representatives.getByRole('img', { name: 'グループ 1 の 1 番目の代表の写真 n2_green.png' }),
    ).toBeVisible()
    await expect
      .poll(() =>
        photos.evaluateAll((images) =>
          images.every((image) => (image as HTMLImageElement).naturalWidth > 0),
        ),
      )
      .toBe(true)

    // 群 1 (緑) の写真だけを見て, 読めない写真は理由を出す
    const rows = page.getByRole('table', {
      name: 'グループに割り当てた行 (行ごとのグループと距離)',
    })
    await page.getByRole('button', { name: 'グループ 1 の行を見る' }).click()
    await expect(rows.locator('tbody tr')).toHaveCount(1)
    await expect(rows.locator('tbody tr').first()).toContainText('n2_green.png')
    await page.getByLabel('グループで絞る').selectOption('')
    await page.getByLabel('状態で絞る').selectOption('skipped')
    await expect(rows.locator('tbody tr')).toHaveCount(1)
    // 読めない理由の文は ML-Inference が返すのでコピーせず, 理由があることを確かめる
    await expect(rows.locator('tbody tr').first().locator('td').last()).not.toBeEmpty()
    await page.getByLabel('状態で絞る').selectOption('')

    // 学習に無い淡い赤の写真は赤の群に入るが群の中心から遠い
    await expect(
      page.getByText(/^1 行はグループの中心から学習のときより遠い \(.*グループ 0 1 行\)/),
    ).toBeVisible()
    await expect(page.getByText('中心から遠い行 1 行')).toBeVisible()
    const far = page.getByRole('table', {
      name: 'グループの中心から遠い行 (グループごとの遠い行の件数と距離の上限、全体)',
    })
    await expect(far.locator('thead th')).toHaveText([
      'グループ',
      '遠い行',
      '距離の上限',
      '遠い行を見る',
    ])
    await expect(far.locator('tbody tr')).toHaveCount(4)
    await expect(far.locator('tbody tr').nth(3)).toContainText('全体')
    await page.getByRole('button', { name: 'グループ 0 の遠い行を見る' }).click()
    await expect(page.getByLabel('グループで絞る')).toHaveValue('0')
    await expect(page.getByLabel('遠さで絞る')).toHaveValue('true')
    await expect(rows.locator('tbody tr')).toHaveCount(1)
    await expect(rows.locator('tbody tr').first()).toContainText('n5_pale.png')
    await expect(rows.locator('tbody tr').first()).toContainText('遠い')
    // 遠くない行は赤の群の残りの 2 枚
    await page.getByLabel('遠さで絞る').selectOption('false')
    await expect(rows.locator('tbody tr')).toHaveCount(2)
  } finally {
    await page.request.delete(`/api/bundles/${bundle.id}`)
  }
})

// 段に分けた問題で条件を変えた結果に名前を付け, 答え合わせの数を並べて比べる
// (e2e/make_chain.py が作った問題と実験. 傘の段は湿度ありと雨の量だけの 2 つ. 推論パッケージを
// 足すので, 一覧が空であることを見る他のテストより後に置く)
test('条件を変えた段をつないだ結果に名前を付けて、答え合わせの数を並べて比べる', async ({
  page,
}) => {
  const places = JSON.parse(
    fs.readFileSync(path.resolve(import.meta.dirname, '.work', 'chain', 'places.json'), 'utf-8'),
  ) as Record<string, { dataset: string; spec: string; weights: string } | string>
  const create = async (key: string, name: string) => {
    const place = places[key] as { dataset: string; spec: string; weights: string }
    const response = await page.request.post('/api/bundles/create', {
      data: { name, spec: place.spec, dataset: place.dataset, weights: place.weights },
    })
    expect(response.status(), await response.text()).toBe(201)
    return String((await response.json()).id)
  }
  const weather = await create('weather', '天気_3日後の雨')
  const umbrella = await create('umbrella', '傘_湿度あり')
  const rainOnly = await create('rain_only', '傘_雨の量だけ')
  const problem = String(places.problem)
  for (const part of [umbrella, rainOnly]) {
    const response = await page.request.post(`/api/chains/${problem}/predict`, {
      data: { bundles: { 天気: weather, 傘: part }, source: places.source },
    })
    expect(response.status(), await response.text()).toBe(201)
  }

  // 段をつなぐ画面の「この問題の結果」に, 後の結果は前の結果との違いの案で並ぶ. 推論する
  // データの既定は前に段をつないで推論したファイル
  await page.goto(`/chains/${problem}`)
  await expect(page.getByLabel(/推論するデータ/)).toHaveValue(
    fs.realpathSync(String(places.source)),
  )
  // 1 段目 (天気) の欄には, 傘の段の推論パッケージを並べない (逆も同じ)
  await expect(page.locator('#chain-part-0 option')).toContainText([
    '選んでください',
    '天気_3日後の雨',
  ])
  await expect(page.locator('#chain-part-0')).not.toContainText('傘_湿度あり')
  await expect(page.locator('#chain-part-1')).toContainText('傘_湿度あり')
  await expect(page.locator('#chain-part-1')).not.toContainText('天気_3日後の雨')
  const results = page.getByRole('region', { name: 'この問題の結果' })
  const hint = '2 段目「傘」から humidity の列を外した'
  await expect(results.getByText('(名前の案)')).toBeVisible()
  await results.getByRole('link', { name: hint }).click()

  // 結果の画面で案をそのまま名前にする
  await expect(page.getByText('(前の結果との違いから作った案)')).toBeVisible()
  await page.getByRole('button', { name: 'この名前にする' }).click()
  await expect(page.getByRole('button', { name: '名前を変える' })).toBeVisible()

  // 前の結果には名前を書いて付ける
  await page.goto(`/chains/${problem}`)
  await expect(results.getByText('(名前の案)')).toHaveCount(0)
  await results.getByRole('listitem').filter({ hasNotText: hint }).getByRole('link').click()
  await expect(page.getByText('まだ付けていません')).toBeVisible()
  await page.getByRole('button', { name: '名前を付ける' }).click()
  await page.getByLabel('名前', { exact: true }).fill('湿度と雨の量')
  await page.getByRole('button', { name: '保存' }).click()
  // 付けた名前が見出しになる
  await expect(page.getByRole('heading', { level: 1, name: '湿度と雨の量' })).toBeVisible()
  await expect(page.getByRole('button', { name: '名前を変える' })).toBeVisible()

  // 2 つを選んで比べる (推論した順に並び, 名前が列の見出しになる)
  await page.goto(`/chains/${problem}`)
  await expect(results.getByRole('checkbox')).toHaveCount(2)
  for (const box of await results.getByRole('checkbox').all()) await box.check()
  await results.getByRole('button', { name: '選んだ結果を比べる (2 件)' }).click()
  await expect(page.getByText('「傘を持っていくか」の段をつないだ 2 つの結果')).toBeVisible()
  const changes = page.getByRole('region', { name: '何が違うか' })
  // (結果は「結果 n (時刻)」で指し, 案をそのまま付けた名前と違いの文を 2 回並べない)
  await expect(changes.getByRole('listitem')).toHaveText(
    new RegExp(`^結果 1 \\(.+\\) → 結果 2 \\(.+\\): ${hint}。$`),
  )
  const headers = page.getByRole('columnheader')
  await expect(headers.nth(1)).toContainText('湿度と雨の量')
  await expect(headers.nth(2)).toContainText(hint)
  const row = (name: string) =>
    page
      .getByRole('row')
      .filter({ has: page.getByRole('rowheader', { name: new RegExp(`^${name}(違う)?$`) }) })
  await expect(row('見逃し')).toContainText('日')
  await expect(row('2 段目「傘」で使った列')).toContainText('humidity、rain')
  await expect(row('2 段目「傘」で使った列')).toContainText('違う')
  await expect(row('1 段目「天気」の元の実験')).toContainText('weather/2026-12-08/09-00-00')
  // 英字の列の名前やプログラムの引数を見出しに出さない
  await expect(
    page.getByRole('rowheader', { name: /false_alarm|miss_cost|header_row/ }),
  ).toHaveCount(0)
})

// 気象庁のサイトから落とした CSV (先頭に説明の行があり, Shift_JIS) をそのまま入れても, 推論
// パッケージ 1 つの画面で読み方を決めて推論できる (e2e/make_chain.py が作った天気の段の実験と,
// 同じ日を気象庁の形で書いたファイル)
test('推論パッケージ 1 つの画面でも、気象庁の CSV の読み方を決めて推論する', async ({ page }) => {
  const places = JSON.parse(
    fs.readFileSync(path.resolve(import.meta.dirname, '.work', 'chain', 'places.json'), 'utf-8'),
  ) as Record<string, { dataset: string; spec: string; weights: string } | string>
  const place = places.weather as { dataset: string; spec: string; weights: string }
  const created = await page.request.post('/api/bundles/create', {
    data: {
      name: '天気_気象庁の形',
      spec: place.spec,
      dataset: place.dataset,
      weights: place.weights,
    },
  })
  expect(created.status(), await created.text()).toBe(201)
  const id = String((await created.json()).id)
  let resultId = ''
  try {
    await page.goto(`/bundles/${id}`)
    await page.getByLabel(/^推論するデータ/).fill(String(places.jma))

    // 学習のときの読み方では読めないので, 理由と, ファイルから作った案を入れた欄を出す
    const panel = page
      .locator('div', { has: page.getByRole('heading', { name: '読み方を決める' }) })
      .last()
    await expect(
      panel.getByText(/^学習のときの読み方では、jma\.csv を表として読めません。/),
    ).toBeVisible({
      timeout: 30_000,
    })
    await expect(panel.getByText(/読み方で読めません: /)).toHaveCount(0)
    await expect(panel.getByLabel('列の名前の行')).toHaveValue('4')
    await expect(panel.getByLabel('データの始まる行')).toHaveValue('7')
    await expect(panel.getByText(/ファイルに無い列があります: /)).toBeVisible()
    const run = page.getByRole('button', { name: '推論する' })
    await expect(run).toBeDisabled()

    // ファイルの列に, モデルが使う名前を付ける
    const name = (position: number, header: string) =>
      panel.getByLabel(`左から ${position} 列目 (${header}) の推論で使う名前`)
    await name(1, '年月日').fill('date')
    await name(2, '平均湿度(％)').fill('humidity')
    await name(4, '平均現地気圧(hPa)').fill('pressure')
    await name(6, '降水量の合計(mm)').fill('rain')
    await expect(panel.getByText('この読み方で、4 列、30 行を読めます。')).toBeVisible({
      timeout: 30_000,
    })

    // 決めた読み方で推論し, 結果の画面へ移る
    await expect(run).toBeEnabled()
    await run.click()
    await expect(page).toHaveURL(/\/results\/[^/]+$/, { timeout: 30_000 })
    resultId = page.url().split('/').pop() ?? ''
    await expect(page.getByText(/^30 件の値を予測した。/)).toBeVisible({ timeout: 30_000 })
    // 右の補足の欄に, 決めた読み方を出す (開き直したときに, どの読み方で読んだかが分かるように)
    await expect(
      page
        .getByRole('complementary', { name: 'この結果の補足' })
        .getByText(
          '読み方: 列の名前は 4 行目、データは 7 行目から、使う列は date、humidity、pressure、rain',
        ),
    ).toBeVisible()
  } finally {
    if (resultId) await page.request.delete(`/api/results/${resultId}`)
    await page.request.delete(`/api/bundles/${id}`)
  }
})

test('段をつないで 3 日後を答えた結果で, 日付ごとの表の実際の列が上の答え合わせの数とそろう', async ({
  page,
}) => {
  // e2e/make_chain_result.py が作った結果 (正解の列は 0.0 と 1.0 の数) を, 推論の結果の
  // 保存場所にコピーして開く
  // (他のテストの結果の一覧を変えないよう, 終わったら消す)
  const work = path.resolve(import.meta.dirname, '.work')
  const id = fs.readdirSync(path.join(work, 'chain-result'))[0]
  const place = path.join(work, 'home', 'results', id)
  fs.cpSync(path.join(work, 'chain-result', id), place, { recursive: true })
  try {
    await page.goto(`/results/${id}`)
    const counts = page.getByRole('list', { name: '答え合わせの数' })
    await expect(counts).toBeVisible({ timeout: 30_000 })
    const expected: Record<string, [string, number]> = {
      hit: ['必要だった (当たり)', 1],
      miss: ['必要だった (見逃し)', 1],
      false_alarm: ['必要が無かった (空振り)', 1],
      pass: ['必要が無かった (見送り)', 6],
      pending: ['まだ分からない', 3],
    }
    for (const [key, [, count]] of Object.entries(expected)) {
      await expect(counts.locator(`[data-outcome="${key}"]`)).toContainText(`${count} 日`)
    }

    // 表の日付は答えの日 (3 日後) で, 実際はその日に傘が要ったか
    const table = page
      .getByRole('table')
      .filter({ has: page.getByRole('columnheader', { name: '実際' }) })
    const rows = table.locator('tbody tr')
    await expect(rows).toHaveCount(12)
    await expect(rows.filter({ hasText: '2026-01-05' })).toContainText('必要だった (見逃し)')
    await expect(rows.filter({ hasText: '2026-01-07' })).toContainText('必要だった (当たり)')
    await expect(rows.filter({ hasText: '2026-01-11' })).toContainText('必要が無かった (空振り)')
    // 表の行を数えても, 上の数と同じ
    for (const [label, count] of Object.values(expected)) {
      await expect(rows.filter({ hasText: label })).toHaveCount(count)
    }
  } finally {
    fs.rmSync(place, { recursive: true, force: true })
  }
})
