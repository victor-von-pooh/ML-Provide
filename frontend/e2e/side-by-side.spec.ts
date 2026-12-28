import path from 'node:path'

import { expect, test, type APIRequestContext } from '@playwright/test'

/** 見比べの API の返事のうち, ここで見る所 */
interface View {
  id: string
  pairs: { left: string | null }[]
  result: { chosen: string | null; models: { bundle: string; measurement: string }[] } | null
}

/** ノイズから画像を作る推論パッケージを, 画面と同じ API で作る */
async function createImages(request: APIRequestContext, name: string, seed: number) {
  const root = path.resolve(import.meta.dirname, '.work', 'images')
  const response = await request.post('/api/bundles/create', {
    data: {
      name,
      spec: path.join(root, 'denoiser.yaml'),
      weights: path.join(root, `weights-${seed}.pt`),
      inputs: { noisy: { source: 'state' }, step: { source: 'time' } },
      form: 'image',
      output_options: { shape: [1, 8, 8] },
      procedure: { name: 'ddim', steps: 2, seed: 0 },
    },
  })
  expect(response.status(), await response.text()).toBe(201)
  return ((await response.json()) as { id: string }).id
}

test('2 つのモデルが作った画像を 30 組見比べて答えると, どちらが良いかが出て「どれにするか」にも答えられる', async ({
  page,
}) => {
  const { request } = page
  const bundles = [
    await createImages(request, '前のモデル', 0),
    await createImages(request, '新しいモデル', 1),
  ]
  let id = ''
  try {
    // 推論パッケージの画面で相手を選んで始める
    await page.goto(`/bundles/${bundles[0]}`)
    const card = page.getByRole('region', { name: 'ほかのモデルと見比べる' })
    await card.getByLabel('見比べる相手').selectOption({ label: '新しいモデル' })
    await card.getByRole('button', { name: '見比べる' }).click()
    await expect(page.getByRole('heading', { name: /^1 組目/ })).toBeVisible({ timeout: 30_000 })
    id = new URL(page.url()).pathname.split('/').at(-1) ?? ''
    const read = async () => (await (await request.get(`/api/side-by-side/${id}`)).json()) as View

    // 見終わるまで, API の返事からも, どちらのモデルが作ったかは分からない
    expect((await read()).pairs.every((pair) => pair.left === null)).toBe(true)

    // いつも左を選ぶ. 左右は半分ずつなので, 30 組ではどちらが良いか分からない
    const same = page.getByRole('button', { name: '同じくらい' })
    for (let number = 1; number <= 30; number += 1) {
      await expect(page.getByRole('heading', { name: new RegExp(`^${number} 組目`) })).toBeVisible()
      await expect(same).toBeEnabled()
      await page.keyboard.press('ArrowLeft')
    }
    await page.getByRole('button', { name: '結果を見る' }).click()
    await expect(
      page.getByRole('heading', { name: '30 組では、どちらが良いか分かりませんでした' }),
    ).toBeVisible()

    // 測った結果が 2 つ残り, 測り直さずに「どれにするか」に答えられる
    const { result } = await read()
    const [first, second] = result?.models ?? []
    const metric = { name: '人の目で見た良さ', better: 'higher', form: 'rate' }
    const answer = await request.post('/api/measurements/answer', {
      data: {
        question: {
          text: '新しいモデルに替えるか',
          kind: 'choose',
          evaluation: { name: metric.name, method: 'human', metric },
        },
        measurement: second?.measurement,
        other: first?.measurement,
      },
    })
    expect(answer.status(), await answer.text()).toBe(200)
    expect(((await answer.json()) as { answer: { answer: string } }).answer.answer).toBe('unknown')

    // 分からなかったので, 1 度だけ組を足せる
    await page.getByRole('button', { name: 'あと 30 組見る' }).click()
    await expect(page.getByRole('heading', { name: /^31 組目/ })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('button', { name: '1 つ前に戻る' })).toBeDisabled()
  } finally {
    // 他のテストの一覧に残さない
    if (id) await request.delete(`/api/side-by-side/${id}`)
    for (const bundle of bundles) await request.delete(`/api/bundles/${bundle}`)
  }
})

test('2 つのモデルに同じ文を渡して作った文を読み比べ, 使える件が少なくても, どちらが良いかに答えられる', async ({
  page,
}) => {
  const { request } = page
  const root = path.resolve(import.meta.dirname, '.work', 'texts')
  const bundles: string[] = []
  for (const [name, seed] of [
    ['前の文のモデル', 1],
    ['新しい文のモデル', 2],
  ]) {
    const response = await request.post('/api/bundles', {
      data: { path: path.join(root, `writer-${seed}`), name },
    })
    expect(response.status(), await response.text()).toBe(201)
    bundles.push(((await response.json()) as { id: string }).id)
  }
  let id = ''
  try {
    await page.goto(`/bundles/${bundles[0]}`)
    const card = page.getByRole('region', { name: 'ほかのモデルと見比べる' })
    await card.getByLabel('見比べる相手').selectOption({ label: '新しい文のモデル' })
    const start = card.getByRole('button', { name: '見比べる' })
    await expect(start).toBeDisabled()
    await card.getByLabel('2 つのモデルに渡す文のデータ').fill(path.join(root, 'fresh.csv'))
    await start.click()

    // 渡した文と 2 つの文がそろってから答える. ↓ は長い文を読むのに使うので, 答えにならない
    await expect(page.getByRole('heading', { name: /^1 組目/ })).toBeVisible({ timeout: 30_000 })
    id = new URL(page.url()).pathname.split('/').at(-1) ?? ''
    await expect(page.getByLabel('1 組目の渡した文', { exact: true })).toHaveText(/^[あ-こ]{4}$/)
    await expect(page.getByLabel('1 組目の左', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: '同じくらい' })).toBeEnabled()
    await page.keyboard.press('ArrowDown')
    await expect(page.getByRole('heading', { name: /^1 組目/ })).toBeVisible()

    // 使える 12 件より多くの組は作らない. いつも左を選ぶので, どちらが良いかは分からない
    const view = (await (await request.get(`/api/side-by-side/${id}`)).json()) as View
    const total = view.pairs.length
    expect(total).toBeGreaterThanOrEqual(5)
    expect(total).toBeLessThanOrEqual(12)
    for (let number = 1; number <= total; number += 1) {
      await expect(page.getByRole('heading', { name: new RegExp(`^${number} 組目`) })).toBeVisible()
      await expect(page.getByRole('button', { name: '左が良い' })).toBeEnabled()
      await page.keyboard.press('ArrowLeft')
    }
    await page.getByRole('button', { name: '結果を見る' }).click()
    const result = page.getByRole('region', { name: '見比べた結果' })
    await expect(result).toContainText(`見比べた組が ${total} 組と少ないので`)

    // 使える件が残っていないので組は足せず, 組ごとの文とモデルを見られる
    await expect(page.getByRole('button', { name: /組を足す/ })).toHaveCount(0)
    await page.getByRole('button', { name: '組ごとのモデルと答え' }).click()
    await expect(page.getByLabel('1 組目の「新しい文のモデル」', { exact: true })).toBeVisible()
  } finally {
    // 他のテストの一覧に残さない
    if (id) await request.delete(`/api/side-by-side/${id}`)
    for (const bundle of bundles) await request.delete(`/api/bundles/${bundle}`)
  }
})
