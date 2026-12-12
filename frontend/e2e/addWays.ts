import type { Locator, Page } from '@playwright/test'

/**
 * 推論の最初の画面で「推論パッケージを足す」を開き (閉じていれば), 足し方のボタンを返す.
 * 足すボタンは一覧を読み終えてから出るので, 開いているかは一覧の後で見る
 *
 * @param page - 推論の最初の画面を開いたページ
 * @param name - 足し方のボタンの名前 (「実験の一覧から登録」など)
 * @returns 足し方のボタン
 */
export async function addWay(page: Page, name: string): Promise<Locator> {
  const toggle = page.getByRole('button', { name: '推論パッケージを足す' })
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click()
  return page.getByRole('list', { name: '推論パッケージの足し方' }).getByRole('button', { name })
}
