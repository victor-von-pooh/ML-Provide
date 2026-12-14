import { expect, type Page } from '@playwright/test'

/**
 * 画面に出た「調整する」「詳しく見る」のたたむ欄 (Fold) を, 出たときに 1 度だけ開く.
 * 欄の中身を確かめる e2e のため. たたんだ形で始まることと ① 決める欄の操作は, この関数を
 * 使わない three-columns.spec.ts で確かめる. 1 度開いた欄は, テストが閉じても開き直さない
 *
 * @param page - 開く画面
 */
export async function autoOpenFolds(page: Page) {
  await page.addInitScript(() => {
    const open = () => {
      for (const button of document.querySelectorAll<HTMLButtonElement>(
        'h2 > button[aria-expanded="false"], h3 > button[aria-expanded="false"]',
      )) {
        const text = button.textContent ?? ''
        if (button.dataset.autoOpened || !/^(調整する|詳しく見る)/.test(text)) continue
        button.dataset.autoOpened = 'true'
        button.click()
      }
    }
    new MutationObserver(open).observe(document, { childList: true, subtree: true })
  })
}

/**
 * たたむ欄を開く. 開いていればそのまま (2 回押すと閉じるため)
 *
 * @param page - 開く画面
 * @param title - 欄の見出し
 */
export async function openFold(page: Page, title: '調整する' | '詳しく見る') {
  const button = page.getByRole('button', { name: new RegExp(`^${title}`) })
  await expect(button).toBeVisible({ timeout: 30_000 })
  if ((await button.getAttribute('aria-expanded')) !== 'true') await button.click()
  await expect(button).toHaveAttribute('aria-expanded', 'true')
}
