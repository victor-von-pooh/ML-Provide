import { fireEvent, screen } from '@testing-library/react'

/**
 * 推論の最初の画面で「推論パッケージを足す」を開き (閉じていれば), 足し方のボタンを返す
 *
 * @param name - 足し方のボタンの名前 (「実験の一覧から登録」など)
 * @returns 足し方のボタン
 */
export async function findAddWay(name: string): Promise<HTMLElement> {
  const toggle = await screen.findByRole('button', { name: '推論パッケージを足す' })
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle)
  return screen.findByRole('button', { name })
}
