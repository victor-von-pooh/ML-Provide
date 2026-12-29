import { installText, roughTime } from './askedTexts'

test.each([
  [1, '約 5 秒'],
  [31, '約 30 秒'],
  [59, '約 1 分'],
  [770, '約 13 分'],
  [3590, '約 1 時間'],
  [5400, '約 1 時間 30 分'],
  [7100, '約 2 時間'],
])('%d 秒を、おおよその時間の言葉にする', (seconds, text) => {
  expect(roughTime(seconds)).toBe(text)
})

test('入れ方は、開いているアプリのもの', () => {
  expect(installText('transformers', true)).toContain(
    'ML-Studio のフォルダに移って make extras EXTRAS="huggingface" を実行し',
  )
})
