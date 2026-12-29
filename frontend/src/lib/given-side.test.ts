import type { Description, GivenSide } from '../api/types'
import { besideHint, besideLabel } from './beside'
import { sideHint, sideLabel } from './given-side'

/** 前と後の写真で学習し, 後だけを使う式の, 渡す側 */
const after: GivenSide = {
  name: '後',
  kind: 'image',
  unneeded: [{ name: '前', kind: 'image' }],
}

test('渡す側の名前と、もう片方が要らないことを言う', () => {
  expect(sideLabel(after)).toBe('推論するデータ (「後」の画像のファイルか、画像を並べたフォルダ)')
  expect(sideHint(after)).toBe(
    '「後」の画像だけを使う。組にして学習した「前」の画像は要らない。学習のときと同じ置き方のフォルダも渡せる。読めない件は、理由を付けて飛ばす。',
  )
})

test('渡す側に名前が無ければ、要らない側だけを言う', () => {
  const photo = { name: null, kind: 'image', unneeded: [{ name: '温度', kind: 'array' }] }
  expect(sideLabel(photo)).toBe('推論するデータ (画像のファイルか、画像を並べたフォルダ)')
  expect(sideHint(photo)).toMatch(/^組にして学習した「温度」の配列は要らない。学習のとき/)
})

test('写真と組にした配列だけを使う式では、フォルダで渡すように言う', () => {
  const grid = { name: '温度', kind: 'array', unneeded: [] }
  expect(sideLabel(grid)).toBe('推論するデータ (「温度」の配列を並べたフォルダ)')
  expect(sideHint(grid)).toBe(
    '「温度」の配列だけを使う。学習のときと同じ置き方のフォルダも渡せる。読めない件は、理由を付けて飛ばす。',
  )
})

test('要らない側が 2 つ以上なら、全て言う', () => {
  const voice = {
    name: 'mix',
    kind: 'audio',
    unneeded: [
      { name: 'voice', kind: 'audio' },
      { name: 'noise', kind: 'audio' },
    ],
  }
  expect(sideLabel(voice)).toBe('推論するデータ (「mix」の音声のファイルか、音声を並べたフォルダ)')
  expect(sideHint(voice)).toMatch(
    /^「mix」の音声だけを使う。組にして学習した「voice」の音声、「noise」の音声は要らない。/,
  )
})

test('片方だけを使う式でなければ、何も言わない', () => {
  for (const side of [null, undefined])
    expect([sideLabel(side), sideHint(side)]).toEqual([null, null])
})

test('表の列も使う式では、使う側のファイルの場所だけを表に書くように言う', () => {
  const description = {
    kind: 'image',
    formula: {},
    reading: { loader: 'image_folder', options: {} },
    steps: ['cast'],
    materials: [
      { name: 'picture', kind: 'image', column: '後' },
      { name: 'columns', kind: 'table', columns: ['角度'] },
    ],
  } as unknown as Description
  expect(besideLabel(description, after)).toBe(
    '推論するデータ (「後」の画像と表 metadata.csv を入れたフォルダ)',
  )
  expect(besideHint(description, after)).toBe(
    '「後」の画像だけを使う。組にして学習した「前」の画像は要らない。「後」の画像をフォルダに入れ、その直下に表 metadata.csv を置いて、フォルダの場所を渡す。表には、列 file_name に「後」の画像の場所、列 角度 に値を書く。',
  )
})
