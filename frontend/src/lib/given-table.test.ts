import type { GivenColumn, GivenTable } from '../api/types'
import { givenHint, givenLabel } from './given-table'

/** 表の 1 列 (数の列) */
function column(name: string, more: Partial<GivenColumn> = {}): GivenColumn {
  return { name, kind: 'number', names: [], count: 0, ...more }
}

/** 表の列だけから計算する式に渡す表 */
function table(columns: GivenColumn[], unneeded = 'image'): GivenTable {
  return { unneeded, columns, rows: [], arrays: false }
}

test('種類の列には使える名前を、数の列には数を書くと言い、続く数の列はまとめる', () => {
  const given = table([
    column('形', { kind: 'name', names: ['三角', '丸', '四角'], count: 3 }),
    column('色', { kind: 'name', names: ['緑', '赤', '青'], count: 3 }),
    column('横'),
    column('縦'),
  ])
  expect(givenLabel(given)).toBe('推論するデータ (表のファイル)')
  expect(givenHint(given)).toBe(
    '画像は要らない。表 (CSV、Excel など) だけを渡すと、1 行ごとに 1 件を計算する。表には、列 形 に種類の名前 (三角、丸、四角)、列 色 に種類の名前 (緑、赤、青)、列 横、縦 に数を書く。',
  )
})

test('種類の名前が多ければ始めの名前と数を言い、名前が分からなければ名前を言わない', () => {
  const names = ['犬', '猫', '鳥', '馬', '羊']
  expect(givenHint(table([column('label', { kind: 'name', names, count: 12 })]))).toContain(
    '列 label に種類の名前 (犬、猫、鳥、馬、羊 など 12 種類) を書く。',
  )
  expect(givenHint(table([column('label', { kind: 'name' })]))).toContain(
    '列 label に種類の名前を書く。',
  )
})

test('点群や音声で学習した式では、渡さなくてよいものを画面の言葉で言う', () => {
  expect(givenHint(table([column('幅'), column('高さ')], 'pointcloud'))).toBe(
    '点群は要らない。表 (CSV、Excel など) だけを渡すと、1 行ごとに 1 件を計算する。表には、列 幅、高さ に数を書く。',
  )
  expect(givenHint(table([column('説明', { kind: 'text' })], 'audio'))).toBe(
    '音声は要らない。表 (CSV、Excel など) だけを渡すと、1 行ごとに 1 件を計算する。表には、列 説明 に文を書く。',
  )
  expect(givenHint(table([column('時刻', { kind: 'date' })], 'graph'))).toMatch(
    /^学習に使ったファイルは要らない。.*列 時刻 に日時を書く。$/,
  )
})

test('値の配列も渡せるときは、欄の題と文の終わりで言う', () => {
  const given = { ...table([column('speed'), column('angle')], 'array'), arrays: true }
  expect(givenLabel(given)).toBe('推論するデータ (表のファイルか、値の配列)')
  expect(givenHint(given)).toBe(
    '1 件に 1 つの値だけを使う。表 (CSV、Excel など) を渡すと、1 行ごとに 1 件を計算する。表には、列 speed、angle に数を書く。表の代わりに、学習のときと同じ名前の値を入れた .npz や .npy のファイルかフォルダも渡せる。',
  )
})

test('表だけを渡す式でなければ、文を出さない', () => {
  for (const none of [null, undefined]) {
    expect([givenLabel(none), givenHint(none)]).toEqual([null, null])
  }
})
