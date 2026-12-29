import type { Description } from '../api/types'
import { besideHint, besideLabel } from './beside'

/** 続けて撮った写真と, 回の番号の列を使う式の推論パッケージの説明 */
function description(more: Partial<Description> = {}): Description {
  return {
    kind: 'image',
    formula: { name: '間の操作', formula: 'G(image, 次の写真)' },
    reading: { loader: 'image_folder', options: {} },
    steps: ['neighbor_rows'],
    materials: [
      { name: 'x', kind: 'image' },
      { name: 'columns', kind: 'table', columns: ['episode'] },
    ],
    ...more,
  } as unknown as Description
}

test('写真と表の列を使う式では、表を置いたフォルダを渡すことと、表の列を言う', () => {
  expect(besideLabel(description())).toBe('推論するデータ (画像と表 metadata.csv を入れたフォルダ)')
  expect(besideHint(description())).toBe(
    '画像をフォルダに入れ、その直下に表 metadata.csv を置いて、フォルダの場所を渡す。表には、列 file_name に画像の場所、列 episode に値を書く。',
  )
})

test('ロボットの記録で学習したら記録のフォルダも渡せることを言い、2 つ目のカメラの列も言う', () => {
  const hint = besideHint(
    description({
      reading: { loader: 'lerobot', options: {} },
      materials: [
        { name: 'x', kind: 'image' },
        { name: 'wrist', kind: 'image', column: 'camera_wrist' },
        { name: 'columns', kind: 'table', columns: ['episode', 'state_x'] },
      ],
    }),
  )
  expect(hint).toContain(
    '列 file_name に画像の場所、列 camera_wrist に組にする画像の場所、列 episode、state_x に値を書く。画像は表の順ではなく名前の順に読むので、2 の前に 10 が来ないように、名前の数字の桁をそろえる (0002、0010)。学習のときと同じ形の記録のフォルダも渡せる。',
  )
})

test('点群と表の列を使う式では、画面のほかの所と同じ言葉で言う', () => {
  const cloud = description({
    kind: 'pointcloud',
    reading: { loader: 'point_cloud', options: {} },
    materials: [
      { name: 'x', kind: 'pointcloud' },
      { name: 'columns', kind: 'table', columns: ['高さ'] },
    ],
  })
  expect(besideLabel(cloud)).toBe('推論するデータ (点群と表 metadata.csv を入れたフォルダ)')
  expect(besideHint(cloud)).toBe(
    '点群をフォルダに入れ、その直下に表 metadata.csv を置いて、フォルダの場所を渡す。表には、列 file_name に点群の場所、列 高さ に値を書く。',
  )
})

test('前後の行を使わない式では、名前の桁をそろえることを言わない', () => {
  const hint = besideHint(description({ reading: { loader: 'lerobot', options: {} }, steps: [] }))
  expect(hint).toContain('学習のときと同じ形の記録のフォルダも渡せる。')
  expect(hint).not.toContain('桁')
})

test('写真だけの式、表だけの式、式でない推論パッケージの文は変えない', () => {
  for (const other of [
    description({ materials: undefined }),
    description({ kind: 'text' }),
    description({ formula: undefined }),
  ]) {
    expect([besideLabel(other), besideHint(other)]).toEqual([null, null])
  }
})
