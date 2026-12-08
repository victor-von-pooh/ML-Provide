import { cleanTitle, readingText, resultName } from './names'

describe('結果の名前', () => {
  it('空白を整える', () => {
    expect(cleanTitle('  rain を\n 足した ')).toBe('rain を 足した')
  })

  it('名前、案、時刻の順で呼び名を決める', () => {
    expect(resultName({ title: 'A', title_hint: 'B' }, '結果 1')).toEqual({
      text: 'A',
      hint: false,
    })
    expect(resultName({ title: null, title_hint: 'B' }, '結果 1')).toEqual({
      text: 'B',
      hint: true,
    })
    expect(resultName({}, '結果 1')).toEqual({ text: '結果 1', hint: false })
  })

  it('読み方を 1 から数えた行で書く', () => {
    expect(readingText(null)).toBe('学習のときと同じ')
    expect(readingText({ header_row: 2, data_start: 3, columns: [0, 1, 4] })).toBe(
      '列の名前は 3 行目、データは 4 行目から、3 列を使う',
    )
  })
})
