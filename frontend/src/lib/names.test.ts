import { cleanTitle, listTimes, readingText, resultName, titleLength } from './names'

describe('結果の名前', () => {
  it('空白を整える', () => {
    expect(cleanTitle('  rain を\n 足した ')).toBe('rain を 足した')
  })

  it('見えない文字を除き、改行とタブは空白にする (API と同じ)', () => {
    expect(cleanTitle('\ufeffrain\u200b を\u202e\t足した\u0000')).toBe('rain を 足した')
    expect(cleanTitle('\u200b \u2066')).toBe('')
  })

  it('長さを文字で数える (API と同じ)', () => {
    expect(titleLength('☔'.repeat(60))).toBe(60)
    expect('☔'.repeat(60).length).toBe(60)
    expect(titleLength('🌂'.repeat(60))).toBe(60)
    expect('🌂'.repeat(60).length).toBe(120)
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
    expect(
      readingText({
        header_row: 3,
        data_start: 6,
        columns: [0, 1, 5],
        names: ['date', 'temp_mean', 'temp_max'],
      }),
    ).toBe('列の名前は 4 行目、データは 7 行目から、使う列は date、temp_mean、temp_max')
  })
})

describe('一覧に並べる結果の時刻', () => {
  it('同じ分の時刻が並ぶ結果だけ秒まで出す', () => {
    const times = listTimes([
      { id: 'a', created_at: '2026-12-11T10:00:05' },
      { id: 'b', created_at: '2026-12-11T10:00:40' },
      { id: 'c', created_at: '2026-12-11T09:30:00' },
      { id: 'd', created_at: null },
    ])
    expect(times.get('a')).toMatch(/10:00:05$/)
    expect(times.get('b')).toMatch(/10:00:40$/)
    expect(times.get('c')).toMatch(/9:30$/)
    expect(times.get('d')).toBe('d')
  })
})
