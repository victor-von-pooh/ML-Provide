import { describe, expect, it } from 'vitest'
import { formatTime, joinWords, shortPath, shortPathsIn } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml-projects/churn', '/Users/alice')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/runner/work/x', '/home/runner')).toBe('~/work/x')
    expect(shortPath('/Users/alice', '/Users/alice')).toBe('~')
    expect(shortPath('/Users/John Doe/x', '/Users/John Doe')).toBe('~/x')
    expect(shortPath('/Users/alice/x', '/Users/alice/')).toBe('~/x')
  })

  it('ホームでない場所は、名前の形が似ていても縮めない', () => {
    expect(shortPath('/home/datasets/x', '/home/runner')).toBe('/home/datasets/x')
    expect(shortPath('/Users/Shared/data', '/Users/alice')).toBe('/Users/Shared/data')
    expect(shortPath('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
  })

  it('ホームを受け取るまでと受け取れないときは、全体のパスのまま返す', () => {
    expect(shortPath('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', null)).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '/')).toBe('/Users/alice/x')
  })

  it('ホームの外と相対パスはそのまま返す', () => {
    expect(shortPath('/private/tmp/x', '/Users/alice')).toBe('/private/tmp/x')
    expect(shortPath('outputs/dataset', '/Users/alice')).toBe('outputs/dataset')
    expect(shortPath(null, '/Users/alice')).toBe('')
  })
})

describe('shortPathsIn', () => {
  it('文の中のホームの下のパスを ~ にする', () => {
    expect(
      shortPathsIn(
        '記録したプロジェクト /Users/alice/ml-projects/x が無いか (/Users/alice/y)',
        '/Users/alice',
      ),
    ).toBe('記録したプロジェクト ~/ml-projects/x が無いか (~/y)')
    expect(shortPathsIn('場所 /Users/alice', '/Users/alice')).toBe('場所 ~')
  })

  it('ホームでない場所は縮めず、ホームを受け取るまでは文のまま返す', () => {
    expect(shortPathsIn('/home/datasets/x が無い', '/home/runner')).toBe('/home/datasets/x が無い')
    expect(shortPathsIn('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
    expect(shortPathsIn('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPathsIn(null, '/Users/alice')).toBe('')
  })
})

describe('formatTime', () => {
  it('時刻を日本語の形の日付と時刻にする', () => {
    expect(formatTime('2026-12-09T11:21:47+09:00')).toMatch(/^2026\/12\/\d{1,2} \d{1,2}:\d{2}$/)
  })

  it('空なら空の文字にし, 読めなければそのまま返す', () => {
    expect(formatTime(null)).toBe('')
    expect(formatTime('不明')).toBe('不明')
  })
})

describe('joinWords', () => {
  it('英数字との間だけ空白を入れる', () => {
    expect(joinWords('pressure', 'を予測した')).toBe('pressure を予測した')
    expect(joinWords('降水量、平均気温', 'を予測した')).toBe('降水量、平均気温を予測した')
    expect(joinWords('降水量', 'p50')).toBe('降水量 p50')
  })
})
