import { describe, expect, it } from 'vitest'
import { shortPath, shortPathsIn } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml/bundles/a')).toBe('~/ml/bundles/a')
    expect(shortPath('/home/runner/x')).toBe('~/x')
    expect(shortPath('/home/bob')).toBe('~')
  })

  it('空白を含む名前も 1 つの名前として縮める', () => {
    expect(shortPath('/Users/John Doe/x')).toBe('~/x')
  })

  it('/Users/Shared, ホームの外, 相対のパスはそのまま', () => {
    expect(shortPath('/Users/Shared/data')).toBe('/Users/Shared/data')
    expect(shortPath('/tmp/x/Users/alice')).toBe('/tmp/x/Users/alice')
    expect(shortPath('data/Users/a.csv')).toBe('data/Users/a.csv')
    expect(shortPath(null)).toBe('')
  })

  it('名前の形で決めるので, ホームでない /home/datasets も ~ に縮む (限界)', () => {
    expect(shortPath('/home/datasets/x')).toBe('~/x')
  })
})

describe('shortPathsIn', () => {
  it('文の中のパスを縮める', () => {
    expect(shortPathsIn('元のデータセットのテスト用の分割 (/Users/alice/ds の test)')).toBe(
      '元のデータセットのテスト用の分割 (~/ds の test)',
    )
    expect(shortPathsIn('/Users/alice/x.csv')).toBe('~/x.csv')
  })

  it('空白を含む名前でも崩れない', () => {
    expect(shortPathsIn('分割 (/Users/John Doe/x の test)')).toBe('分割 (~/x の test)')
  })

  it('/Users/Shared と, 後に / が続かないホームはそのまま', () => {
    expect(shortPathsIn('分割 (/Users/Shared/data の test)')).toBe(
      '分割 (/Users/Shared/data の test)',
    )
    expect(shortPathsIn('/Users/alice と /Users/bob/x')).toBe('/Users/alice と ~/x')
    expect(shortPathsIn('書いた文 3 件')).toBe('書いた文 3 件')
  })
})
