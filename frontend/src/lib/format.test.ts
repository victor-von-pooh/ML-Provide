import { describe, expect, it } from 'vitest'
import { shortPath } from './format'

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml/bundles/a')).toBe('~/ml/bundles/a')
    expect(shortPath('/home/bob/data.csv')).toBe('~/data.csv')
    expect(shortPath('/home/bob')).toBe('~')
  })

  it('文の中のパスも短くする', () => {
    expect(shortPath('元のデータセットのテスト用の分割 (/Users/alice/ds の test)')).toBe(
      '元のデータセットのテスト用の分割 (~/ds の test)',
    )
  })

  it('ホームの外と相対のパスはそのまま', () => {
    expect(shortPath('/tmp/x/Users/alice')).toBe('/tmp/x/Users/alice')
    expect(shortPath('data/Users/a.csv')).toBe('data/Users/a.csv')
    expect(shortPath('書いた文 3 件')).toBe('書いた文 3 件')
  })
})
