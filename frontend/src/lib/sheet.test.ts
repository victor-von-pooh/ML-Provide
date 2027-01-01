import { describe, expect, it } from 'vitest'

import { buildSheet, escapeHtml, openSheet, sheetAim, type SheetInput } from './sheet'

const base: SheetInput = {
  name: '解約の予測',
  createdAt: '2026-01-01 09:00',
  verdictLabel: 'この結果: 良い',
  red: false,
  trainingLines: [],
  sentence: '40 人のうち 7 人に連絡する。',
  note: '費用は合わせて 10,500。',
  tried: false,
  reasons: ['accuracy は 80 %。'],
  premise: [{ key: 'budget', label: '行動する件数の上限', value: '7' }],
  triedPremise: null,
}

describe('buildSheet', () => {
  it('結論, 根拠, 前提を 1 枚に並べる', () => {
    const html = buildSheet(base)
    expect(html).toContain('40 人のうち 7 人に連絡する。')
    expect(html).toContain('<h2>根拠</h2>')
    expect(html).toContain('accuracy は 80 %。')
    expect(html).toContain('行動する件数の上限')
    expect(html).not.toContain('試した値')
  })

  it('課題の種類に合う 1 行を題の下に書き, 決めることの無い課題では決めることを書かない', () => {
    const info = { id: null, name: '読み上げ', pain: '自分の声で読む <音声合成>', what: null }
    const html = buildSheet({ ...base, aim: sheetAim({ ...info, kind: 'build' }) })
    expect(html).toContain('<p>作りたいもの: 自分の声で読む &lt;音声合成&gt;</p>')
    expect(html).not.toContain('決めること')
    expect(sheetAim({ ...info, kind: 'learn' })).toBe('知りたいこと: 自分の声で読む <音声合成>')

    // 何かを決める課題と, 種類の無い前の結果は, 決めることを書く
    expect(sheetAim({ ...info, kind: 'decide', what: '作る量' })).toBe('決めること: 作る量')
    expect(sheetAim({ ...info, what: '作る量' })).toBe('決めること: 作る量')

    // 書く答えが無ければ行を出さない
    expect(sheetAim({ ...info, kind: 'build', pain: null })).toBeNull()
    expect(sheetAim(info)).toBeNull()
    expect(sheetAim(null)).toBeNull()
    expect(buildSheet({ ...base, aim: null })).toBe(buildSheet(base))
  })

  it('学習済みの重みのライセンスとクレジットを書き, 無ければ区域を出さない', () => {
    expect(buildSheet(base)).not.toContain('重みのライセンス')
    const html = buildSheet({
      ...base,
      licenses: [
        {
          title: 'org/demo: ライセンス 不明 (商用で使えるか分からない)。',
          lines: [
            '確認する手順: 配布元のページでライセンスを確認する。',
            'クレジット: org の <demo>',
          ],
          warn: true,
        },
      ],
    })
    expect(html).toContain('<h2>重みのライセンス</h2>')
    expect(html).toContain('org/demo: ライセンス 不明 (商用で使えるか分からない)。')
    expect(html).toContain('確認する手順: 配布元のページでライセンスを確認する。')
    expect(html).toContain('クレジット: org の &lt;demo&gt;')
  })

  it('試した前提は問題の値と並べ, 試した結論であることを書く', () => {
    const html = buildSheet({
      ...base,
      tried: true,
      sentence: '40 人のうち 4 人に連絡する。',
      triedPremise: [{ key: 'budget', label: '行動する件数の上限', value: '4' }],
    })
    expect(html).toContain('40 人のうち 4 人に連絡する。')
    expect(html).toContain('前提を変えて試した結論')
    expect(html).toContain('<td class="num">7</td><td class="num">4</td>')
  })

  it('試した間は, 根拠が動かす前の前提の数だと断る', () => {
    const note = '根拠は、動かす前の前提で数えたもの。'
    expect(buildSheet(base)).not.toContain(note)
    const html = buildSheet({ ...base, tried: true, reasonsNote: note })
    expect(html).toContain(`<h2>根拠</h2><p class="tried">${note}</p><ul>`)
  })

  it('判定が赤なら結論の文を書かず, 赤のラベルと理由だけを書く', () => {
    const html = buildSheet({
      ...base,
      red: true,
      verdictLabel: 'この結果: 失敗',
      trainingLines: ['比べる相手を明らかに下回った。'],
    })
    expect(html).not.toContain('40 人のうち')
    expect(html).not.toContain('data-conclusion')
    expect(html).toContain('class="label red"')
    expect(html).toContain('この結果は当てにならないため、結論の文は書かない。')
    // 色が印刷でも出る
    expect(html).toContain('print-color-adjust:exact')
    expect(html).toContain('break-inside:avoid')
    expect(html).toContain('比べる相手を明らかに下回った。')
  })

  it('文字を逃がす', () => {
    expect(escapeHtml('<b>"a"&</b>')).toBe('&lt;b&gt;&quot;a&quot;&amp;&lt;/b&gt;')
    expect(buildSheet({ ...base, name: '<x>' })).toContain('&lt;x&gt;の結論')
  })
})

describe('openSheet', () => {
  it('開けたら opener を外し, 阻止されたら false を返して URL を捨てる', () => {
    const create = vi.fn(() => 'blob:sheet')
    const revoke = vi.fn()
    vi.stubGlobal('URL', { createObjectURL: create, revokeObjectURL: revoke })
    const tab = { opener: 'window' as unknown }
    const open = vi.spyOn(window, 'open')
    open.mockReturnValueOnce(tab as unknown as Window)
    expect(openSheet('<p>a</p>')).toBe(true)
    expect(tab.opener).toBeNull()
    expect(revoke).not.toHaveBeenCalled()
    open.mockReturnValueOnce(null)
    expect(openSheet('<p>a</p>')).toBe(false)
    expect(revoke).toHaveBeenCalledWith('blob:sheet')
    open.mockRestore()
    vi.unstubAllGlobals()
  })
})
