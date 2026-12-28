import type { Bundle, SideBySide } from '../api/types'
import { isOutdated, keyAction, modelNames, sideBySideStatus, sideKind } from './sideBySide'

afterEach(() => {
  document.body.innerHTML = ''
})

/** 要素の上でキーを押したときの操作 */
function pressed(key: string, init: KeyboardEventInit = {}, target: Element = document.body) {
  let action: ReturnType<typeof keyAction> = null
  const listen = (event: KeyboardEvent) => {
    action = keyAction(event)
  }
  document.addEventListener('keydown', listen)
  target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, ...init }))
  document.removeEventListener('keydown', listen)
  return action
}

describe('modelNames', () => {
  it('名前が重なるときだけ、登録した時刻を見分けられる細かさで添える', () => {
    const at = (name: string, time: string) => ({ name, added_at: `2026-01-02T${time}` })
    expect(modelNames([at('前', '09:00:00'), at('後', '09:00:00')])).toEqual(['前', '後'])
    expect(
      modelNames([at('絵', '09:00:10'), at('絵', '10:30:00'), at('文字', '09:00:00')]),
    ).toEqual(['絵 (2026/01/02 9:00 に登録)', '絵 (2026/01/02 10:30 に登録)', '文字'])
    expect(modelNames([at('絵', '09:00:10'), at('絵', '09:00:40')])).toEqual([
      '絵 (2026/01/02 9:00:10 に登録)',
      '絵 (2026/01/02 9:00:40 に登録)',
    ])
  })
})

describe('keyAction', () => {
  it('矢印のキーを答えと、1 つ前に戻る操作にする', () => {
    expect(pressed('ArrowLeft')).toBe('left')
    expect(pressed('ArrowDown')).toBe('same')
    expect(pressed('ArrowRight')).toBe('right')
    expect(pressed('ArrowUp')).toBe('back')
    expect(pressed('Enter')).toBeNull()
  })

  it('押したままの繰り返し、ほかのキーとの組み合わせ、入力の欄と段階の外のキーは見ない', () => {
    document.body.innerHTML =
      '<button id="bar"></button><div data-stage-root><input id="field"><button id="inner"></button></div>'
    const at = (id: string) => document.getElementById(id)!
    expect(pressed('ArrowLeft', {}, at('inner'))).toBe('left')
    expect(pressed('ArrowLeft', { repeat: true }, at('inner'))).toBeNull()
    expect(pressed('ArrowLeft', { metaKey: true }, at('inner'))).toBeNull()
    expect(pressed('ArrowLeft', {}, at('field'))).toBeNull()
    expect(pressed('ArrowLeft', {}, at('bar'))).toBeNull()
  })
})

describe('左右のキーだけを見るとき', () => {
  it('画面を動かす ↑ と ↓ は答えにしない', () => {
    const at = (key: string) => keyAction(new KeyboardEvent('keydown', { key }), true)
    expect(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].map(at)).toEqual([
      'left',
      'right',
      null,
      null,
    ])
  })
})

describe('sideKind', () => {
  it('ノイズから画像を作るものと、文から文を作るものだけを見比べられる', () => {
    const kinds = [
      ['noise', 'image'],
      ['text', 'text'],
      ['noise', 'table'],
      ['text', 'class'],
      ['image', 'text'],
      ['audio', 'text'],
    ].map(([kind, form]) => sideKind({ description: { kind, output: { form } } } as Bundle))
    expect(kinds).toEqual(['image', 'text', null, null, null, null])
    expect(sideKind({ description: null } as Bundle)).toBeNull()
  })
})

describe('isOutdated', () => {
  it('モデルか入力のデータの中身が変わっていれば、同じ条件では続けられない', () => {
    const view = (model: string, data: string | null) =>
      ({ models: [{ bundle_now: model }], data: data && { now: data } }) as SideBySide
    expect(isOutdated(view('same', null))).toBe(false)
    expect(isOutdated(view('same', 'same'))).toBe(false)
    expect(isOutdated(view('changed', null))).toBe(true)
    expect(isOutdated(view('same', 'changed'))).toBe(true)
  })
})

describe('sideBySideStatus', () => {
  it('進みか、良いと言えるモデルを出す', () => {
    const view: SideBySide = {
      id: 'c',
      kind: 'image',
      data: null,
      created_at: '',
      models: [
        { bundle: 'a', name: '前', added_at: null, bundle_now: 'same' },
        { bundle: 'b', name: '後', added_at: null, bundle_now: 'same' },
      ],
      state: 'answering',
      made: 2,
      counted: 0,
      notes: [],
      error: null,
      pairs: [
        { choice: 'left', left: null },
        { choice: null, left: null },
      ],
      result: null,
    }
    const result = {
      models: [],
      same: 0,
      gap: { value: 0, low: 0, high: 0 },
      alike: null,
      limits: [],
      more: 0,
    }
    expect(sideBySideStatus(view)).toBe('2 組のうち 1 組に答えた')
    expect(sideBySideStatus({ ...view, state: 'making' })).toBe('見比べるものを作っている途中')
    expect(sideBySideStatus({ ...view, result: { ...result, chosen: 'b', can_add: false } })).toBe(
      '「後」のほうが良い',
    )
    expect(sideBySideStatus({ ...view, result: { ...result, chosen: null, can_add: true } })).toBe(
      'どちらが良いか分からなかった',
    )
  })
})
