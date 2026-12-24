import {
  emptySegmentText,
  segmentRowColumns,
  segmentsOutputText,
  segmentsRuleText,
} from './segments'

describe('時間の区間の表', () => {
  it('件, 始まり, 終わり, ラベル, 確率, 状態, 理由を先に並べ, 判断の列は出さない', () => {
    const columns = [
      'path',
      'duration',
      'status',
      'reason',
      'learned',
      'item',
      'start',
      'end',
      'label',
      'score',
      'decision',
      'index',
    ]
    expect(segmentRowColumns(columns)).toEqual([
      'index',
      'item',
      'start',
      'end',
      'label',
      'score',
      'status',
      'reason',
      'path',
      'duration',
      'learned',
    ])
  })

  it('区間の無い件は「区間なし」, 推論しなかった件は空, 区間のある行は値のまま', () => {
    expect(emptySegmentText({ status: 'ok', label: null })).toBe('区間なし')
    expect(emptySegmentText({ status: 'skipped', label: null })).toBe('')
    expect(emptySegmentText({ status: 'ok', label: 'speech' })).toBeNull()
  })

  it('区間に戻す決め方を, 推論の前は「除く」, 後は「除いた」と書く', () => {
    const settings = { step: 0.02, threshold: 0.5, min_seconds: 0.1 }
    expect(segmentsRuleText(settings)).toBe(
      '確率 0.5 以上の刻みが続く所を区間にし、0.1 秒より短い隙間を埋めてから 0.1 秒より短い区間を除く (モデルの出力の 1 刻みは 0.02 秒)',
    )
    expect(segmentsRuleText(settings, true)).toContain('区間を除いた (モデルの出力')
    // 除く秒が 0 なら隙間も区間も除かない
    expect(segmentsRuleText({ ...settings, min_seconds: 0 }, true)).toBe(
      '確率 0.5 以上の刻みが続く所を区間にした (モデルの出力の 1 刻みは 0.02 秒)',
    )
  })

  it('推論パッケージの出力の欄の文は, 時間の区間で設定が揃うときだけ', () => {
    const output = {
      form: 'segments',
      classes: ['a'],
      step: 0.01,
      threshold: 0.9,
      min_seconds: 0.1,
    }
    expect(segmentsOutputText(output)).toContain('確率 0.9 以上の刻みが続く所を区間にし')
    expect(segmentsOutputText({ ...output, form: 'mask' })).toBeNull()
    expect(segmentsOutputText({ form: 'segments', classes: ['a'] })).toBeNull()
    expect(segmentsOutputText(undefined)).toBeNull()
  })
})
