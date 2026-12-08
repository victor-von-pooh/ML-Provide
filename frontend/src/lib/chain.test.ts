import type { ChainAnswer, ChainPart, ResultChain } from '../api/types'
import { answerLabel, inputsText, latestAnswer, receivedNote, timeNote } from './chain'

const part = (inputs: ChainPart['inputs']): ChainPart => ({
  id: '傘',
  index: 1,
  final: true,
  outputs: ['傘'],
  inputs,
  project: null,
  choices: [],
  selected: null,
})

const chain = (horizon: number | null, inputs: boolean): ResultChain => ({
  problem_id: 'p',
  problem: '傘',
  final: '傘',
  parts: [
    { id: '天気', index: 0, bundle_id: 'w', bundle: 'w', outputs: [], inputs: [], horizon },
    {
      id: '傘',
      index: 1,
      bundle_id: 'u',
      bundle: 'u',
      outputs: [],
      inputs: inputs ? [{ part: '天気', output: '降水量', column: '降水量' }] : [],
      horizon: null,
    },
  ],
})

describe('段をつないだ推論の文', () => {
  it('前の段から受け取る列を段ごとにまとめ、名前が違えばこの段の列も添える', () => {
    expect(inputsText(part([]))).toBe('推論するファイルの列だけを使います。')
    expect(
      inputsText(
        part([
          { part: '天気', output: '降水量', column: '降水量' },
          { part: '天気', output: '平均気温', column: '気温' },
        ]),
      ),
    ).toBe('前の段の予測を受け取ります: 「天気」の段の 降水量、平均気温 (この段の 気温)。')
  })

  it('最も新しい答えは予測できた行の最後で、日付が無ければ行の番号', () => {
    const answers: [ChainAnswer, ChainAnswer] = [
      { row: 0, time: null, answer: '要る', status: 'ok', reason: null },
      { row: 1, time: null, answer: null, status: 'skipped', reason: 'x' },
    ]
    expect(latestAnswer(answers)).toBe(answers[0])
    expect(latestAnswer([answers[1]])).toBeNull()
    expect(answerLabel(answers[1])).toBe('2 行目')
  })

  it('日付の文は何期先を当てる段があるときだけ、注意は予測を受け取る段があるときだけ', () => {
    expect(timeNote(chain(3, true))).toBe('日付は、天気が予測した時点 (各行の 3 期先) です。')
    expect(timeNote(chain(3, true), '1D')).toBe('日付は、天気が予測した時点 (各行の 3 日後) です。')
    expect(timeNote(chain(null, true))).toBeNull()
    expect(receivedNote(chain(3, true))).toMatch(/^「傘」の段は、学習では本当の観測で学び/)
    expect(receivedNote(chain(3, false))).toBeNull()
  })
})
