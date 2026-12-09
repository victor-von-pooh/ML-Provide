import type { ChainAnswer, ChainPart, ResultChain } from '../api/types'
import {
  answerLabel,
  inputsText,
  latestAnswer,
  partColumns,
  partHeading,
  partValue,
  receivedNote,
  timeNote,
} from './chain'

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

describe('途中の段の予測の表', () => {
  // 気温の段の予測の表の列 (入力の列の後ろに推論が足した列が並ぶ)
  const columns = [
    'date',
    'temp_mean',
    'humidity',
    'status',
    'reason',
    'prediction',
    'prediction:temp_mean',
    'prediction:humidity',
    'target_time',
    'decision',
  ]

  it('日付の次に推論が足した列を並べ、最初の列の予測と同じ prediction は出さない', () => {
    const rows = [
      { status: 'skipped', reason: '前の行が足りません。', decision: '予測なし' },
      { status: 'ok', reason: '', decision: '' },
    ]
    expect(partColumns(columns, rows)).toEqual([
      'date',
      'target_time',
      'prediction:temp_mean',
      'prediction:humidity',
      'status',
      'reason',
      'temp_mean',
      'humidity',
    ])
    // 正解の列が 1 つなら prediction を残す. 判断に中身があれば出し、理由が全て空なら出さない
    expect(
      partColumns(
        ['x', 'prediction', 'status', 'reason', 'decision'],
        [{ status: 'ok', reason: '', decision: '保留' }],
      ),
    ).toEqual(['x', 'prediction', 'status', 'decision'])
  })

  it('推論が足した列は日本語の見出しにし、入力の列は名前のまま出す', () => {
    expect(columns.map((column) => partHeading(column, '3 日後'))).toEqual([
      'date',
      'temp_mean',
      'humidity',
      '状態',
      '予測しなかった理由',
      '予測',
      'temp_mean の予測',
      'humidity の予測',
      '予測した時点 (各行の 3 日後)',
      '判断',
    ])
    expect(partHeading('target_time', null)).toBe('予測した時点')
    expect(partHeading('p:1', null)).toBe('1 の確率')
  })

  it('状態を日本語にし、予測の数だけを丸める', () => {
    expect(partValue('status', 'ok')).toBe('予測した')
    expect(partValue('status', 'skipped')).toBe('予測なし')
    expect(partValue('prediction:temp_mean', '8.47204124988275')).toBe('8.472')
    expect(partValue('prediction:temp_mean', '')).toBe('')
    // 入力の値はファイルのまま
    expect(partValue('temp_mean', '8.47204124988275')).toBe('8.47204124988275')
  })
})
