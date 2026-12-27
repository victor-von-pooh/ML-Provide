import type { ChainAnswer, ChainPart, ResultChain } from '../api/types'
import {
  answerLabel,
  copiedRows,
  inputsText,
  latestAnswer,
  partColumns,
  partHeading,
  partsText,
  partTitle,
  partTitleOf,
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
    // 段の並びを渡せば, 前の段を「1 段目「天気」」の形で呼ぶ
    expect(
      inputsText(part([{ part: '天気', output: '降水量', column: '降水量' }]), [
        { id: '天気', index: 0 },
        { id: '傘', index: 1 },
      ]),
    ).toBe('前の段の予測を受け取ります: 1 段目「天気」の 降水量。')
    expect(partTitleOf([{ id: '傘', index: 1 }], '傘')).toBe('2 段目「傘」')
    // 並びに無い段は, 並びが分からないので今まで通り
    expect(partTitleOf([], '傘')).toBe('「傘」の段')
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
    expect(timeNote(chain(3, true))).toBe(
      '日付は、1 段目「天気」が予測した時点 (各行の 3 期先) です。',
    )
    expect(timeNote(chain(3, true), '1D')).toBe(
      '日付は、1 段目「天気」が予測した時点 (各行の 3 日後) です。',
    )
    expect(timeNote(chain(null, true))).toBeNull()
    expect(receivedNote(chain(3, true))).toMatch(/^2 段目「傘」は、学習では本当の観測で学び/)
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

  it('分類の段は予測の次にクラスの確率と信頼度を並べ、action は入力の列として扱う', () => {
    const rows = [{ status: 'ok', reason: '', decision: '' }]
    expect(
      partColumns(
        ['date', 'action', 'status', 'reason', 'p:0', 'p:1', 'confidence', 'prediction'],
        rows,
      ),
    ).toEqual(['date', 'prediction', 'p:0', 'p:1', 'confidence', 'status', 'action'])
    expect(partHeading('action', null)).toBe('action')
  })

  it('推論が足した列は日本語の見出しにし、入力の列は名前のまま出す', () => {
    expect(columns.map((column) => partHeading(column, '3 日後'))).toEqual([
      'date',
      'temp_mean',
      'humidity',
      '予測の状態',
      '予測しなかった理由',
      '予測',
      'temp_mean の予測',
      'humidity の予測',
      '予測の対象日 (各行の 3 日後)',
      '結論の判断',
    ])
    expect(partHeading('target_time', null)).toBe('予測の対象日')
    expect(partHeading('target_time', '3 期先')).toBe('予測の対象 (各行の 3 期先)')
    // 日本語の列の名前には空白を挟まない
    expect(partHeading('prediction:降水量', null)).toBe('降水量の予測')
    expect(partHeading('p:1', null)).toBe('クラス 1 の確率')
    expect(partHeading('p:要る', null)).toBe('クラス「要る」の確率')
    // 入力の同じ名前の列は ML-Inference が「(入力)」を付けるので、名前のまま
    expect(partHeading('status (入力)', null)).toBe('status (入力)')
  })

  it('状態を日本語にし、予測と確率の数を有効数字 4 桁の普通の数にする', () => {
    expect(partValue('status', 'ok')).toBe('予測した')
    expect(partValue('status', 'skipped')).toBe('予測しなかった')
    expect(partValue('decision', '予測なし')).toBe('予測しなかった')
    expect(partValue('prediction:temp_mean', '8.47204124988275')).toBe('8.472')
    expect(partValue('prediction:temp_mean', '')).toBe('')
    // 小さい確率と大きい予測も指数の形にしない
    expect(partValue('p:1', '0.0000123456')).toBe('0.00001235')
    expect(partValue('prediction', '123456789.5')).toBe('123,500,000')
    expect(partValue('prediction', '1012.9608')).toBe('1013')
    // 数でない予測 (分類のクラス) と入力の値はそのまま
    expect(partValue('prediction', '要る')).toBe('要る')
    // 分類の段の予測はクラスの名前なので、数のクラスも丸めない
    expect(partValue('prediction', '12345', true)).toBe('12345')
    expect(partValue('p:12345', '0.123456', true)).toBe('0.1235')
    expect(partValue('temp_mean', '8.47204124988275')).toBe('8.47204124988275')
  })
})

describe('段のカードの題', () => {
  it('名前を「<段の順> 段目」の後に「」で囲んで付ける', () => {
    expect(partTitle({ index: 1, id: '傘' })).toBe('2 段目「傘」')
  })

  it('名前が既定の「<段の順> 段目」なら, 番号が 2 つ並ばないよう名前を付けない', () => {
    expect(partTitle({ index: 0, id: '1 段目' })).toBe('1 段目')
  })

  it('既定の形でも, 順と違う番号の名前は名前として付ける', () => {
    expect(partTitle({ index: 0, id: '2 段目' })).toBe('1 段目「2 段目」')
  })
})

describe('段に分けた問題の行の段の並び', () => {
  it('段のカードの題と同じ形で並べ、既定の名前の段は番号だけにする', () => {
    expect(partsText(['1 段目', '傘'])).toBe('段: 1 段目 → 2 段目「傘」')
    expect(partsText(['天気', '傘'])).toBe('段: 1 段目「天気」 → 2 段目「傘」')
  })
})

describe('重複する行の予測を入れた行の数', () => {
  it('推論パッケージ 1 つの結果は、結果の数をそのまま返す', () => {
    expect(copiedRows({ copied_rows: 3 })).toEqual([{ part: null, rows: 3 }])
    expect(copiedRows({ copied_rows: null })).toEqual([])
    expect(copiedRows({})).toEqual([])
  })

  it('段をつないだ結果は、入れた段だけを段の呼び方で返す', () => {
    const shown = chain(null, true)
    const counted = (rows: (number | null)[]) => ({
      ...shown,
      parts: shown.parts.map((item, index) => ({ ...item, copied_rows: rows[index] })),
    })
    expect(copiedRows({ chain: counted([2, null]), copied_rows: null })).toEqual([
      { part: '1 段目「天気」', rows: 2 },
    ])
    // 最後の段の数は段の記録にもあるので, 二重に返さない
    expect(copiedRows({ chain: counted([null, 5]), copied_rows: 5 })).toEqual([
      { part: '2 段目「傘」', rows: 5 },
    ])
    // 数える前に保存した結果の段には, 数が無い
    expect(copiedRows({ chain: shown })).toEqual([])
  })
})
