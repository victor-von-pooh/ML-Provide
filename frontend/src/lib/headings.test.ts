import type { Result } from '../api/types'
import names from '../test/names.json'
import {
  actionBasis,
  actionColumnsNote,
  bundleLabel,
  bundleNaming,
  classCellText,
  classList,
  classPhrases,
  defaultKind,
  inputColumns,
  monitorLabel,
  predictionHeadings,
  reasonShown,
  resultHeadings,
  rowColumnGroups,
} from './headings'
import { setNames } from './labels'

describe('画面に出す名前', () => {
  it('アプリが足した列は日本語にし, データの列と確率の列は元の名前のまま', () => {
    const headings = predictionHeadings({})
    expect(headings.expected_gain).toBe('見込みの得')
    expect(headings.current_method).toBe('今のやり方')
    expect(headings.gain_if_acted).toBe('行動したときの見込みの得')
    expect(headings.confidence).toBe('信頼度')
    expect(headings.action).toBe('行動')
    expect(headings['p:yes']).toBeUndefined()
    expect(headings.title).toBeUndefined()
    // 画像の列は画像の結果だけ (表のデータの path や label はユーザーの列の名前)
    expect(headings.width).toBeUndefined()
    expect(predictionHeadings({ image: true }).width).toBe('幅')
    expect(predictionHeadings({ image: true }).label).toBe('正解')
    expect(predictionHeadings({ text: true }).words).toBe('語の数')
    // 効果の列と, 量を決める意思決定の行動の列
    expect(predictionHeadings({ uplift: true }).treated).toBe('処置したときの予測')
    expect(predictionHeadings({ decisionType: 'quantity' }).action).toBe('足す量')
    // 何期先の列は ML-EDA の前処理の引数 horizon の名前
    expect(headings.step).toBe('何期先')
  })

  it('名前の表を読む前は, 何期先の列の見出しを引数のキーのまま出す', () => {
    try {
      setNames({})
      expect(predictionHeadings({}).step).toBe('horizon')
    } finally {
      setNames(names)
    }
  })

  it('既定の名前は, 名前の後ろがタスクと一致し, 前が目的の列と一致するときだけ型の名前で読む', () => {
    const bundle = { target: 'label', task: 'classification' }
    expect(defaultKind('label_classification', bundle)).toBe('分類')
    // ユーザーが付けた, 形だけ同じ名前は読まない
    expect(defaultKind('売上_regression', { target: 'sales', task: 'regression' })).toBeNull()
    expect(defaultKind('group_a', bundle)).toBeNull()
    expect(defaultKind('label_regression', bundle)).toBeNull()
    // 目的の列の名前に使えない文字は, ML-Quest と同じく _ にしてから比べる
    expect(defaultKind('売上 額_regression', { target: '売上 額', task: 'regression' })).toBeNull()
    expect(defaultKind('売上_額_regression', { target: '売上 額', task: 'regression' })).toBe(
      '回帰',
    )
    // 目的の列が分からなければ, 問題の名前が分かっても見なさない
    expect(defaultKind('label_classification', { task: 'classification' })).toBeNull()
    expect(
      defaultKind('売上_regression', { problem: '売上を当てる', task: 'regression' }),
    ).toBeNull()
  })

  it('既定の名前の型の名前は, 画面に持たずに ML-Quest のタスクの名前 (/api/names の tasks) から引く', () => {
    const bundle = { target: 'label', task: 'classification' }
    try {
      setNames({ ...names, tasks: { ...names.tasks, classification: '分類する' } })
      expect(defaultKind('label_classification', bundle)).toBe('分類する')
      // 既定の名前を付けないタスクは, 名前の表にあっても見なさない
      expect(defaultKind('label_demand', { target: 'label', task: 'demand' })).toBeNull()
    } finally {
      setNames(names)
    }
  })

  it('名前の表を読む前と読めなかったときは, 既定の名前の型をタスクのキーのまま出す', () => {
    const bundle = { problem: '論文を見分ける', target: 'label', task: 'classification' }
    try {
      setNames({})
      expect(defaultKind('label_classification', bundle)).toBe('classification')
      expect(bundleNaming('label_classification', bundle)).toEqual({
        text: '論文を見分ける (classification)',
        form: 'problem',
      })
      // 既定の名前を付けないタスクは, 表が空でも見なさない
      expect(defaultKind('label_demand', { target: 'label', task: 'demand' })).toBeNull()
    } finally {
      setNames(names)
    }
  })

  it('既定の名前は問題の名前と型で出し, ユーザーが付けた名前はそのまま', () => {
    const result = { problem: '論文を見分ける', target: 'label', task: 'classification' }
    expect(bundleNaming('label_classification', result)).toEqual({
      text: '論文を見分ける (分類)',
      form: 'problem',
    })
    expect(
      bundleNaming('label_classification', { target: 'label', task: 'classification' }),
    ).toEqual({ text: '分類の推論パッケージ', form: 'plain' })
    // 目的の列を持たない結果 (前に保存した結果) は元の名前のまま
    expect(
      bundleNaming('label_classification', { problem: '論文', task: 'classification' }),
    ).toEqual({ text: 'label_classification', form: null })
    expect(
      bundleLabel('論文を見分ける (label_classification/2026-12-10/22-51-29)', {
        target: 'label',
        task: 'classification',
      }),
    ).toBe('論文を見分ける (2026/12/10 22:51 に学習した分類)')
    // 括弧の形も, 目的の列が分からなければ元の名前のまま
    expect(
      bundleLabel('論文を見分ける (label_classification/2026-12-10/22-51-29)', {
        task: 'classification',
      }),
    ).toBe('論文を見分ける (label_classification/2026-12-10/22-51-29)')
    expect(
      bundleNaming('label_classification/2026-12-10/22-51-29', {
        target: 'label',
        task: 'classification',
      }),
    ).toEqual({ text: '2026/12/10 22:51 に学習した分類', form: 'run' })
    expect(bundleLabel('売上_regression', { target: 'sales', task: 'regression' })).toBe(
      '売上_regression',
    )
    expect(bundleLabel('解約の引き止め (見本)', result)).toBe('解約の引き止め (見本)')
    expect(bundleLabel('天気_3日後の雨', result)).toBe('天気_3日後の雨')
    expect(bundleLabel(null)).toBe('')
  })

  it('学習で見張った指標は ML-Quest の指標の名前と分割の名前で出し, 知らない名前はそのまま出す', () => {
    expect(monitorLabel('valid/loss')).toBe('検証用の loss')
    expect(monitorLabel('train_eval/accuracy')).toBe('学習用の accuracy')
    expect(monitorLabel('valid/rmse')).toBe('検証用の RMSE')
    expect(monitorLabel('valid/qini')).toBe('検証用の Qini 係数')
    expect(monitorLabel('loss')).toBe('loss')
    expect(monitorLabel('valid/my_metric')).toBe('valid/my_metric')
    expect(monitorLabel('other/loss')).toBe('other/loss')
  })

  it('種類の名前は画面の文なので「、」で並べ, 全て数なら「, 」のまま', () => {
    expect(classList(['関係しない', '関係する'])).toBe('関係しない、関係する')
    expect(classList(['0', '1'])).toBe('0, 1')
  })
})

describe('ユーザーが入れたデータの列', () => {
  it('結果が持つ入力の列の一覧を使う', () => {
    expect(inputColumns({ input_columns: ['status', 'a'], unused_columns: ['x'] })).toEqual(
      new Set(['status', 'a']),
    )
  })

  it('一覧の無い前の結果は、推論に使わなかった列、ID の列と「(入力)」付きの列', () => {
    expect(
      inputColumns({
        unused_columns: ['memo'],
        ids: { columns: ['member_id'], note: null },
        columns: ['status (入力)', 'status', 'prediction'],
      }),
    ).toEqual(new Set(['memo', 'member_id', 'status (入力)']))
  })
})

describe('結果ごとに変わる列の見出し', () => {
  // 傘の課題 (3 日後に雨が降るかの振り分け)
  const umbrella = {
    classes: ['0', '1'],
    decision: {
      decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1 },
      summary: { rows: 3, acting: 1 },
      sentences: [],
      notes: [],
    },
    problem_terms: { verb: '傘を持っていく', negative: '傘を持っていかない' },
    ahead: { horizon: 3, part: null, time: 'date', freq: 'D' },
  } as unknown as Result
  const columns = ['date', 'p:0', 'p:1', 'target_time', 'actual', 'decision', 'action']

  it('振り分けの確率の列は結論のカードと同じ行動の言葉で, 対象日と実際の値も日本語にする', () => {
    const headings = resultHeadings(umbrella, columns)
    expect(headings['p:1']).toBe('傘を持っていく必要がある確率')
    expect(headings['p:0']).toBe('傘を持っていく必要が無い確率')
    expect(headings.target_time).toBe('予測の対象日 (各行の 3 日後)')
    expect(headings.actual).toBe('実際')
    expect(headings.date).toBeUndefined()
    // 判断と行動の見出しは変えない (違いは表の上の文で言う)
    expect(headings.decision).toBeUndefined()
    expect(headings.action).toBeUndefined()
    expect(classPhrases(umbrella)).toEqual({
      '0': '傘を持っていく必要が無い',
      '1': '傘を持っていく必要がある',
    })
  })

  it('意思決定が無ければ確率の列はクラスの名前で, 判断と行動の見出しは変えない', () => {
    const plain = { classes: ['残る', '解約'] } as unknown as Result
    const headings = resultHeadings(plain, ['p:残る', 'p:2', 'target_time'])
    expect(headings['p:残る']).toBe('クラス「残る」の確率')
    expect(headings['p:2']).toBe('クラス 2 の確率')
    expect(headings.target_time).toBe('予測の対象日')
    expect(headings.decision).toBeUndefined()
    expect(classPhrases(plain)).toBeNull()
    expect(actionColumnsNote(plain)).toBeNull()
  })

  it('意思決定のある結果は, 見る列を言い切り, 確率が低くても行動する理由を課題の言葉で言う', () => {
    expect(actionColumnsNote(umbrella)).toBe(
      '迷ったら、上の結論と同じ決め方の「行動」の列を見る。「行動」は見逃しと空振りの損を比べて決めるので、確率が低くても見逃しの損が大きければ「傘を持っていく」になる。「予測」は確率が最も高いクラスで、「判断」は「結論の決め方」の欄で決めた答え。「予測」と「判断」は見逃しと空振りの損を比べないので、「行動」と違う行がある。',
    )
    // 前提を変えて試している間は, 初めの文を, 表の「行動」が動かす前の前提のままだと言う文に替える
    const tried = actionColumnsNote(umbrella, true)
    expect(tried).toMatch(
      /^前提を変えて試している間も、表の「行動」は、動かす前の前提で決めた答えのまま。試した前提での答えは、上の結論と「前提を変えて試す」に出ている。「行動」は見逃しと空振りの損を比べて決める/,
    )
    expect(tried).not.toContain('迷ったら')
    expect(actionColumnsNote(umbrella, false)).toBe(actionColumnsNote(umbrella))
    // 選ぶ型は当たりの価値と費用で言う
    const chosen = {
      decision: {
        decision: { type: 'select', positive: '解約', value: 100, cost: 10 },
        summary: { rows: 3, acting: 1 },
        sentences: [],
        notes: [],
      },
      problem_terms: { verb: '連絡する', negative: '連絡しない' },
    } as unknown as Result
    expect(actionColumnsNote(chosen)).toContain(
      '「行動」は当たりの価値と費用を比べて決めるので、確率が低くても当たりの価値が大きければ「連絡する」になる。',
    )
    // 効果を確率の差で渡した選ぶ型は, 予測が確率の高いクラスと結び付かないので出さない
    const uplift = {
      decision: {
        ...chosen.decision,
        decision: { ...chosen.decision!.decision, effect_kind: 'uplift' },
      },
    } as unknown as Result
    expect(actionColumnsNote(uplift)).toBeNull()
    expect(actionBasis(uplift)).toBeNull()
    // 量を決める型は行動が足す量なので出さない
    const quantity = {
      decision: {
        decision: { type: 'quantity', under_cost: 3, over_cost: 1 },
        summary: { rows: 3, acting: 1 },
        sentences: [],
        notes: [],
      },
    } as unknown as Result
    expect(actionColumnsNote(quantity)).toBeNull()
  })
})

describe('予測と判断の表の列の並び', () => {
  const own = new Set([
    'index',
    'status',
    'reason',
    'prediction',
    'confidence',
    'decision',
    'action',
    'expected_cost',
  ])
  // 傘の課題 (入力の umbrella は当日の雨, actual は 3 日後の答え)
  const columns = [
    'index',
    'date',
    'rain',
    'umbrella',
    'status',
    'reason',
    'prediction',
    'confidence',
    'p:0',
    'p:1',
    'decision',
    'action',
    'expected_cost',
    'target_time',
    'actual',
  ]
  const options = {
    inputs: new Set(['date', 'rain', 'umbrella']),
    inputsKnown: true,
    ids: [],
    own,
    decision: true,
    probabilities: true,
  }

  it('結論に関わる列を識別の列のすぐ後に置き, 入力の列は後ろに元の並びで置く', () => {
    expect(rowColumnGroups(columns, options)).toEqual({
      lead: ['index', 'status'],
      result: [
        'target_time',
        'action',
        'prediction',
        'decision',
        'confidence',
        'actual',
        'expected_cost',
        'p:0',
        'p:1',
        'reason',
      ],
      input: ['date', 'rain', 'umbrella'],
    })
  })

  it('今のやり方の値は、実際の値のすぐ後に置く', () => {
    const groups = rowColumnGroups(
      ['index', 'status', 'x', 'prediction', 'current_method', 'actual'],
      {
        ...options,
        inputs: new Set(['x']),
        own: new Set([...own, 'current_method']),
      },
    )
    expect(groups.result).toEqual(['prediction', 'actual', 'current_method'])
    expect(groups.input).toEqual(['x'])
  })

  it('判断の列や確率の列を出さない結果では、その列を除く', () => {
    const groups = rowColumnGroups(['member_id', ...columns], {
      ...options,
      ids: ['member_id'],
      decision: false,
      probabilities: false,
    })
    expect(groups.lead).toEqual(['index', 'member_id', 'status'])
    expect(groups.result).not.toContain('decision')
    expect(groups.result).not.toContain('p:0')
    expect(groups.input).toEqual(['date', 'rain', 'umbrella'])
  })

  it('アプリが足す列と同じ名前の入力の列は入力の側に置く', () => {
    const groups = rowColumnGroups(['index', 'status', 'action', 'decision', 'x'], {
      ...options,
      inputs: new Set(['decision', 'x']),
      decision: false,
    })
    expect(groups.result).toEqual(['action'])
    expect(groups.input).toEqual(['decision', 'x'])
  })

  it('行の位置の列は、同じ名前の入力の列があっても先頭に置く', () => {
    const groups = rowColumnGroups(['index', 'status', 'action', 'x'], {
      ...options,
      inputs: new Set(['index', 'status', 'x']),
    })
    expect(groups.lead).toEqual(['index'])
    expect(groups.result).toEqual(['action'])
    expect(groups.input).toEqual(['status', 'x'])
  })

  it('異常の結果の score, column, column_share は結果の側に置く', () => {
    const groups = rowColumnGroups(
      ['index', 'temp', 'status', 'score', 'column', 'column_share', 'decision'],
      { ...options, inputs: new Set(['temp']) },
    )
    expect(groups.result).toEqual(['decision', 'score', 'column', 'column_share'])
    expect(groups.input).toEqual(['temp'])
  })

  it('値段の結果の今の値段や利益の列は結果の側に置く', () => {
    const priced = ['current_price', 'cost', 'units', 'current_profit', 'elasticity', 'change']
    const groups = rowColumnGroups(
      ['index', 'item', 'status', ...priced, 'price', 'price_units', 'profit'],
      { ...options, inputs: new Set(['item']) },
    )
    expect(groups.result).toEqual([...priced, 'price', 'price_units', 'profit'])
    expect(groups.input).toEqual(['item'])
  })

  it('需要の結果の発注の量と水準ごとの予測は結果の側に置く', () => {
    const demand = ['order_date', 'on_hand', 'previous_demand', 'quantile', 'order', 'capped']
    const groups = rowColumnGroups(
      ['index', 'shop', 'sales', 'status', 'prediction', ...demand, 'q:0.9', 'baseline_order'],
      { ...options, inputs: new Set(['shop', 'sales']) },
    )
    expect(groups.result).toEqual(['prediction', ...demand, 'q:0.9', 'baseline_order'])
    expect(groups.input).toEqual(['shop', 'sales'])
  })

  it('input_columns を持たない古い結果は、予測と判断の列でない列を後ろに置く', () => {
    const groups = rowColumnGroups(['index', 'temp', 'status', 'score', 'decision', 'actual'], {
      ...options,
      inputs: new Set(),
      inputsKnown: false,
    })
    expect(groups.result).toEqual(['decision', 'actual'])
    expect(groups.input).toEqual(['temp', 'score'])
  })

  it('理由の列を出さない結果では、結果の側からも入力の側からも除く', () => {
    const groups = rowColumnGroups(columns, { ...options, reason: false })
    expect(groups.result).not.toContain('reason')
    expect(groups.input).not.toContain('reason')
    // input_columns を持たない古い結果でも, 入力の側に回さない
    const old = rowColumnGroups(['index', 'temp', 'status', 'reason', 'decision'], {
      ...options,
      inputs: new Set(),
      inputsKnown: false,
      reason: false,
    })
    expect(old.result).toEqual(['decision'])
    expect(old.input).toEqual(['temp'])
  })

  it('入力の列の reason は、理由の列を出さない結果でも入力の側に残す', () => {
    const groups = rowColumnGroups(['index', 'status', 'reason', 'action'], {
      ...options,
      inputs: new Set(['reason']),
      reason: false,
    })
    expect(groups.input).toEqual(['reason'])
  })
})

describe('理由の列を出すか (reasonShown)', () => {
  it('予測しなかった行が無い結果では出さず、ある結果では今のページの理由が空でも出す', () => {
    const empty = [{ reason: '' }, { reason: null }, {}]
    expect(reasonShown(0, empty)).toBe(false)
    expect(reasonShown(3, empty)).toBe(true)
  })

  it('今のページに中身のある行があれば、件数が 0 でも出す', () => {
    expect(reasonShown(0, [{ reason: '' }, { reason: '列 x がありません。' }])).toBe(true)
  })

  it('予測しなかった行の数が分からない結果は、隠さずに出す', () => {
    expect(reasonShown(undefined, [{ reason: '' }])).toBe(true)
    expect(reasonShown(null, [])).toBe(true)
  })
})

describe('予測と判断の値に添える言葉 (classCellText)', () => {
  const phrases = { '0': '傘を持っていく必要が無い', '1': '傘を持っていく必要がある' }

  it('0 と 1 の後ろに、確率の列の見出しと同じ言葉を括弧で添える', () => {
    expect(classCellText('1', phrases)).toBe('1 (傘を持っていく必要がある)')
    expect(classCellText('0', phrases)).toBe('0 (傘を持っていく必要が無い)')
    // 数で届いた値も同じ
    expect(classCellText(1, phrases)).toBe('1 (傘を持っていく必要がある)')
  })

  it('答え合わせと同じく、文字の "1.0" と数の 1.0 を 1 として引く', () => {
    expect(classCellText('1.0', phrases)).toBe('1 (傘を持っていく必要がある)')
    expect(classCellText(' 0.0 ', phrases)).toBe('0 (傘を持っていく必要が無い)')
    expect(classCellText(1.0, phrases)).toBe('1 (傘を持っていく必要がある)')
  })

  it('真偽の値は、backend と同じく True と False として引く', () => {
    const named = { False: '傘を持っていく必要が無い', True: '傘を持っていく必要がある' }
    expect(classCellText(true, named)).toBe('True (傘を持っていく必要がある)')
    expect(classCellText(false, named)).toBe('False (傘を持っていく必要が無い)')
    expect(classCellText('True', named)).toBe('True (傘を持っていく必要がある)')
  })

  it('予測しなかった行と言い方の無い値は、添えずにそのまま出す', () => {
    expect(classCellText('予測なし', phrases)).toBeNull()
    expect(classCellText(null, phrases)).toBeNull()
    expect(classCellText('', phrases)).toBeNull()
    expect(classCellText('1', null)).toBeNull()
  })
})
