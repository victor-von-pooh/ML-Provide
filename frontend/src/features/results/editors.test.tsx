import { render, screen, within } from '@testing-library/react'
import { ProcedureFields } from '../bundles/CreateBundleFields'
import { EMPTY_PROCEDURE } from '../../lib/bundleForm'
import type { DecisionForm } from '../../lib/decision'
import type { RulesForm } from '../../lib/rules'
import { DecisionEditor } from './DecisionEditor'
import { RulesEditor } from './RulesEditor'

const noop = () => {}

describe('選ばない選択肢の「-」と欄の下の説明', () => {
  it('意思決定の型, 当たりのクラス, 必須の選択肢は「-」で, 選ぶまで欄の下の説明につなぐ', () => {
    const empty: DecisionForm = { type: '', positive: '', values: {} }
    const { rerender } = render(
      <DecisionEditor
        form={empty}
        onChange={noop}
        task="classification"
        classes={['残る', '解約']}
        idBase="d"
      />,
    )
    const type = screen.getByLabelText('型')
    expect(within(type).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(type).toHaveAccessibleDescription('意思決定せず, 予測と結論だけを出します')

    // 型を選ぶと型の説明は外れ, 当たりのクラスと必須の選択肢が「-」と説明を持つ
    const select: DecisionForm = { type: 'select', positive: '', values: { effect_kind: 'uplift' } }
    rerender(
      <DecisionEditor
        form={select}
        onChange={noop}
        task="classification"
        classes={['残る', '解約']}
        idBase="d"
      />,
    )
    expect(screen.getByLabelText('型')).not.toHaveAccessibleDescription()
    const positive = screen.getByLabelText('当たりのクラス (行動の対象)')
    expect(within(positive).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(positive).toHaveAccessibleDescription('行動の対象にするクラスを選んでください')
    const goal = screen.getByLabelText(/^当たりをどうしたいか/)
    expect(within(goal).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(goal).toHaveAccessibleDescription('選択肢から 1 つ選んでください (必要です)')

    // 選ぶと説明は外れる
    rerender(
      <DecisionEditor
        form={{
          ...select,
          positive: '解約',
          values: { effect_kind: 'uplift', effect_goal: 'reduce' },
        }}
        onChange={noop}
        task="classification"
        classes={['残る', '解約']}
        idBase="d"
      />,
    )
    expect(screen.getByLabelText('当たりのクラス (行動の対象)')).not.toHaveAccessibleDescription()
    expect(screen.getByLabelText(/^当たりをどうしたいか/)).not.toHaveAccessibleDescription()
  })

  it('陽性のクラスとまとめる列は「-」で, 選ばないときの動きを欄の下の説明につなぐ', () => {
    const form: RulesForm = {
      minConfidence: '',
      positive: '',
      threshold: '',
      bands: [],
      groupBy: '',
    }
    const { rerender } = render(
      <RulesEditor
        form={form}
        onChange={noop}
        task="classification"
        classes={['残る', '解約']}
        columns={['店']}
        idBase="r"
      />,
    )
    const positive = screen.getByLabelText('陽性のクラス')
    expect(within(positive).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(positive).toHaveAccessibleDescription(
      '陽性のクラスを選ばなければ, 確率の最も大きいクラスにします',
    )
    const group = screen.getByLabelText(/^まとめる列/)
    expect(within(group).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(group).toHaveAccessibleDescription('列を選ばなければ, まとめずに全体を出します')

    rerender(
      <RulesEditor
        form={{ ...form, positive: '解約', groupBy: '店' }}
        onChange={noop}
        task="classification"
        classes={['残る', '解約']}
        columns={['店']}
        idBase="r"
      />,
    )
    expect(screen.getByLabelText('陽性のクラス')).not.toHaveAccessibleDescription()
    expect(screen.getByLabelText(/^まとめる列/)).not.toHaveAccessibleDescription()
  })

  it('繰り返しの手順は「-」で, 選ばないときの動きを欄の下の説明につなぐ', () => {
    const procedures = [
      {
        name: 'diffusion',
        builtin: true,
        description: 'ノイズから作る',
        start: 'noise',
        time: true,
        options: [],
      },
    ]
    const { rerender } = render(
      <ProcedureFields
        form={EMPTY_PROCEDURE}
        onChange={noop}
        procedures={procedures}
        noData={false}
        maxSteps={1000}
      />,
    )
    const name = screen.getByLabelText(/^手順/)
    expect(within(name).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(name).toHaveAccessibleDescription('手順を使わず, モデルを 1 回呼びます')

    rerender(
      <ProcedureFields
        form={EMPTY_PROCEDURE}
        onChange={noop}
        procedures={procedures}
        noData
        maxSteps={1000}
      />,
    )
    expect(screen.getByLabelText(/^手順/)).toHaveAccessibleDescription(
      'ノイズから始まる手順を選んでください',
    )

    rerender(
      <ProcedureFields
        form={{ ...EMPTY_PROCEDURE, name: 'diffusion' }}
        onChange={noop}
        procedures={procedures}
        noData={false}
        maxSteps={1000}
      />,
    )
    expect(screen.getByLabelText(/^手順/)).not.toHaveAccessibleDescription()
  })
})
