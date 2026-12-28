import { FolderInput } from 'lucide-react'

import { Button, Card } from '../../components/common'
import type { ComposedStep } from '../../lib/composed'
import { STAGE_NAMES, type StageKey } from '../../lib/stage'

/** 式で組み立てた課題の, 推論パッケージが無いときの案内 */
export function ComposedGuide({
  step,
  primary,
  disabled,
  onRegister,
  onStageChange,
}: {
  step: ComposedStep
  /** ボタンを緑にするか (ダイアログを開いている間は, ダイアログの側が緑を持つ) */
  primary: boolean
  disabled: boolean
  onRegister: () => void
  /** 別の段階へ移る (無ければ, 移るボタンを出さない) */
  onStageChange?: (stage: StageKey) => void
}) {
  const { action } = step
  const variant = primary ? 'primary' : 'secondary'
  return (
    <Card tone={action === 'register' ? undefined : 'warning'}>
      <p role="status" className="text-sm">
        {step.text}
      </p>
      {step.reasons.length > 0 && (
        <ul aria-label="作れなかった値と理由" className="mt-2 list-disc pl-5 text-sm">
          {step.reasons.map(({ name, reason }) => (
            <li key={name}>
              {name}: {reason}
            </li>
          ))}
        </ul>
      )}
      {action === 'register' && (
        <Button
          variant={variant}
          icon={FolderInput}
          className="mt-3"
          disabled={disabled}
          onClick={onRegister}
        >
          学習が作った推論パッケージを登録する
        </Button>
      )}
      {action !== null && action !== 'register' && onStageChange !== undefined && (
        <Button variant={variant} className="mt-3" onClick={() => onStageChange(action)}>
          {STAGE_NAMES[action]}の段階へ
        </Button>
      )}
    </Card>
  )
}
