import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { useEffect, useState, type ReactNode } from 'react'

import { useApi } from '../../api/client'
import { Button, ErrorBox, Spinner } from '../../components/common'

/** これより小さい画像は, 引き伸ばすとぼやけるので, 画素のまま大きくする (2 枚とも同じ決まり) */
const SMALL_PIXELS = 128

/** 1 つの出力を見せる部品の props */
interface OutputProps {
  url: string
  /** 何の出力か (読み上げの名前) */
  label: string
  /** 見られるようになったら呼ぶ */
  onReady?: () => void
}

/** 画像の出力 */
function ImageOutput({ url, label, onReady }: OutputProps) {
  // 読み終えるまで null. 拡大のしかたが決まる前の絵を見せないように, それまでは隠す
  const [small, setSmall] = useState<boolean | null>(null)
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <div className="flex aspect-square flex-col items-center justify-center gap-2 rounded-lg border border-line text-sm text-ink-2">
        <p role="alert">画像を読めません。</p>
        <Button
          onClick={() => {
            setSmall(null)
            setFailed(false)
          }}
        >
          読み直す
        </Button>
      </div>
    )
  }
  return (
    <img
      src={url}
      alt={label}
      onLoad={(event) => {
        setSmall(event.currentTarget.naturalWidth < SMALL_PIXELS)
        onReady?.()
      }}
      onError={() => setFailed(true)}
      className={clsx(
        'aspect-square w-full rounded-lg border border-line bg-surface-2 object-contain',
        small === null && 'invisible',
        small && '[image-rendering:pixelated]',
      )}
    />
  )
}

/** 文の出力と入力 (改行もそのまま見せる) */
export function TextOutput({ url, label, onReady }: OutputProps) {
  const api = useApi()
  // (同じ組の文は変わらない. 1 つ前に戻ったときに読み直さない)
  const { data, error, refetch } = useQuery({
    queryKey: ['side-text', url],
    queryFn: () => api.sideText(url),
    staleTime: Infinity,
  })
  const loaded = data !== undefined
  useEffect(() => {
    if (loaded) onReady?.()
  }, [loaded, onReady])
  if (error) {
    return (
      <div className="flex flex-col items-start gap-2">
        <ErrorBox error={error} />
        <Button onClick={() => void refetch()}>読み直す</Button>
      </div>
    )
  }
  if (!loaded) return <Spinner />
  return (
    <div
      role="group"
      aria-label={label}
      className="rounded-lg border border-line bg-surface-2 p-3 text-sm leading-relaxed break-words whitespace-pre-wrap"
    >
      {data.trim() ? data : <span className="text-ink-3">(何も書かれていません)</span>}
    </div>
  )
}

/** 出力の種類 (見比べの kind) ごとの, 見せる部品 */
const OUTPUTS: Record<string, (props: OutputProps) => ReactNode> = {
  image: ImageOutput,
  text: TextOutput,
}

/** 1 つの出力を, 種類に合わせて見せる */
export function SideOutput({ kind, ...props }: OutputProps & { kind: string }) {
  const Output = OUTPUTS[kind]
  if (!Output) return <p className="text-sm text-ink-2">この画面では見せられない種類の出力です。</p>
  return <Output {...props} />
}
