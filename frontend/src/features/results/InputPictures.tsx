import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'

import { useApi } from '../../api/client'
import type { InputPicture, InputSound, Result } from '../../api/types'
import { Spinner } from '../../components/common'
import { imagePixels } from '../../lib/artifacts'
import { Player } from './AudioCard'
import { PixelCanvas } from './PixelCanvas'

/** 元の画像 1 枚. 描けなければ理由だけを出す */
function Picture({ input }: { input: InputPicture }) {
  const { name, place, picture, note } = input
  const pixels = useMemo(() => (picture ? imagePixels(picture.image) : null), [picture])
  const title = `入力${name === null ? '' : `「${name}」`}`
  return (
    <figure className="flex max-w-80 flex-col gap-3 text-sm">
      <figcaption className="text-ink-2">
        {title}
        {place && <span className="ml-2 font-mono text-xs break-all">{place}</span>}
      </figcaption>
      {pixels && <PixelCanvas pixels={pixels} label={`${title} (${place ?? '名前なし'})`} />}
      {[picture?.shade, picture?.lost, note].map(
        (text) =>
          text && (
            <p key={text} className="text-xs text-ink-2">
              {text}
            </p>
          ),
      )}
    </figure>
  )
}

/** 元の音声 1 つ. 聞けなければ理由だけを出す */
function Sound({ input, src }: { input: InputSound; src: string }) {
  const { name, place, note } = input
  const title = name === null ? '入力の音声' : `入力「${name}」`
  if (note === null)
    return (
      <div className="w-80 max-w-full">
        <Player label={title} src={src} caption={place} />
      </div>
    )
  return (
    <div className="flex max-w-80 flex-col gap-3 text-sm text-ink-2">
      <p>
        {title}
        {place && <span className="ml-2 font-mono text-xs break-all">{place}</span>}
      </p>
      <p className="text-xs">{note}</p>
    </div>
  )
}

/** 元の画像か音声か, 画像の形をした配列 (深度など) を渡すデータの種類 */
const SHOWN_KINDS = ['image', 'audio', 'array']

/** 結果の行の推論に使った元の画像と音声 (どちらも使わない推論パッケージの結果では, 何も出さない) */
export function InputPictures({ result, row }: { result: Result; row: number }) {
  const api = useApi()
  const shown = SHOWN_KINDS.includes(result.kind ?? '')
  const inputs = useQuery({
    queryKey: ['input-pictures', result.id, row],
    queryFn: () => api.inputPictures(result.id, row),
    enabled: shown,
    retry: false,
  })
  if (!shown) return null
  if (inputs.isPending) return <Spinner label="入力を読み込んでいます" />
  if (inputs.error)
    return <p className="text-xs text-ink-2">入力を出せない: {inputs.error.message}</p>
  const { pictures, sounds } = inputs.data
  const drawn = pictures.map((input) => (
    <Picture key={`${input.name}/${input.place}`} input={input} />
  ))
  if (sounds.length === 0) return drawn
  // 音の欄を写真の横に置くと, 見比べたい出力が下の段に回るので, 写真の下に積む
  return (
    <div className="flex min-w-0 flex-col gap-4">
      {drawn}
      {sounds.map((input) => {
        const src = api.inputSoundUrl(result.id, row, input.column)
        return <Sound key={src} input={input} src={src} />
      })}
    </div>
  )
}
