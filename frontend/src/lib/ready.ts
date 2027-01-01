import { classList } from './headings'
import type { ReadyLicense, ReadyPreprocess, WeightLicense } from '../api/types'

/** 種類の名前を並べて見せる数 (ImageNet の 1000 などを全ては出さない) */
export const CLASS_PREVIEW = 10

/** 学習済みのモデルの推論パッケージで使えない機能 (データセットと予測誤差の記録を持たないため) */
export const READY_UNSUPPORTED =
  '学習済みのモデルの推論パッケージはデータセットと予測誤差の記録が無いので、意思決定、過去のデータでのバックテスト、予測誤差の確認、列の重要度、何期も先の予測は使えません。結論の決め方 (信頼度の下限など) は使えます'

/** 種類の名前の表の要約 (多ければ先頭だけと残りの数) */
export function classesText(classes: string[], limit = CLASS_PREVIEW): string {
  if (classes.length <= limit) return classList(classes)
  return `${classList(classes.slice(0, limit))} ほか ${(classes.length - limit).toLocaleString()} 種類`
}

/** 前処理の文 (短い辺をそろえ, 真ん中を切り出し, 正規化する) */
export function preprocessText(preprocess: ReadyPreprocess): string {
  const numbers = (values: number[]) => values.map((value) => String(value)).join(', ')
  return (
    `短い辺を ${preprocess.resize} にそろえ (${preprocess.interpolation})、` +
    `真ん中の ${preprocess.crop} × ${preprocess.crop} を切り出し、` +
    `平均 [${numbers(preprocess.mean)}] と標準偏差 [${numbers(preprocess.std)}] で正規化`
  )
}

/**
 * ライセンスの警告の文 (警告しないものは null).
 * 警告の目印の無い記録は, 商用で使えると分かったもの (commercial) の他を警告する
 */
export function licenseAlert(license: ReadyLicense | null | undefined): string | null {
  if (!license) return 'ライセンスの情報がありません。使う前に配布元で確認してください'
  const alert = license.alert ?? license.status !== 'commercial'
  if (!alert) return null
  // 文末の「。」を外してから括弧を付け, 最後に「。」で閉じる
  const message = (license.message ?? 'ライセンスを確認してください').replace(/。$/, '')
  return license.source ? `${message} (情報: ${license.source})。` : `${message}。`
}

/** 使う人が書いたライセンスで分類した重み (userWritten) の断り (分類に依らず出す) */
export const USER_BASIS_NOTE =
  'この分類は使う人が書いたライセンスによるもので、配布元の記載とは照合していません。'

/**
 * 「商用で使える」と出すときの断り (何に基づく判断か). 商用で使えるもの以外は null.
 * ライセンスの文が正しいかまでは確認していないことを, 結論を使う人に伝える
 */
export function commercialNote(
  license:
    | (Pick<ReadyLicense, 'status'> & { basis?: string | null; license?: string | null })
    | null
    | undefined,
): string | null {
  if (license?.status !== 'commercial') return null
  return userWritten(license)
    ? USER_BASIS_NOTE
    : '商用で使えるかは、配布元に書かれたライセンスから判断しました。書かれたライセンスが正しいかまでは確認していません。'
}

/**
 * 使う人が書いたライセンスで分類した重みか (basis が user で, ライセンスを書いたもの).
 * ML-ModelControl の user_written と同じ条件. 書いていない手元の重みも basis は user だが,
 * 分類は unknown で, 分からないものとして理由と手順だけを出す
 */
export function userWritten(entry: { basis?: string | null; license?: string | null }): boolean {
  return entry.basis === 'user' && Boolean(entry.license)
}

/** 申請制で商用に使えない重みの文 (前の警告と同じ文. ML-ModelControl の説明の文と同じ) */
export const GATED_NONCOMMERCIAL = '申請制の重みで、研究や評価だけに使い、商用の製品には使わない。'

/** 学習済みの重み 1 つのライセンスの表示 (見出しの 1 文と, 続ける文) */
export interface LicenseView {
  title: string
  lines: string[]
  /** 注意として出すか (商用で使えると分かったもの以外, この重みを元に学習したもの, 使う人が書いたライセンスのもの) */
  warn: boolean
}

/**
 * 学習済みの重み 1 つのライセンスを, 画面と「1 枚に書き出す」に出す文にする.
 * 分からない理由と確認の手順は ML-ModelControl の文をそのまま出す
 */
export function licenseView(entry: WeightLicense): LicenseView {
  const title = `${entry.name}: ライセンス ${entry.license ?? '不明'} (${entry.status_name})。`
  const lines: string[] = []
  if (entry.status === 'unknown') {
    if (entry.reason) lines.push(`分からない理由: ${entry.reason}。`)
    if (entry.steps) lines.push(`確認する手順: ${entry.steps}`)
    lines.push('商用で使えると確認できるまでは、この結論を商用の判断に使わないでください。')
  } else if (entry.status === 'noncommercial') {
    lines.push(
      entry.gated ? GATED_NONCOMMERCIAL : '商用の製品には使わず、研究や評価だけに使ってください。',
    )
  }
  if (userWritten(entry) && entry.status !== 'commercial') {
    lines.push(USER_BASIS_NOTE)
  } else if (entry.status === 'commercial') {
    const note = commercialNote(entry)
    if (note) lines.push(note)
  }
  if (entry.trained) {
    lines.push(
      'この推論パッケージの重みは、上に書いた重みを元に学習したものです。学習した重みにも元の重みのライセンスが及ぶので、元の重みのライセンスも確認してください。',
    )
  }
  // どこから読んだか (読めなかった理由) は, 前の警告の「(情報: …)」と同じ
  if (entry.source) lines.push(`情報: ${entry.source}`)
  if (entry.url) lines.push(`配布元のページ: ${entry.url}`)
  if (entry.attribution) lines.push(`表示の義務: ${entry.attribution}`)
  if (entry.credit) lines.push(`クレジット: ${entry.credit}`)
  return {
    title,
    lines,
    warn: entry.status !== 'commercial' || entry.trained || userWritten(entry),
  }
}

/**
 * 学習済みの重みのライセンスを, 出す文にする. 1 つの公開のモデルから 2 つの部分 (エンコーダーとデコーダー
 * など) を使うと, 部分ごとに同じ文になるので, 同じものは 1 つにする
 */
export function licenseViews(entries: WeightLicense[] | undefined): LicenseView[] {
  const views = new Map(
    (entries ?? []).map((entry) => {
      const view = licenseView(entry)
      return [JSON.stringify(view), view]
    }),
  )
  return [...views.values()]
}
