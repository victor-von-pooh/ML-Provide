/**
 * 推論の段階に固有の部品. 共通の部品は common.tsx (ML-Studio の common.tsx (正) のコピー) から使い, ここでは
 * 共通の部品を組み合わせた段階の形 (パンくず, 読み込み中と開けないときの画面,
 * 欄の確認のエラーの並び) だけを持つ
 */
import { Fragment } from 'react'
import { Link } from 'react-router'

import { problemIds } from '../lib/problems'
import { STAGE_NAMES } from '../lib/stage'
import { ErrorBox, FieldError, PageHeader, Spinner } from './common'

/** パンくずの 1 つの項目 (段階の頭の画面より下の画面へのリンク) */
export interface Crumb {
  to: string
  label: string
  /** リンクの title (言い換えた名前の元の名前など. 無ければ付けない) */
  title?: string
}

/**
 * パンくず. 頭に段階の名前「推論」で段階の頭の画面 (推論パッケージの一覧) へのリンクを置き,
 * その後に items を並べる (ML-Studio の段階の並びと同じ名前で, 今どこにいるかが分かるように).
 * note は見出しに出さない名前や識別子で, 後ろに小さく添える
 */
export function Crumbs({ items = [], note }: { items?: Crumb[]; note?: string }) {
  return (
    <>
      <Link to="/">{STAGE_NAMES.infer}</Link>
      {items.map((item) => (
        <Fragment key={item.to}>
          {' / '}
          <Link to={item.to} title={item.title}>
            {item.label}
          </Link>
        </Fragment>
      ))}
      {note && <span className="text-xs text-ink-3">{` ・ ${note}`}</span>}
    </>
  )
}

/**
 * 段階の頭の画面より下の画面の, 読み込み中 (見出しはパスの識別子) か開けないとき
 * (見出しは「<物>を開けません」) の画面. エラーは画面を開いたときの読み込みのエラーなので
 * 読み上げない
 */
export function PageStatus({
  id,
  thing,
  error,
  crumbs,
}: {
  /** パスの識別子 (読み込み中の見出し) */
  id: string
  /** 開く物の名前 (「<物>を開けません」) */
  thing: string
  /** 読み込めなかった理由 (無ければ読み込み中) */
  error: Error | null
  crumbs?: Crumb[]
}) {
  return (
    <>
      <PageHeader
        title={error ? `${thing}を開けません` : id}
        breadcrumb={<Crumbs items={crumbs} />}
      />
      {error ? <ErrorBox error={error} live={false} /> : <Spinner />}
    </>
  )
}

/**
 * 欄にまたがる確認のエラーの並び (要求を送る前に画面で分かる, いくつもの欄の組み合わせの
 * エラー). FieldError と同じく読み上げの役割を持たず (打つたびに読み上げないため), 送る
 * ボタンの aria-describedby から lib/problems の problemIds で結ぶ. 1 つの欄のエラーは
 * 欄の下に FieldError で出す
 */
export function FieldProblems({
  idBase,
  problems,
  className,
}: {
  idBase: string
  problems: string[]
  className?: string
}) {
  const ids = problemIds(idBase, problems)
  return (
    <div className={className}>
      {problems.map((problem, index) => (
        // 同じ文のエラーが 2 つあっても重ならないように, 順番と組にする
        <FieldError key={`${index}:${problem}`} id={ids[index] ?? ''}>
          {problem}
        </FieldError>
      ))}
    </div>
  )
}
