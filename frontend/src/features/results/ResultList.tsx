import { bundleLabel } from '../../lib/headings'
import clsx from 'clsx'
import { Link } from 'react-router'

import type { Result } from '../../api/types'
import { VerdictBadge } from '../../components/common'
import { briefLevel, cautionText, splitSentences } from '../../lib/brief'
import { VERDICT_LEVELS } from '../../lib/conclusion'
import { verdictHead, verdictName } from '../../lib/labels'
import { listTimes, resultName } from '../../lib/names'
import { useShortPathsIn } from '../../lib/useShortPath'

/**
 * 一覧に出す結果の文.
 * 要約があれば, 予測のクラスの内訳でなく, 結果の画面の結論と同じ文 (意思決定の後の答えか, 最新の
 * 答え) と, 答え合わせの数の文にする. 要約が無ければ結論の文の頭の 2 つ
 */
function listSentences(result: Result): string[] {
  if (result.brief) {
    const { decided, answer_check: check } = result.brief
    return check ? [decided, check] : [decided]
  }
  return result.sentences.slice(0, 2)
}

/**
 * 結果の一覧 (新しい順. 推論パッケージの名前を出すかを選べる. onToggle を渡すと比べる結果を選べる).
 * 名前か名前の案のある結果は名前を先に出し, 時刻を添える
 */
export function ResultList({
  results,
  showBundle,
  selected,
  onToggle,
  full = false,
}: {
  results: Result[]
  showBundle: boolean
  selected?: ReadonlySet<string>
  onToggle?: (id: string) => void
  /** 選べる数の上限まで選んだか (選んでいない結果は選べなくする) */
  full?: boolean
}) {
  const shortIn = useShortPathsIn()
  const times = listTimes(results)
  if (results.length === 0) return <p className="text-sm text-ink-3">まだ結果がない。</p>
  return (
    <ul className="flex flex-col divide-y divide-line">
      {results.map((result) => {
        const time = times.get(result.id) ?? result.id
        const name = resultName(result, time)
        // 段をつないだ結果は, 最後の段の推論パッケージより問題の名前の方が分かる
        const owner = result.chain
          ? result.chain.problem
          : bundleLabel(result.bundle?.name, {
              problem: result.problem_info?.name,
              target: result.bundle?.target,
              task: result.task,
            })
        // 「この結果: 注意」の印に添える, 何に注意するかの文 (結論を出していない赤の結果は出さない)
        const caution =
          result.experiment_verdict?.level === 'bad' ? null : cautionText(result.brief ?? null)
        // 一覧では頭の 1 文だけを出す (数を入れた続きの文は結果の画面で読む. 各結果の下に
        // 同じ長い評価の文が並ぶと, 一覧が読みにくいため)
        const cautionHead = caution ? (splitSentences(caution)[0] ?? caution) : null
        return (
          <li key={result.id} className="flex items-start gap-3 py-2">
            {onToggle && (
              <input
                type="checkbox"
                className="mt-1"
                checked={selected?.has(result.id) ?? false}
                disabled={full && !selected?.has(result.id)}
                onChange={() => onToggle(result.id)}
                aria-label={`${name.text === time ? time : `${name.text} (${time})`} の結果を比べる`}
              />
            )}
            <div className="min-w-0 flex-1">
              <Link
                to={`/results/${result.id}`}
                className="text-sm font-medium text-accent-text hover:underline"
              >
                {name.text}
              </Link>
              {name.hint && <span className="ml-1 text-xs text-ink-3">(名前の案)</span>}
              {name.text !== time && <span className="ml-2 text-xs text-ink-3">{time}</span>}
              {showBundle && owner && (
                <span
                  className="ml-2 text-xs text-ink-3"
                  title={result.chain ? undefined : (result.bundle?.name ?? undefined)}
                >
                  {owner}
                </span>
              )}
              <div className="truncate text-xs text-ink-3" title={result.source ?? undefined}>
                {shortIn(result.source)}
              </div>
              {/* 元の実験の判定が赤の結果は, 結果の画面と同じく結論の文を出さない */}
              {result.experiment_verdict?.level === 'bad' ? (
                <div className="text-xs text-critical-text">
                  結論はまだ出していない (学習の評価で{result.experiment_verdict.title})
                </div>
              ) : (
                <div className="flex flex-wrap items-center gap-2">
                  {/* 結論の良し悪し (結果の画面の結論のカードと同じラベル) */}
                  {result.brief && (
                    <span data-verdict={result.brief.verdict} data-level={briefLevel(result.brief)}>
                      <VerdictBadge
                        text={verdictName(briefLevel(result.brief))}
                        level={VERDICT_LEVELS[briefLevel(result.brief)]}
                      />
                    </span>
                  )}
                  {/* 黄はバッジのすぐ後に理由の文の頭を添える (「注意」だけでは何に注意するかが分からないため) */}
                  {result.brief && briefLevel(result.brief) === 'unclear' && (
                    <span data-verdict-head className="text-xs font-medium text-warning-text">
                      {verdictHead('unclear')}
                    </span>
                  )}
                  {/* 何を上回ったかの見出し (結果の画面の結論のカードと同じ) */}
                  {result.brief?.title && (
                    <span data-verdict-title className="text-xs font-medium text-ink">
                      {result.brief.title}
                    </span>
                  )}
                  <span className="text-xs text-ink-2">{listSentences(result).join(' / ')}</span>
                </div>
              )}
              {/* 頭の 1 文を出し, 長ければ 2 行で切る. 全文はマウスを置くと出る */}
              {/* 文の色はラベルと同じにする (黄は黄, 灰は灰. R33 で黄と灰を混ぜないため) */}
              {cautionHead && (
                <div
                  data-caution
                  className={clsx(
                    'line-clamp-2 text-xs',
                    result.brief && briefLevel(result.brief) === 'unknown'
                      ? 'text-ink-2'
                      : 'text-warning-text',
                  )}
                  title={caution ?? undefined}
                >
                  {cautionHead}
                </div>
              )}
            </div>
          </li>
        )
      })}
    </ul>
  )
}
