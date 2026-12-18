import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'

import { useApi } from '../../api/client'
import type {
  AheadTally,
  ChainAnswer,
  ChainDetail,
  DecisionResult,
  DecisionThreshold,
  Result,
  ResultChain,
} from '../../api/types'
import { Card, ErrorBox, Spinner } from '../../components/common'
import {
  aheadWords,
  chanceText,
  laterText,
  outcomeLabel,
  percentApart,
  triageRuleText,
  triageThreshold,
} from '../../lib/ahead'
import {
  answerLabel,
  latestAnswer,
  partColumns,
  partHeading,
  partTitleOf,
  partValue,
  receivedNote,
  timeNote,
} from '../../lib/chain'
import { AheadCheck } from '../results/AheadCheck'

/**
 * 途中の段の予測の表. 推論が足した列は日本語の見出しにし, 入力の列は名前のまま出す
 * (later は何期先を当てる段の「3 日後」などの言葉. 無ければ null)
 */
function PartTable({
  part,
  title,
  later,
}: {
  part: ChainDetail['parts'][number]
  /** 段の呼び方 (「1 段目「天気」」) */
  title: string
  later: string | null
}) {
  const columns = partColumns(part.columns, part.rows)
  // 分類の段 (クラスの確率の列がある段) の予測はクラスの名前なので丸めない
  const classified = part.columns.some((column) => column.startsWith('p:'))
  return (
    <div className="mt-3">
      <p className="text-sm font-medium">
        {`${title} (推論パッケージ ${part.bundle})`}
        {part.total > part.rows.length && (
          <span className="font-normal text-ink-2">
            {` 先頭の ${part.rows.length.toLocaleString()} 行 / ${part.total.toLocaleString()} 行`}
          </span>
        )}
      </p>
      <div className="mt-1 max-h-80 relative overflow-auto rounded-lg border border-line">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-surface-2">
            <tr>
              {columns.map((column) => (
                <th key={column} scope="col" className="px-2 py-1 text-left whitespace-nowrap">
                  {partHeading(column, later)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {part.rows.map((row, index) => (
              <tr key={index} className="border-t border-line">
                {columns.map((column) => (
                  <td
                    key={column}
                    className={clsx(
                      'px-2 py-1',
                      // 理由の文は長いので折り返す
                      column === 'reason' ? 'min-w-64' : 'whitespace-nowrap',
                    )}
                  >
                    {partValue(column, row[column], classified)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** 前提を変えて試している間に「最終の答え」に出す, 試した前提の値 */
export interface ChainTried {
  decision: DecisionResult
  threshold: DecisionThreshold | null
  tally: AheadTally | null
  /** 試した前提での行ごとの最終の答え (無い前の API は null) */
  answers: ChainAnswer[] | null
}

/**
 * 段をつないだ結果の最終の答え. 最も新しい行の答えを大きく出し, 行ごとの答えと,
 * 開けば途中の段の予測の表を見られるようにする. 前提を変えて試している間は, 答え, 境目,
 * 答え合わせの数を試した前提の値で出す (同じ画面の結論と数が食い違わないように)
 */
export function ChainCard({
  result: saved,
  chain,
  tried = null,
}: {
  result: Result
  chain: ResultChain
  tried?: ChainTried | null
}) {
  const api = useApi()
  // 試している間は, 意思決定, 境目, 答え合わせを試した前提の値にした結果で読む
  const result: Result = tried
    ? {
        ...saved,
        decision: tried.decision,
        decision_threshold: tried.threshold,
        ahead_tally: tried.tally,
      }
    : saved
  // 結論や判断を出し直したら読み直す (答えは最後の段の今の表から作る)
  const detail = useQuery({
    queryKey: [
      'result-chain',
      saved.id,
      JSON.stringify(saved.rules ?? {}),
      JSON.stringify(saved.decision?.decision ?? null),
    ],
    queryFn: () => api.resultChain(saved.id),
  })
  const answers = (tried ? tried.answers : null) ?? detail.data?.answers ?? []
  const latest = latestAnswer(answers)
  // 意思決定があれば, 答えは行動 (予測は答えの下に出さない)
  const decided = answers.some((answer) => answer.prediction != null)
  // 日付の文は, 日付のある行があるときだけ
  const time = answers.some((answer) => answer.time) ? timeNote(chain, result.ahead?.freq) : null
  const received = receivedNote(chain)
  // 振り分ける型の分類は, 予測のクラスの代わりに行動が必要な確率を出す (確率が 0.5 より
  // 低くても行動するので, クラスを並べると答えと食い違って読めるため)
  const words = aheadWords(result)
  const chanced = answers.some((answer) => answer.chance != null)
  const threshold = chanced ? triageThreshold(result.decision, result.decision_threshold) : null
  const rule = chanced
    ? triageRuleText(result.decision, result.decision_threshold, words, latest?.chance ?? null)
    : null
  // 量を決める型だけ, 一覧に最終の答えを決める段の予測の値を「<列>の予測」で並べる. 分類の
  // クラスの値 (「0」など) は問題の言葉にできず, 行動の隣に並ぶとどちらが答えか分からなくなる
  const amount = decided && result.decision?.decision.type === 'quantity'
  const target = chain.parts.find((part) => part.id === chain.final)?.outputs[0]
  const predicted = amount
    ? partHeading(target ? `prediction:${target}` : 'prediction', null)
    : null
  // 答え合わせができれば「実際」の列を足す
  const checked = answers.some((answer) => answer.outcome != null)
  return (
    <Card title="最終の答え" tone="highlight">
      {tried && (
        <p data-chain-tried className="mb-2 text-[15px] font-medium text-warning-text">
          前提を変えて試した値で決めた答え。この結果には保存していない。
        </p>
      )}
      {detail.isPending && <Spinner />}
      {detail.error && <ErrorBox error={detail.error} live={false} />}
      {detail.data &&
        (latest ? (
          <div>
            <p className="text-sm text-ink-2">最も新しい答え</p>
            <p className="text-2xl font-bold">{`${answerLabel(latest)}: ${latest.answer}`}</p>
            {latest.chance != null && (
              <p className="text-sm text-ink-2">
                {chanceText(latest.chance, words, threshold)}
                {rule}
              </p>
            )}
          </div>
        ) : (
          <p className="text-[15px]">
            予測できた行がありません。下の一覧で理由を確認してください。
          </p>
        ))}
      <p className="mt-3 text-sm text-ink-2">
        {decided
          ? `答えは ${partTitleOf(chain.parts, chain.final)}の予測から意思決定で決めました。`
          : `答えは ${partTitleOf(chain.parts, chain.final)}の出力から出しました。`}
        {time}
      </p>
      {received && (
        <p className="mt-2 text-sm text-warning-text" role="note">
          {received}
        </p>
      )}
      <AheadCheck result={result} />
      {answers.length > 0 && (
        <div className="mt-4 max-h-72 relative overflow-auto rounded-lg border border-line">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-surface-2">
              <tr>
                <th scope="col" className="px-3 py-1 text-left whitespace-nowrap">
                  {answers.some((answer) => answer.time) ? '日付' : '行'}
                </th>
                <th scope="col" className="px-3 py-1 text-left whitespace-nowrap">
                  答え
                </th>
                {(chanced || predicted) && (
                  // 長い見出し (「傘を持っていく必要がある確率」) は折り返して表を枠に収める.
                  // 1 文字ずつに潰れないよう幅の下限を持たせる
                  <th scope="col" className="min-w-28 px-3 py-1 text-left">
                    {chanced ? `${words.verb}必要がある確率` : predicted}
                  </th>
                )}
                {checked && (
                  <th scope="col" className="px-3 py-1 text-left whitespace-nowrap">
                    実際
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {answers.map((answer) => (
                <tr key={answer.row} className="border-t border-line">
                  <td className="px-3 py-1 whitespace-nowrap">{answerLabel(answer)}</td>
                  {/* 答えは「傘を持っていかない」が 1 行に収まる幅を下限にし, 長い答えだけを折り返す */}
                  <td className="min-w-40 px-3 py-1">
                    {answer.answer ?? (
                      <span className="text-ink-2">
                        予測なし
                        {answer.reason && (
                          <span className="block min-w-48 text-xs whitespace-normal">
                            {answer.reason}
                          </span>
                        )}
                      </span>
                    )}
                  </td>
                  {(chanced || predicted) && (
                    <td className="px-3 py-1 whitespace-nowrap tabular-nums">
                      {chanced
                        ? answer.chance != null
                          ? percentApart(answer.chance, threshold)
                          : ''
                        : // 予測の数は途中の段の表と同じく有効数字 4 桁に丸める
                          partValue('prediction', answer.prediction ?? '', false)}
                    </td>
                  )}
                  {checked && (
                    <td className="px-3 py-1 whitespace-nowrap">{outcomeLabel(answer)}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {detail.data && detail.data.parts.length > 0 && (
        <details className="mt-4">
          <summary className="cursor-pointer text-sm font-medium">途中の段の結果</summary>
          {detail.data.parts.map((part) => {
            const horizon = chain.parts.find((item) => item.id === part.id)?.horizon
            return (
              <PartTable
                key={part.id}
                part={part}
                title={partTitleOf(chain.parts, part.id)}
                later={horizon ? laterText(horizon, result.ahead?.freq) : null}
              />
            )
          })}
        </details>
      )}
    </Card>
  )
}
