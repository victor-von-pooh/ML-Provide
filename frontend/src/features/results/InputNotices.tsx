import { Card } from '../../components/common'
import { laterText } from '../../lib/ahead'
import { STAGE_NAMES } from '../../lib/stage'

/**
 * 前の推論の結果の列か (予測と, クラスごとの確率の列). status や reason のような名前は業務の
 * CSV にもよくあるので, 見分けに使わない
 */
function fromResult(column: string): boolean {
  return column === 'prediction' || column.startsWith('prediction:') || column.startsWith('p:')
}

/** 1 期先から horizon 期先までの全てを当てた結果か (予測の列が prediction:<列>_lead1 から順にそろう) */
function everyStep(columns: string[], horizon: number): boolean {
  const first = columns.find((column) => /^prediction:.+_lead1$/.test(column))
  if (!first || horizon < 2) return false
  const base = first.slice(0, -1)
  return Array.from({ length: horizon }, (_, index) => `${base}${index + 1}`).every((column) =>
    columns.includes(column),
  )
}

/**
 * モデルが使わない列を推論に使わなかった理由の文. 学習のデータの列と照らし合わせた結果だけ,
 * 学習のデータに無いと言い切る (照らし合わせる前に保存した結果には, 学習で削除した列も入って
 * いるおそれがあるため)
 */
function unusedReason(checked: boolean, chained: boolean): string {
  if (!checked) return 'モデルが使わない列なので、推論には使っていません。'
  return chained
    ? 'どの段の学習のデータにも無い列なので、モデルは使っていません。'
    : '学習のデータに無い列なので、モデルは使っていません。'
}

/**
 * 推論に渡したデータの注意 (何期先の予測か, 重複する行の予測が入った行, 推論に使わなかった列).
 * 前の推論の結果をそのまま渡したときに, 使われた列を読み違えないため.
 * part が top なら結論の上に置く注意 (推論に使わなかった列のほか) だけを出し, unused なら
 * 結果に関わらない「推論に使わなかった列」だけを閉じた補足の欄で出す (結論より先に読ませないため)
 */
export function InputNotices({
  horizon,
  freq,
  unused,
  columns,
  checked = false,
  chained = false,
  copied = [],
  part = 'all',
}: {
  horizon: number | null | undefined
  /** ずらす間隔 (答え合わせのある結果だけ. 「3 日後」のように答え合わせの文とそろえる) */
  freq?: string | null
  unused: string[] | null | undefined
  columns: string[]
  /** 推論に使わなかった列を学習のデータの列と照らし合わせたか */
  checked?: boolean
  /** 段をつないだ結果か */
  chained?: boolean
  /** 重複する行の予測を入れた行の数 (段をつないだ結果は, 入れた段ごとに段の呼び方も) */
  copied?: { part: string | null; rows: number }[]
  /** 出す部分 (all は全て, top は結論の上に置く注意, unused は推論に使わなかった列の補足) */
  part?: 'all' | 'top' | 'unused'
}) {
  const timed = columns.includes('target_time')
  const top = part !== 'unused'
  const ahead = top && typeof horizon === 'number' && horizon > 0
  const results = top ? (unused ?? []).filter(fromResult) : []
  const others = part === 'top' ? [] : (unused ?? []).filter((column) => !fromResult(column))
  const copies = top ? copied : []
  if (!ahead && copies.length === 0 && results.length === 0 && others.length === 0) return null
  const these = others.length > 1 ? 'これらの列' : 'この列'
  const unusedText = (
    <p>
      {`推論に使わなかった列: ${others.join('、')}。`}
      {unusedReason(checked, chained)}
      結果には影響しないので、このままで問題ありません。
    </p>
  )
  // 使いたい人は一部なので, 手順は閉じた欄に入れて結論を押し下げない
  const steps = (
    <details>
      <summary className="cursor-pointer">{`${these}も推論に使いたいとき`}</summary>
      <p className="mt-1">次の順に進めてください。</p>
      <ol className="list-decimal pl-5">
        <li>
          {STAGE_NAMES.problem}
          の段階で、列が手元のデータに入るようにしてください。先頭に説明の行がある CSV
          では、「読み方を変える」で使う列に入れます。
        </li>
        <li>
          {chained
            ? '同じ段階で、列を使いたい段の、学習に使う列を選ぶ問い (「予測の時点で分かっている列はどれですか」など) で、列を選んでください。'
            : '同じ段階で、学習に使う列を選ぶ問い (「予測の時点で分かっている列はどれですか」など) で、列を選んでください。'}
        </li>
        <li>{STAGE_NAMES.data}の段階で、データセットを書き出し直してください。</li>
        <li>{STAGE_NAMES.model}の段階で、モデルの定義をデータセットに合わせ直してください。</li>
        <li>
          {chained
            ? `${STAGE_NAMES.train}の段階で、列を使いたい段を学習し直してください。`
            : `${STAGE_NAMES.train}の段階で、学習し直してください。`}
        </li>
        <li>新しい推論パッケージで、推論し直してください。</li>
      </ol>
    </details>
  )
  return (
    <div
      role="note"
      aria-label={part === 'unused' ? '推論に使わなかった列の補足' : '推論に渡したデータの注意'}
      className="flex flex-col gap-1"
    >
      {ahead && (
        <Card tone="accent" landmark={false}>
          <p className="text-sm">
            {everyStep(columns, horizon)
              ? `各行の予測は、その行の時点の 1 期先から ${horizon} 期先までの値です。`
              : `各行の予測は、その行の時点から ${laterText(horizon, freq)}の値です。`}
            {timed &&
              (everyStep(columns, horizon)
                ? 'いちばん先の時点は target_time の列にあります。'
                : '何の時点の予測かは target_time の列にあります。')}
          </p>
        </Card>
      )}
      {copies.length > 0 && (
        // その行の値での予測と読み違えるので, 注意の枠で理由と直し方を書く
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">
            {/* 残した行は表で最初の行とは限らない (先に空の行を除くモデルなど) ので,「上にある行」と書く */}
            {copies
              .map(
                ({ part: name, rows }) =>
                  `${name ? `${name}で` : ''}重複とみなした ${rows.toLocaleString()} 行`,
              )
              .join('と、')}
            {'には、その行の予測ではなく、重複する行のうち表で上にある行の予測が入っています。'}
            過去の値を学習のときと同じ行から作れるように、推論でも重複を除くからです。行ごとに別の予測が要るときは、
            {STAGE_NAMES.data}の段階で重複を除く手順を見直して、学習し直してください。
          </p>
        </Card>
      )}
      {results.length > 0 && (
        // 予測を使ったと読み違えると結果を誤って信じるので, 注意の枠で直し方を書く
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">
            {`ファイルにある ${results.join('、')} は前の推論の結果の列なので、推論には使っていません。`}
            予測ではなく、ファイルの元の列の値で推論しました。前の段の予測を使いたいときは、段をつないで推論してください。
          </p>
        </Card>
      )}
      {others.length > 0 && (
        // モデルが使わない列は結果に関わらないので, 目立たない文で出す. 何も間違えていない
        // ことと, 使いたいときにどの段階で何をするかを閉じた欄に書く (学習に使う列が欠けると
        // ML-Inference がエラーで止めるので, 結果が出ていればモデルが使う列はそろっている)
        <div className="flex flex-col gap-0.5 text-sm text-ink-2">
          {part === 'unused' ? (
            // 結論の下では, 閉じた補足の欄にして結論を読む邪魔をしない
            <details data-unused>
              <summary className="cursor-pointer">
                補足: 推論に使わなかった列 (結果には影響しません)
              </summary>
              <div className="mt-1 flex flex-col gap-0.5">
                {unusedText}
                {steps}
              </div>
            </details>
          ) : (
            unusedText
          )}
          {part !== 'unused' && steps}
        </div>
      )}
    </div>
  )
}
