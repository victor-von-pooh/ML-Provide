import type { Answers, ExperimentRow, StageProgress } from '../api/types'
import { STAGE_NAMES, type StageKey } from './stage'

/** 学習の後に使う値を書く, 問題の設定の問いの題 (ML-Quest の問いと同じ文) */
const USES_QUESTION = '学習の後に使う値は何ですか'

/** 推論パッケージができるしくみの文. 学習した言語モデルの分は, 使う値を書かなくてもできる */
function madeByTraining({ uses, writes }: Pick<Answers, 'uses' | 'writes'>): string {
  const value = '「学習の後に使う値」'
  const model = '新しい文を渡して書かせる言語モデル'
  const each = !writes ? value : uses ? `${value}と、${model}` : model
  return `推論パッケージは、学習のコードが、学習の終わりに${each}ごとに作る。`
}

/** 式で組み立てた課題で, 推論パッケージが無いときの理由と, 次にすること */
export interface ComposedStep {
  text: string
  /** 学習のコードが推論パッケージを作れなかった値と理由 (最も新しい実験の分) */
  reasons: { name: string; reason: string }[]
  /** 登録する, 学習か問題の設定の段階へ移る, この段階ではすることが無い (null) */
  action: 'register' | Extract<StageKey, 'train' | 'problem'> | null
}

/**
 * 式で組み立てた課題の, 推論パッケージが無い理由と次にすることを決める
 *
 * この課題の推論パッケージは学習のコードが作り, 画面からは作れない. 同じ「無い」でも, 値を書いて
 * いないか, 書き出したコードが古いか, まだ学習していないかで, することが違う
 *
 * @param answers - 学習の後に使う値を書いたか, 言語モデルに文を書かせる問題か, 学習のコードが
 *   推論パッケージを作るか, 済んだ学習
 * @param rows - その問題の実験の, 推論パッケージの行 (新しい順)
 * @param progress - その問題の推論の段階の進み (読めなければ undefined)
 * @returns 理由の文と, 次にすること
 */
export function composedStep(
  answers: Pick<Answers, 'uses' | 'writes' | 'makes' | 'runs'>,
  rows: ExperimentRow[],
  progress: StageProgress | undefined,
): ComposedStep {
  if (rows.some((row) => row.path !== null)) {
    const next =
      answers.writes && !answers.uses
        ? '新しい文を渡して続きを書かせられる'
        : '新しいデータから値を求められる'
    return {
      text: `学習が作った推論パッケージがある。登録すると、${next}。`,
      reasons: [],
      action: 'register',
    }
  }
  const madeBy = madeByTraining(answers)
  if (!answers.uses && !answers.writes) {
    return {
      text: `${madeBy}この課題には、その値をまだ書いていない。問題の設定の「${USES_QUESTION}」に、新しいデータから求めたい値の名前と式を書く。書いた後は、学習のプロジェクトを書き出し直してから学習する。`,
      reasons: [],
      action: 'problem',
    }
  }
  // 値を書いても推論の段階で計算できない課題は, 理由をサーバーの文で出す
  if (progress?.state === 'skip') {
    return { text: progress.summary, reasons: [], action: null }
  }
  const newest = rows[0]
  const latest = rows.filter(
    (row) => row.experiment === newest?.experiment && row.project === newest?.project,
  )
  const reasons = latest.flatMap((row) =>
    row.reason ? [{ name: row.value ?? row.problem, reason: row.reason }] : [],
  )
  if (reasons.length > 0) {
    return {
      text: '学習は終わったが、次の推論パッケージを作れなかった。理由に合わせて問題の設定を直し、学習のプロジェクトを書き出し直してから、もう一度学習する。',
      reasons,
      action: 'problem',
    }
  }
  if (!answers.makes) {
    return {
      text: `${madeBy}そのための学習のコードがまだ無いので、問題の設定の段階で学習のプロジェクトを書き出してから学習する。前に書き出していれば、書き出し直す。`,
      reasons: [],
      action: 'problem',
    }
  }
  // 学習のコードは今のままでよいが, 問題の設定が仕上がっていない
  if (progress?.state === 'blocked' && progress.back === 'problem') {
    return { text: progress.summary, reasons: [], action: 'problem' }
  }
  // 学習し直すだけでは, 作らない設定のままのことがある
  if (answers.writes && answers.runs.some((run) => run.finished)) {
    return {
      text: `${madeBy}済んだ学習には、推論パッケージが無い。作らない前のコードで学習したか、学習の設定の language.inference が false になっている。設定を確かめてから、もう一度学習する。`,
      reasons: [],
      action: 'train',
    }
  }
  return {
    text: `${madeBy}学習の結果に推論パッケージがまだ無いので、先に${STAGE_NAMES.train}の段階で学習する。`,
    reasons: [],
    action: 'train',
  }
}
