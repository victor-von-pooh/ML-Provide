import { createContext, useContext } from 'react'

import { sliceParam } from '../components/array-view-utils'
import { errorText, fetchApi } from '../components/common-utils'
import type { Names } from '../lib/labels'

import type {
  AppInfo,
  Answers,
  ArrayChoices,
  ArtifactPreview,
  AskedFile,
  AskedText,
  AutoRegister,
  Bundle,
  BundleCreateBody,
  Chain,
  ChainDetail,
  FileReading,
  ChainSummary,
  Comparison,
  DatasetDescription,
  Decision,
  ExperimentList,
  Judgment,
  FinderInfo,
  GraphPictures,
  InputPicture,
  InputSound,
  FinderKind,
  FinderResult,
  Listing,
  OrderRows,
  PlaceVerdict,
  PicturesTold,
  Policy,
  PolicyAct,
  PolicyExperimentRow,
  PolicyResult,
  PolicyResultRows,
  PriceRows,
  PointSide,
  ProblemState,
  ProjectProblem,
  Remeasure,
  Representatives,
  Result,
  ResultArrays,
  ResultPoints,
  ReviewQueue,
  ReviewRecord,
  RowReason,
  Rows,
  Rules,
  ShapeOptions,
  ShapeTold,
  Side,
  SideBySide,
  SideBySideData,
  SideChoice,
  StageProgress,
  TestSplit,
  TreatedRows,
  TrialResult,
  Writing,
} from './types'

/** API がエラーを返したときの例外 */
export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/** エラーの応答から画面の文を作る (本文が JSON でなければ状態の番号と文) */
async function readError(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => undefined)
  return errorText(response.status, response.statusText, body)
}

/** JSON の API を呼ぶ */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchApi(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    throw new ApiError(response.status, await readError(response))
  }
  // 中身の無い応答 (消した場合の 204) は undefined
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** 文のファイルを返す API を呼ぶ */
async function requestText(path: string): Promise<string> {
  const response = await fetchApi(path)
  if (!response.ok) throw new ApiError(response.status, await readError(response))
  return response.text()
}

/** 全ての画像をまとめた zip と, 見出しに書いた枚数を受け取る */
async function requestPictures(path: string): Promise<{ file: Blob; told: PicturesTold }> {
  const response = await fetchApi(path)
  if (!response.ok) throw new ApiError(response.status, await readError(response))
  const told = JSON.parse(response.headers.get('X-Pictures') ?? 'null') as PicturesTold
  return { file: await response.blob(), told }
}

/** ML-Studio で選んだ問題の識別子の検索の文 (選んでいなければ空) */
const projectQuery = (project: string | null): string =>
  project ? `?project=${encodeURIComponent(project)}` : ''

const json = (method: string, body: unknown): RequestInit => ({
  method,
  body: JSON.stringify(body),
})

/**
 * API の頭 (単独では `/api`, ML-Studio に載せたときは `/api/infer`) の下に送る呼び出しの関数のまとまりを作る
 *
 * @param base - API の頭 (末尾の `/` は無し)
 * @param problemBase - 問題の設定の段階の API の頭 (ML-Studio に載せたときだけ. 例 `/api/problem`)
 */
export function createApi(base: string, problemBase?: string) {
  return {
    info: () => request<AppInfo>(`${base}/info`),
    /** 画面に出す名前の表 (タスク, 指標, データの種類) */
    names: () => request<Names>(`${base}/names`),
    browse: (path: string) => request<Listing>(`${base}/browse?path=${encodeURIComponent(path)}`),
    // Finder のダイアログを使えるか (macOS で, 手元の画面から開いたときだけ使える)
    finder: () => request<FinderInfo>(`${base}/finder`),
    // Finder のダイアログを開く (選ぶか閉じるまで返らない)
    chooseInFinder: (kind: FinderKind) =>
      request<FinderResult>(`${base}/finder`, json('POST', { kind })),
    // 開いている Finder のダイアログを閉じる (待っている chooseInFinder は null を返す)
    stopFinder: () => request<{ stopped: boolean }>(`${base}/finder`, { method: 'DELETE' }),
    bundles: () => request<Bundle[]>(`${base}/bundles`),
    bundle: (id: string) => request<Bundle>(`${base}/bundles/${id}`),
    /** 推論パッケージを場所で登録する (problem は ML-Studio で選んだ問題の識別子. 渡せば登録と同時につなぐ) */
    registerBundle: (path: string, name?: string, problem?: string) =>
      request<Bundle>(`${base}/bundles`, json('POST', { path, name, problem })),
    createBundle: (body: BundleCreateBody) =>
      request<Bundle>(`${base}/bundles/create`, json('POST', body)),
    /** ML-Studio で選んだ問題を, 学習の結果から作る推論パッケージにつなげるか */
    projectProblem: (project: string) =>
      request<ProjectProblem>(`${base}/project-problem${projectQuery(project)}`),
    /** 選んだ問題に推論パッケージが無ければ, 学習した最も新しい実験の推論パッケージを登録する */
    autoRegister: (project: string) =>
      request<AutoRegister>(
        `${base}/problems/${encodeURIComponent(project)}/bundle`,
        json('POST', {}),
      ),
    /** ML-Studio で選んだ問題の推論の段階の進み */
    progress: (project: string) =>
      request<StageProgress>(`${base}/progress?problem=${encodeURIComponent(project)}`),
    /** 求めた値が答えの問題の, 実験の答えの表 (他の問題は solved が false) */
    answers: (project: string) =>
      request<Answers>(`${base}/answers?problem=${encodeURIComponent(project)}`),
    answerDownloadUrl: (problem: string, experiment: string, modified: string, table: string) =>
      `${base}/answers/download?${new URLSearchParams({ problem, experiment, modified, table })}`,
    /** 実験の一覧 (project は ML-Studio で選んだ問題の識別子. 渡せばそのプロジェクトの実験だけ) */
    experiments: (project: string | null = null) =>
      request<ExperimentList>(`${base}/experiments${projectQuery(project)}`),
    policyExperiments: (project: string | null = null) =>
      request<ExperimentList<PolicyExperimentRow>>(
        `${base}/experiments/policies${projectQuery(project)}`,
      ),
    /** 選んだ場所 (推論パッケージか, 実験か重み) の元の実験の判定 */
    placeVerdict: (path: string) =>
      request<PlaceVerdict>(`${base}/experiments/verdict?path=${encodeURIComponent(path)}`),
    describeDataset: (path: string) =>
      request<DatasetDescription>(`${base}/datasets/describe?path=${encodeURIComponent(path)}`),
    addSamples: () => request<Bundle[]>(`${base}/samples`, json('POST', {})),
    restoreUncertainty: (id: string) =>
      request<Bundle>(`${base}/bundles/${id}/restore-uncertainty`, json('POST', {})),
    deleteBundle: (id: string) => request<void>(`${base}/bundles/${id}`, { method: 'DELETE' }),
    /** つないだ問題の設定 (project は ML-Studio で選んだ問題の識別子. 推論パッケージの上に候補が無い場合の候補) */
    bundleProblem: (id: string, project: string | null = null) =>
      request<ProblemState>(`${base}/bundles/${id}/problem${projectQuery(project)}`),
    linkProblem: (id: string, path: string | null, project: string | null = null) =>
      request<ProblemState>(
        `${base}/bundles/${id}/problem${projectQuery(project)}`,
        json('PUT', { path }),
      ),
    /** 保存場所にある段に分けた問題の一覧 */
    chains: () => request<ChainSummary[]>(`${base}/chains`),
    /** 段に分けた問題の段のつなぎと, 段ごとの推論パッケージの候補 */
    chain: (problem: string) => request<Chain>(`${base}/chains/${encodeURIComponent(problem)}`),
    /** 段ごとに選んだ推論パッケージで, 1 段目から順に推論する */
    predictChain: (
      problem: string,
      body: { bundles: Record<string, string>; source: string; options?: ShapeOptions },
    ) =>
      request<Result>(`${base}/chains/${encodeURIComponent(problem)}/predict`, json('POST', body)),
    /** 推論するファイルを段ごとの読み方 (と重ねる読み方) で読めるかと, 読み方の案 */
    chainReading: (
      problem: string,
      body: { bundles: Record<string, string>; source: string; options?: ShapeOptions },
    ) =>
      request<FileReading>(
        `${base}/chains/${encodeURIComponent(problem)}/reading`,
        json('POST', body),
      ),
    /** 推論するファイルを推論パッケージ 1 つの読み方 (と重ねる読み方) で読めるかと, 読み方の案 */
    bundleReading: (id: string, body: { source: string; options?: ShapeOptions }) =>
      request<FileReading>(`${base}/bundles/${encodeURIComponent(id)}/reading`, json('POST', body)),
    /** 推論するデータの中で, 入力と正解に選べる数値の配列 */
    arrays: (id: string, body: { source: string; options?: ShapeOptions }) =>
      request<ArrayChoices>(`${base}/bundles/${encodeURIComponent(id)}/arrays`, json('POST', body)),
    /** 段をつないだ結果の最終の答えと途中の段の表 */
    resultChain: (id: string) => request<ChainDetail>(`${base}/results/${id}/chain`),
    /** 実験から登録した推論パッケージの, 元のデータセットのテスト用の分割 */
    testSplit: (id: string) => request<TestSplit>(`${base}/bundles/${id}/test-split`),
    /** 言語モデルに渡すファイルの, 文として読む列, 件数, 先頭の文 */
    asked: (id: string, body: { source: string; column?: string }) =>
      request<AskedFile>(`${base}/bundles/${encodeURIComponent(id)}/asked`, json('POST', body)),
    /** 言語モデルに, ファイルの全ての件を裏で書かせている処理の進み (無ければ null) */
    writing: (id: string) =>
      request<Writing | null>(`${base}/bundles/${encodeURIComponent(id)}/writing`),
    startWriting: (id: string, body: { source: string; options?: { text_column: string } }) =>
      request<Writing>(`${base}/bundles/${encodeURIComponent(id)}/writing`, json('POST', body)),
    /** 書いている 1 件が終わったら止める (書いた分は結果に残る) */
    stopWriting: (id: string) =>
      request<Writing | null>(
        `${base}/bundles/${encodeURIComponent(id)}/writing/stop`,
        json('POST', {}),
      ),
    /** 終わった通知を画面から消す (結果は消さない) */
    closeWriting: (id: string) =>
      request<void>(`${base}/bundles/${encodeURIComponent(id)}/writing`, { method: 'DELETE' }),
    predict: (
      id: string,
      body: {
        source?: string
        /** 言語モデルに渡すファイルの, 先頭だけに書かせる件の数 */
        first?: number
        /** 元のデータセットの分割の名前 (場所はサーバが推論パッケージの実験から見つけ直す) */
        split?: string
        texts?: AskedText[]
        /** 雑音だけの推論パッケージの件数と種 */
        count?: number
        seed?: number
        rules?: Rules
        forecast?: boolean
        /**
         * 画面で決めた読み方 (学習のときの読み方に重ねる. 省くと学習のときの読み方のまま).
         * points は座標から値を求める推論パッケージの, 座標ごとに使う列
         */
        options?: ShapeOptions & {
          points?: Record<string, string[]>
          takes?: Record<string, string[]>
        }
        /** 効果の推論パッケージは効果の上位から配る判断, 値段のパッケージは値段の判断, 需要のパッケージは発注の判断 */
        decision?:
          | Decision
          | Record<string, never>
          | { type: 'treat'; budget: number }
          | { type: 'price'; candidates: number[]; max_change: number }
          | { type: 'order'; shortage_cost: number; holding_cost: number; max_order: number }
        /** ランキングの推論パッケージのユーザー (書いた値), 件数, 前に反応した品物の表と正解の反応の表 */
        users?: string[]
        k?: number
        seen?: string
        truth?: string
      },
    ) => request<Result>(`${base}/bundles/${id}/predict`, json('POST', body)),
    results: (bundle?: string) =>
      request<Result[]>(`${base}/results${bundle ? `?bundle=${encodeURIComponent(bundle)}` : ''}`),
    result: (id: string) => request<Result>(`${base}/results/${id}`),
    compare: (ids: string[]) =>
      request<Comparison>(`${base}/results/compare?ids=${ids.map(encodeURIComponent).join(',')}`),
    rows: (
      id: string,
      params: {
        offset: number
        limit: number
        status?: string
        decision?: string
        group?: number
        /** 群の中心から遠い行 (true) か遠くない行 (false) に絞る */
        far?: boolean
        row?: number
        /** 結論が選んだ行 (true) か, 選ばなかった行 (false) に絞る */
        action?: boolean
        /** 並べ替える列 (action を渡せば, 既定は結論の判断に使った値) */
        sort?: string
        descending?: boolean
        /** 何歩分かの操作の結果で, 1 歩ずつの操作の列も受け取る */
        steps?: boolean
      },
    ) => {
      const search = new URLSearchParams()
      for (const [key, value] of Object.entries(params)) {
        if (value !== undefined && value !== '') search.set(key, String(value))
      }
      return request<Rows>(`${base}/results/${id}/rows?${search.toString()}`)
    },
    representatives: (id: string, count: number) =>
      request<Representatives>(`${base}/results/${id}/representatives?count=${count}`),
    treated: (id: string, offset: number, limit: number) =>
      request<TreatedRows>(`${base}/results/${id}/treated?offset=${offset}&limit=${limit}`),
    prices: (id: string, offset: number, limit: number) =>
      request<PriceRows>(`${base}/results/${id}/prices?offset=${offset}&limit=${limit}`),
    orders: (id: string, offset: number, limit: number) =>
      request<OrderRows>(`${base}/results/${id}/orders?offset=${offset}&limit=${limit}`),
    queue: (id: string) => request<ReviewQueue>(`${base}/results/${id}/queue`),
    reviews: (id: string) => request<{ records: ReviewRecord[] }>(`${base}/results/${id}/reviews`),
    addReview: (id: string, row: string | number, judgment: Judgment, reviewer: string) =>
      request<ReviewRecord>(
        `${base}/results/${id}/reviews`,
        json('POST', { row, judgment, reviewer }),
      ),
    conclude: (id: string, rules: Rules) =>
      request<Result>(`${base}/results/${id}/conclude`, json('POST', { rules })),
    setTitle: (id: string, title: string) =>
      request<{ id: string; title: string | null }>(
        `${base}/results/${id}/title`,
        json('PUT', { title }),
      ),
    decide: (id: string, decision: Decision | null) =>
      request<Result>(`${base}/results/${id}/decide`, json('POST', { decision })),
    problemDecision: (id: string) =>
      request<{ questions: { id: string; value: unknown }[] }>(
        `${problemBase}/problems/${encodeURIComponent(id)}`,
      ),
    answerProblemDecision: (id: string, value: Decision) =>
      request<unknown>(
        `${problemBase}/problems/${encodeURIComponent(id)}/answers`,
        json('PUT', { id: 'action.decision', value }),
      ),
    decideTrial: (id: string, decision: Decision) =>
      request<TrialResult>(`${base}/results/${id}/decide-trial`, json('POST', { decision })),
    backtest: (id: string) => request<Result>(`${base}/results/${id}/backtest`, json('POST', {})),
    remeasure: (id: string, write: boolean, horizon?: number, time?: string, groups?: string) =>
      request<Remeasure>(
        `${base}/results/${id}/remeasure`,
        json('POST', { write, horizon, time, groups }),
      ),
    explain: (id: string) => request<Result>(`${base}/results/${id}/explain`, json('POST', {})),
    rowReason: (id: string, row: number) =>
      request<RowReason>(`${base}/results/${id}/rows/${row}/reason`, json('POST', {})),
    downloadUrl: (id: string) => `${base}/results/${id}/download`,
    artifact: (id: string, row: number) =>
      request<ArtifactPreview>(`${base}/results/${id}/artifacts/${row}`),
    /** 行の出力のファイルの場所 (channel を渡すと, 音声のチャンネル 1 つだけ) */
    artifactUrl: (id: string, row: number, channel?: number) =>
      `${base}/results/${id}/artifacts/${row}/file${channel === undefined ? '' : `?channel=${channel}`}`,
    /**
     * 1 回の計算の予測を時刻の順に並べた .npy か, 1 本の録音の出力をつなげた .wav の場所 (index は
     * output_runs の位置. channel は, 録音の 1 つのチャンネルだけを聞くとき)
     */
    runUrl: (id: string, index: number, channel?: number) =>
      `${base}/results/${id}/runs/${index}/file${channel === undefined ? '' : `?channel=${channel}`}`,
    /** 区間に分けて推論した結果の, 渡した録音の場所 */
    runInputUrl: (id: string, index: number) => `${base}/results/${id}/runs/${index}/input`,
    /** 行の推論に使った元の画像と音声 */
    inputPictures: (id: string, row: number) =>
      request<{ row: number; pictures: InputPicture[]; sounds: InputSound[] }>(
        `${base}/results/${id}/inputs/${row}/pictures`,
      ),
    /** 行の推論に使った元の音声の 1 つの場所 (column は InputSound の値) */
    inputSoundUrl: (id: string, row: number, column: string | null) =>
      `${base}/results/${id}/inputs/${row}/sound${column === null ? '' : `?${new URLSearchParams({ column }).toString()}`}`,
    /** 始めの何枚かのグラフの図と, 求めた値 */
    resultGraphs: (id: string) => request<GraphPictures>(`${base}/results/${id}/graphs`),
    /** 行の画像の, 画面と同じ絵の .png の場所 */
    pictureUrl: (id: string, row: number) => `${base}/results/${id}/artifacts/${row}/picture`,
    /** 行の配列から取り出した立体か平面の形の, 大きさなどの文 */
    shape: (id: string, row: number) =>
      request<ShapeTold>(`${base}/results/${id}/artifacts/${row}/shape`),
    /** 行の配列から取り出した形の, .stl か .dxf の場所 */
    shapeUrl: (id: string, row: number) => `${base}/results/${id}/artifacts/${row}/shape/file`,
    /** 全ての件の画像の .png をまとめた zip */
    pictures: (id: string) => requestPictures(`${base}/results/${id}/pictures`),
    /** 数値の配列か音声の結果の, 行の入力か, 正解と予測と差 (チャンネルと切り口ごと) */
    resultArrays: (
      id: string,
      row: number,
      params: { side: 'input' | 'output'; channel: number; slice: number[] },
    ) => {
      const search = new URLSearchParams({ side: params.side, channel: String(params.channel) })
      const slice = sliceParam(params.slice)
      if (slice) search.set('slice', slice)
      return request<ResultArrays>(`${base}/results/${id}/arrays/${row}?${search.toString()}`)
    },
    /**
     * 点群の 1 点ずつの値の結果の, 1 件の点の位置と値 (part は 1 点の値の番号. null は大きさ. side は
     * 求めた値か, 正解か, 2 つの差)
     */
    resultPoints: (id: string, row: number, part: number | null, side: PointSide) => {
      const search = new URLSearchParams({ side })
      if (part !== null) search.set('part', String(part))
      return request<ResultPoints>(`${base}/results/${id}/points/${row}?${search.toString()}`)
    },
    /** 音声の出力の結果の, 行の入力の音声のファイルの場所 */
    inputUrl: (id: string, row: number) => `${base}/results/${id}/inputs/${row}/file`,
    /** 検索の結果の, 問いの写真 (query) か索引の写真 (item) の縮小画像の場所 */
    searchPhotoUrl: (id: string, side: 'query' | 'item', path: string) =>
      `${base}/results/${id}/search-photo?${new URLSearchParams({ side, path }).toString()}`,
    groupPhotoUrl: (id: string, path: string) =>
      `${base}/results/${id}/group-photo?${new URLSearchParams({ path }).toString()}`,
    deleteResult: (id: string) => request<void>(`${base}/results/${id}`, { method: 'DELETE' }),
    /**
     * 2 つの推論パッケージの見比べを始めるか, 前の続きを開く (出力は裏で作るので, すぐ返る).
     * 文を作るモデルでは, 2 つに渡す文のデータ (data) が要る
     */
    startSideBySide: (
      bundles: [string, string],
      data?: Pick<SideBySideData, 'source' | 'options'>,
    ) => request<SideBySide>(`${base}/side-by-side`, json('POST', { bundles, data })),
    /** 推論パッケージを見比べた記録 (新しい順) */
    sideBySides: (bundle: string) =>
      request<SideBySide[]>(`${base}/side-by-side?bundle=${encodeURIComponent(bundle)}`),
    sideBySide: (id: string) => request<SideBySide>(`${base}/side-by-side/${id}`),
    /** 組の左か右の出力か入力のファイルの場所 (始め直すと中身が変わるので, 始めた時刻を付ける) */
    sideUrl: (view: SideBySide, number: number, side: Side | 'input') =>
      `${base}/side-by-side/${view.id}/pairs/${number}/${side}?${new URLSearchParams({ at: view.created_at }).toString()}`,
    /** 見比べる文 (sideUrl の場所) を読む */
    sideText: (url: string) => requestText(url),
    answerSide: (id: string, number: number, choice: SideChoice) =>
      request<SideBySide>(`${base}/side-by-side/${id}/pairs/${number}`, json('PUT', { choice })),
    /** 全ての組に答えた見比べを数える */
    countSideBySide: (id: string) =>
      request<SideBySide>(`${base}/side-by-side/${id}/count`, json('POST', {})),
    /** 分からなかった見比べに, 1 度だけ組を足す */
    addSidePairs: (id: string) =>
      request<SideBySide>(`${base}/side-by-side/${id}/more`, json('POST', {})),
    deleteSideBySide: (id: string) =>
      request<void>(`${base}/side-by-side/${id}`, { method: 'DELETE' }),
    policies: () => request<Policy[]>(`${base}/policies`),
    policy: (id: string) => request<Policy>(`${base}/policies/${id}`),
    registerPolicy: (path: string, name?: string) =>
      request<Policy>(`${base}/policies`, json('POST', { path, name })),
    deletePolicy: (id: string) => request<void>(`${base}/policies/${id}`, { method: 'DELETE' }),
    act: (id: string, observation: unknown) =>
      request<PolicyAct>(`${base}/policies/${id}/act`, json('POST', { observation })),
    policyBatch: (id: string, source: string) =>
      request<PolicyResult>(`${base}/policies/${id}/batch`, json('POST', { source })),
    policyResults: (policy?: string) =>
      request<PolicyResult[]>(
        `${base}/policy-results${policy ? `?policy=${encodeURIComponent(policy)}` : ''}`,
      ),
    policyResult: (id: string) => request<PolicyResult>(`${base}/policy-results/${id}`),
    policyResultRows: (id: string, params: { offset: number; limit: number; status?: string }) => {
      const query = new URLSearchParams({
        offset: String(params.offset),
        limit: String(params.limit),
      })
      if (params.status) query.set('status', params.status)
      return request<PolicyResultRows>(`${base}/policy-results/${id}/rows?${query}`)
    },
    policyResultDownloadUrl: (id: string) => `${base}/policy-results/${id}/download`,
    deletePolicyResult: (id: string) =>
      request<void>(`${base}/policy-results/${id}`, { method: 'DELETE' }),
  }
}

/** 呼び出しの関数のまとまりの型 */
export type Api = ReturnType<typeof createApi>

/** 単独の頭 `/api` の関数のまとまり (ルートの部品の外の既定. 画面の部品は useApi を使う) */
export const api: Api = createApi('/api')

/** ルートの部品が決めた API の頭の呼び出しの関数のまとまり */
export const ApiContext = createContext<Api>(api)

/** ルートの部品が決めた API の頭の呼び出しの関数のまとまりを使う */
export function useApi(): Api {
  return useContext(ApiContext)
}
