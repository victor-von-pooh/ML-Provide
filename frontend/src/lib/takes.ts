import type { Description, FormulaTake } from '../api/types'

/** 学習で見た範囲の端を, 読みやすい桁にする (ML-Inference の結論の文と同じ) */
function numberText(value: number): string {
  return Math.abs(value) < 1000
    ? String(Number(value.toPrecision(3)))
    : Math.round(value).toLocaleString()
}

/** 1 件が数いくつかを, 「8 個の複素数」「2 × 3 個の数」「1 つの数」の形にする */
function sizeText(take: FormulaTake): string {
  const kind = take.complex ? '複素数' : '数'
  return take.shape.every((size) => size === 1)
    ? `1 つの${kind}`
    : `${take.shape.join(' × ')} 個の${kind}`
}

/** 途中の値に, 測ったデータを配列か表で渡す式の値 (ほかの推論パッケージは空) */
export function takenValues(description: Description): FormulaTake[] {
  const takes = description.formula?.takes ?? []
  return takes.filter((take): take is FormulaTake => !('kind' in take))
}

/**
 * 種類の名前と番号の, 渡し方. どれかの名前が数と読めると, 表に書いた数が名前か番号かを見分けられ
 * ないので, 表には名前だけを書く (ML-Inference と同じ)
 */
function kindsText(kinds: string[]): string {
  const last = kinds.length - 1
  const numbers = `その順の番号 ${last > 0 ? `0〜${last}` : '0'}`
  const names = `${columnsText(kinds)} のどれかの名前`
  const numeric = kinds.some((kind) => Number.isFinite(Number(kind)))
  return numeric ? `${names}。配列では、${numbers}` : `${names}か、${numbers}`
}

/**
 * 1 件の中身と, 学習で見た範囲. 1 件が 1 つの数なら値, ほかは 1 件の大きさの範囲. 種類を渡す値は,
 * 番号の範囲だけではどれが何か分からないので, 種類の名前を番号の順に言う
 */
export function takeText(take: FormulaTake): string {
  if (take.kinds) return kindsText(take.kinds)
  const single = take.shape.every((size) => size === 1)
  const [low, high] = single ? [take.low, take.high] : [take.size_low, take.size_high]
  // 配列の形の大きさと読み違えないように, 何の大きさかも言う
  const seen = !single ? '大きさ (RMS)' : take.complex ? '値の絶対値' : '値'
  return `1 件が ${sizeText(take)}、学習で見た${seen} ${numberText(low)}〜${numberText(high)}`
}

/**
 * ファイルの欄の題. 渡す値が 2 つ以上なら名前の要る .npz だけを, 列が多すぎて表で渡せなければ
 * 配列のファイルだけを言う
 */
export function takesLabel(takes: FormulaTake[], byTable: boolean): string {
  const files = takes.length === 1 ? '.npy か .npz' : '.npz'
  return `測ったデータ (配列のファイル ${files}${byTable ? '、または 1 行に 1 件を書いた表' : ''})`
}

/** ファイルの欄の説明. 渡す値の中身と学習で見た範囲, 配列の形, 飛ばす件と範囲の外の件の扱い */
export function takesHint(takes: FormulaTake[]): string {
  const given = takes.map((take) => `${take.name} (${takeText(take)})`).join('、')
  const shape = (take: FormulaTake) => `(件数, ${take.shape.join(', ')})`
  const shapes =
    takes.length === 1
      ? `形を ${shape(takes[0]!)} にする`
      : `${takes.map((take) => `${take.name} を ${shape(take)}`).join('、')} の形にし、この名前で 1 つの .npz に入れる`
  // 種類の名前を書ける値があるときだけ, 学習に無い名前の扱いも言う
  const skipped = takes.some((take) => take.kinds)
    ? '空か数でない値のある件と、学習に無い種類の件は'
    : '空か数でない値のある件は'
  return `渡すのは ${given}。配列は先頭の軸に件を並べ、${shapes}。${skipped}、理由を付けて飛ばす。学習で見た範囲の外の件は、計算して結論で伝える。`
}

/** 列の名前の並び. 名前は番号の順なので, 多いときは間を省く */
export function columnsText(columns: string[]): string {
  const shown = columns.length > 16 ? [...columns.slice(0, 4), '…', ...columns.slice(-1)] : columns
  return shown.join('、')
}

/** 配列のファイルか (列の名前を持たないので, 使う列を選ばない) */
export function isArrayFile(source: string): boolean {
  return /\.np[yz]$/i.test(source.trim())
}

/**
 * 書いた列の名前を, 並びにする. 表計算の見出しを貼っても読めるように, 改行かタブがあればそこで,
 * 無ければカンマで分ける (名前の中のカンマを分けないため)
 */
export function writtenColumns(text: string): string[] {
  const mark = /[\n\t]/.test(text) ? /[\n\t]/ : ','
  return text
    .split(mark)
    .map((column) => column.trim())
    .filter(Boolean)
}

/** 書いた列の数が 1 件の数と違うときの文 (合っているか, 書いていなければ null) */
export function columnsProblem(take: FormulaTake, text: string): string | null {
  const written = writtenColumns(text)
  if (written.length === 0 || written.length === take.columns.length) return null
  return `${take.name} の列は ${take.columns.length} 列。今は ${written.length} 列なので、数を合わせる。`
}

/** 名前ごとに使う列の設定. 書いた名前が無ければ undefined (決まった名前の列を使う) */
export function takeOptions(
  takes: FormulaTake[],
  chosen: Record<string, string>,
): { takes: Record<string, string[]> } | undefined {
  const written = takes
    .map((take): [string, string[]] => [take.name, writtenColumns(chosen[take.name] ?? '')])
    .filter(([, columns]) => columns.length > 0)
  return written.length > 0 ? { takes: Object.fromEntries(written) } : undefined
}
