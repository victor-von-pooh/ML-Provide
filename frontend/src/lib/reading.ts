import type { ChainReading, ShapeColumn, ShapeOptions } from '../api/types'

/** 画面で決める読み方 (行は上から何行目か. 1 から数える) */
export interface ReadingDraft {
  headerRow: string
  dataStart: string
  /** 列の位置ごとの, 使うかと推論で使う名前 */
  columns: Record<number, { use: boolean; name: string }>
}

/** 列の名前の行の文字列を比べる形にする (ML-EDA と同じく, 全角と半角の違いと前後の空白を除く) */
function sameText(text: string): string {
  return text.normalize('NFKC').trim()
}

/**
 * 初めの欄の値を作る. 学習のときの読み方で読めて, 表に整える設定の記録があれば, その設定にする.
 * それ以外 (と fromFile が真のとき) は, ファイルからの案にする. 案の列のうち, 列の名前の行の
 * 文字列が学習のときと同じ列に, 学習のときの名前を付ける (項目が足されて列がずれても, 同じ
 * 項目に同じ名前を付けるため. 位置では当てない. 空の文字列では当てず, 1 つの名前は 1 回だけ使う)
 */
export function initialDraft(reading: ChainReading, fromFile = false): ReadingDraft | null {
  const shape = reading.shape
  if (!shape) return null
  const recorded = reading.recorded
  const fromRecord = recorded.header_row != null || (recorded.columns?.length ?? 0) > 0
  if (fromRecord && !reading.error && !fromFile) return draftOf(recorded, shape.columns)
  const draft = draftOf(shape.options, shape.columns)
  const headers = recorded.headers ?? []
  const names = recorded.names ?? []
  const taken = new Set<number>()
  for (const column of shape.columns) {
    const value = draft.columns[column.position]
    const text = sameText(column.header)
    if (!value?.use || text === '') continue
    const index = headers.findIndex(
      (header, at) => !taken.has(at) && names[at] && sameText(header) === text,
    )
    if (index < 0) continue
    taken.add(index)
    value.name = names[index]!
  }
  return draft
}

/** 読み方の設定を欄の値にする (行の番号は 1 から, 名前の無い列はファイルの列の名前) */
export function draftOf(options: ShapeOptions, columns: ShapeColumn[]): ReadingDraft {
  const used = options.columns ?? columns.map((column) => column.position)
  const names = options.names ?? []
  const draft: ReadingDraft = {
    headerRow: options.header_row != null ? String(options.header_row + 1) : '',
    dataStart: options.data_start != null ? String(options.data_start + 1) : '',
    columns: {},
  }
  for (const column of columns) {
    const index = used.indexOf(column.position)
    draft.columns[column.position] = {
      use: index >= 0,
      name: (index >= 0 ? names[index] : undefined) ?? column.header,
    }
  }
  return draft
}

/** 欄の値を, 学習のときの読み方に重ねる設定にする */
export function optionsOf(draft: ReadingDraft): ShapeOptions {
  const positions = Object.keys(draft.columns)
    .map(Number)
    .filter((position) => draft.columns[position]?.use)
    .sort((a, b) => a - b)
  const row = (text: string) => {
    const value = Number.parseInt(text, 10)
    return Number.isFinite(value) && value >= 1 ? value - 1 : null
  }
  return {
    header_row: row(draft.headerRow),
    data_start: row(draft.dataStart),
    columns: positions,
    names: positions.map((position) => draft.columns[position]?.name.trim() || `列${position + 1}`),
    // 今のファイルを見て決め直したので, 学習のときの列の名前の行とは比べない
    headers: [],
    header: null,
  }
}
