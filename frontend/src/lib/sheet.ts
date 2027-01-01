import type { Result } from '../api/types'
import type { PremiseTile } from './conclusion'
import type { LicenseView } from './ready'

/** 1 枚に書き出す中身 */
export interface SheetInput {
  /** 題 (つないだ問題の名前. 無ければ推論パッケージの名前) */
  name: string
  /** 題の下に出す, 何のための結論かを示す 1 行 (sheetAim の文. 無ければ null) */
  aim?: string | null
  /** 結果を作った日時 (無ければ空) */
  createdAt: string
  /** 判定のラベルの文 (例「この結果: 良い」). 無ければ null */
  verdictLabel: string | null
  /** 判定が赤か (結果の判定か学習の評価が赤. 真なら結論の文を書かない) */
  red: boolean
  /** 学習の評価の判定の見出しと文 (赤のときに根拠へ添える). 無ければ空 */
  trainingLines: string[]
  /** 結論の 1 文 */
  sentence: string | null
  /** 結論の補足 */
  note: string | null
  /** 前提を変えて試した結論か */
  tried: boolean
  /** 根拠の箇条 */
  reasons: string[]
  /** 根拠の箇条の上に添える文 (前提を変えて試している間の, どの前提の数かの断り). 無ければ null */
  reasonsNote?: string | null
  /** 問題の値の前提 */
  premise: PremiseTile[]
  /** 試した前提 (試していなければ null) */
  triedPremise: PremiseTile[] | null
  /** 学習済みの重みのライセンス (重みごとの文とクレジット). 無ければ空 */
  licenses?: LicenseView[]
}

/** HTML に入れる文字を逃がす */
export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

/** 課題の種類 (`issue.kind`) が build と learn のときに, `issue.pain` の前に付ける見出し */
const AIM_LABELS: Record<string, string> = { build: '作りたいもの', learn: '知りたいこと' }

/**
 * シートの題の下に出す, 何のための結論かを示す 1 行を作る
 *
 * @param info - 推論したときにつないだ問題 (つないでいなければ null か無い)
 * @returns 作る課題なら作りたいもの, 知る課題なら知りたいこと, 他は決めること (答えが無ければ null)
 */
export function sheetAim(info: Result['problem_info']): string | null {
  const label = AIM_LABELS[info?.kind ?? '']
  if (label) return info?.pain ? `${label}: ${info.pain}` : null
  return info?.what ? `決めること: ${info.what}` : null
}

const STYLE = `
body{margin:0;background:#fff;color:#1f2328;font:15px/1.7 system-ui,"Hiragino Sans","Noto Sans JP",sans-serif}
main{max-width:720px;margin:0 auto;padding:32px 24px}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:15px;margin:24px 0 8px}
.meta{color:#59636e;font-size:13px;margin:0 0 16px}
.label{display:inline-block;border:1px solid #d0d7de;border-radius:999px;padding:1px 12px;font-size:13px;font-weight:600}
.label.red{background:#ffebe9;color:#a40e26;border-color:#ff8182}
.label,.label.red{-webkit-print-color-adjust:exact;print-color-adjust:exact}
tr,section{break-inside:avoid}
.conclusion{font-size:28px;line-height:1.4;font-weight:700;margin:12px 0 4px}
.note{color:#59636e;margin:0}
.tried{color:#7d4e00;font-weight:600;margin:4px 0 0}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #d0d7de;padding:6px 8px;text-align:left}
td.num{text-align:right;font-variant-numeric:tabular-nums}
button{margin-top:24px;padding:6px 16px;border:1px solid #d0d7de;border-radius:8px;background:#f6f8fa;font:inherit;cursor:pointer}
@media print{button{display:none}main{padding:0}}
`

/** 前提の表 (試していれば問題の値と試した値の 2 列) */
function premiseTable(input: SheetInput): string {
  if (input.premise.length === 0) return ''
  const tried = input.triedPremise
  const head = tried
    ? '<tr><th>項目</th><th>問題の値</th><th>試した値</th></tr>'
    : '<tr><th>項目</th><th>値</th></tr>'
  const rows = input.premise
    .map((tile) => {
      const other = tried?.find((item) => item.key === tile.key)
      const cells = tried
        ? `<td class="num">${escapeHtml(tile.value)}</td><td class="num">${escapeHtml(other?.value ?? tile.value)}</td>`
        : `<td class="num">${escapeHtml(tile.value)}</td>`
      return `<tr><th scope="row">${escapeHtml(tile.label)}</th>${cells}</tr>`
    })
    .join('')
  return `<section aria-label="前提"><h2>前提</h2><table>${head}${rows}</table></section>`
}

/** 学習済みの重みのライセンスの区域 (重みごとに分類の 1 文と, 理由, 手順, クレジット) */
function licenseSection(input: SheetInput): string {
  const views = input.licenses ?? []
  if (views.length === 0) return ''
  const items = views
    .map(
      (view) =>
        `<li>${escapeHtml(view.title)}${view.lines
          .map((line) => `<br><span class="note">${escapeHtml(line)}</span>`)
          .join('')}</li>`,
    )
    .join('')
  return `<section aria-label="重みのライセンス"><h2>重みのライセンス</h2><ul>${items}</ul></section>`
}

/**
 * 結論, 根拠, 前提を 1 枚に並べた印刷用の HTML を作る
 *
 * 判定が赤のときは結論の文を書かず, 赤のラベルと根拠だけを書く (渡した先で, 結論の文だけが
 * 読まれて当てにされないようにするため)
 *
 * @param input - 書き出す中身
 * @returns HTML の全体
 */
export function buildSheet(input: SheetInput): string {
  const label = input.verdictLabel
    ? `<p><span class="label${input.red ? ' red' : ''}" data-verdict>${escapeHtml(input.verdictLabel)}</span></p>`
    : ''
  const conclusion = input.red
    ? '<p class="note">この結果は当てにならないため、結論の文は書かない。</p>'
    : input.sentence
      ? `<p class="conclusion" data-conclusion>${escapeHtml(input.sentence)}</p>${
          input.note ? `<p class="note">${escapeHtml(input.note)}</p>` : ''
        }${input.tried ? '<p class="tried">前提を変えて試した結論。試しただけで、問題の設定はまだ変えていない。</p>' : ''}`
      : ''
  const reasons = [...input.trainingLines, ...input.reasons]
  const reasonList =
    reasons.length > 0
      ? `<section aria-label="根拠"><h2>根拠</h2>${
          input.reasonsNote ? `<p class="tried">${escapeHtml(input.reasonsNote)}</p>` : ''
        }<ul>${reasons.map((point) => `<li>${escapeHtml(point)}</li>`).join('')}</ul></section>`
      : ''
  const meta = [input.createdAt].filter(Boolean).join(' ')
  const aim = input.aim ? `<p>${escapeHtml(input.aim)}</p>` : ''
  return `<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(input.name)}の結論</title>
<style>${STYLE}</style>
</head>
<body>
<main>
<h1>${escapeHtml(input.name)}</h1>
<p class="meta">${escapeHtml(meta)}</p>
${aim}
${label}
<section aria-label="結論">${conclusion}</section>
${reasonList}
${premiseTable(input)}
${licenseSection(input)}
<button type="button" onclick="window.print()">印刷する</button>
</main>
</body>
</html>
`
}

/**
 * 1 枚の HTML を新しいタブで開く
 *
 * ポップアップをブラウザーに阻止されたら開けない. 開けたタブからは元の画面を触れないよう
 * opener を外す. HTML の URL は, 開いた画面を閉じるまで残す (タブを再読み込みしても読めるように)
 *
 * @param html - 書き出した HTML
 * @returns 開けたか
 */
export function openSheet(html: string): boolean {
  const url = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }))
  // noopener を付けると成功しても null が返り, 阻止を見分けられない
  const opened = window.open(url, '_blank')
  if (!opened) {
    URL.revokeObjectURL(url)
    return false
  }
  opened.opener = null
  window.addEventListener('pagehide', () => URL.revokeObjectURL(url), { once: true })
  return true
}
