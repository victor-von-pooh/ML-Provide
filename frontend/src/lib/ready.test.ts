import type { WeightLicense } from '../api/types'
import {
  classesText,
  commercialNote,
  licenseAlert,
  licenseView,
  preprocessText,
  sha256Problem,
  USER_BASIS_NOTE,
} from './ready'

describe('既製のモデルの推論パッケージの文', () => {
  it('種類の名前は多ければ先頭と残りの数にする', () => {
    expect(classesText(['cat', 'dog'])).toBe('cat、dog')
    const many = Array.from({ length: 1000 }, (_, i) => `c${i}`)
    expect(classesText(many)).toBe('c0、c1、c2、c3、c4、c5、c6、c7、c8、c9 ほか 990 種類')
  })

  it('前処理を大きさ、切り出し、正規化の文にする', () => {
    const text = preprocessText({
      resize: 256,
      crop: 224,
      interpolation: 'bilinear',
      mean: [0.485, 0.456, 0.406],
      std: [0.229, 0.224, 0.225],
    })
    expect(text).toContain('短い辺を 256 にそろえ (bilinear)')
    expect(text).toContain('224 × 224')
    expect(text).toContain('[0.485, 0.456, 0.406]')
  })

  it('ライセンスは警告するものだけ文を返し、情報が無ければ確認するよう言う', () => {
    const base = {
      license: 'apache-2.0',
      status: 'ok',
      redistributable: true,
      gated: false,
      alert: false,
      message: null,
      source: null,
      url: null,
    }
    expect(licenseAlert(base)).toBeNull()
    expect(
      licenseAlert({ ...base, alert: true, message: 'ライセンス: 不明', source: 'torchvision' }),
    ).toBe('ライセンス: 不明 (情報: torchvision)。')
    expect(
      licenseAlert({ ...base, alert: true, message: 'ライセンス: 不明。', source: 'torchvision' }),
    ).toBe('ライセンス: 不明 (情報: torchvision)。')
    expect(licenseAlert({ ...base, alert: true, message: 'ライセンス: 不明。' })).toBe(
      'ライセンス: 不明。',
    )
    expect(licenseAlert(null)).toMatch(/確認して/)
    expect(licenseAlert({ ...base, alert: null, status: 'unknown' })).toMatch(/確認して/)
    expect(licenseAlert({ ...base, alert: null, status: 'commercial' })).toBeNull()
  })

  it('重みのハッシュ値は空か 16 進の 64 文字', () => {
    expect(sha256Problem('')).toBeNull()
    expect(sha256Problem(` ${'A'.repeat(64)} `)).toBeNull()
    expect(sha256Problem('abc')).toMatch(/64 文字/)
    expect(sha256Problem('g'.repeat(64))).toMatch(/64 文字/)
  })

  it('分からない重みは理由と確認する手順を出し、学習した重みは元の重みも確認するよう言う', () => {
    const entry: WeightLicense = {
      node: null,
      name: 'torchvision の resnet18 (重み IMAGENET1K_V1)',
      trained: false,
      license: null,
      status: 'unknown',
      status_name: '商用で使えるか分からない',
      unknown_reason: 'no_metadata',
      reason: 'ライブラリの重みに、機械で読めるライセンスの情報が無い',
      steps: 'ライブラリの文書で重みの出どころを調べる。',
      basis: 'source',
      url: null,
      source: null,
      attribution: null,
      credit:
        'torchvision の resnet18 (重み IMAGENET1K_V1), https://example.com/r.pth, ライセンス 不明',
    }
    const view = licenseView(entry)
    expect(view.title).toBe(
      'torchvision の resnet18 (重み IMAGENET1K_V1): ライセンス 不明 (商用で使えるか分からない)。',
    )
    expect(view.lines).toContain(
      '分からない理由: ライブラリの重みに、機械で読めるライセンスの情報が無い。',
    )
    expect(view.lines).toContain('確認する手順: ライブラリの文書で重みの出どころを調べる。')
    expect(view.lines.some((line) => line.startsWith('クレジット: torchvision'))).toBe(true)
    expect(view.lines.join('')).not.toMatch(/元の重み/)
    expect(view.warn).toBe(true)

    // 商用で使えるものは何に基づく判断かを添え, 学習した重みは注意にする
    const trained = licenseView({
      ...entry,
      trained: true,
      status: 'commercial',
      status_name: '商用で使える',
      license: 'mit',
      url: 'https://example.com/org/demo',
    })
    expect(trained.lines[0]).toBe(commercialNote({ status: 'commercial', basis: 'source' }))
    expect(trained.lines.join('')).toMatch(/元の重みのライセンスも確認/)
    expect(trained.lines).toContain('配布元のページ: https://example.com/org/demo')
    expect(trained.warn).toBe(true)
    expect(licenseView({ ...entry, status: 'commercial', status_name: '商用で使える' }).warn).toBe(
      false,
    )
    expect(commercialNote({ status: 'commercial', basis: 'user' })).toBe(USER_BASIS_NOTE)

    // 使う人が書いたライセンスは, 商用で使えるものでも照合していないことを出し, 注意にする
    const user = licenseView({
      ...entry,
      status: 'commercial',
      status_name: '商用で使える',
      basis: 'user',
    })
    expect(user.lines).toContain(USER_BASIS_NOTE)
    expect(user.warn).toBe(true)
    expect(licenseView({ ...entry, basis: 'user' }).lines).toContain(USER_BASIS_NOTE)
    expect(commercialNote({ status: 'unknown', basis: 'source' })).toBeNull()
  })
})
