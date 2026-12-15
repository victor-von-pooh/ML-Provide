import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import {
  entryName,
  FORM_KEYS,
  formName,
  getNames,
  guardName,
  kindName,
  metricName,
  originName,
  reasonsHeading,
  ROLE_KEYS,
  roleName,
  scoreName,
  setNames,
  splitName,
  subscribeNames,
  targetKindName,
  taskName,
  verdictHead,
  verdictName,
} from './labels'

afterEach(() => {
  setNames(names)
})

test('読んだ表から名前を引き, 表に無いキーはそのまま出す', () => {
  expect(taskName('forecasting')).toBe('時系列の予測')
  expect(metricName('acc')).toBe('accuracy')
  expect(metricName('my_metric')).toBe('my_metric')
  // toString など Object が持つプロパティ名は, キーのまま返す
  expect(taskName('toString')).toBe('toString')
})

test('項目の種類は ML-EDA の名前で出し, 表に無い種類は値のまま出す', () => {
  expect(entryName('capture')).toBe('多視点の撮影')
  expect(entryName('point_cloud')).toBe('点群')
  expect(entryName('my_kind')).toBe('my_kind')
  setNames({})
  expect(entryName('capture')).toBe('capture')
})

test('正解の種類は項目の種類の名前で出し, ML-Inference だけの column は表の列と出す', () => {
  expect(targetKindName('mask')).toBe('領域')
  expect(targetKindName('vector')).toBe('ベクトル')
  expect(targetKindName('column')).toBe('表の列')
  expect(targetKindName('my_kind')).toBe('my_kind')
  expect(targetKindName('toString')).toBe('toString')
  setNames({})
  expect(targetKindName('mask')).toBe('mask')
  expect(targetKindName('column')).toBe('表の列')
})

test('推論パッケージの種類は, タスクと同じ名前のものをタスクの名前で出す', () => {
  expect(kindName('uplift')).toBe('効果を見積もる (uplift)')
  expect(kindName('anomaly')).toBe('異常の検知')
  expect(kindName('group')).toBe('グループ分け')
  expect(kindName('table')).toBe('表')
  expect(kindName('noise')).toBe('ノイズだけ')
  expect(kindName('unknown')).toBe('unknown')
})

test('読み込む前 (空の表) はキーをそのまま出す', () => {
  setNames({})
  expect(taskName('uplift')).toBe('uplift')
  expect(kindName('uplift')).toBe('uplift')
  expect(kindName('table')).toBe('table')
})

test('普通のオブジェクトでない表 (null, 配列, 文字) は空の表にする', () => {
  setNames({ tasks: null, metrics: ['acc'], kinds: 'table' })
  expect(taskName('uplift')).toBe('uplift')
  expect(metricName('acc')).toBe('acc')
  expect(kindName('table')).toBe('table')
  expect(kindName('uplift')).toBe('uplift')
})

test('表を置き直すと通知し, 外した後は通知しない', () => {
  let count = 0
  const stop = subscribeNames(() => {
    count += 1
  })
  const before = getNames()
  setNames({ tasks: { classification: '分類' } })
  expect(count).toBe(1)
  expect(getNames()).not.toBe(before)
  stop()
  setNames(names)
  expect(count).toBe(1)
})

test('役割, 出力の形, 正解の出どころ, 安全上の制約の結果, 分割の名前を受け取った表から引く', () => {
  expect(roleName('generate')).toBe('生成する')
  expect(formName('effect')).toBe('行動ごとの差')
  expect(originName('none')).toBe('正解なし')
  expect(guardName('handover')).toBe('元の制御に戻す')
  expect(splitName('valid')).toBe('検証用')
})

test('名前の表が空なら、役割, 出力の形, 正解の出どころ, 安全上の制約の結果, 分割はキーのまま出す', () => {
  setNames({})
  expect(roleName('generate')).toBe('generate')
  expect(formName('effect')).toBe('effect')
  expect(originName('none')).toBe('none')
  expect(guardName('handover')).toBe('handover')
  expect(splitName('valid')).toBe('valid')
})

test('選択肢の値は受け取る表のキーと同じ並び', () => {
  expect(ROLE_KEYS).toEqual(Object.keys(names.roles))
  expect(FORM_KEYS).toEqual(Object.keys(names.forms))
})

test('異常の度合いの決め方とこの結果の判定は, 読んだ表の名前で出し, 読む前はキーのまま出す', () => {
  expect(scoreName('distance')).toBe('学習用の正常の行の中心からの距離')
  expect(verdictName('reliable')).toBe('この結果: 良い')
  expect(verdictHead('unknown')).toBe('確認できない')
  expect(reasonsHeading('unreliable')).toBe('なぜ当てにできないか')
  setNames({})
  expect(scoreName('distance')).toBe('distance')
  expect(verdictName('reliable')).toBe('reliable')
})
