import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import { getNames, kindName, metricName, setNames, subscribeNames, taskName } from './labels'

afterEach(() => {
  setNames(names)
})

test('読んだ表から名前を引き, 表に無いキーはそのまま出す', () => {
  expect(taskName('forecasting')).toBe('時系列の予測')
  expect(metricName('acc')).toBe('accuracy')
  expect(metricName('my_metric')).toBe('my_metric')
  // Object の持つ名前も表に無いキーとして扱う
  expect(taskName('toString')).toBe('toString')
})

test('推論パッケージの種類は, タスクに当たるものをタスクの名前で出す', () => {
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
