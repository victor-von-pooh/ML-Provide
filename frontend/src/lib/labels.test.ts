import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import {
  clusterColumnNames,
  clusterStatusNames,
  decisionFieldName,
  decisionOptionName,
  decisionTypeName,
  effectUnit,
  entryName,
  evaluationColumnName,
  evaluationTitle,
  fallbackName,
  learnerName,
  levelBadge,
  outcomeName,
  plainDecisionFieldName,
  stabilityName,
  FORM_KEYS,
  formName,
  getNames,
  guardName,
  kindName,
  metricBetterText,
  metricName,
  metricNote,
  optionName,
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

test('指標の意味の文を表から引き, 読み込む前と表に文の無い指標は null にする', () => {
  expect(metricNote('precision_at_k')).toBe(names.metric_notes.precision_at_k)
  expect(metricNote('silhouette')).toBe('グループのまとまりの良さ。-1 から 1。')
  // ari と ari_min は同じ文で, 平均か最も低い値かは名前が言う
  expect(metricNote('ari_min')).toBe(metricNote('ari'))
  expect(metricName('ari_min')).not.toBe(metricName('ari'))
  expect(metricNote('other')).toBeNull()
  expect(metricNote('toString')).toBeNull()
  setNames({})
  expect(metricNote('precision_at_k')).toBeNull()
})

test('指標の向きの語を表の better から決め, 向きの無い指標と読み込む前は null にする', () => {
  expect(metricBetterText('average_precision')).toBe('大きいほど良い')
  expect(metricBetterText('mae')).toBe('小さいほど良い')
  expect(metricBetterText('acc')).toBe('大きいほど良い')
  // 表に行の無い指標 (ari) は METRIC_EXTRA_BETTER の向き. 向きの無い other は添えない
  expect(metricBetterText('ari')).toBe('大きいほど良い')
  expect(metricBetterText('ndcg_at_k')).toBe('大きいほど良い')
  expect(metricBetterText('other')).toBeNull()
  expect(metricBetterText('toString')).toBeNull()
  setNames({})
  expect(metricBetterText('mae')).toBeNull()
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

// 名前だけを決めた出力の形 (ML-Inference の NAME_ONLY_FORMS. 推論パッケージを作れないので選択肢に出さない)
const NAME_ONLY_FORMS = ['action', 'boxes', 'structured']
// 推論パッケージの役割に無い役割 (ML-Quest の ROLES にあり, ML-Inference の ROLES に無い)
const UNPACKED_ROLES = ['act', 'compose', 'own']

test('選択肢の値は受け取る表のキーと同じ並び (推論パッケージを作れないものを除く)', () => {
  expect(ROLE_KEYS).toEqual(Object.keys(names.roles).filter((key) => !UNPACKED_ROLES.includes(key)))
  expect(FORM_KEYS).toEqual(
    Object.keys(names.forms).filter((key) => !NAME_ONLY_FORMS.includes(key)),
  )
})

test('異常の度合いの決め方とこの結果の判定は, 読んだ表の名前で出し, 読む前はキーのまま出す', () => {
  expect(scoreName('distance')).toBe('学習用の正常の行の中心からの距離')
  expect(verdictName('good')).toBe('この結果: 良い')
  expect(verdictName('unclear')).toBe('この結果: 注意')
  expect(verdictName('unknown')).toBe('この結果: 判定できない')
  expect(verdictHead('unclear')).toBe('差がはっきりしない')
  // 灰の理由の文は頭の言葉を持たない
  expect(verdictHead('unknown')).toBeNull()
  expect(reasonsHeading('bad')).toBe('なぜ当てにできないか')
  expect(reasonsHeading('unknown')).toBe('なぜ判定できないか')
  setNames({})
  expect(scoreName('distance')).toBe('distance')
  expect(verdictName('good')).toBe('good')
})

test('意思決定の欄は, 型で変わる欄を型の名前, 効果を渡し方の名前で出す (ML-Quest の decision_field_name と同じ)', () => {
  expect(decisionFieldName('select', 'budget')).toBe('行動する件数の上限')
  expect(decisionFieldName('treat', 'budget')).toBe('配る数の上限')
  expect(decisionFieldName('select', 'effect')).toBe('防げる割合')
  expect(decisionFieldName('select', 'effect', 'uplift')).toBe('確率の差')
  expect(plainDecisionFieldName('effect')).toBe('行動の効果')
  expect(decisionFieldName('order', 'shortage_cost')).toBe('品切れの損')
  expect(decisionFieldName('select', 'my_field')).toBe('my_field')
  expect(decisionFieldName('toString', 'budget')).toBe('行動する件数の上限')
  expect(decisionOptionName('reduce')).toBe('当たりを減らす')
})

test('学習の評価のバッジ, 効果の見積もり, 群, 方策の名前を受け取った表から引く', () => {
  expect(levelBadge('unclear')).toBe('注意')
  expect(learnerName('t_learner')).toBe('T-learner')
  expect(outcomeName('binary')).toBe('起きたか')
  expect(effectUnit('amount')).toBe('値の差')
  expect(effectUnit('my_kind')).toBeNull()
  expect(stabilityName('seed')).toBe('種を変えて作り直す')
  expect(fallbackName('handover')).toBe('元の制御に戻す')
  expect(clusterColumnNames().far).toBe('中心から遠い')
  expect(clusterStatusNames().skipped).toBe('割り当て不可')
})

test('名前の表が空なら, 意思決定の欄と方策などの名前はキーのまま出し, 効果の単位は無い', () => {
  setNames({})
  expect(decisionFieldName('treat', 'budget')).toBe('budget')
  expect(decisionFieldName('select', 'effect', 'uplift')).toBe('effect')
  expect(levelBadge('bad')).toBe('bad')
  expect(learnerName('s_learner')).toBe('s_learner')
  expect(effectUnit('binary')).toBeNull()
  expect(fallbackName('stop')).toBe('stop')
  expect(clusterColumnNames()).toEqual({})
})

test('学習の評価の名前と列, 読み込みの設定, 意思決定の型の名前を受け取った表から引く', () => {
  expect(evaluationTitle('anomaly_scores')).toBe('異常スコアの分布')
  expect(evaluationColumnName('demand', 'mae')).toBe('需要の MAE')
  // 同じ列の名前でも, 評価の種類ごとに別の名前を引く
  expect(evaluationColumnName('price', 'mae')).toBe('販売数の MAE')
  expect(optionName('sep')).toBe('区切り文字')
  expect(decisionTypeName('quantity')).toBe('量を決める')
})

test('名前がデータで決まる列は, 名前の始まりから引き, 値をそのまま入れる', () => {
  expect(evaluationColumnName('items', 'rmse:温度')).toBe('温度 の RMSE')
  // 値の中の $ を置き換えの記号に読まない
  expect(evaluationColumnName('items', 'rmse:$&')).toBe('$& の RMSE')
  // 始まりだけの列と, 始まりを持たない評価の種類は, 列のまま出す
  expect(evaluationColumnName('items', 'rmse:')).toBe('rmse:')
  expect(evaluationColumnName('demand', 'rmse:温度')).toBe('rmse:温度')
  setNames({})
  expect(evaluationColumnName('items', 'rmse:温度')).toBe('rmse:温度')
})

test('表に無いキーは, 学習の評価, 読み込みの設定, 意思決定の型の名前をキーのまま出す', () => {
  expect(evaluationTitle('my_evaluation')).toBe('my_evaluation')
  expect(evaluationColumnName('my_evaluation', 'mae')).toBe('mae')
  expect(evaluationColumnName('demand', 'my_column')).toBe('my_column')
  expect(evaluationColumnName('toString', 'mae')).toBe('mae')
  expect(optionName('my_option')).toBe('my_option')
  expect(decisionTypeName('my_type')).toBe('my_type')
})

test('名前の表が空なら, 学習の評価, 読み込みの設定, 意思決定の型の名前をキーのまま出す', () => {
  setNames({})
  expect(evaluationTitle('anomaly_scores')).toBe('anomaly_scores')
  expect(evaluationColumnName('demand', 'mae')).toBe('mae')
  expect(optionName('sep')).toBe('sep')
  expect(decisionTypeName('quantity')).toBe('quantity')
})
