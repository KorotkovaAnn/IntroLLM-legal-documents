import test from 'node:test'
import assert from 'node:assert/strict'
import { conditionList, indexConditions, sharedTitle } from '../src/conditions.ts'
import type { Clause, Fact, FieldGroup } from '../src/types.ts'

const source = { clause_id: 'p7', quote: 'После приёмки товара', start: 100, end: 120 }
const clauses = new Map<string, Clause>([
  ['p7', { id: 'p7', number: '3.2', section: 'Сроки', start: 100, end: 120, text: source.quote }],
])

function deadline(category: string, action: string, party = 'Заказчик'): Fact {
  return {
    value: action,
    attributes: { category, action, party, term: '5 дней', trigger: 'Подписание акта', day_type: 'рабочие' },
    sources: [source],
  }
}

test('В четырёх группах остаются все 55 сроков, в том числе 26 спорных', () => {
  const group: FieldGroup = { status: 'partial', facts: [], review_facts: [] }
  const sizes = [['Действие договора', 13, 6], ['Исполнение', 13, 4], ['Приёмка', 26, 14], ['Оплата', 3, 2]] as const
  for (const [name, total, review] of sizes) {
    for (let i = 0; i < total; i++) {
      const list = i < review ? group.review_facts! : group.facts
      list.push(deadline(name, 'Условие ' + i))
    }
  }
  const index = indexConditions('deadlines', group, clauses)
  const list = conditionList(index, '', '', 'all', false)
  assert.deepEqual(list.counts, { all: 55, confirmed: 29, review: 26 })
  assert.deepEqual(list.buckets.map(b => [b.title, b.rows.length, b.review]), sizes)
  assert.equal(conditionList(index, '', '', 'confirmed', false).size, 29)
  assert.equal(conditionList(index, '', '', 'review', false).size, 26)
})

test('Поиск по названию, цитате, номеру и событию отсчёта учитывает фильтры', () => {
  const fact = deadline('Приёмка', 'Передача акта')
  const review = deadline('Оплата', 'Платёж', 'Поставщик')
  const items = indexConditions('deadlines', { status: 'partial', facts: [fact], review_facts: [review] }, clauses)
  for (const query of ['  ПРИЕМКИ  товара ', '3.2', 'подписание   акта', 'передача', '5 дней']) {
    const list = conditionList(items, query, 'Заказчик', 'confirmed', false)
    assert.equal(list.buckets[0].rows[0].item.fact, fact)
    assert.deepEqual(list.counts, { all: 1, confirmed: 1, review: 0 })
  }
  assert.equal(conditionList(items, 'платеж', '', 'review', true).size, 1)
  assert.deepEqual(conditionList(items, 'платеж', 'Заказчик', 'all', true).buckets, [])
})

test('В общей строке остаются все исходные действия, а поиск отбирает только подходящие', () => {
  const facts = [deadline('Исполнение', 'Передать'), deadline('Приёмка', 'Принять'), deadline('Оплата', 'Оплатить')]
  const items = indexConditions('deadlines', { status: 'found', facts }, clauses)
  const merged = conditionList(items, '', '', 'all', true)
  assert.equal(merged.counts.all, 3)
  assert.equal(merged.size, 1)
  assert.equal(merged.buckets[0].title, sharedTitle)
  const row = merged.buckets[0].rows[0]
  facts.forEach((fact, i) => assert.equal(row.facts[i], fact))
  const filtered = conditionList(items, 'оплатить', '', 'all', true)
  assert.equal(filtered.buckets[0].title, 'Оплата')
  assert.deepEqual(filtered.buckets[0].rows[0].facts, [facts[2]])
  assert.equal(conditionList(items, '', '', 'all', false).size, 3)
})

test('Разные стороны, основания, единицы, источники и спорные цитаты не объединяются', () => {
  const first = deadline('Исполнение', 'Выдать')
  const second = deadline('Приёмка', 'Получить')
  const changes: Record<string, string>[] = [{ trigger: 'Доставка' }, { day_type: 'календарные' }, { term: '10 дней' }]
  const facts: Fact[] = [
    first, deadline('Приёмка', 'Получить', 'Поставщик'),
    ...changes.map(change => ({ ...second, attributes: { ...second.attributes, ...change } })),
    ...[[{ ...source, start: 200, end: 220 }], [{ ...source, clause_id: 'p8' }], [{ ...source, quote: 'Другой текст' }],
      [source, source], [], []].map(sources => ({ ...second, sources })),
  ]
  const items = indexConditions('deadlines', { status: 'partial', facts, review_facts: [second] }, clauses)
  assert.equal(conditionList(items, '', '', 'all', true).size, facts.length + 1)
})

test('Ответственность группируется по стороне, расторжение по инициатору, пустые поля допустимы', () => {
  const group: FieldGroup = { status: 'found', facts: [
    { value: 'Санкция', attributes: { party: 'Заказчик', initiator: 'Исполнитель', breach: 'Задержка', method: 'Отказ' } },
    { value: 'Прочее' },
  ] }
  const liability = indexConditions('liability', group, clauses)
  const termination = indexConditions('termination', group, clauses)
  assert.deepEqual(liability.map(i => [i.bucket, i.title]), [['Заказчик', 'Задержка'], ['Другие условия', 'Прочее']])
  assert.equal(termination[0].party, 'Исполнитель')
  assert.equal(termination[0].bucket, 'Исполнитель')
  assert.equal(termination[0].title, 'Отказ')
})
