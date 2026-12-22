import test from 'node:test'
import assert from 'node:assert/strict'
import { cardBrief, cardSources } from '../src/cardSummary.ts'
import type { Fact } from '../src/types.ts'

function fact(attributes: Record<string, string | null>, quote: string): Fact {
  return { attributes, value: '', sources: [{ quote, clause_id: '2.1', start: 5, end: 5 + quote.length }] }
}

test('В сводке сроков сохраняются единицы и отсчёт из цитаты, без повторов и добавления соседних условий', () => {
  const quote = 'Оплата в течение семи рабочих дней со дня подписания акта.'
  const attrs = { action: 'Оплата', term: 'в течение семи рабочих дней', trigger: 'дня подписания акта' }
  assert.equal(cardBrief('deadlines', [fact(attrs, quote)]).text, 'Оплата — в течение семи рабочих дней со дня подписания акта.')
  const full = { ...attrs, term: attrs.term + ' со дня подписания акта' }
  assert.equal(cardBrief('deadlines', [fact(full, quote)]).text, cardBrief('deadlines', [fact(attrs, quote)]).text)
  assert.ok(!cardBrief('deadlines', [fact({ ...attrs, trigger: 'получения счёта' }, quote)]).text.includes('счёта'))
})

test('Окончание договора отделено от оплаты, разные сроки не превращаются в один', () => {
  const terms = [
    fact({ category: 'Действие договора', action: 'Окончание действия договора', term: '31.12.2026' }, 'до 31.12.2026'),
    fact({ category: 'Исполнение', action: 'Поставка товара', term: 'до 31.01.2027' }, 'поставка до 31.01.2027'),
    fact({ category: 'Оплата', term: '20 дней' }, '20 дней'),
    fact({ category: 'Оплата', term: '10 дней' }, '10 дней'),
  ]
  assert.equal(cardBrief('deadlines', terms).text,
    'Окончание договора — 31.12.2026. Поставка товара — до 31.01.2027. Оплата — несколько условий.')
})

test('Спорные сведения видны отдельно, а полностью спорная сводка помечена как предварительная', () => {
  const confirmed = fact({ amount: '25 000 рублей' }, '25 000 рублей')
  const review = fact({ amount: '70 рублей' }, '70 рублей')
  assert.deepEqual(cardBrief('price', [confirmed, review], [review]), {
    text: 'Цена договора — 25 000 рублей.', reviewOnly: false, excluded: 1,
  })
  assert.equal(cardBrief('price', [{ ...review, review_reason: 'Сверить' }]).reviewOnly, true)
  assert.match(cardBrief('price', [fact({ amount: null, vat: 'НДС 20 %' }, '___ рублей, НДС 20 %')]).text, /Общая цена не указана\. НДС 20 %/)
})

test('Совпадающие позиции учитываются один раз, у разных позиций и спорных фрагментов сохраняется переход', () => {
  const a = fact({ action: 'Поставка', term: '10 дней' }, '10 дней')
  const other: Fact = { value: '', clause_id: '2.2', quote: '10 дней', start: 20, end: 27 }
  const pending: Fact = { value: '', sources: [{ clause_id: '3.2', quote: '8 дней' }], review_reason: 'Нет совпадения' }
  const sources = cardSources([a, a, other, pending])
  assert.deepEqual(sources.map(s => [s.clause_id, s.review]), [['2.1', false], ['2.2', false], ['3.2', true]])
  assert.equal(cardSources([{ value: 'нет цитаты', review_reason: 'нет источника' }]).length, 0)
  assert.equal(cardSources([{ ...a, review_reason: 'сверить' }, a])[0].review, false)
})

test('Содержание остальных разделов составляется из полей или исходной цитаты', () => {
  assert.match(cardBrief('parties', [fact({ role: 'Покупатель', name: 'ООО «Мир»' }, 'ООО «Мир»')]).text, /Покупатель — ООО «Мир»/)
  assert.match(cardBrief('subject', [fact({ goods: 'Бумага', quantity: '5', unit: 'пачек' }, 'Бумага, 5 пачек')]).text, /5 пачек/)
  assert.match(cardBrief('termination', [fact({ method: 'Решение суда' }, 'По решению суда')]).text, /Решение суда/)
  assert.match(cardBrief('liability', [fact({ breach: 'Просрочка', consequence: 'Пени 1 %' }, 'Пени 1 %')]).text, /Пени 1 %/)
  assert.match(cardBrief('jurisdiction', [fact({ kind: 'Суд', rule: 'Арбитражный суд' }, 'Арбитражный суд')]).text, /Арбитражный суд/)
  assert.equal(cardBrief('subject', [{ value: '', clause_id: '1', quote: 'Поставка оборудования.' }]).text, 'Поставка оборудования.')
})
