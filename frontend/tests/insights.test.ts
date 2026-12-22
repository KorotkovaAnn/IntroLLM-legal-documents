import test from 'node:test'
import assert from 'node:assert/strict'
import { annotations, fragments, riskSummary, summaryRows } from '../src/insights.ts'
import { followUps, historyFor, questionWithContext } from '../src/document.ts'
import type { Card, Clause, Risk } from '../src/types.ts'

const text = '3.1. Цена 100 рублей. Срок оплаты 7 дней.'
const clause: Clause = { id: '3.1', number: '3.1', section: 'Цена', start: 50, end: 50 + text.length, text }
const clauses = new Map([[clause.id, clause]])
const source = (quote: string) => ({ clause_id: clause.id, quote, start: clause.start + text.indexOf(quote) })
const price = { value: 'Сумма', attributes: { amount: '100 рублей' }, sources: [source('Цена 100 рублей.')] }
const review = { value: 'Нужна сверка', review_reason: 'Сверить', sources: [source('7 дней')] }
const card: Card = { groups: {
  price: { status: 'found', facts: [price] },
  deadlines: { status: 'partial', facts: [
    { value: 'Срок', attributes: { category: 'Оплата', term: '7 дней' }, sources: [source('Срок оплаты 7 дней.')] },
  ], review_facts: [review] },
} }
const risk: Risk = {
  status: 'risk_found', risk_type: 'Неустойка', sources: [source('оплаты 7 дней.')], explanation: '', norms: [],
}

test('Цвета привязаны к проверенным диапазонам. Наложения сохраняют исходный текст', () => {
  const ranges = annotations(clauses, card, [risk]).get(clause.id)!.ranges
  const parts = fragments(text, ranges)
  assert.equal(parts.map(part => part.text).join(''), text)
  assert.equal(parts.find(p => p.annotation?.kind === 'term')?.text, '100 рублей')
  assert.equal(parts.find(p => p.annotation?.kind === 'risk')?.text, 'оплаты 7 дней.')
  const filtered = fragments(text, ranges.filter(range => range.kind !== 'risk'))
  assert.equal(filtered.find(p => p.annotation?.kind === 'review')?.text, '7 дней')
  const focus = { start: text.indexOf('рублей'), end: text.indexOf('7 дней') + 1 }
  const active = fragments(text, ranges, focus)
  assert.equal(active.find(p => p.active)?.text, text.slice(focus.start, focus.end))
  assert.equal(active.map(p => p.text).join(''), text)
})

test('Нет красной подсветки для недоказанного риска и дополнительных материалов', () => {
  for (const status of ['not_found', 'insufficient'] as const) {
    assert.equal(annotations(clauses, null, [{ ...risk, status }]).size, 0)
  }
  assert.equal(annotations(clauses, null, [{ ...risk, sources: [], available_sources: risk.sources }]).size, 0)
  assert.equal(riskSummary([{ ...risk, status: 'insufficient' }, risk]), '1 из 2 · без вывода — 1')
  assert.equal(riskSummary(null), 'Проверить')
})

test('Для спорной цитаты без точной позиции есть только пометка на полях', () => {
  const marks = annotations(clauses, { groups: { subject: {
    status: 'unverified', facts: [], review_facts: [{ ...review, sources: [{ clause_id: clause.id, quote: '7 дней' }] }],
  } } }, null).get(clause.id)!
  assert.equal(marks.ranges.length, 0)
  assert.equal(marks.flags.length, 1)
})

test('Сводка различает дату окончания договора, дату поставки и срок оплаты', () => {
  const facts = [
    { value: 'Поставка', attributes: { category: 'Действие договора', action: 'Окончание', term: 'за 5 дней' } },
    { value: 'Договор', attributes: { category: 'Действие договора', action: 'Окончание действия договора (общий)', term: '31.12.2026' } },
    { value: 'Расчёты', attributes: { category: 'Действие договора', action: 'Окончание действия договора (оплата)', term: 'до полного расчёта' } },
    ...card.groups.deadlines!.facts,
  ]
  const updated: Card = { groups: { ...card.groups, deadlines: { status: 'found', facts } } }
  assert.deepEqual(summaryRows(updated).map(row => row.value), ['100 рублей', '31.12.2026', '7 дней'])
  facts.push({ value: 'Аванс', attributes: { category: 'Оплата', action: 'Внести аванс', term: '10 дней' } })
  assert.equal(summaryRows(updated)[2].value, 'Несколько условий')
})

test('Сводка не выдаёт спорную цену за подтверждённую', () => {
  const rows = summaryRows({ groups: { price: { status: 'unverified', facts: [], review_facts: [price] } } })
  assert.equal(rows[0].value, 'Требует сверки')
  assert.equal(rows[0].source, undefined)
})

test('Выделенный фрагмент входит в вопрос, историю и подсказки для продолжения', () => {
  const passage = { ids: ['3.1'], label: 'Пункт 3.1', text: 'Срок оплаты 7 дней.' }
  const turn = { question: 'Что это означает?', passage, answer: { complete: true, parts: [], notice: '' } }
  const prompt = questionWithContext(turn.question, passage)
  assert.ok(prompt.includes(passage.label) && prompt.includes(passage.text))
  assert.equal(historyFor([turn])[0].question, prompt)
  assert.equal(questionWithContext(turn.question), turn.question)
  assert.match(followUps(turn)[0], /оплат/)
})

test('Разные пробелы в значении и цитате не сдвигают подсветку', () => {
  const original = 'Срок — 7  рабочих\nдней с даты поставки.'
  const input = { ...clause, text: original, end: clause.start + original.length }
  const record = {
    attributes: { term: '7 рабочих дней' }, value: 'Срок',
    sources: [{ clause_id: clause.id, start: clause.start, quote: original }],
  }
  const result = annotations(new Map([[input.id, input]]), { groups: {
    deadlines: { status: 'found', facts: [record] },
  } }, null)
  const { start, end } = result.get(input.id)!.ranges[0]
  assert.equal(original.slice(start, end), '7  рабочих\nдней')
})

test('Сводка отличает окончание контракта от других дат и период оплаты от даты списания', () => {
  const end = { value: 'Срок', attributes: { category: 'Действие договора', action: 'Окончание', term: '15.02.2027' },
    sources: [source('Контракт вступает в силу с момента подписания Сторонами и действует по 15.02.2027.')] }
  const transfer = { value: 'Расчёты', attributes: { category: 'Оплата', action: 'Дата оплаты', term: 'дата списания средств' } }
  const deadlines = [end, { ...end, sources: [source('Срок поставки до 31.12.2026.')], attributes: { ...end.attributes, term: '31.12.2026' } },
    transfer, ...card.groups.deadlines!.facts]
  const rows = summaryRows({ groups: { deadlines: { status: 'found', facts: deadlines } } })
  assert.equal(rows[1].value, '15.02.2027')
  assert.equal(rows[2].value, '7 дней')
  assert.equal(deadlines.length, 4)
})
