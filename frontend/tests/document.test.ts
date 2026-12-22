import test from 'node:test'
import assert from 'node:assert/strict'
import { factBuckets, historyFor, quoteRange, riskExplanation, searchText, sectionsOf, uploadProblem } from '../src/document.ts'
import type { Clause, FieldGroup } from '../src/types.ts'

const text = '📄 Срок — 5 дней. Срок — 5 дней.'
const clause: Clause = { id: '2.1', number: '2.1', section: 'Сроки', start: 17, end: 17 + [...text].length, text }
const duplicate = { ...clause, id: '2.1b', section: 'Приложение' }

test('Проверяет расширение и размер файла до отправки', () => {
  for (const name of ['Заказ.DOCX', 'акт.pdf', 'договор.doc']) {
    assert.equal(uploadProblem({ name, size: 20 * 1024 * 1024 }), '')
  }
  assert.ok(uploadProblem({ name: 'заказ.xlsx', size: 13 }))
  assert.ok(uploadProblem({ name: 'акт.pdf', size: 0 }))
  assert.ok(uploadProblem({ name: 'договор.docx', size: 20 * 1024 * 1024 + 1 }))
})

test('Оглавление сохраняет порядок и не склеивает несмежные разделы', () => {
  const sections = sectionsOf([clause, { ...clause, id: '2.2' }, duplicate, clause])
  assert.deepEqual(sections.map(s => s.title), ['Сроки', 'Приложение', 'Сроки'])
  assert.equal(sections[0].clauses.length, 2)
})

test('Позиция в Python указывает на вторую цитату даже после символа вне BMP', () => {
  const quote = '5 дней'
  const start = text.lastIndexOf(quote)
  const ref = { clause_id: clause.id, quote, start: clause.start + [...text.slice(0, start)].length }
  assert.deepEqual(quoteRange(clause, ref), { start, end: start + quote.length })
  assert.equal(quoteRange(duplicate, ref), null)
})

test('Не подсвечивает спорную цитату без подтверждённых координат', () => {
  const source = { clause_id: clause.id, quote: 'Срок' }
  assert.equal(quoteRange(clause, source, true), null)
  assert.equal(quoteRange(clause, { ...source, start: 18 }, true), null)
  assert.equal(quoteRange(clause, { ...source, quote: 'не тот текст' }), null)
  assert.equal(quoteRange(clause, source)?.start, text.indexOf('Срок'))
})

test('Поиск по тексту различает пункты с одинаковым номером', () => {
  assert.deepEqual(searchText([clause, duplicate], ' срок ').map(m => m.id), ['2.1', '2.1', '2.1b', '2.1b'])
  assert.deepEqual(searchText([clause], ' '), [])
})

test('Группировка условий сохраняет спорные записи', () => {
  const group: FieldGroup = {
    status: 'partial',
    facts: [{ value: 'Срок 1', attributes: { category: 'Оплата' } }],
    review_facts: [{ value: 'Срок 2', attributes: { category: 'Оплата' }, review_reason: 'Сверить' },
      { value: 'Срок 3', attributes: { category: 'Исполнение' }, review_reason: 'Сверить' }],
  }
  assert.deepEqual(factBuckets('deadlines', group).map(b => [b.title, b.facts.length]), [['Оплата', 2], ['Исполнение', 1]])
})

test('Служебные ссылки в пояснении риска раскрываются в понятные названия', () => {
  assert.equal(riskExplanation({
    risk_type: 'Отказ', status: 'risk_found', explanation: '**Условие** [п.2.1@13] по [norm@0]',
    sources: [], norms: [{ norm_id: 'norm', act: 'Закон', citation: 'ст. 1', edition_date: '', quote: '', source_url: '' }],
  }), 'Условие п. 2.1 по Закон, ст. 1')
})

test('В историю идут только четыре последние полученные пары, с ограничением длины ответа', () => {
  const turns = Array.from({ length: 6 }, (_, index) => ({
    question: String(index),
    answer: { complete: false, parts: [{ text: 'а'.repeat(4100), sources: [] }], notice: 'Уточните' },
  }))
  const history = historyFor([...turns, { question: 'сбой', error: 'Ошибка' }, { question: 'ещё нет ответа' }])
  assert.deepEqual(history.map(turn => turn.question), ['2', '3', '4', '5'])
  assert.equal(history[0].answer.length, 4000)
})
