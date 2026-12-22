import test from 'node:test'
import assert from 'node:assert/strict'
import { chatTopics, explainPrompt, riskGroups } from '../src/grouping.ts'
import type { Risk, Turn } from '../src/types.ts'
import { historyFor } from '../src/document.ts'

test('Проверки группируются по статусу и сохраняют связь с исходным результатом', () => {
  const checks: Risk[] = (['not_found', 'insufficient', 'risk_found', 'insufficient'] as const)
    .map((status, i) => ({ status, risk_type: String(i), explanation: '', sources: [], norms: [] }))
  const groups = riskGroups(checks)
  assert.deepEqual(groups.map(g => [g.status, g.rows.map(r => r.index)]), [
    ['risk_found', [2]], ['insufficient', [1, 3]], ['not_found', [0]],
  ])
  for (const group of groups) {
    for (const row of group.rows) assert.equal(row.check, checks[row.index])
  }
  assert.equal(riskGroups(checks.slice(0, 1)).length, 1)
  assert.deepEqual(riskGroups([]), [])
})

const turns: Turn[] = [
  { question: 'Кто стороны договора?' },
  { question: 'В какой срок заказчик должен произвести оплату?', answer: {
    complete: true, notice: '', parts: [{ text: 'После приёмки товара', sources: [{ clause_id: '4.3', quote: 'По накладной' }] }],
  } },
  { question: 'Какая неустойка за просрочку оплаты?', error: 'Ошибка соединения' },
  { question: 'Какова цена договора?' },
  { question: 'А ещё?' },
]

test('В темах нет дублей, вопросы внутри темы идут в исходном порядке', () => {
  const before = historyFor(turns)
  const groups = chatTopics(turns, '')
  assert.deepEqual(groups.map(g => [g.title, g.rows.map(r => r.index)]), [
    ['Стороны', [0]], ['Цена и оплата', [1, 3]], ['Ответственность', [2]], ['Другие вопросы', [4]],
  ])
  assert.equal(groups[1].rows[1].turn, turns[3])
  assert.deepEqual(historyFor(turns), before)
})

test('Поиск видит ответы, вопросы, статусы и цитаты и сохраняет номер вопроса', () => {
  for (const query of ['ПОСЛЕ  приемки', '4.3', 'по накладной', 'заказчик']) {
    const groups = chatTopics(turns, query)
    assert.deepEqual(groups.flatMap(g => g.rows.map(r => r.index)), [1])
  }
  assert.equal(chatTopics(turns, 'ошибка соединения')[0].rows[0].index, 2)
  assert.deepEqual(chatTopics(turns, 'другой документ'), [])
})

test('Для команды объяснения тема определяется по приложенному фрагменту', () => {
  const passage = { label: 'Пункт 6.1', text: 'Расторжение договора', ids: ['6.1'] }
  const questions = [{ question: explainPrompt, passage }, { question: 'В какой суд обращаться?', passage }]
  assert.deepEqual(chatTopics(questions, '').map(g => g.title), ['Расторжение', 'Споры и подсудность'])
  assert.equal(chatTopics(questions, 'пункт 6.1').length, 2)
})
