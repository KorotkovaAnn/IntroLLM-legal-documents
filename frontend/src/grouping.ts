import { normalizeQuery } from './document.ts'
import type { Risk, Turn } from './types'

const statuses = ['risk_found', 'insufficient', 'not_found'] as const

export function riskGroups(checks: Risk[]) {
  const rows = checks.map((check, index) => ({ check, index }))
  return statuses.map(status => ({
    status, rows: rows.filter(row => row.check.status === status),
  })).filter(group => group.rows.length)
}

export const explainPrompt = 'Объясни простыми словами, что означает выделенный фрагмент и что он предусматривает для сторон.'

const topics: [string, RegExp][] = [
  ['Ответственность', /неустойк|штраф|(?:^|\s)пен[ияею]|ответственност|просроч|санкци|убытк/],
  ['Расторжение', /расторж|расторг|отказ|прекращен/],
  ['Споры и подсудность', /подсуд|арбитраж|судебн|(?:^|\s)суд[еуа]?(?!\p{L})|спор[аоуы]|претензи/u],
  ['Цена и оплата', /оплат|платеж|цен[ауые]|стоимост|аванс|ндс|расчет|сумм/],
  ['Сроки', /срок|действует до|действи[яе] договор|пролонгац|когда|сколько дней|дат[ауые]/],
  ['Предмет и поставка', /предмет|товар|услуг|работ[уыа]|поставк|поставить|переда[чт]|приемк|качеств|количеств/],
  ['Риски', /риск/],
  ['Стороны', /сторон|реквизит|заказчик|исполнител|поставщик|подрядчик|покупател/],
]

function topicFor(turn: Turn) {
  const question = turn.question.startsWith(explainPrompt) ? turn.question.slice(explainPrompt.length) : turn.question
  for (const value of [question, turn.passage?.text]) {
    if (!value) continue
    const text = normalizeQuery(value)
    const match = topics.find(([, pattern]) => pattern.test(text))
    if (match) return match[0]
  }
  return 'Другие вопросы'
}

// Номер привязан к диалогу, даже когда поиск скрыл часть вопросов.
export function chatTopics(turns: Turn[], query: string) {
  const search = normalizeQuery(query)
  const groups = new Map<string, { turn: Turn; index: number }[]>()
  turns.forEach((turn, index) => {
    const title = topicFor(turn)
    if (search) {
      const text = [
        title, turn.question, turn.passage?.label, turn.passage?.text, turn.answer?.notice, turn.error,
        ...(turn.answer?.parts ?? []).flatMap(part => [part.text, ...part.sources.flatMap(s => [s.clause_id, s.quote])]),
        ...(turn.answer?.related_sources ?? []).flatMap(s => [s.clause_id, s.quote]),
      ]
      if (!normalizeQuery(text.join(' ')).includes(search)) return
    }
    if (!groups.has(title)) groups.set(title, [])
    groups.get(title)!.push({ turn, index })
  })
  return Array.from(groups, ([title, rows]) => ({ title, rows }))
}
