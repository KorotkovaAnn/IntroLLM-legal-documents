import type { Clause, Evidence, Fact, FieldGroup, GroupKey, Risk, Turn } from './types'

export function uploadProblem(file: Pick<File, 'name' | 'size'>) {
  if (!/\.(docx?|pdf)$/i.test(file.name)) return 'Выберите файл DOC, DOCX или PDF.'
  if (!file.size) return 'Выбранный файл пуст.'
  if (file.size > 20 * 1024 * 1024) return 'Размер файла превышает 20 МБ.'
  return ''
}

export function sectionsOf(clauses: Clause[]) {
  const sections: { title: string; clauses: Clause[] }[] = []
  for (const clause of clauses) {
    const title = clause.section || 'Текст договора'
    if (sections.at(-1)?.title !== title) sections.push({ title, clauses: [] })
    sections.at(-1)!.clauses.push(clause)
  }
  return sections
}

export function sourceLabel(clause?: Clause) {
  if (!clause) return 'Текст договора'
  return clause.number ? 'Пункт ' + clause.number : clause.section || 'Фрагмент договора'
}

// В API позиции заданы в символах Python, а индексы строки в JS — в единицах UTF-16.
export function quoteRange(clause: Clause, source: Evidence, review = false) {
  if (!source.quote || clause.id !== source.clause_id) return null
  const offset = (source.start ?? NaN) - clause.start
  if (Number.isInteger(offset) && offset >= 0) {
    const start = Array.from(clause.text).slice(0, offset).join('').length
    if (clause.text.startsWith(source.quote, start)) {
      return { start, end: start + source.quote.length }
    }
  }
  if (review) return null
  const start = clause.text.indexOf(source.quote)
  return start < 0 ? null : { start, end: start + source.quote.length }
}

export function historyFor(turns: Turn[]) {
  return turns.filter(turn => turn.answer).slice(-4).map(({ question, passage, answer }) => ({
    question: questionWithContext(question, passage),
    answer: [...answer!.parts.map(part => part.text), answer!.notice].filter(Boolean).join(' ').slice(0, 4000),
  }))
}

export function factBuckets(key: GroupKey, group: FieldGroup) {
  const field = key === 'deadlines' ? 'category' : key === 'liability' ? 'party' : key === 'termination' ? 'initiator' : ''
  const buckets = new Map<string, Fact[]>()
  for (const fact of [...group.facts, ...(group.review_facts ?? [])]) {
    const title = fact.attributes?.[field] || ''
    if (!buckets.has(title)) buckets.set(title, [])
    buckets.get(title)!.push(fact)
  }
  return Array.from(buckets, ([title, facts]) => ({ title, facts }))
}

export function riskExplanation(check: Risk) {
  const refs = [...check.norms, ...(check.available_sources ?? [])]
  return check.explanation
    .replace(/\[([^\]\n]+)@(\d+)\]/g, (_, key: string) => {
      if (key.startsWith('п.')) return 'п. ' + key.slice(2)
      const ref = refs.find(r => 'norm_id' in r && r.norm_id === key)
      return ref && 'act' in ref ? ref.act + ', ' + ref.citation : key
    })
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/(?:^|\s)\*\s+/g, '\n• ').trim()
}

export function normalizeQuery(text: string) {
  return text.toLowerCase().replaceAll('ё', 'е').replace(/\s+/g, ' ').trim()
}

export function searchText(clauses: Clause[], input: string) {
  const query = input.trim().toLowerCase()
  const matches: { id: string; start: number; end: number }[] = []
  if (query) {
    for (const clause of clauses) {
      const text = clause.text.toLowerCase()
      let position = text.indexOf(query)
      while (position !== -1) {
        matches.push({ id: clause.id, start: position, end: position + query.length })
        position = text.indexOf(query, position + query.length)
      }
    }
  }
  return matches
}

export function questionWithContext(question: string, passage?: Turn['passage']) {
  return passage ? `${question}\n\nФрагмент договора (${passage.label})\n«${passage.text}»` : question
}

export function followUps(turn: Turn) {
  const text = [turn.question, turn.passage?.text, ...(turn.answer?.parts.map(p => p.text) ?? [])].join(' ').toLowerCase()
  const items = []
  if (/оплат|расч[её]т|плат[её]ж/.test(text)) {
    items.push('От какого события отсчитывается срок оплаты?', 'Что будет при просрочке оплаты?')
  }
  if (/поставк|при[её]мк|передач/.test(text)) {
    items.push('Какие документы нужны для приёмки?', 'Когда переходит право собственности?')
  }
  if (/штраф|неустойк|ответственност|просроч/.test(text)) {
    items.push('Как рассчитывается неустойка?', 'Какие есть исключения из ответственности?')
  }
  if (/расторж|отказ|прекращ/.test(text)) {
    items.push('За сколько дней нужно уведомить другую сторону?', 'Каковы последствия расторжения?')
  }
  items.push('Какие сроки исполнения установлены договором?', 'Какие обязанности есть у заказчика?', 'Какие условия расторжения?')
  return items.filter(q => q.toLowerCase() !== turn.question.toLowerCase()).slice(0, 2)
}
