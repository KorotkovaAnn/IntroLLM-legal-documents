import { quoteRange } from './document.ts'
import { groupNames, type Card, type Clause, type Evidence, type Fact, type GroupKey, type Risk } from './types.ts'

export const colors = {
  term: 'Сроки и суммы',
  review: 'Сверить',
  risk: 'Риски',
}

export type Color = keyof typeof colors
export type Target = { group: GroupKey; fact: Fact } | { risk: Risk }
export interface Annotation {
  kind: Color
  title: string
  target: Target
  start: number
  end: number
}
export interface Fragment {
  text: string
  annotation?: Annotation
  active?: boolean
}
export interface Marks {
  ranges: Annotation[]
  flags: Annotation[]
}

export function evidenceFor(fact: Fact): Evidence[] {
  return fact.sources?.length ? fact.sources : fact.clause_id ? [fact] : []
}

// PDF и Word могут оставлять повторные пробелы. Возвращаем срез исходной цитаты.
function valueRange(text: string, value: string) {
  const direct = text.indexOf(value)
  if (direct >= 0) return { start: direct, end: direct + value.length }
  const positions: number[] = []
  let normalized = ''
  for (let i = 0; i < text.length; i++) {
    const char = /\s/.test(text[i]) ? ' ' : text[i]
    if (char === ' ' && normalized.endsWith(' ')) continue
    positions.push(i)
    normalized += char
  }
  const needle = value.trim().replace(/\s+/g, ' ')
  const start = normalized.indexOf(needle)
  if (!needle || start < 0) return null
  return { start: positions[start], end: positions[start + needle.length - 1] + 1 }
}

// Подсвечиваем только проверенный отрывок. Без точной цитаты оставляем пометку у пункта.
export function annotations(clauses: Map<string, Clause>, card: Card | null, checks: Risk[] | null) {
  const result = new Map<string, Marks>()
  function add(source: Evidence, kind: Color, title: string, target: Target, values?: string[]) {
    const clause = clauses.get(source.clause_id || '')
    if (!clause) return
    const range = quoteRange(clause, source, true)
    const marks = result.get(clause.id) ?? { ranges: [], flags: [] }
    result.set(clause.id, marks)
    if (!range) {
      if (kind === 'review' && !marks.flags.some(flag => 'fact' in flag.target && 'fact' in target && flag.target.fact === target.fact)) {
        marks.flags.push({ start: 0, end: 0, kind, title, target })
      }
      return
    }
    if (values) {
      const excerpt = clause.text.slice(range.start, range.end)
      for (const value of values) {
        const match = valueRange(excerpt, value)
        if (!match) continue
        marks.ranges.push({ start: range.start + match.start, end: range.start + match.end, kind, title, target })
      }
    } else {
      marks.ranges.push({ ...range, kind, title, target })
    }
  }
  for (const key of Object.keys(groupNames) as GroupKey[]) {
    const group = card?.groups[key]
    if (!group) continue
    for (const fact of group.review_facts ?? []) {
      for (const source of evidenceFor(fact)) add(source, 'review', 'Сверить · ' + groupNames[key], { group: key, fact })
    }
    if (!['price', 'deadlines', 'liability'].includes(key)) continue
    for (const fact of group.facts) {
      const attrs = fact.attributes
      const values = [attrs?.term, attrs?.amount, attrs?.vat, attrs?.amount_or_rate].filter((s): s is string => !!s)
      for (const source of evidenceFor(fact)) add(source, 'term', groupNames[key], { group: key, fact }, values)
    }
  }
  for (const risk of checks ?? []) {
    if (risk.status !== 'risk_found') continue
    for (const source of risk.sources) add(source, 'risk', risk.risk_type, { risk })
  }
  return result
}

// Поиск и переход к источнику имеют приоритет. Пересечения не меняют исходный текст.
export function fragments(text: string, ranges: Annotation[], active?: { start: number; end: number }): Fragment[] {
  if (!ranges.length && !active) return [{ text }]
  const order = { term: 1, review: 2, risk: 3 }
  const spans = [...ranges].sort((a, b) => order[b.kind] - order[a.kind])
  const points = new Set([0, text.length])
  for (const range of active ? [...spans, active] : spans) {
    points.add(range.start)
    points.add(range.end)
  }
  const edges = Array.from(points).sort((a, b) => a - b)
  const parts: Fragment[] = []
  for (let i = 1; i < edges.length; i++) {
    const start = edges[i - 1]
    const focused = !!active && start >= active.start && start < active.end
    const annotation = focused ? undefined : spans.find(span => start >= span.start && start < span.end)
    const previous = parts.at(-1)
    const chunk = text.slice(start, edges[i])
    if (previous && previous.annotation === annotation && previous.active === focused) previous.text += chunk
    else parts.push({ text: chunk, annotation, active: focused })
  }
  return parts
}

export interface SummaryRow {
  label: string
  value: string
  group: 'price' | 'deadlines'
  source?: Evidence
  category?: string
}

export function isContractEnd(fact: Fact) {
  const a = fact.attributes
  if (a?.category !== 'Действие договора') return false
  const action = a.action || ''
  if (/оплат|гарант|расч[её]т|вступлени|начал[оа]|расторж/i.test(action)) return false
  if (/окончани[ея] (?:срока )?действия|действует до|истечени[ея] срока действия|срок действия (?:договора|контракта)/i.test(action)) return true
  // Короткое «Окончание» встречается и у сроков поставки. Сверяем дату с цитатой.
  return /^окончание$/i.test(action) && evidenceFor(fact).some(({ quote }) => {
    const date = quote?.match(/(?:контракт|договор)[^.!?\n]{0,150}действует\s+(?:по|до)\s+(\d{2}\.\d{2}\.\d{4})/i)?.[1]
    return !!date && a.term?.includes(date)
  })
}

export function paymentDeadlines(facts: Fact[]) {
  // Правило, определяющее момент оплаты, остаётся в полном списке условий.
  return facts.filter(({ attributes: a }) => a?.category === 'Оплата' &&
    !/^(?:дата|день|момент)\s+(?:списания|зачисления|поступления|перечисления)(?:\s|$)/i.test(a.term || ''))
}

export function summaryRows(card: Card): SummaryRow[] {
  const price = card.groups.price
  const deadlines = card.groups.deadlines
  const terms = deadlines?.facts ?? []
  const contractEnd = terms.filter(isContractEnd)
  const payments = paymentDeadlines(terms)

  function row(label: string, facts: Fact[], key: 'amount' | 'term', category?: string): SummaryRow {
    const group = key === 'amount' ? 'price' : 'deadlines'
    const data = key === 'amount' ? price : deadlines
    const values = new Map<string, Fact>()
    for (const fact of facts) {
      const value = fact.attributes?.[key]
      if (value) values.set(value, fact)
    }
    if (values.size === 1) {
      const [value, fact] = Array.from(values)[0]
      const sources = evidenceFor(fact)
      return { label, group, category, value, source: sources.find(s => s.quote && valueRange(s.quote, value)) || sources[0] }
    }
    const review = data?.review_facts?.some(f => !category || f.attributes?.category === category)
    const value = values.size > 1 ? 'Несколько условий' : data?.status === 'error' ? 'Ошибка извлечения'
      : review ? 'Требует сверки' : key === 'amount' && facts.length ? 'Не указана' : 'Не найдено'
    return { label, value, group, category }
  }
  return [
    row('Стоимость', price?.facts ?? [], 'amount'),
    row('Окончание договора', contractEnd, 'term', 'Действие договора'),
    row('Срок оплаты', payments, 'term', 'Оплата'),
  ]
}

export function riskSummary(checks: Risk[] | null) {
  if (!checks?.length) return 'Проверить'
  const found = checks.filter(check => check.status === 'risk_found').length
  const unresolved = checks.filter(check => check.status === 'insufficient').length
  return `${found} из ${checks.length}` + (unresolved ? ` · без вывода — ${unresolved}` : '')
}
