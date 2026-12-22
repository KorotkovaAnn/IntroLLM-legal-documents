import { normalizeQuery } from './document.ts'
import { evidenceFor, isContractEnd, paymentDeadlines } from './insights.ts'
import type { Evidence, Fact, GroupKey } from './types.ts'

export type CardSource = Evidence & { review: boolean }

// Один и тот же фрагмент может подтверждать несколько записей. У каждой записи
// по-прежнему свой список, а в обзоре раздела одна позиция показывается один раз.
export function cardSources(facts: Fact[], reviewFacts: Fact[] = []): CardSource[] {
  const sources = new Map<string, CardSource>()
  const disputed = new Set(reviewFacts)
  for (const fact of facts) {
    const review = disputed.has(fact) || !!fact.review_reason
    for (const { clause_id, quote, start, end } of evidenceFor(fact)) {
      const key = JSON.stringify([clause_id, start, end, quote])
      if (sources.has(key) && review) continue
      sources.set(key, { clause_id, quote, start, end, review })
    }
  }
  return [...sources.values()]
}

function sentence(value?: string | null) {
  const text = value?.trim().replace(/\s+/g, ' ')
  if (!text) return ''
  return text[0].toUpperCase() + text.slice(1) + (/[.!?…]$/.test(text) ? '' : '.')
}

function unique(values: string[]) {
  return [...new Set(values.filter(Boolean))]
}

function paired(label: string, value?: string | null) {
  return value ? sentence(label + ' — ' + value) : ''
}

function excerpt(fact: Fact) {
  const quote = evidenceFor(fact).find(s => s.quote?.trim())?.quote
  const text = (quote || fact.value || '').trim().replace(/\s+/g, ' ')
  if (text.length <= 220) return text
  return text.slice(0, 217).replace(/\s+\S*$/, '') + '…'
}

function deadlineLine(fact: Fact, label?: string) {
  const a = fact.attributes
  if (!a?.term) return excerpt(fact)
  const term = normalizeQuery(a.term)
  const trigger = a.trigger?.trim()
  let period = a.term
  // Не повторяем отсчёт внутри срока и не подставляем событие из соседнего пункта.
  if (trigger && !term.includes(normalizeQuery(trigger))) {
    const quoted = evidenceFor(fact).map(s => normalizeQuery(s.quote || ''))
    const bare = a.term.trim().replace(/\.$/, '')
    const link = ['', 'с ', 'со ', 'от ', 'после ', 'при '].find(prefix => {
      const phrase = normalizeQuery(bare + ' ' + prefix + trigger)
      return quoted.some(q => q.includes(phrase))
    })
    if (link !== undefined) period = bare + ' ' + link + trigger
  }
  return paired(label || a.action || a.category || 'Срок', period)
}

function briefFor(group: GroupKey, fact: Fact) {
  const a = fact.attributes
  if (!a) return excerpt(fact)
  switch (group) {
    case 'parties':
      return paired(a.role || 'Сторона', a.name || 'наименование не указано')
    case 'subject': {
      const title = a.goods ? 'Предмет поставки' : a.work ? 'Работы' : 'Услуги'
      const quantity = a.quantity ? [a.quantity, a.unit].filter(Boolean).join(' ') : ''
      return [paired(title, a.goods || a.work || a.services), paired('Количество', quantity),
        paired('Поставщик', a.supplier === 'Поставщик' ? null : a.supplier), paired('Исполнитель', a.provider || a.contractor),
        paired('Получатель', a.recipient), paired('Заказчик', a.customer)].filter(Boolean).join(' ')
    }
    case 'price':
      return [a.amount ? paired('Цена договора', a.amount) : 'Общая цена не указана.',
        a.vat && !a.amount?.includes(a.vat) ? (/ндс/i.test(a.vat) ? sentence(a.vat.replace(/^в том числе\s+/i, '')) : paired('НДС', a.vat)) : ''].filter(Boolean).join(' ')
    case 'deadlines':
      return deadlineLine(fact)
    case 'liability':
      return [sentence(a.breach), sentence(a.consequence && a.consequence.length < 190 ? a.consequence : a.amount_or_rate || a.consequence)].filter(Boolean).join(' ')
    case 'termination':
      return [sentence(a.method), paired('Уведомление', a.notice_period), paired('Основание', a.grounds)].filter(Boolean).join(' ')
    case 'jurisdiction':
      return [paired(a.kind === 'Суд' ? 'Суд' : 'До обращения в суд', a.rule), paired('Срок ответа', a.response_term)].filter(Boolean).join(' ')
  }
}

function keyDeadlines(facts: Fact[]) {
  const end = facts.filter(isContractEnd)
  const delivery = facts.filter(({ attributes: a }) => a?.category === 'Исполнение' &&
    /^(поставка|срок поставки|выполнение работ|оказание услуг|завершение работ)/i.test(a.action || ''))
  const payment = paymentDeadlines(facts)
  function line(label: string, entries: Fact[]) {
    const options = unique(entries.map(f => deadlineLine(f, label)))
    return options.length > 1 ? label + ' — несколько условий.' : options[0]
  }
  const actions = unique(delivery.map(f => f.attributes?.action || ''))
  return [line('Окончание договора', end), line(actions.length === 1 ? actions[0] : 'Исполнение', delivery),
    line('Оплата', payment)].filter(Boolean)
}

// Сводка целиком локальная. Проверенные и спорные сведения не смешиваем.
export function cardBrief(key: GroupKey, facts: Fact[], reviewFacts: Fact[] = [], shared = false) {
  const verified = facts.filter(f => !f.review_reason && !reviewFacts.includes(f))
  const used = verified.length ? verified : facts
  let lines: string[] = []
  if (key === 'deadlines' && used.length > 1) lines = shared ? [deadlineLine(used[0], 'Срок')] : keyDeadlines(used)
  if (key === 'termination' && used.length > 1) {
    const methods = unique(used.map(f => f.attributes?.method || ''))
    if (methods.length) lines = [paired('Способы расторжения', methods.map(method => method.toLowerCase()).join(', '))]
  }
  if (!lines.length) lines = unique(used.map(f => briefFor(key, f) || excerpt(f)))
  const text = lines.slice(0, 3).join(' ')
  return {
    text: text.length > 320 ? text.slice(0, 317).replace(/\s+\S*$/, '') + '…' : text,
    reviewOnly: !verified.length && !!facts.length,
    excluded: verified.length ? facts.length - verified.length : 0,
  }
}
