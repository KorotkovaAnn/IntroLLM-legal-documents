import { factBuckets, normalizeQuery } from './document.ts'
import { evidenceFor } from './insights.ts'
import type { Clause, Fact, FieldGroup, GroupKey } from './types.ts'

export type CompactGroup = 'deadlines' | 'liability' | 'termination'
export type ConditionStatus = 'all' | 'confirmed' | 'review'
export const sharedTitle = 'Совпадения по цитате'

export function isCompact(key: GroupKey): key is CompactGroup {
  return key === 'deadlines' || key === 'liability' || key === 'termination'
}

// Совпадение текста срока само по себе ничего не говорит о совпадении обязательств.
// Общими могут быть только детали записей с одинаковыми условиями и точными источниками.
function sharedKey(fact: Fact) {
  const sources = evidenceFor(fact)
  if (!fact.attributes?.term || !sources.length ||
      sources.some(s => !s.clause_id || !s.quote || !Number.isInteger(s.start) || !Number.isInteger(s.end))) return
  const fields = Object.entries(fact.attributes)
    .filter(([name]) => name !== 'action' && name !== 'category')
    .sort(([a], [b]) => a.localeCompare(b))
  return JSON.stringify([fields, sources.map(s => [s.clause_id, s.start, s.end, s.quote])])
}

export function indexConditions(key: CompactGroup, group: FieldGroup, clauses: Map<string, Clause>) {
  const disputed = new Set(group.review_facts)
  const facts = factBuckets(key, group).flatMap(bucket => bucket.facts.map(fact => ({ fact, bucket: bucket.title })))
  return facts.map(({ fact, bucket }, id) => {
    const a = fact.attributes ?? {}
    const review = disputed.has(fact) || !!fact.review_reason
    const sources = evidenceFor(fact)
    const numbers = sources.map(s => clauses.get(s.clause_id ?? '')?.number)
    const party = (key === 'termination' ? a.initiator : a.party) || 'Не указана'
    const [title, detail] = key === 'deadlines' ? [a.action, a.term]
      : key === 'liability' ? [a.breach, a.amount_or_rate || a.consequence]
        : [a.method, a.notice_period || a.grounds || a.effective]
    return {
      id, fact, review, party, bucket: bucket || 'Другие условия',
      title: title || fact.value || 'Условие', detail, number: numbers[0],
      search: normalizeQuery([fact.value, ...Object.values(a), ...numbers, ...sources.flatMap(s => [s.clause_id, s.quote])].join(' ')),
      shared: key === 'deadlines' && !review ? sharedKey(fact) : undefined,
    }
  })
}

type Condition = ReturnType<typeof indexConditions>[number]
export interface ConditionRow {
  item: Condition
  facts: Fact[]
}

export function conditionList(items: Condition[], query: string, party: string, status: ConditionStatus, merge: boolean) {
  const text = normalizeQuery(query)
  const matches = items.filter(item => (!party || item.party === party) && item.search.includes(text))
  const review = matches.filter(item => item.review).length
  const counts = { all: matches.length, confirmed: matches.length - review, review }
  const shared = new Map<string, ConditionRow>()
  const rows: ConditionRow[] = []
  for (const item of matches) {
    if (status !== 'all' && item.review !== (status === 'review')) continue
    const existing = item.shared && shared.get(item.shared)
    if (merge && existing) {
      existing.facts.push(item.fact)
      continue
    }
    const row = { item, facts: [item.fact] }
    rows.push(row)
    if (item.shared) shared.set(item.shared, row)
  }
  const buckets = new Map<string, ConditionRow[]>()
  for (const row of rows) {
    const title = row.facts.length > 1 ? sharedTitle : row.item.bucket
    if (!buckets.has(title)) buckets.set(title, [])
    buckets.get(title)!.push(row)
  }
  return {
    counts, size: rows.length,
    buckets: Array.from(buckets, ([title, rows]) => ({
      title, rows, review: rows.filter(row => row.item.review).length,
    })),
  }
}
