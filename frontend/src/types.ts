export type Regime = '44-ФЗ' | '223-ФЗ'

export interface Clause {
  id: string
  number: string | null
  section: string | null
  start: number
  end: number
  text: string
}

export interface Evidence {
  clause_id?: string
  quote?: string
  start?: number
  end?: number
}

export interface Fact extends Evidence {
  value: string
  attributes?: Record<string, string | null>
  sources?: Evidence[]
  review_reason?: string
}

export const groupNames = {
  parties: 'Стороны',
  subject: 'Предмет',
  price: 'Цена',
  deadlines: 'Сроки',
  liability: 'Ответственность',
  termination: 'Условия расторжения',
  jurisdiction: 'Подсудность',
}

export type GroupKey = keyof typeof groupNames

export interface FieldGroup {
  status: 'found' | 'not_found' | 'partial' | 'unverified' | 'error'
  summary?: string
  facts: Fact[]
  review_facts?: Fact[]
}

export interface Card {
  groups: Partial<Record<GroupKey, FieldGroup>>
}

export interface Contract {
  document_id: string
  procurement_regime: Regime
  filename: string
  format: string
  clauses: Clause[]
  pages_without_text: number[]
  index_notice: string
  card: Card | null
  checks?: Risk[]
}

export interface Norm {
  act: string
  citation: string
  edition_date: string
  norm_id: string
  quote: string
  source_url: string
}

export interface Risk {
  risk_type: string
  status: 'risk_found' | 'not_found' | 'insufficient'
  issue_kind?: 'missing' | 'conflict' | 'references' | 'inconsistent' | 'technical' | null
  explanation: string
  sources: Evidence[]
  norms: Norm[]
  available_sources?: (Evidence | Norm)[]
  comparison?: {
    customer_terms: string
    counterparty_terms: string
    exceptions: string
    impact: string
  }
}

export interface Answer {
  complete: boolean
  parts: { text: string; sources: Evidence[] }[]
  notice: string
  related_sources?: Evidence[]
}

export interface Turn {
  question: string
  passage?: Passage
  answer?: Answer
  error?: string
}

export interface Passage {
  text: string
  label: string
  ids: string[]
}

export type PassageAction = 'explain' | 'risks' | 'ask'
