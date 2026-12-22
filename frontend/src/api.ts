import type { Answer, Card, Contract, Regime, Risk, Turn } from './types'
import { historyFor } from './document.ts'

async function post<T>(path: string, signal: AbortSignal, body?: FormData | string): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      method: 'POST', signal, body,
      headers: typeof body === 'string' ? { 'Content-Type': 'application/json' } : undefined,
    })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Нет связи с сервером. Проверьте подключение и повторите попытку.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === 'string'
      ? data.detail
      : 'Сервер не смог обработать запрос. Повторите попытку.')
  }
  return data
}

export function analyze(file: File, regime: Regime, signal: AbortSignal) {
  const body = new FormData()
  body.append('file', file)
  body.append('procurement_regime', regime)
  return post<Contract>('/analyze', signal, body)
}

export function openDemo(signal: AbortSignal) {
  return post<Contract>('/documents/demo', signal)
}

export function extract(id: string, signal: AbortSignal) {
  return post<Card>(`/documents/${id}/fields`, signal)
}

export async function checkRisks(id: string, signal: AbortSignal) {
  const data = await post<{ checks: Risk[] }>(`/documents/${id}/risks`, signal)
  return data.checks
}

export function ask(id: string, question: string, turns: Turn[], signal: AbortSignal) {
  return post<Answer>('/ask', signal, JSON.stringify({
    document_id: id, question, history: historyFor(turns),
  }))
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Не удалось получить результат.'
}
