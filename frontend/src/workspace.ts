import { onBeforeUnmount, ref, shallowRef } from 'vue'
import type { InjectionKey } from 'vue'
import { errorMessage } from './api'
import type { Clause, Evidence } from './types'

export const readerKey: InjectionKey<{
  clauses: Map<string, Clause>
  open: (evidence: Evidence, review?: boolean) => void
}> = Symbol('reader')

// Компоненты документа размонтируются при его замене. Не переносим ответы в новый документ.
export function useAnalysis<T>(load: (signal: AbortSignal) => Promise<T>, initial: T | null = null) {
  const result = shallowRef<T | null>(initial)
  const pending = ref(false)
  const error = ref('')
  const controller = new AbortController()
  onBeforeUnmount(() => controller.abort())

  async function run() {
    if (pending.value) return
    pending.value = true
    error.value = ''
    try {
      result.value = await load(controller.signal)
    } catch (reason) {
      if (!controller.signal.aborted) error.value = errorMessage(reason)
    } finally {
      pending.value = false
    }
  }

  return { result, pending, error, run }
}
