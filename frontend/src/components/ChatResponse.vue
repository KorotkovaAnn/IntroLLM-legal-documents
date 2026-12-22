<script setup lang="ts">
import { inject, onBeforeUnmount, ref } from 'vue'
import { ArrowUpRight, Check, Copy, LoaderCircle } from 'lucide-vue-next'
import { followUps, sourceLabel } from '../document'
import type { Answer, Evidence, Turn } from '../types'
import { readerKey } from '../workspace'
import SourceList from './SourceList.vue'

defineProps<{ turn: Turn; latest: boolean }>()
defineEmits<{ suggest: [text: string] }>()
const reader = inject(readerKey)!
const copied = ref(false)
const copyFailed = ref(false)
let timer: ReturnType<typeof setTimeout>
onBeforeUnmount(() => clearTimeout(timer))

function labelFor(source: Evidence) {
  return sourceLabel(reader.clauses.get(source.clause_id ?? ''))
}

async function copyAnswer(answer: Answer) {
  const text = answer.parts.map(part => {
    const labels = [...new Set(part.sources.map(labelFor))]
    return [part.text, labels.join(', ')].filter(Boolean).join('\n')
  })
  if (answer.notice) text.push(answer.notice)
  clearTimeout(timer)
  copied.value = copyFailed.value = false
  try {
    await navigator.clipboard.writeText(text.join('\n\n'))
    copied.value = true
  } catch {
    copyFailed.value = true
  }
  timer = setTimeout(() => { copied.value = copyFailed.value = false }, 2500)
}
</script>

<template>
  <div v-if="turn.answer" class="answer-content">
    <div v-for="(part, j) in turn.answer.parts" :key="j" class="answer">
      <p>{{ part.text }}</p>
      <div v-if="part.sources.length" class="chat-citations">
        <button v-for="(source, k) in part.sources" :key="k" class="evidence" :title="source.quote"
          @click="reader.open(source)">
          {{ labelFor(source) }}<ArrowUpRight :size="13" />
        </button>
      </div>
    </div>
    <p v-if="turn.answer.notice" class="warning whitespace-pre-line">{{ turn.answer.notice }}</p>
    <SourceList v-if="turn.answer.related_sources?.length" :items="turn.answer.related_sources"
      label="Найденные пункты договора" :expanded="!turn.answer.parts.length" />
    <button class="copy-answer" @click="copyAnswer(turn.answer)">
      <Check v-if="copied" :size="14" /><Copy v-else :size="14" />
      {{ copied ? 'Скопировано' : 'Скопировать ответ' }}
    </button>
    <p v-if="copyFailed" role="alert" class="error-note">Буфер обмена недоступен. Выделите текст и скопируйте вручную.</p>
    <div v-if="latest" class="follow-up">
      <p>Можно уточнить</p>
      <button v-for="sample in followUps(turn)" :key="sample" @click="$emit('suggest', sample)">
        {{ sample }}<ArrowUpRight :size="14" />
      </button>
    </div>
  </div>
  <p v-else-if="turn.error" role="alert" class="error-note">{{ turn.error }}</p>
  <p v-else class="flex items-center gap-2 text-sm text-muted" role="status">
    <LoaderCircle class="spin" :size="16" />Готовим ответ…
  </p>
</template>
