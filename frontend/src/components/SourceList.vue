<script setup lang="ts">
import { computed, inject, ref, watch } from 'vue'
import { ArrowUpRight, ChevronDown, ChevronLeft, ChevronRight, ExternalLink, Quote } from 'lucide-vue-next'
import type { Evidence, Norm } from '../types'
import { sourceLabel } from '../document'
import { readerKey } from '../workspace'

type Source = Evidence & { review?: boolean }
const props = defineProps<{ items: (Source | Norm)[]; label?: string; review?: boolean; expanded?: boolean; pageSize?: number }>()
const reader = inject(readerKey)!
const offset = ref(0)
const size = computed(() => props.pageSize || props.items.length)
const visible = computed(() => props.items.slice(offset.value, offset.value + size.value))
watch(() => props.items, () => { offset.value = 0 })

function labelFor(item: Source) {
  const clause = reader.clauses.get(item.clause_id ?? '')
  if (!clause && (item.review || props.review) && item.clause_id && /^\d+(?:\.\d+)*$/.test(item.clause_id)) {
    return 'Пункт ' + item.clause_id + ' не распознан отдельно · Открыть текст'
  }
  return sourceLabel(clause)
}
</script>

<template>
  <details v-if="items.length" class="source-list" :open="expanded">
    <summary class="flex items-center gap-1.5">
      <Quote :size="13" />{{ label || 'Цитаты' }} · {{ items.length }}<ChevronDown class="chevron" :size="13" />
    </summary>
    <div v-if="items.length > size" class="quote-pages">
      <span aria-live="polite">{{ offset + 1 }}–{{ offset + visible.length }} из {{ items.length }}</span>
      <button aria-label="Предыдущие цитаты" :disabled="!offset" @click="offset -= size"><ChevronLeft :size="16" /></button>
      <button aria-label="Следующие цитаты" :disabled="offset + size >= items.length" @click="offset += size"><ChevronRight :size="16" /></button>
    </div>
    <template v-for="(item, i) in visible" :key="offset + i">
      <a v-if="'norm_id' in item" class="evidence" :href="/^https?:\/\//i.test(item.source_url) ? item.source_url : undefined"
        target="_blank" rel="noopener noreferrer">
        <b>{{ item.act }} · {{ item.citation }} <ExternalLink :size="13" /></b>
        <span>Ред. {{ item.edition_date }}</span>
        <span>{{ item.quote }}</span>
      </a>
      <button v-else class="evidence" @click="reader.open(item, item.review || review)">
        <b>{{ labelFor(item) }} <ArrowUpRight :size="14" /></b>
        <small v-if="item.review || review" class="caution"> · Сверить</small>
        <span v-if="item.quote">{{ (item.review || review) && !Number.isInteger(item.start) ? 'Цитата модели* ' : '' }}«{{ item.quote }}»</span>
      </button>
    </template>
  </details>
</template>
