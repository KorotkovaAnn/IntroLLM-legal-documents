<script setup lang="ts">
import { computed, nextTick, ref, shallowRef, watch } from 'vue'
import { ChevronDown, ChevronUp, Minus, Plus, Search, X } from 'lucide-vue-next'
import type { Clause, Contract, Evidence, Passage, PassageAction } from '../types'
import { colors, fragments, type Color, type Marks, type Target } from '../insights'
import PassageMenu from './PassageMenu.vue'
import { quoteRange, searchText, type sectionsOf } from '../document'

const props = defineProps<{ contract: Contract; sections: ReturnType<typeof sectionsOf>; marks: Map<string, Marks> }>()
const emit = defineEmits<{
  section: [index: number]
  action: [action: PassageAction, passage: Passage]
  follow: [target: Target]
}>()
const enabled = ref<Record<Color, boolean>>({ term: true, review: true, risk: true })
const present = computed(() => {
  const keys = new Set<Color>()
  for (const marks of props.marks.values()) {
    for (const mark of [...marks.ranges, ...marks.flags]) keys.add(mark.kind)
  }
  return (Object.keys(colors) as Color[]).filter(key => keys.has(key))
})

function pieces(clause: Clause) {
  const marks = props.marks.get(clause.id)
  const active = highlight.value?.id === clause.id ? highlight.value : undefined
  return fragments(clause.text, marks?.ranges.filter(range => enabled.value[range.kind]) ?? [], active)
}

function follow(target: Target) {
  if (!window.getSelection()?.toString().trim()) emit('follow', target)
}
const page = ref<HTMLElement>()
const scroll = ref<HTMLElement>()
const fontSize = ref(17)
const searchOpen = ref(false)
const input = ref<HTMLInputElement>()
const query = ref('')
const position = ref(0)
const matches = computed(() => searchText(props.contract.clauses, query.value))
const highlight = shallowRef<{ id: string; start: number; end: number }>()
const selectedId = ref<string>()

function activeSection() {
  if (!scroll.value || !page.value) return
  const top = scroll.value.getBoundingClientRect().top + 72
  const sections = page.value.children
  let index = 0
  while (sections[index + 1] && sections[index + 1].getBoundingClientRect().top <= top) index++
  if (scroll.value.scrollTop > 0 && scroll.value.scrollTop + scroll.value.clientHeight >= scroll.value.scrollHeight - 2) {
    index = sections.length - 1
  }
  emit('section', index)
}

function openSearch() {
  searchOpen.value = true
  nextTick(() => input.value?.focus())
}

function clear() {
  searchOpen.value = false
  query.value = ''
  highlight.value = undefined
  selectedId.value = undefined
}

async function reveal(id: string) {
  await nextTick()
  const clause = document.getElementById('clause-' + id)
  const target = clause?.querySelector('mark') || clause
  if (target) {
    target.scrollIntoView({ block: 'center', inline: 'nearest' })
    if (!searchOpen.value) clause?.focus({ preventScroll: true })
  }
}

function toSource(source: Evidence, review: boolean) {
  clear()
  const clause = props.contract.clauses.find(c => c.id === source.clause_id)
  if (!clause) {
    scroll.value?.scrollTo({ top: 0 })
    return
  }
  const range = quoteRange(clause, source, review)
  if (range) highlight.value = { id: clause.id, ...range }
  else selectedId.value = clause.id
  reveal(clause.id)
}

function toSection(index: number) {
  clear()
  page.value?.children[index]?.scrollIntoView({ block: 'start' })
}

function find(step: number) {
  if (!matches.value.length) {
    highlight.value = undefined
    return
  }
  position.value = (position.value + step + matches.value.length) % matches.value.length
  highlight.value = matches.value[position.value]
  selectedId.value = undefined
  reveal(highlight.value.id)
}

watch(query, () => {
  if (!searchOpen.value) return
  position.value = 0
  find(0)
})

defineExpose({ toSource, toSection })
</script>

<template>
  <section class="reader" aria-label="Текст договора" @keydown.esc="clear">
    <div class="reader-tools">
      <template v-if="searchOpen">
        <Search :size="17" class="shrink-0 text-muted" />
        <input ref="input" v-model="query" type="search" aria-label="Поиск по тексту" placeholder="Найти в договоре"
          class="min-w-0 grow" @keydown.enter.prevent="find($event.shiftKey ? -1 : 1)" @keydown.esc.prevent="clear">
        <span class="text-xs whitespace-nowrap text-muted" role="status">
          {{ matches.length ? (position + 1) + ' / ' + matches.length : query.trim() ? 'Нет совпадений' : '' }}
        </span>
        <UButton aria-label="Предыдущее совпадение" variant="ghost" color="neutral" :disabled="!matches.length" @click="find(-1)"><ChevronUp :size="17" /></UButton>
        <UButton aria-label="Следующее совпадение" variant="ghost" color="neutral" :disabled="!matches.length" @click="find(1)"><ChevronDown :size="17" /></UButton>
        <UButton aria-label="Закрыть поиск" variant="ghost" color="neutral" @click="clear"><X :size="17" /></UButton>
      </template>
      <template v-else>
        <slot />
        <h2 class="reader-title truncate">Текст договора</h2>
        <div class="ml-auto flex items-center gap-0.5">
          <UButton aria-label="Уменьшить шрифт" variant="ghost" color="neutral" :disabled="fontSize <= 14" @click="fontSize--"><Minus :size="15" /></UButton>
          <span class="text-sm font-semibold" aria-hidden="true">Аа</span>
          <UButton aria-label="Увеличить шрифт" variant="ghost" color="neutral" :disabled="fontSize >= 23" @click="fontSize++"><Plus :size="15" /></UButton>
        </div>
        <UButton v-if="highlight || selectedId" variant="ghost" color="neutral" aria-label="Снять подсветку цитаты"
          title="Снять подсветку цитаты" @click="clear"><X :size="16" /></UButton>
        <UButton aria-label="Найти в договоре" title="Найти в договоре" variant="ghost" color="neutral" @click="openSearch"><Search :size="17" /></UButton>
      </template>
    </div>
    <div v-if="present.length" class="legend-bar" role="group" aria-label="Подсветка в договоре">
      <button v-for="kind in present" :key="kind" :class="kind" :aria-pressed="enabled[kind]"
        :title="(enabled[kind] ? 'Скрыть' : 'Показать') + ' подсветку'" @click="enabled[kind] = !enabled[kind]">
        <i></i>{{ colors[kind] }}
      </button>
    </div>
    <div ref="scroll" class="reader-scroll" tabindex="0" @scroll.passive="activeSection">
      <article ref="page" class="paper" :style="{ fontSize: fontSize + 'px' }">
        <section v-for="(section, i) in sections" :key="i">
          <h2>{{ section.title }}</h2>
          <div v-for="clause in section.clauses" :key="clause.id" class="clause-line">
            <button v-if="enabled.review && marks.get(clause.id)?.flags.length" class="clause-flag"
              title="Сверить пункт с карточкой. Точную цитату не удалось подтвердить."
              aria-label="Сверить пункт с карточкой" @click="emit('follow', marks.get(clause.id)!.flags[0].target)"></button>
            <p :id="'clause-' + clause.id" :data-clause="clause.id" :class="{ 'selected-clause': selectedId === clause.id }"
              tabindex="-1" :aria-label="clause.number ? 'Пункт ' + clause.number : undefined"><template
                v-for="(part, n) in pieces(clause)" :key="n"><mark v-if="part.active">{{ part.text }}</mark><span
                v-else-if="part.annotation" role="button" tabindex="0" class="annotation" :class="part.annotation.kind"
                :title="part.annotation.title" @click="follow(part.annotation.target)"
                @keydown.enter.prevent="emit('follow', part.annotation.target)"
                @keydown.space.prevent="emit('follow', part.annotation.target)">{{ part.text }}</span><template
                v-else>{{ part.text }}</template></template></p>
          </div>
        </section>
      </article>
    </div>
    <PassageMenu :page="page" :clauses="contract.clauses"
      @action="(action, passage) => emit('action', action, passage)" />
  </section>
</template>
