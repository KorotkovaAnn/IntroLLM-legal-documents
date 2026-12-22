<script setup lang="ts">
import { computed, inject, nextTick, ref, watch } from 'vue'
import { CircleAlert, ChevronDown, ChevronsDownUp, Search, X } from 'lucide-vue-next'
import { conditionList, indexConditions, sharedTitle, type CompactGroup, type ConditionStatus } from '../conditions'
import { readerKey } from '../workspace'
import type { Fact, FieldGroup } from '../types'
import FactEntry from './FactEntry.vue'

const props = defineProps<{ groupKey: CompactGroup; group: FieldGroup }>()
const { clauses } = inject(readerKey)!
const root = ref<HTMLElement>()
const filters = ref<HTMLElement>()
const query = ref('')
const party = ref('')
const status = ref<ConditionStatus>('all')
const merge = ref(false)
const opened = ref(new Set<string>())
const selected = ref<number>()
const statuses = [
  { id: 'all', label: 'Все' },
  { id: 'confirmed', label: 'Подтверждено' },
  { id: 'review', label: 'Сверить' },
] as const
const items = computed(() => indexConditions(props.groupKey, props.group, clauses))
const parties = computed(() => [...new Set(items.value.map(item => item.party))].sort((a, b) => a.localeCompare(b, 'ru')))
const hasRepeats = computed(() => {
  const keys = items.value.map(item => item.shared).filter(Boolean)
  return new Set(keys).size < keys.length
})
const list = computed(() => conditionList(items.value, query.value, party.value, status.value, merge.value))

function collapse() {
  opened.value.clear()
  selected.value = undefined
}

function resetFilters() {
  query.value = ''
  party.value = ''
  status.value = 'all'
}

watch(() => props.group, () => {
  resetFilters()
  merge.value = false
  collapse()
})

function scrollToTop() {
  const panel = root.value?.closest('.panel-scroll')
  if (root.value && panel && root.value.getBoundingClientRect().top < panel.getBoundingClientRect().top) {
    root.value.scrollIntoView({ block: 'start' })
  }
}

watch([query, party, status, merge], ([text, side], [oldText, oldSide]) => {
  scrollToTop()
  selected.value = undefined
  const titles = list.value.buckets.map(b => b.title)
  if (text.trim() || side) opened.value = new Set(titles)
  else {
    if (oldText.trim() || oldSide) opened.value.clear()
    opened.value = new Set(titles.filter(title => opened.value.has(title) || title === sharedTitle))
  }
})

function toggle(title: string) {
  if (opened.value.has(title)) opened.value.delete(title)
  else opened.value.add(title)
}

function positionTarget(target: HTMLElement) {
  target.style.scrollMarginTop = (filters.value?.offsetHeight ?? 0) + 8 + 'px'
}

async function selectRow(id: number, event: MouseEvent) {
  const row = (event.currentTarget as HTMLElement).parentElement!
  selected.value = selected.value === id ? undefined : id
  await nextTick()
  const panel = root.value?.closest('.panel-scroll')
  if (!panel || !filters.value || selected.value === undefined) return
  const bounds = row.getBoundingClientRect()
  if (bounds.top < filters.value.getBoundingClientRect().bottom || bounds.bottom > panel.getBoundingClientRect().bottom) {
    positionTarget(row)
    row.scrollIntoView({ block: 'start' })
  }
}

// Переход из текста должен находить тот же объект даже после поиска или объединения.
async function reveal(fact?: Fact, category?: string) {
  const findBucket = () => list.value.buckets.find(bucket => fact
    ? bucket.rows.some(row => row.facts.includes(fact)) : bucket.title === category)
  if (!fact || !findBucket()) {
    resetFilters()
    if (!fact) merge.value = false
    await nextTick()
  }
  const bucket = findBucket()
  if (!bucket) return root.value
  opened.value.add(bucket.title)
  const row = fact && bucket.rows.find(row => row.facts.includes(fact))
  selected.value = row?.item.id
  await nextTick()
  const target = row ? root.value?.querySelector<HTMLElement>('[data-row="' + row.item.id + '"]')
    : root.value?.querySelectorAll<HTMLElement>('.condition-bucket')[list.value.buckets.indexOf(bucket)]
  if (target) positionTarget(target)
  return target
}
defineExpose({ groupKey: props.groupKey, reveal })
</script>

<template>
  <div ref="root" class="conditions">
    <div ref="filters" class="condition-filters">
      <div class="condition-search">
        <label>
          <Search :size="15" />
          <input v-model="query" type="search" aria-label="Поиск по условиям" placeholder="Поиск по условиям" />
        </label>
        <select v-if="parties.length > 1" v-model="party" aria-label="Сторона договора" :title="party || 'Все стороны'">
          <option value="">Все стороны</option>
          <option v-for="name in parties" :key="name" :value="name">{{ name }}</option>
        </select>
      </div>
      <div role="group" aria-label="Статус цитаты" class="condition-status">
        <button v-for="s in statuses" :key="s.id" :aria-pressed="status === s.id" :class="{ caution: s.id === 'review' }"
          :title="s.id === 'review' ? 'Цитаты требуют сверки с договором' : s.id === 'confirmed' ? 'Цитаты подтверждены в договоре' : 'Все записи'"
          @click="status = s.id">
          {{ s.label }} <b>{{ list.counts[s.id] }}</b>
        </button>
      </div>
      <div v-if="hasRepeats || opened.size || party || query || status !== 'all'" class="condition-actions">
        <label v-if="hasRepeats" title="Одинаковые сроки с одной и той же цитатой показывать вместе">
          <input v-model="merge" type="checkbox" />Объединить повторы<span v-if="merge"> · строк {{ list.size }}</span>
        </label>
        <button v-if="party || query || status !== 'all'" @click="resetFilters">
          <X :size="13" />Сбросить
        </button>
        <button v-if="opened.size" @click="scrollToTop(); collapse()">
          <ChevronsDownUp :size="14" />Свернуть все
        </button>
      </div>
    </div>

    <p v-if="!list.size" class="condition-empty" role="status">Нет условий с такими фильтрами</p>
    <div v-for="bucket in list.buckets" :key="bucket.title" class="condition-bucket">
      <button class="condition-heading" :aria-expanded="opened.has(bucket.title)" @click="toggle(bucket.title)">
        <ChevronDown :size="15" />
        <span>{{ bucket.title }}</span>
        <b class="counter">{{ bucket.rows.length }}</b>
        <b v-if="bucket.review" class="counter caution" :title="'Требуют сверки — ' + bucket.review">
          <CircleAlert :size="12" /><span class="sr-only">Требуют сверки </span>{{ bucket.review }}
        </b>
      </button>
      <template v-if="opened.has(bucket.title)">
        <div v-for="{ item, facts } in bucket.rows" :key="item.id" class="condition-row" :data-row="item.id">
          <button :aria-expanded="selected === item.id" class="condition-summary"
            @click="selectRow(item.id, $event)">
            <span class="condition-lines">
              <strong>{{ facts.length > 1 ? 'Общий срок × ' + facts.length : item.title }}</strong>
              <span v-if="item.detail">{{ item.detail }}</span>
            </span>
            <span v-if="item.number" class="condition-source">п. {{ item.number }}</span>
            <span v-if="item.review" class="caution" title="Требует сверки">
              <CircleAlert :size="14" /><span class="sr-only">Требует сверки</span>
            </span>
            <ChevronDown :size="14" />
          </button>
          <FactEntry v-if="selected === item.id" compact :group="groupKey" :fact="item.fact"
            :shared="facts.length > 1 ? facts : undefined" :review="item.review" />
        </div>
      </template>
    </div>
  </div>
</template>
