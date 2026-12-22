<script setup lang="ts">
import { computed, inject, nextTick, ref } from 'vue'
import {
  ArrowUpRight, CalendarDays, ChevronDown, ChevronRight, ShieldAlert, Banknote, FileCheck2, FileMinus, Gavel,
  ListChecks, LoaderCircle, RefreshCw, Scale, UsersRound,
} from 'lucide-vue-next'
import { riskSummary, summaryRows, type SummaryRow } from '../insights'
import { isCompact } from '../conditions'
import CompactFacts from './CompactFacts.vue'
import { readerKey, type useAnalysis } from '../workspace'
import { groupNames, type Card, type Fact, type Risk, type FieldGroup, type GroupKey } from '../types'
import FactEntry from './FactEntry.vue'
import QuoteBrief from './QuoteBrief.vue'

const props = defineProps<{
  analysis: ReturnType<typeof useAnalysis<Card>>
  checks: Risk[] | null
  checking: boolean
}>()
defineEmits<{ risks: [] }>()
const { result: card, pending, error, run } = props.analysis
const reader = inject(readerKey)!
const summary = computed(() => card.value ? summaryRows(card.value) : [])
const container = ref<HTMLElement>()
const lists = ref<InstanceType<typeof CompactFacts>[]>([])

async function reveal(key: GroupKey, fact?: Fact, category?: string) {
  const section = container.value?.querySelector<HTMLDetailsElement>(`[data-group="${key}"]`)
  if (!section) return
  section.open = true
  await nextTick()
  const list = lists.value.find(child => child.groupKey === key)
  let target: HTMLElement = section.querySelector('summary') ?? section
  if (list) {
    target = await list.reveal(fact, category) ?? target
  } else if (fact) {
    const records = section.querySelector<HTMLDetailsElement>('.field-records')
    if (records) records.open = true
    const index = groups.value.find(group => group.key === key)?.facts.indexOf(fact) ?? -1
    target = section.querySelectorAll<HTMLElement>('.fact')[index] ?? target
  }
  target.scrollIntoView({ block: list ? 'start' : 'center' })
  target.animate?.([{ background: '#ece9ff' }, { background: 'transparent' }], 1300)
}

function openRow(row: SummaryRow) {
  if (row.source) reader.open(row.source)
  else reveal(row.group, undefined, row.category)
}
defineExpose({ reveal })
const icons = {
  parties: UsersRound, subject: ListChecks, price: Banknote, deadlines: CalendarDays,
  liability: Scale, termination: FileMinus, jurisdiction: Gavel,
}
const groups = computed(() => (Object.keys(groupNames) as GroupKey[]).map(key => {
  const group = card.value?.groups[key]
  const facts = group ? [...group.facts, ...(group.review_facts ?? [])] : []
  return {
    key, name: groupNames[key], group, icon: icons[key],
    count: facts.length, facts,
  }
}))

function note(group: FieldGroup) {
  if (group.review_facts?.length) return '* Требуют сверки — ' + group.review_facts.length
  if (!group.review_facts && ['partial', 'unverified'].includes(group.status)) {
    return 'Извлеките заново, чтобы увидеть спорные записи.'
  }
  return group.summary || {
    found: 'Цитаты найдены в договоре', partial: 'Извлечена часть условий',
    not_found: 'Сведений в проверенных фрагментах нет', unverified: 'Цитаты не подтверждены',
    error: 'Не удалось получить ответ модели',
  }[group.status]
}
</script>

<template>
  <div ref="container" class="panel panel-scroll">
    <div class="panel-intro">
      <div class="flex items-center justify-between gap-2">
        <h2>Карточка договора</h2>
        <UButton v-if="card" variant="ghost" color="neutral" size="sm" :disabled="pending" @click="run">
          <RefreshCw :size="14" :class="{ spin: pending }" />Заново
        </UButton>
      </div>
      <template v-if="!card">
        <p>Соберите ключевые условия по семи разделам. У каждого условия можно открыть источник.</p>
        <UButton block size="lg" :disabled="pending" @click="run">
          <LoaderCircle v-if="pending" class="spin" :size="17" /><FileCheck2 v-else :size="17" />
          {{ pending ? 'Извлекаем сведения…' : 'Извлечь сведения' }}
        </UButton>
      </template>
      <p v-if="pending" role="status">Модель разбирает условия. Пока можно читать договор или открыть чат.</p>
      <p v-if="error" class="error-note" role="alert">{{ error }}</p>
    </div>
    <section v-if="card" class="quick-summary" aria-label="Главное по договору">
      <button v-for="row in summary" :key="row.label" :title="row.value" @click="openRow(row)">
        <component :is="icons[row.group]" :size="16" />
        <span>{{ row.label }}<strong>{{ row.value }}</strong></span>
        <ArrowUpRight v-if="row.source" :size="15" /><ChevronRight v-else :size="15" />
      </button>
      <button :class="{ 'has-risks': checks?.some(r => r.status === 'risk_found') }" @click="$emit('risks')">
        <ShieldAlert :size="16" />
        <span>{{ checks ? 'Выявлено рисков' : 'Риски договора' }}<strong>{{ checking ? 'Идёт проверка…' : riskSummary(checks) }}</strong></span>
        <ChevronRight :size="15" />
      </button>
    </section>
    <div v-for="entry in groups" :key="entry.key" class="field-group">
      <details :data-group="entry.key" :open="!!entry.group && entry.key === 'parties'">
        <summary class="group-title" :class="{ idle: !entry.group }">
          <component :is="entry.icon" :size="17" />
          <h3>{{ entry.name }}</h3>
          <span v-if="entry.group" class="counter" :class="{ caution: entry.group.status !== 'found' }">{{ entry.count }}</span>
          <ChevronDown :size="16" class="chevron" />
        </summary>
        <div class="group-body">
          <p v-if="!entry.group" class="group-note">{{ pending ? 'Ожидаем результат…' : 'Чтобы заполнить раздел, нажмите «Извлечь сведения».' }}</p>
          <template v-else>
            <p v-if="!entry.count || (!entry.group.review_facts && ['partial', 'unverified'].includes(entry.group.status))"
              class="group-note" :class="{ caution: entry.group.status !== 'found' }">{{ note(entry.group) }}</p>
            <QuoteBrief v-if="entry.count > 1 || (entry.count && isCompact(entry.key))" class="section-brief"
              :group="entry.key" :facts="entry.facts" :review-facts="entry.group.review_facts" />
            <CompactFacts v-if="entry.count && isCompact(entry.key)" ref="lists" :group="entry.group" :group-key="entry.key" />
            <details v-else-if="entry.count > 1" class="field-records">
              <summary>Отдельные записи · {{ entry.count }}<ChevronDown :size="14" class="chevron" /></summary>
              <FactEntry v-for="(fact, index) in entry.facts" :key="index" :fact="fact" :group="entry.key"
                :review="index >= entry.group.facts.length" />
            </details>
            <FactEntry v-else-if="entry.count" :fact="entry.facts[0]" :group="entry.key" :review="!entry.group.facts.length" />
          </template>
        </div>
      </details>
    </div>
  </div>
</template>
