<script setup lang="ts">
import { computed } from 'vue'
import { AlertCircle, ChevronDown } from 'lucide-vue-next'
import type { Fact, GroupKey } from '../types'
import { groupNames } from '../types'
import QuoteBrief from './QuoteBrief.vue'

const props = defineProps<{ fact: Fact; group: GroupKey; compact?: boolean; shared?: Fact[]; review?: boolean }>()
const needsReview = computed(() => props.review || !!props.fact.review_reason)
const labels: Record<string, string> = {
  role: 'Сторона', name: 'Наименование', kind: 'Вид', goods: 'Товар', quantity: 'Количество',
  unit: 'Единица измерения', supplier: 'Поставщик', recipient: 'Получатель', work: 'Работы',
  site: 'Объект', result: 'Результат', contractor: 'Подрядчик', customer: 'Заказчик',
  services: 'Услуги', provider: 'Исполнитель', object_serviced: 'Объект обслуживания',
  amount: 'Цена договора', vat: 'НДС', category: 'Событие', action: 'Действие', party: 'Сторона',
  term: 'Срок', trigger: 'Отсчёт', day_type: 'Вид дней', breach: 'Нарушение',
  consequence: 'Последствие', amount_or_rate: 'Размер', basis: 'База расчёта',
  accrual: 'Начисление', limits: 'Оговорки', method: 'Способ прекращения', initiator: 'Инициатор',
  grounds: 'Основание', procedure: 'Порядок', notice_period: 'Уведомление', effective: 'Когда прекращается',
  consequences: 'Последствия', rule: 'Условие', response_term: 'Срок ответа',
}
const titleKey = computed(() => ({
  parties: 'role',
  subject: props.fact.attributes?.goods ? 'goods' : props.fact.attributes?.work ? 'work' : 'services',
  price: 'amount', deadlines: 'action', liability: 'breach', termination: 'method', jurisdiction: 'kind',
})[props.group])
const rows = computed(() => Object.entries(props.fact.attributes ?? {}).filter(([key, value]) => {
  if (key === titleKey.value || (props.shared && key === 'category')) return false
  return value || (props.group === 'parties' && key === 'name')
}))
const facts = computed(() => props.shared ?? [props.fact])
const reviewFacts = computed(() => needsReview.value ? facts.value : [])
</script>

<template>
  <div class="fact" :class="{ review: needsReview }">
    <QuoteBrief :group="group" :facts="facts" :review-facts="reviewFacts" :shared="!!shared" />
    <div v-if="needsReview && fact.review_reason" class="review-note">
      <AlertCircle :size="14" />{{ fact.review_reason }}
    </div>
    <details v-if="fact.attributes || fact.value" class="fact-fields">
      <summary>Подробности<ChevronDown :size="13" class="chevron" /></summary>
      <dl v-if="shared" class="shared-actions">
        <div v-for="(entry, i) in shared" :key="i">
          <dt>{{ entry.attributes?.category || 'Действие' }}</dt>
          <dd>{{ entry.attributes?.action || entry.value }}</dd>
        </div>
      </dl>
      <h5 v-else-if="fact.attributes && !compact">{{ fact.attributes[titleKey] || (group === 'price' ? 'Общая цена не указана' : groupNames[group]) }}</h5>
      <dl v-if="rows.length">
        <div v-for="[key, value] in rows" :key="key">
          <dt>{{ labels[key] ?? key }}</dt>
          <dd>{{ value || 'Не указано' }}</dd>
        </div>
      </dl>
      <p v-if="!fact.attributes">{{ fact.value }}</p>
    </details>
  </div>
</template>
