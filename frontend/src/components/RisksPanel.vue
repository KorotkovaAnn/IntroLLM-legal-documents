<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { X, AlertTriangle, ChevronDown, CircleCheck, CircleHelp, LoaderCircle, RefreshCw, ShieldCheck } from 'lucide-vue-next'
import { riskExplanation } from '../document'
import { riskGroups } from '../grouping'
import type { Contract, Passage, Risk } from '../types'
import type { useAnalysis } from '../workspace'
import SourceList from './SourceList.vue'

const props = defineProps<{ contract: Contract; analysis: ReturnType<typeof useAnalysis<Risk[]>> }>()
const { result: checks, pending, error, run } = props.analysis
const container = ref<HTMLElement>()
const groups = computed(() => riskGroups(checks.value ?? []))
const scope = ref<Passage>()
const related = computed(() => checks.value?.filter(check =>
  check.sources.some(source => scope.value?.ids.includes(source.clause_id || ''))) ?? [])

function expandResult(index: number) {
  const item = container.value?.querySelector<HTMLDetailsElement>('[data-risk="' + index + '"]')
  const group = item?.closest<HTMLDetailsElement>('.risk-group')
  if (group && item) {
    group.open = true
    item.open = true
  }
  return item
}

watch([checks, scope], () => {
  for (const check of related.value) expandResult(checks.value!.indexOf(check))
}, { flush: 'post' })

function inspect(passage?: Passage) {
  scope.value = passage
  if (container.value) container.value.scrollTop = 0
}

async function reveal(risk: Risk) {
  scope.value = undefined
  await nextTick()
  const item = expandResult(checks.value?.indexOf(risk) ?? -1)
  item?.scrollIntoView({ block: 'start' })
  item?.animate?.([{ background: '#ffebec' }, { background: 'transparent' }], 1300)
}
defineExpose({ inspect, reveal })
const labels = {
  risk_found: 'Риск выявлен', not_found: 'Признаков риска не выявлено', insufficient: 'Требуют проверки',
}
const issueLabels = {
  missing: 'Недостаточно данных',
  conflict: 'Противоречие в источниках', references: 'Требуется сверка цитат',
  inconsistent: 'Статус расходится с пояснением', technical: 'Ошибка проверки',
}
const statusIcon = { risk_found: AlertTriangle, not_found: CircleCheck, insufficient: CircleHelp }
const comparison = {
  customer_terms: 'Заказчик', counterparty_terms: 'Контрагент', exceptions: 'Исключения', impact: 'Последствия',
}
</script>

<template>
  <div ref="container" class="panel panel-scroll">
    <div class="panel-intro">
      <div class="flex items-center justify-between gap-2">
        <h2>Проверка рисков</h2>
        <UButton v-if="checks" variant="ghost" color="neutral" size="sm" :disabled="pending" @click="run">
          <RefreshCw :size="14" :class="{ spin: pending }" />Заново
        </UButton>
      </div>
      <template v-if="!checks">
        <p>Проверим три условия договора и сопоставим их с нормами для закупок по {{ contract.procurement_regime }}.</p>
        <UButton block size="lg" :disabled="pending" @click="run">
          <LoaderCircle v-if="pending" class="spin" :size="17" /><ShieldCheck v-else :size="17" />
          {{ pending ? 'Проверяем риски…' : 'Проверить риски' }}
        </UButton>
      </template>
      <p v-if="pending" role="status">Изучаем пункты договора и правовые нормы…</p>
      <p v-if="error" class="error-note" role="alert">{{ error }}</p>
    </div>

    <aside v-if="scope" class="excerpt-preview">
      <UButton aria-label="Снять выделение" size="xs" color="neutral" variant="ghost" @click="scope = undefined"><X :size="14" /></UButton>
      <b>{{ scope.label }}</b>
      <blockquote>{{ scope.text }}</blockquote>
      <p v-if="pending">Проверяем весь договор. Отметим выводы со ссылкой на выделенные пункты.</p>
      <p v-else-if="checks && related.length">Проверки со ссылками на выбранные пункты — {{ related.length }} из {{ checks.length }}. Ниже все результаты по договору.</p>
      <p v-else-if="checks">В результатах нет ссылок на эти пункты. Это не исключает других рисков. Ниже все проверки договора.</p>
    </aside>
    <ol v-if="!checks" class="risk-list">
      <li v-for="(risk, i) in ['Односторонний отказ', 'Автопролонгация', 'Несимметричная неустойка']" :key="risk">
        <span>{{ i + 1 }}</span>{{ risk }}
      </li>
    </ol>
    <p v-else-if="!checks.length" class="condition-empty">Нет результатов проверки</p>
    <div v-else class="risk-results">
      <details v-for="{ status, rows } in groups" :key="status" class="risk-group condition-bucket" open>
        <summary class="condition-heading">
          <ChevronDown :size="15" class="disclosure-arrow" />
          <span class="verdict" :class="status">
            <component :is="statusIcon[status]" :size="15" class="shrink-0" />
            {{ status === 'risk_found' && rows.length > 1 ? 'Выявленные риски' : labels[status] }}
          </span>
          <b class="counter">{{ rows.length }}</b>
        </summary>
        <details v-for="{ check, index } in rows" :key="check.risk_type" class="risk-item condition-row" :data-risk="index">
          <summary class="condition-summary">
            <span class="condition-lines">
              <strong>{{ check.risk_type }}</strong>
              <span v-if="check.issue_kind" class="caution">{{ issueLabels[check.issue_kind] }}</span>
              <span v-if="related.includes(check)" class="related-label">Ссылается на выбранный пункт</span>
            </span>
            <ChevronDown :size="15" />
          </summary>
          <div class="risk-detail">
            <p class="whitespace-pre-line">{{ riskExplanation(check) }}</p>
            <details v-if="check.comparison" class="comparison">
              <summary class="flex items-center gap-1">Сравнение условий<ChevronDown :size="14" class="chevron" /></summary>
              <dl>
                <div v-for="(name, key) in comparison" :key="key">
                  <dt>{{ name }}</dt><dd>{{ check.comparison[key] }}</dd>
                </div>
              </dl>
            </details>
            <SourceList :items="check.sources" label="Пункты договора" />
            <SourceList :items="check.norms" label="Правовые нормы" />
            <SourceList v-if="check.available_sources" :items="check.available_sources" label="Дополнительные материалы" />
          </div>
        </details>
      </details>
    </div>
  </div>
</template>
