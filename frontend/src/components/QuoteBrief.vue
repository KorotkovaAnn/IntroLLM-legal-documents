<script setup lang="ts">
import { computed } from 'vue'
import { AlignLeft } from 'lucide-vue-next'
import { cardBrief, cardSources } from '../cardSummary'
import type { Fact, GroupKey } from '../types'
import SourceList from './SourceList.vue'

const props = defineProps<{
  group: GroupKey
  facts: Fact[]
  reviewFacts?: Fact[]
  shared?: boolean
}>()
const brief = computed(() => cardBrief(props.group, props.facts, props.reviewFacts, props.shared))
const sources = computed(() => cardSources(props.facts, props.reviewFacts))
</script>

<template>
  <div class="quote-brief" :class="{ preliminary: brief.reviewOnly }">
    <div class="brief-label">
      <AlignLeft :size="14" />{{ brief.reviewOnly ? 'Предварительно · сверить' : 'Кратко' }}
    </div>
    <p v-if="brief.text">{{ brief.text }}</p>
    <p v-if="brief.excluded" class="brief-note">Вне сводки · требуют сверки — {{ brief.excluded }}</p>
    <SourceList v-if="sources.length" label="Все цитаты" :items="sources" :page-size="5" />
    <p v-else class="brief-note">Нет цитат для этого условия</p>
  </div>
</template>
