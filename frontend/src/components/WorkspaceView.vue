<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, provide, reactive, ref, shallowRef } from 'vue'
import {
  AlertCircle, ArrowLeft, BookOpen, ClipboardList, List, Maximize2, MessagesSquare, Minimize2,
  PanelLeftClose, PanelLeftOpen, ShieldCheck, X,
} from 'lucide-vue-next'
import type { Contract, Evidence, Passage, PassageAction } from '../types'
import { extract, checkRisks } from '../api'
import { annotations, type Target } from '../insights'
import { readerKey, useAnalysis } from '../workspace'
import { sectionsOf } from '../document'
import DocumentReader from './DocumentReader.vue'
import FieldsPanel from './FieldsPanel.vue'
import RisksPanel from './RisksPanel.vue'
import ChatPanel from './ChatPanel.vue'

const props = defineProps<{ contract: Contract }>()
const fields = useAnalysis(signal => extract(props.contract.document_id, signal), props.contract.card)
const risks = useAnalysis(signal => checkRisks(props.contract.document_id, signal), props.contract.checks)
const clauses = new Map(props.contract.clauses.map(c => [c.id, c]))
const marks = computed(() => annotations(clauses, fields.result.value, risks.result.value))
const fieldsPanel = ref<InstanceType<typeof FieldsPanel>>()
const riskPanel = ref<InstanceType<typeof RisksPanel>>()
const chat = ref<InstanceType<typeof ChatPanel>>()
const expanded = reactive({ card: false, risks: false, chat: false })
const reader = ref<InstanceType<typeof DocumentReader>>()
const sections = sectionsOf(props.contract.clauses)
const activeSection = ref(0)
const toc = ref<HTMLElement>()
const collapsed = ref(false)
const mobileToc = ref(false)

const tabs = [
  { id: 'card', title: 'Карточка', icon: ClipboardList },
  { id: 'risks', title: 'Риски', icon: ShieldCheck },
  { id: 'chat', title: 'Чат', icon: MessagesSquare },
] as const
const panel = ref<(typeof tabs)[number]['id']>('card')
const widePanel = computed(() => expanded[panel.value])
const sizeLabel = computed(() => (widePanel.value ? 'Свернуть ' : 'Расширить ') +
  ({ card: 'карточку', risks: 'риски', chat: 'чат' })[panel.value])
const sourceOrigin = shallowRef<HTMLElement>()
const mobile = window.matchMedia('(max-width: 799px)')
const reading = ref(mobile.matches)
function resize() {
  reading.value = mobile.matches
  sourceOrigin.value = undefined
  mobileToc.value = false
}
mobile.addEventListener('change', resize)
onBeforeUnmount(() => mobile.removeEventListener('change', resize))
const returnTitle = computed(() => ({ card: 'К карточке', risks: 'К рискам', chat: 'К чату' })[panel.value])

function updateSection(index: number) {
  activeSection.value = index
  const link = toc.value?.querySelectorAll('button')[index]
  if (!link || !toc.value) return
  const { top, bottom } = link.getBoundingClientRect()
  const bounds = toc.value.getBoundingClientRect()
  if (top < bounds.top || bottom > bounds.bottom) link.scrollIntoView({ block: 'nearest' })
}

function navigate(index: number) {
  mobileToc.value = false
  reader.value?.toSection(index)
}

function open(evidence: Evidence, review = false) {
  sourceOrigin.value = document.activeElement instanceof HTMLElement ? document.activeElement : undefined
  reading.value = mobile.matches
  nextTick(() => reader.value?.toSource(evidence, review))
}

function returnToPanel() {
  reading.value = false
  nextTick(() => sourceOrigin.value?.focus({ preventScroll: true }))
}

function showPanel(id: typeof panel.value) {
  panel.value = id
  reading.value = false
  sourceOrigin.value = undefined
}

async function showRisks(passage?: Passage) {
  showPanel('risks')
  await nextTick()
  riskPanel.value?.inspect(passage)
  if (!risks.result.value) risks.run()
}

async function followMark(target: Target) {
  showPanel('risk' in target ? 'risks' : 'card')
  await nextTick()
  if ('risk' in target) riskPanel.value?.reveal(target.risk)
  else fieldsPanel.value?.reveal(target.group, target.fact)
}

async function handlePassage(action: PassageAction, passage: Passage) {
  if (action === 'risks') return showRisks(passage)
  showPanel('chat')
  await nextTick()
  chat.value?.attach(passage, action === 'explain')
}

provide(readerKey, { clauses, open })

const workspace = ref<HTMLElement>()
onMounted(() => workspace.value?.focus({ preventScroll: true }))
</script>

<template>
  <main ref="workspace" tabindex="-1" class="workspace" :class="{ collapsed: collapsed || widePanel, 'show-text': reading, 'wide-panel': widePanel }"
    :aria-label="contract.filename">
    <div v-if="contract.pages_without_text.length" class="page-warning" role="status">
      <AlertCircle :size="16" class="shrink-0" />
      Пропущены страницы без текстового слоя — {{ contract.pages_without_text.join(', ') }}.
    </div>
    <div class="workspace-grid">
      <aside class="contents">
        <div class="pane-head">
          <h2>Содержание</h2>
          <UButton variant="ghost" color="neutral" aria-label="Свернуть содержание" @click="collapsed = true">
            <PanelLeftClose :size="18" />
          </UButton>
        </div>
        <nav ref="toc" aria-label="Разделы договора" class="toc-links">
          <button v-for="(section, i) in sections" :key="i" :aria-current="activeSection === i ? 'location' : undefined"
            @click="navigate(i)">{{ section.title }}</button>
        </nav>
      </aside>

      <DocumentReader ref="reader" :sections="sections" :contract="contract" :marks="marks" @section="updateSection"
        @action="handlePassage" @follow="followMark">
        <UButton v-if="collapsed || widePanel" class="expand-toc" variant="ghost" color="neutral" aria-label="Развернуть содержание"
          @click="collapsed = false; expanded[panel] = false"><PanelLeftOpen :size="18" /></UButton>
        <UButton class="open-toc" variant="ghost" color="neutral" aria-label="Содержание"
          @click="mobileToc = true"><List :size="19" /></UButton>
        <UButton v-if="sourceOrigin" class="return-link" variant="soft" @click="returnToPanel">
          <ArrowLeft :size="14" />{{ returnTitle }}
        </UButton>
      </DocumentReader>

      <section class="analysis" aria-label="Анализ договора">
        <div class="panel-tabs" role="group" aria-label="Инструменты">
          <button class="text-tab" :aria-pressed="reading" @click="reading = true; sourceOrigin = undefined">
            <BookOpen :size="17" />Текст
          </button>
          <button v-for="tab in tabs" :key="tab.id" :class="{ selected: panel === tab.id }"
            :aria-pressed="panel === tab.id && !reading"
            @click="showPanel(tab.id)">
            <component :is="tab.icon" :size="17" />{{ tab.title }}
          </button>
          <button class="expand-panel" :title="sizeLabel" :aria-label="sizeLabel"
            @click="expanded[panel] = !widePanel">
            <Minimize2 v-if="widePanel" :size="16" /><Maximize2 v-else :size="16" />
          </button>
        </div>
        <FieldsPanel v-show="panel === 'card'" ref="fieldsPanel" :analysis="fields" :checks="risks.result.value"
          :checking="risks.pending.value" @risks="showRisks()" />
        <RisksPanel v-show="panel === 'risks'" ref="riskPanel" :contract="contract" :analysis="risks" />
        <ChatPanel v-show="panel === 'chat'" ref="chat" :contract="contract"
          :visible="panel === 'chat' && !reading" />
      </section>
    </div>

    <UModal v-model:open="mobileToc" title="Содержание" description="Разделы договора" :close="false">
      <template #content>
        <div class="pane-head">
          <h2>Содержание</h2>
          <UButton color="neutral" variant="ghost" aria-label="Закрыть" @click="mobileToc = false"><X :size="18" /></UButton>
        </div>
        <nav class="toc-links" aria-label="Разделы договора">
          <button v-for="(section, i) in sections" :key="i" :aria-current="activeSection === i ? 'location' : undefined"
            @click="navigate(i)">{{ section.title }}</button>
        </nav>
      </template>
    </UModal>
  </main>
</template>
