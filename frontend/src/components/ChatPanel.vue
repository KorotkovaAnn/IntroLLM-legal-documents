<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import {
  ArrowUp, ArrowUpRight, ChevronDown, ChevronsDownUp, ListTree, MessagesSquare, Quote, Search, X,
} from 'lucide-vue-next'
import { ask, errorMessage } from '../api'
import { questionWithContext } from '../document'
import type { Contract, Passage, Turn } from '../types'
import { chatTopics, explainPrompt } from '../grouping'
import ChatResponse from './ChatResponse.vue'

const props = defineProps<{ contract: Contract; visible: boolean }>()
const turns = ref<Turn[]>([])
const question = ref('')
const passage = ref<Passage>()
const busy = ref(false)
const input = ref<HTMLTextAreaElement>()
const log = ref<HTMLElement>()
const controller = new AbortController()
const suggestions = [
  'Кто стороны договора?',
  'В какой срок заказчик должен произвести оплату?',
  'Какая неустойка предусмотрена за просрочку?',
]
const remaining = computed(() => 4000 - questionWithContext(question.value.trim(), passage.value).length)
const canSend = computed(() => !!question.value.trim() && remaining.value >= 0 && !busy.value)
const byTopic = ref(false)
const search = ref('')
const topics = computed(() => chatTopics(turns.value, search.value))
const opened = ref(new Set<string>())
const selected = ref<number>()
let chatScroll = 0

onBeforeUnmount(() => controller.abort())

function toggleTopics() {
  if (log.value && !byTopic.value) chatScroll = log.value.scrollTop
  byTopic.value = !byTopic.value
  nextTick(() => {
    if (log.value) log.value.scrollTop = byTopic.value ? 0 : chatScroll
  })
}

function toggleGroup(title: string) {
  if (opened.value.has(title)) opened.value.delete(title)
  else opened.value.add(title)
}

watch(search, () => {
  selected.value = undefined
  opened.value = new Set(search.value.trim() ? topics.value.map(t => t.title) : [])
  if (log.value) log.value.scrollTop = 0
})

async function selectQuestion(index: number, event: MouseEvent) {
  const row = (event.currentTarget as HTMLElement).parentElement!
  selected.value = selected.value === index ? undefined : index
  await nextTick()
  if (selected.value !== undefined && log.value) {
    const bounds = row.getBoundingClientRect()
    const area = log.value.getBoundingClientRect()
    if (bounds.top < area.top || bounds.bottom > area.bottom) row.scrollIntoView({ block: 'start' })
  }
}

function scrollToTurn() {
  nextTick(() => {
    if (byTopic.value) return
    const last = log.value?.querySelector<HTMLElement>('.chat-turn:last-child')
    if (last && log.value) log.value.scrollTop = last.offsetTop
  })
}

let unread = false
watch(() => props.visible, visible => {
  if (visible && unread) {
    scrollToTurn()
    unread = false
  }
})

async function send() {
  if (!canSend.value) return
  byTopic.value = false
  selected.value = undefined
  search.value = ''
  const text = question.value.trim()
  const prompt = questionWithContext(text, passage.value)
  busy.value = true
  turns.value.push({ question: text, passage: passage.value })
  const turn = turns.value.at(-1)!
  question.value = ''
  passage.value = undefined
  scrollToTurn()
  try {
    turn.answer = await ask(props.contract.document_id, prompt, turns.value, controller.signal)
  } catch (reason) {
    if (controller.signal.aborted) return
    turn.error = errorMessage(reason)
    if (!question.value && !passage.value) {
      question.value = text
      passage.value = turn.passage
    }
  } finally {
    busy.value = false
    unread = !props.visible
    if (props.visible) scrollToTurn()
  }
}

function handleEnter(event: KeyboardEvent) {
  if (event.shiftKey || event.isComposing) return
  event.preventDefault()
  send()
}

function useSuggestion(text: string) {
  question.value = text
  input.value?.focus()
}

function attach(selection: Passage, explain: boolean) {
  passage.value = selection
  if (explain) {
    if (!question.value.trim()) {
      question.value = explainPrompt
      if (canSend.value) send()
    } else {
      question.value = explainPrompt + '\n' + question.value
    }
  }
  nextTick(() => input.value?.focus())
}
defineExpose({ attach })
</script>

<template>
  <div class="panel chat">
    <div class="chat-header">
      <MessagesSquare :size="17" />
      <h2>Чат по договору</h2>
      <button v-if="turns.length" class="topics-switch" :aria-pressed="byTopic" @click="toggleTopics">
        <MessagesSquare v-if="byTopic" :size="15" /><ListTree v-else :size="15" />
        {{ byTopic ? 'К переписке' : 'По темам' }}<b v-if="!byTopic" class="counter">{{ turns.length }}</b>
      </button>
    </div>
    <p v-if="contract.index_notice" class="warning chat-warning">{{ contract.index_notice }}</p>
    <div v-if="byTopic" class="topic-tools condition-search">
      <label>
        <Search :size="15" />
        <input v-model="search" type="search" placeholder="Поиск по вопросам и ответам" aria-label="Поиск по вопросам и ответам" />
      </label>
      <button v-if="opened.size" aria-label="Свернуть все темы" title="Свернуть все темы" @click="opened.clear(); selected = undefined">
        <ChevronsDownUp :size="17" />
      </button>
    </div>
    <div ref="log" class="chat-log" :class="{ 'topic-list': byTopic }" :role="byTopic ? 'region' : 'log'"
      :aria-label="byTopic ? 'Вопросы по темам' : 'Переписка'" :aria-live="byTopic ? 'off' : 'polite'">
      <div v-if="!turns.length" class="chat-empty">
        <span class="chat-icon"><Quote :size="23" /></span>
        <h2>{{ passage ? 'Что уточнить по фрагменту?' : 'Что вас интересует?' }}</h2>
        <p>{{ passage ? 'Выбранный текст уже прикреплён к вопросу.' : 'Спросите о договоре или выделите фрагмент в тексте, чтобы обсудить его отдельно.' }}</p>
        <button v-for="sample in passage ? ['Что это означает для заказчика?', 'Какие обязательства возникают у сторон?'] : suggestions"
          :key="sample" @click="useSuggestion(sample)">
          {{ sample }}<ArrowUpRight :size="16" class="shrink-0" />
        </button>
      </div>
      <template v-else-if="byTopic">
        <p v-if="!topics.length" class="condition-empty" role="status">Совпадений в переписке нет</p>
        <div v-for="topic in topics" :key="topic.title" class="condition-bucket">
          <button class="condition-heading" :aria-expanded="opened.has(topic.title)" @click="toggleGroup(topic.title)">
            <ChevronDown :size="15" />
            <span>{{ topic.title }}</span>
            <b class="counter">{{ topic.rows.length }}</b>
          </button>
          <template v-if="opened.has(topic.title)">
            <div v-for="{ turn, index } in topic.rows" :key="index" class="condition-row">
              <button class="condition-summary" :aria-expanded="selected === index" @click="selectQuestion(index, $event)">
                <span class="question-index">{{ index + 1 }}</span>
                <span class="condition-lines">
                  <strong>{{ turn.question }}</strong>
                  <span v-if="turn.passage">{{ turn.passage.label }}</span>
                  <span v-if="turn.error" class="caution">Ошибка ответа</span>
                </span>
                <ChevronDown :size="14" />
              </button>
              <div v-if="selected === index" class="topic-answer">
                <blockquote v-if="turn.passage" class="excerpt-preview">{{ turn.passage.text }}</blockquote>
                <ChatResponse :turn="turn" :latest="index === turns.length - 1" @suggest="useSuggestion" />
              </div>
            </div>
          </template>
        </div>
      </template>
      <template v-else>
        <section v-for="(turn, i) in turns" :key="i" class="chat-turn">
          <h3><span v-if="turn.passage" class="attached-quote" :title="turn.passage.text">{{ turn.passage.label }} · {{ turn.passage.text }}</span>{{ turn.question }}</h3>
          <ChatResponse :turn="turn" :latest="i === turns.length - 1" @suggest="useSuggestion" />
        </section>
      </template>
    </div>
    <form class="composer" @submit.prevent="send">
      <aside v-if="passage" class="excerpt-preview">
        <UButton aria-label="Убрать фрагмент" size="xs" color="neutral" variant="ghost" @click="passage = undefined"><X :size="14" /></UButton>
        <b>{{ passage.label }}</b>
        <blockquote :title="passage.text">{{ passage.text }}</blockquote>
      </aside>
      <div>
        <textarea ref="input" v-model="question" aria-label="Вопрос по договору" rows="2" required maxlength="4000"
          :placeholder="passage ? 'Спросите об этом фрагменте…' : 'Задайте вопрос по договору…'" @keydown.enter="handleEnter"></textarea>
        <UButton type="submit" square aria-label="Отправить" :disabled="!canSend">
          <ArrowUp :size="19" />
        </UButton>
      </div>
      <p v-if="remaining < 0" class="error-note" role="alert">Сократите вопрос или выделенный текст на {{ -remaining }} симв. Лимит — 4000.</p>
      <p v-else>Проверяйте ответы по цитатам из договора</p>
    </form>
  </div>
</template>
