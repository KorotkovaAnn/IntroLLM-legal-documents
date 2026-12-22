<script setup lang="ts">
import { ref, onBeforeUnmount } from 'vue'
import { ArrowRight, ArrowUpFromLine, BookOpen, FileText, FileSearch, MessagesSquare, ShieldCheck, X, LoaderCircle } from 'lucide-vue-next'
import { analyze, errorMessage, openDemo } from '../api'
import { uploadProblem } from '../document'
import type { Contract, Regime } from '../types'

const emit = defineEmits<{ loaded: [contract: Contract] }>()
const regimes = [
  { id: '44-ФЗ', caption: 'Государственные закупки' },
  { id: '223-ФЗ', caption: 'Закупки отдельных видов юрлиц' },
] as const
const features = [
  { icon: FileSearch, name: 'Карточка договора', description: 'Стороны, цена, сроки и другие условия' },
  { icon: ShieldCheck, name: 'Проверка рисков', description: 'Спорные условия со ссылками на нормы' },
  { icon: MessagesSquare, name: 'Чат по договору', description: 'Ответы на вопросы с цитатами из текста' },
]

const regime = ref<Regime>()
const file = ref<File>()
const input = ref<HTMLInputElement>()
const choices = ref<HTMLFieldSetElement>()
const dragging = ref(false)
const busy = ref<'file' | 'demo'>()
const error = ref('')
const request = new AbortController()
onBeforeUnmount(() => request.abort())

async function submit(mode: 'file' | 'demo' = 'file') {
  if (busy.value) return
  if (mode === 'file' && (!file.value || !regime.value)) return
  busy.value = mode
  dragging.value = false
  error.value = ''
  try {
    const contract = mode === 'demo'
      ? await openDemo(request.signal)
      : await analyze(file.value!, regime.value!, request.signal)
    if (!request.signal.aborted) emit('loaded', contract)
  } catch (reason) {
    if (!request.signal.aborted) error.value = errorMessage(reason)
  } finally {
    busy.value = undefined
  }
}

function select(files: FileList | null) {
  dragging.value = false
  if (busy.value || !files?.length) return
  error.value = files.length > 1 ? 'Загрузите один договор.' : uploadProblem(files[0])
  file.value = error.value ? undefined : files[0]
  if (file.value && !regime.value) choices.value?.querySelector('input')?.focus()
  if (!error.value) submit()
}

function pick() {
  if (!input.value) return
  select(input.value.files)
  input.value.value = ''
}
</script>

<template>
  <main class="landing">
    <div class="landing-inner">
      <h1>Анализ договора</h1>
      <p class="subtitle">Загрузите свой договор или откройте готовый пример</p>
      <div class="upload-box">
        <fieldset ref="choices" :disabled="!!busy">
          <legend class="mb-3 text-sm font-bold">Режим закупки</legend>
          <div class="grid gap-3 sm:grid-cols-2">
            <label v-for="option in regimes" :key="option.id" class="regime" :class="{ chosen: regime === option.id }">
              <input v-model="regime" type="radio" name="regime" :value="option.id" @change="submit()">
              <span><strong>{{ option.id }}</strong><small>{{ option.caption }}</small></span>
            </label>
          </div>
        </fieldset>
        <input ref="input" type="file" accept=".doc,.docx,.pdf" hidden :disabled="!!busy" @change="pick">
        <div class="drop-area" :class="{ dragging, pending: file, busy }"
          @dragover.prevent="dragging = !busy"
          @dragleave.self="dragging = false"
          @drop.prevent="select($event.dataTransfer?.files ?? null)"
          @click="!busy && !file && input?.click()">
          <template v-if="file">
            <LoaderCircle v-if="busy === 'file'" class="spin text-primary" :size="36" />
            <FileText v-else class="text-primary" :size="36" />
            <strong class="mt-4 max-w-full wrap-anywhere">{{ file.name }}</strong>
            <p class="mt-1 mb-4 text-sm text-muted" role="status">
              {{ busy === 'file' ? 'Разбираем договор и готовим поиск…' : !regime ? 'Выберите режим закупки выше, чтобы открыть договор.' : '' }}
            </p>
            <UProgress v-if="busy === 'file'" aria-label="Подготовка договора" class="max-w-56" size="xs" />
            <div v-else class="flex flex-wrap justify-center gap-2">
              <UButton v-if="regime" :disabled="!!busy" @click.stop="submit()">Повторить</UButton>
              <UButton color="neutral" variant="outline" :disabled="!!busy" @click.stop="file = undefined; error = ''"><X :size="15" />Убрать файл</UButton>
            </div>
          </template>
          <template v-else>
            <div class="file-art" aria-hidden="true">
              <div class="sheet back"></div>
              <div class="sheet front"><i></i><i></i><i></i></div>
              <div class="upload-symbol"><ArrowUpFromLine :size="18" :stroke-width="2.4" /></div>
              <svg viewBox="0 0 100 80" fill="currentColor">
                <path d="M13 18q0 7 7 7-7 0-7 7 0-7-7-7 7 0 7-7M84 6q0 9 9 9-9 0-9 9 0-9-9-9 9 0 9-9"/>
                <circle cx="92" cy="33" r="2"/><circle cx="9" cy="53" r="2"/>
              </svg>
            </div>
            <h2>{{ dragging ? 'Отпустите файл' : 'Перетащите договор сюда' }}</h2>
            <p>DOC, DOCX или PDF с текстовым слоем · до 20 МБ</p>
            <UButton size="xl" class="choose-button" :disabled="!!busy" @click.stop="input?.click()">Выбрать файл</UButton>
          </template>
        </div>
        <button type="button" class="demo-button" :disabled="!!busy" :aria-busy="busy === 'demo'"
          aria-labelledby="demo-label" aria-describedby="demo-description" @click="submit('demo')">
          <span class="demo-icon">
            <LoaderCircle v-if="busy === 'demo'" class="spin" :size="19" />
            <BookOpen v-else :size="19" />
          </span>
          <span>
            <strong id="demo-label" aria-live="polite">{{ busy === 'demo' ? 'Открываем пример…' : 'Протестировать на готовом примере' }}</strong>
            <small id="demo-description">44-ФЗ · Поставка лекарств · Анализ уже готов</small>
          </span>
          <ArrowRight :size="17" />
        </button>
        <p v-if="error" class="error-note mt-4" role="alert">{{ error }}</p>
      </div>
      <ul class="features">
        <li v-for="feature in features" :key="feature.name">
          <component :is="feature.icon" :size="22" :stroke-width="1.8" />
          <h2>{{ feature.name }}</h2>
          <p>{{ feature.description }}</p>
        </li>
      </ul>
    </div>
  </main>
</template>
