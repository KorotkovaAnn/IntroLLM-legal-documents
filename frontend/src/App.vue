<script setup lang="ts">
import { ref, shallowRef } from 'vue'
import { CircleHelp, FilePlus2, FileText, X } from 'lucide-vue-next'
import type { Contract } from './types'
import UploadView from './components/UploadView.vue'
import WorkspaceView from './components/WorkspaceView.vue'
import logo from './mark.svg'

const contract = shallowRef<Contract | null>(null)
const helpOpen = ref(false)
</script>

<template>
  <UApp>
    <div class="shell" :class="{ reading: contract }">
      <header class="topbar">
        <div class="brand flex items-center gap-2.5">
          <img :src="logo" alt="" width="34" height="34">
          <span>Пункт</span>
        </div>
        <div v-if="contract" class="file-title flex items-center gap-2.5 min-w-0">
          <FileText :size="17" class="shrink-0 text-muted" />
          <h1 class="truncate" :title="contract.filename">{{ contract.filename }}</h1>
          <UBadge color="neutral" variant="subtle" class="whitespace-nowrap">{{ contract.procurement_regime }}</UBadge>
        </div>
        <span v-else class="brand-sub">Анализатор договоров</span>
        <div class="ml-auto flex shrink-0 items-center gap-2">
          <UButton v-if="contract" color="neutral" variant="outline" aria-label="Загрузить другой договор"
            class="change-document" @click="contract = null">
            <FilePlus2 :size="16" /><span>Другой договор</span>
          </UButton>
          <UButton color="neutral" variant="ghost" aria-label="Как это работает" class="help-button"
            @click="helpOpen = true">
            <CircleHelp :size="17" /><span v-if="!contract">Как это работает</span>
          </UButton>
        </div>
      </header>

      <WorkspaceView v-if="contract" :key="contract.document_id" :contract="contract" />
      <UploadView v-else @loaded="contract = $event" />

      <UModal v-model:open="helpOpen" title="Как это работает" :close="false"
        description="Загрузка, проверка условий и поиск по договору">
        <template #content>
          <div class="p-6 sm:p-8">
            <div class="mb-5 flex items-center justify-between gap-3">
              <h2 class="text-xl font-bold">Как это работает</h2>
              <UButton variant="ghost" color="neutral" aria-label="Закрыть" @click="helpOpen = false"><X :size="19" /></UButton>
            </div>
            <ol class="guide">
              <li><b>Откройте договор</b>Нажмите «Протестировать на готовом примере», чтобы открыть обезличенный контракт по 44-ФЗ с готовой карточкой и рисками. Для своего договора выберите режим закупки и файл. В PDF страницы без текстового слоя будут пропущены.</li>
              <li><b>Откройте карточку или риски</b>Запустите извлечение условий или проверку рисков. Обе функции доступны сразу после загрузки.</li>
              <li><b>Сверьте условия с договором</b>Сроки и суммы подсвечены синим, источники выявленных рисков — красным. Жёлтые отметки требуют сверки. Нажмите на подсветку, чтобы открыть подробности.</li>
              <li><b>Выделите фрагмент текста</b>Можно попросить объяснение, задать свой вопрос или посмотреть, какие проверки рисков ссылаются на выбранные пункты. Нажмите на ссылку в ответе, чтобы вернуться к цитате.</li>
            </ol>
            <p class="mt-5 border-t border-default pt-4 text-sm text-muted">При смене договора история чата и результаты проверки рисков сбрасываются. Сохранённая карточка появится при повторной загрузке того же текста.</p>
          </div>
        </template>
      </UModal>
    </div>
  </UApp>
</template>
