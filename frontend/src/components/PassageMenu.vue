<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'
import { MessageSquareText, ShieldCheck, Sparkles } from 'lucide-vue-next'
import { sourceLabel } from '../document'
import type { Clause, Passage, PassageAction } from '../types'

const props = defineProps<{ page?: HTMLElement; clauses: Clause[] }>()
const emit = defineEmits<{ action: [action: PassageAction, passage: Passage] }>()
const selection = shallowRef<Passage>()
const x = ref(0)
const y = ref(0)
let frame = 0

function update() {
  selection.value = undefined
  const native = window.getSelection()
  if (!props.page || !native?.rangeCount || native.isCollapsed) return
  const range = native.getRangeAt(0)
  if (!props.page.contains(range.commonAncestorContainer)) return
  const text = native.toString().trim()
  if (!text) return
  const bounds = range.getBoundingClientRect()
  if (!bounds.width && !bounds.height) return
  const first = range.getClientRects()[0] || bounds
  const pageRect = props.page.getBoundingClientRect()
  const items = Array.from(props.page.querySelectorAll('p[data-clause]')).filter(node => range.intersectsNode(node))
  const ids = items.map(node => node.getAttribute('data-clause')!)
  const clauses = props.clauses.filter(c => ids.includes(c.id))
  const label = clauses.length > 1 ? sourceLabel(clauses[0]) + ' — ' + sourceLabel(clauses.at(-1)) : sourceLabel(clauses[0])
  const width = Math.min(380, window.innerWidth - 16)
  const center = Math.max(pageRect.left, first.left) + first.width / 2
  x.value = Math.max(8, Math.min(window.innerWidth - width - 8, center - width / 2))
  y.value = Math.min(window.innerHeight - 64, Math.max(8, first.top > 65 ? first.top - 56 : first.bottom + 8))
  selection.value = { ids, text, label }
}

function schedule() {
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(update)
}

function hide() {
  cancelAnimationFrame(frame)
  selection.value = undefined
}

function act(action: PassageAction) {
  if (selection.value) emit('action', action, selection.value)
  window.getSelection()?.removeAllRanges()
  hide()
}

function escape(event: KeyboardEvent) {
  if (event.key === 'Escape') hide()
}

onMounted(() => {
  document.addEventListener('selectionchange', schedule)
  document.addEventListener('keydown', escape)
  window.addEventListener('scroll', hide, true)
  window.addEventListener('resize', hide)
})
onBeforeUnmount(() => {
  hide()
  document.removeEventListener('selectionchange', schedule)
  document.removeEventListener('keydown', escape)
  window.removeEventListener('scroll', hide, true)
  window.removeEventListener('resize', hide)
})
</script>

<template>
  <div v-if="selection" class="passage-menu" role="group" aria-label="Действия с фрагментом"
    :style="{ left: x + 'px', top: y + 'px' }" @mousedown.prevent>
    <button @click="act('explain')"><Sparkles :size="15" />Объяснить</button>
    <button title="Проверить риски договора и показать связанные пункты" @click="act('risks')"><ShieldCheck :size="15" />Проверить риски</button>
    <button @click="act('ask')"><MessageSquareText :size="15" />Спросить у ИИ</button>
  </div>
</template>
