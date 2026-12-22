import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import ui from '@nuxt/ui/vite'

const api = 'http://127.0.0.1:8000'

export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/static/' : '/',
  plugins: [vue(), ui({ colorMode: false, router: false, ui: { colors: { primary: 'indigo' } } })],
  server: {
    proxy: { '/analyze': api, '/documents': api, '/ask': api },
  },
}))
