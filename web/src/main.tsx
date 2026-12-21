import '@fontsource-variable/instrument-sans'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { start } from './store'
import './style.css'

createRoot(document.getElementById('root')!).render(<App />)
void start()
