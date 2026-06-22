import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import './styles/index.css'
import './styles/dyslexia.css'

if (import.meta.env.DEV) {
  const CLIENT_LOG_URL = import.meta.env?.VITE_CLIENT_LOG_URL || 'http://127.0.0.1:8001/api/client-log'

  const toText = (value) => {
    if (typeof value === 'string') return value
    try {
      return JSON.stringify(value)
    } catch {
      return String(value)
    }
  }

  const relayLog = (level, args) => {
    const payload = {
      level,
      message: args.map(toText).join(' '),
      path: window.location.pathname,
      timestamp: new Date().toISOString(),
    }

    // Fire-and-forget relay to print browser logs in backend IDE terminal.
    fetch(CLIENT_LOG_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      keepalive: true,
    }).catch(() => {})
  }

  ;['info', 'warn', 'error'].forEach((level) => {
    const original = console[level].bind(console)
    console[level] = (...args) => {
      original(...args)
      relayLog(level, args)
    }
  })
}

// Restore dyslexia mode from saved preferences before first render
try {
  const prefs = JSON.parse(localStorage.getItem('accessnav_prefs') || '{}')
  if (prefs.dyslexiaFont) document.body.classList.add('dyslexia-mode')
} catch {}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
