'use client'

import { useEffect, useState } from 'react'

type ApiUser = {
  id: string
  email: string | null
  firstName: string | null
  lastName: string | null
  imageUrl: string | null
  createdAt: string | number
  updatedAt: string | number
  sessionId: string | null
}

export default function UserInfo() {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [user, setUser] = useState<ApiUser | null>(null)
  const [syncMsg, setSyncMsg] = useState<string | null>(null)

  useEffect(() => {
    let mounted = true
    ;(async () => {
      try {
        setLoading(true)
        setError(null)
        const res = await fetch('/api/user', { cache: 'no-store' })
        if (!res.ok) {
          const text = await res.text()
          throw new Error(text || `Request failed: ${res.status}`)
        }
        const data = await res.json()
        if (mounted) setUser(data.user as ApiUser)
        // Sync to Supabase
        const syncRes = await fetch('/api/sync-user', { method: 'POST' })
        if (syncRes.ok) setSyncMsg('Synced to Supabase')
        else setSyncMsg('Sync skipped or failed')
      } catch (e: unknown) {
        if (mounted) setError(e instanceof Error ? e.message : String(e))
      } finally {
        if (mounted) setLoading(false)
      }
    })()
    return () => {
      mounted = false
    }
  }, [])

  return (
    <div style={{ border: '1px solid rgba(0,0,0,0.1)', borderRadius: 12, padding: 12, marginBottom: 16 }}>
      <div style={{ fontWeight: 600, marginBottom: 8 }}>Signed-in User</div>
      {loading && <div style={{ opacity: 0.7 }}>Loading…</div>}
      {!loading && error && (
        <div style={{ color: '#c0392b' }}>Error: {error}</div>
      )}
      {!loading && !error && user && (
        <div style={{ fontSize: 14, lineHeight: 1.5 }}>
          <div><strong>ID:</strong> {user.id}</div>
          <div><strong>Email:</strong> {user.email ?? '—'}</div>
          <div><strong>Name:</strong> {[user.firstName, user.lastName].filter(Boolean).join(' ') || '—'}</div>
          <div><strong>Session:</strong> {user.sessionId ?? '—'}</div>
          {syncMsg && <div style={{ marginTop: 6, fontSize: 12, opacity: 0.8 }}>{syncMsg}</div>}
        </div>
      )}
      {!loading && !error && !user && (
        <div style={{ opacity: 0.7 }}>No user (are you signed in?)</div>
      )}
    </div>
  )
}
