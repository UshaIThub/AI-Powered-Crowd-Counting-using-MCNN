import { NextResponse } from 'next/server'
import { auth, clerkClient } from '@clerk/nextjs/server'

function generateRequestId(req: Request) {
  const rid = req.headers.get('x-request-id')
  return rid || `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

export async function GET(req: Request) {
  const startedAt = Date.now()
  const requestId = generateRequestId(req)
  const ip = req.headers.get('x-forwarded-for') || req.headers.get('x-real-ip') || 'unknown'

  try {
    console.info(JSON.stringify({
      event: 'user_api_request_start',
      ts: new Date().toISOString(),
      requestId,
      method: req.method,
      path: '/api/user',
      ip,
    }))

    const { userId, sessionId } = await auth()
    if (!userId) {
      console.warn(JSON.stringify({
        event: 'user_api_unauthorized',
        ts: new Date().toISOString(),
        requestId,
        ip,
        durationMs: Date.now() - startedAt,
      }))
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 })
    }

    const client = await clerkClient()
    const user = await client.users.getUser(userId)

    const payload = {
      id: user.id,
      email: user.emailAddresses?.[0]?.emailAddress ?? null,
      firstName: user.firstName ?? null,
      lastName: user.lastName ?? null,
      imageUrl: user.imageUrl ?? null,
      createdAt: user.createdAt,
      updatedAt: user.updatedAt,
      sessionId: sessionId ?? null,
    }

    console.info(JSON.stringify({
      event: 'user_api_request_success',
      ts: new Date().toISOString(),
      requestId,
      userId,
      sessionId: sessionId ?? null,
      ip,
      durationMs: Date.now() - startedAt,
    }))

    return NextResponse.json({ user: payload })
  } catch (err: unknown) {
    console.error(JSON.stringify({
      event: 'user_api_request_error',
      ts: new Date().toISOString(),
      requestId,
      ip,
      durationMs: Date.now() - startedAt,
      error: err instanceof Error ? { name: err.name, message: err.message } : { message: String(err) }
    }))
    return NextResponse.json({ error: 'Internal Server Error' }, { status: 500 })
  }
}
