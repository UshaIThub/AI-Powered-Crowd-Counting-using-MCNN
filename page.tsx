export default function Home() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <main className="mx-auto max-w-6xl px-6 py-10">
        <div className="text-center mb-6">
          <h1 className="text-2xl font-semibold tracking-tight">Crowd Counter</h1>
          <p className="text-sm opacity-70">Made with ❤️ for Intellify Hackathon</p>
        </div>
        <div className="rounded-xl overflow-hidden border border-black/10 dark:border-white/10">
          <iframe
            title="Crowd Counter App"
            src="http://localhost:8501/?embed=true"
            className="w-full"
            style={{ height: "82vh", border: "0" }}
            allow="clipboard-write; fullscreen"
          />
        </div>
        <div className="mt-8 text-center text-xs opacity-70">
        </div>
      </main>
    </div>
  );
}
