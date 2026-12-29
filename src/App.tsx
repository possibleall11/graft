import { GitBranch } from "lucide-react";

export function App() {
  return (
    <main className="flex h-full flex-col justify-between p-4 text-neutral-900 dark:text-neutral-100">
      <header className="flex items-center justify-between border-b border-black/10 pb-3 dark:border-white/10">
        <div className="flex items-center gap-2">
          <GitBranch className="h-4 w-4 stroke-[1.5]" />
          <span className="text-sm font-medium tracking-tight">Graft</span>
        </div>
        <span className="font-mono text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
          v0.1.0
        </span>
      </header>
      <section className="my-auto py-8 text-center">
        <p className="text-xs text-neutral-500 dark:text-neutral-400">
          Reasoning Graph &amp; Sawtooth Proxy Workspace
        </p>
      </section>
      <footer className="border-t border-black/10 pt-2 text-[11px] font-mono text-neutral-400 dark:border-white/10">
        127.0.0.1:7788 · ~/.graft/graft.db
      </footer>
    </main>
  );
}
