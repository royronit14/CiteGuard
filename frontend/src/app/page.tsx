import Link from "next/link";
import { Navbar } from "@/components/Navbar";

const FEATURES = [
  {
    title: "Hybrid Retrieval + Reranking",
    description:
      "Combines FAISS dense semantic search with BM25 lexical matching via Reciprocal Rank Fusion and FlashRank cross-encoder reranking.",
  },
  {
    title: "Deterministic Citation Verification",
    description:
      "Every generated answer is checked against retrieved source chunks, page numbers, and verbatim excerpts before reaching you.",
  },
  {
    title: "Strict Multi-Tenant Isolation",
    description:
      "Each workspace owns isolated PDF storage, dense/sparse indexes, and its own SQLite + FAISS semantic cache.",
  },
  {
    title: "Corpus-Scoped Semantic Cache",
    description:
      "Semantically equivalent queries return verified cached answers in milliseconds and automatically invalidate when documents change.",
  },
  {
    title: "Abstention Over Hallucination",
    description:
      "When your uploaded corpus lacks supporting evidence, CiteGuard explicitly abstains instead of fabricating claims.",
  },
  {
    title: "Prompt-Injection Hardened",
    description:
      "Document text is framed as untrusted evidence with strict system/human role separation to resist embedded instruction overrides.",
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <Navbar />

      <main className="flex-1">
        <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24 text-center">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-1 text-xs font-medium text-emerald-300 mb-6">
            Citation-Verified Hybrid RAG Platform
          </div>
          <h1 className="text-4xl font-bold tracking-tight text-white sm:text-6xl">
            Document intelligence you can{" "}
            <span className="text-emerald-400">actually verify</span>
          </h1>
          <p className="mx-auto mt-6 max-w-2xl text-lg text-slate-300">
            Upload your PDFs, ask complex questions, and receive grounded answers
            backed by exact page citations, verbatim excerpts, and automatic
            abstention when evidence is missing.
          </p>
          <div className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-4">
            <Link
              href="/register"
              className="w-full sm:w-auto rounded-xl bg-emerald-500 px-6 py-3 text-base font-semibold text-slate-950 hover:bg-emerald-400 transition"
            >
              Create Workspace
            </Link>
            <Link
              href="/login"
              className="w-full sm:w-auto rounded-xl border border-slate-700 bg-slate-900 px-6 py-3 text-base font-semibold text-slate-100 hover:bg-slate-800 transition"
            >
              Sign In
            </Link>
          </div>
        </section>

        <section className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
          <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map((f) => (
              <div
                key={f.title}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 hover:border-slate-700 transition"
              >
                <h2 className="text-lg font-semibold text-white">{f.title}</h2>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">
                  {f.description}
                </p>
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800 py-6 text-center text-xs text-slate-500">
        CiteGuard — Multi-Tenant Citation-Verified RAG Engine
      </footer>
    </div>
  );
}
