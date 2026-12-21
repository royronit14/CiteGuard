"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Navbar } from "@/components/Navbar";
import {
  CacheStats,
  DocumentInfo,
  QueryResponse,
  UserMetadata,
  clearAuthSession,
  clearCache,
  deleteDocument,
  fetchMe,
  getCacheStats,
  getStoredToken,
  getStoredUser,
  listDocuments,
  queryDocuments,
  uploadDocuments,
} from "@/lib/api";

interface ChatEntry {
  id: string;
  question: string;
  result: QueryResponse;
}

export default function DashboardPage() {
  const router = useRouter();
  const [user, setUser] = useState<UserMetadata | null>(null);
  const [authChecking, setAuthChecking] = useState(true);

  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [docsLoading, setDocsLoading] = useState(false);

  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const [deletingFile, setDeletingFile] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<"hybrid_rerank" | "naive">("hybrid_rerank");
  const [useCache, setUseCache] = useState(true);
  const [querying, setQuerying] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [history, setHistory] = useState<ChatEntry[]>([]);

  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);
  const [clearingCache, setClearingCache] = useState(false);

  const refreshWorkspace = useCallback(async () => {
    setDocsLoading(true);
    try {
      const [docRes, cacheRes] = await Promise.all([
        listDocuments(),
        getCacheStats().catch(() => null),
      ]);
      setDocuments(docRes.documents);
      setTotalChunks(docRes.total_chunks);
      if (cacheRes) setCacheStats(cacheRes);
    } catch (err) {
      setUploadStatus({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to load workspace documents.",
      });
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      router.replace("/login");
      return;
    }
    const cachedUser = getStoredUser();
    if (cachedUser) setUser(cachedUser);

    fetchMe()
      .then((me) => {
        setUser(me);
        setAuthChecking(false);
        return refreshWorkspace();
      })
      .catch(() => {
        clearAuthSession();
        router.replace("/login");
      });
  }, [router, refreshWorkspace]);

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (selectedFiles.length === 0) return;

    setUploading(true);
    setUploadStatus(null);
    try {
      const res = await uploadDocuments(selectedFiles);
      setUploadStatus({
        type: "success",
        text: res.message || `Ingested ${res.total_chunks} chunks.`,
      });
      setSelectedFiles([]);
      const input = document.getElementById("pdf-file-input") as HTMLInputElement | null;
      if (input) input.value = "";
      await refreshWorkspace();
    } catch (err) {
      setUploadStatus({
        type: "error",
        text: err instanceof Error ? err.message : "Upload failed.",
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(filename: string) {
    setDeletingFile(filename);
    setUploadStatus(null);
    try {
      const res = await deleteDocument(filename);
      setUploadStatus({ type: "success", text: res.message });
      await refreshWorkspace();
    } catch (err) {
      setUploadStatus({
        type: "error",
        text: err instanceof Error ? err.message : "Failed to delete document.",
      });
    } finally {
      setDeletingFile(null);
    }
  }

  async function handleQuery(e: FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (trimmed.length < 3) {
      setQueryError("Please enter a question of at least 3 characters.");
      return;
    }
    setQueryError(null);
    setQuerying(true);
    try {
      const res = await queryDocuments(trimmed, mode, useCache);
      setHistory((prev) => [
        { id: `${Date.now()}-${Math.random()}`, question: trimmed, result: res },
        ...prev,
      ]);
      setQuestion("");
      const stats = await getCacheStats().catch(() => null);
      if (stats) setCacheStats(stats);
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setQuerying(false);
    }
  }

  async function handleClearCache() {
    setClearingCache(true);
    try {
      await clearCache();
      const stats = await getCacheStats().catch(() => null);
      if (stats) setCacheStats(stats);
    } finally {
      setClearingCache(false);
    }
  }

  if (authChecking) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-400">
        Verifying session...
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <Navbar user={user} />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6">
        <div className="mb-8 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-white">Workspace Dashboard</h1>
            <p className="text-sm text-slate-400">
              {documents.length} document{documents.length === 1 ? "" : "s"} · {totalChunks} indexed chunk{totalChunks === 1 ? "" : "s"}
              {cacheStats?.total_entries !== undefined && (
                <> · {cacheStats.total_entries} cached queries</>
              )}
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleClearCache}
              disabled={clearingCache}
              className="rounded-xl border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50 transition cursor-pointer"
            >
              {clearingCache ? "Clearing Cache..." : "Clear Semantic Cache"}
            </button>
          </div>
        </div>

        <div className="grid gap-8 lg:grid-cols-12">
          {/* Left Column: Upload & Document Library */}
          <section className="lg:col-span-5 space-y-6">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="text-lg font-semibold text-white">Upload PDFs</h2>
              <p className="mt-1 text-xs text-slate-400">
                Max 20 MB per PDF (&lt;100 MB combined). Text is extracted, chunked, and indexed per workspace.
              </p>

              <form onSubmit={handleUpload} className="mt-4 space-y-4">
                <input
                  id="pdf-file-input"
                  type="file"
                  accept=".pdf,application/pdf"
                  multiple
                  onChange={(e) => setSelectedFiles(Array.from(e.target.files || []))}
                  className="block w-full text-sm text-slate-300 file:mr-4 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3.5 file:py-2 file:text-xs file:font-semibold file:text-emerald-400 hover:file:bg-slate-700 cursor-pointer"
                />

                {selectedFiles.length > 0 && (
                  <p className="text-xs text-slate-400">
                    Selected {selectedFiles.length} file(s):{" "}
                    {selectedFiles.map((f) => f.name).join(", ")}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={uploading || selectedFiles.length === 0}
                  className="w-full rounded-xl bg-emerald-500 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50 transition cursor-pointer"
                >
                  {uploading ? "Ingesting & Indexing..." : "Upload & Index"}
                </button>
              </form>

              {uploadStatus && (
                <div
                  role="status"
                  className={`mt-4 rounded-xl border px-4 py-3 text-xs ${
                    uploadStatus.type === "success"
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-red-500/40 bg-red-500/10 text-red-300"
                  }`}
                >
                  {uploadStatus.text}
                </div>
              )}
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-semibold text-white">Document Library</h2>
                {docsLoading && <span className="text-xs text-slate-400">Refreshing...</span>}
              </div>

              {documents.length === 0 ? (
                <p className="mt-4 text-sm text-slate-400">
                  No documents uploaded yet. Upload a PDF above to get started.
                </p>
              ) : (
                <ul className="mt-4 divide-y divide-slate-800">
                  {documents.map((doc) => (
                    <li key={doc.filename} className="flex items-center justify-between py-3 gap-3">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-white">
                          {doc.filename}
                        </p>
                        <p className="text-xs text-slate-400">
                          {(doc.size_bytes / 1024).toFixed(1)} KB ·{" "}
                          {doc.indexed ? "Indexed" : "Pending"}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleDelete(doc.filename)}
                        disabled={deletingFile === doc.filename}
                        className="shrink-0 rounded-lg border border-red-500/30 px-2.5 py-1 text-xs text-red-300 hover:bg-red-500/10 disabled:opacity-50 transition cursor-pointer"
                      >
                        {deletingFile === doc.filename ? "Deleting..." : "Delete"}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          {/* Right Column: Ask CiteGuard & Citations */}
          <section className="lg:col-span-7 space-y-6">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="text-lg font-semibold text-white">Ask CiteGuard</h2>
              <form onSubmit={handleQuery} className="mt-4 space-y-4">
                <textarea
                  rows={3}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask a question grounded in your uploaded PDFs..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
                />

                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
                    <label className="flex items-center gap-2">
                      <span>Mode:</span>
                      <select
                        value={mode}
                        onChange={(e) => setMode(e.target.value as "hybrid_rerank" | "naive")}
                        className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
                      >
                        <option value="hybrid_rerank">Hybrid + Rerank</option>
                        <option value="naive">Hybrid (No Rerank)</option>
                      </select>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useCache}
                        onChange={(e) => setUseCache(e.target.checked)}
                        className="rounded border-slate-600 bg-slate-950"
                      />
                      <span>Use Semantic Cache</span>
                    </label>
                  </div>

                  <button
                    type="submit"
                    disabled={querying || documents.length === 0}
                    className="rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50 transition cursor-pointer"
                  >
                    {querying ? "Generating..." : "Ask Question"}
                  </button>
                </div>
              </form>

              {queryError && (
                <div
                  role="alert"
                  className="mt-4 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300"
                >
                  {queryError}
                </div>
              )}
            </div>

            {history.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-500">
                {documents.length === 0
                  ? "Upload at least one PDF to start asking questions."
                  : "Submit a question above to see citation-verified answers."}
              </div>
            ) : (
              <div className="space-y-6">
                {history.map((item) => {
                  const r = item.result.response;
                  return (
                    <article
                      key={item.id}
                      className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-sm font-semibold text-emerald-400">
                          Q: {item.question}
                        </p>
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span
                            className={`rounded-full px-2.5 py-0.5 font-medium ${
                              r.is_supported
                                ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                                : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                            }`}
                          >
                            {r.is_supported ? "Supported" : "Abstained"}
                          </span>
                          <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-slate-300">
                            {item.result.cache_hit ? "Cache Hit" : "Live"}
                          </span>
                          <span className="text-slate-400">
                            {item.result.latency_ms.toFixed(0)} ms
                          </span>
                        </div>
                      </div>

                      <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
                        {r.answer}
                      </div>

                      {!r.is_supported && r.abstention_reason && (
                        <p className="text-xs text-amber-300/90">
                          Reason: {r.abstention_reason}
                        </p>
                      )}

                      {r.citations.length > 0 && (
                        <div className="border-t border-slate-800 pt-4">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2.5">
                            Verified Citations ({r.citations.length})
                          </h3>
                          <div className="space-y-2.5">
                            {r.citations.map((c, idx) => (
                              <div
                                key={`${c.chunk_id}-${idx}`}
                                className="rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs"
                              >
                                <div className="flex items-center justify-between text-slate-300 font-medium">
                                  <span>
                                    {c.source_file} · Page {c.page_number}
                                  </span>
                                  <span className="text-slate-500 font-mono">{c.chunk_id}</span>
                                </div>
                                <p className="mt-1.5 text-slate-400 italic">
                                  &ldquo;{c.excerpt}&rdquo;
                                </p>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}
