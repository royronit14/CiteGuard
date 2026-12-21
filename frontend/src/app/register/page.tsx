"use client";

import { FormEvent, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Navbar } from "@/components/Navbar";
import { registerWithInvite, setAuthSession, signup } from "@/lib/api";

export default function RegisterPage() {
  const router = useRouter();
  const [mode, setMode] = useState<"signup" | "invite">("signup");
  const [email, setEmail] = useState("");
  const [workspaceName, setWorkspaceName] = useState("");
  const [inviteToken, setInviteToken] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSuccessMsg(null);

    if (password.length < 15) {
      setError("Password must be at least 15 characters long.");
      return;
    }

    setLoading(true);
    try {
      if (mode === "signup") {
        const res = await signup(email.trim(), password, workspaceName.trim() || undefined);
        setAuthSession(res.access_token, res.user);
        router.push("/dashboard");
      } else {
        const res = await registerWithInvite(inviteToken.trim(), password);
        setSuccessMsg(res.message || "Account created. You can now sign in.");
        setTimeout(() => router.push("/login"), 1200);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <Navbar />
      <main className="flex-1 flex items-center justify-center px-4 py-12">
        <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-xl">
          <h1 className="text-2xl font-bold text-white">Create your account</h1>
          <p className="mt-1 text-sm text-slate-400">
            Start a new private workspace or join with an invitation token.
          </p>

          <div className="mt-5 grid grid-cols-2 rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => setMode("signup")}
              className={`rounded-lg py-2 transition cursor-pointer ${
                mode === "signup" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              New Workspace
            </button>
            <button
              type="button"
              onClick={() => setMode("invite")}
              className={`rounded-lg py-2 transition cursor-pointer ${
                mode === "invite" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Invitation Token
            </button>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-4 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300"
            >
              {error}
            </div>
          )}

          {successMsg && (
            <div className="mt-4 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
              {successMsg}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-5 space-y-4">
            {mode === "signup" ? (
              <>
                <div>
                  <label htmlFor="email" className="block text-sm font-medium text-slate-300">
                    Email
                  </label>
                  <input
                    id="email"
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@company.com"
                    className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label htmlFor="workspace" className="block text-sm font-medium text-slate-300">
                    Workspace Name (optional)
                  </label>
                  <input
                    id="workspace"
                    type="text"
                    value={workspaceName}
                    onChange={(e) => setWorkspaceName(e.target.value)}
                    placeholder="Acme Legal"
                    className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
                  />
                </div>
              </>
            ) : (
              <div>
                <label htmlFor="token" className="block text-sm font-medium text-slate-300">
                  Invitation Token
                </label>
                <input
                  id="token"
                  type="text"
                  required
                  value={inviteToken}
                  onChange={(e) => setInviteToken(e.target.value)}
                  placeholder="Paste your invitation token"
                  className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
                />
              </div>
            )}

            <div>
              <label htmlFor="password" className="block text-sm font-medium text-slate-300">
                Password (min 15 characters)
              </label>
              <input
                id="password"
                type="password"
                required
                minLength={15}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 15 characters"
                className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-emerald-500 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50 transition cursor-pointer"
            >
              {loading ? "Creating account..." : mode === "signup" ? "Create Workspace" : "Complete Registration"}
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-slate-400">
            Already have an account?{" "}
            <Link href="/login" className="text-emerald-400 hover:underline">
              Sign in
            </Link>
          </p>
        </div>
      </main>
    </div>
  );
}
