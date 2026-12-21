"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { UserMetadata, logout } from "@/lib/api";

interface NavbarProps {
  user?: UserMetadata | null;
}

export function Navbar({ user }: NavbarProps) {
  const router = useRouter();

  async function handleLogout() {
    await logout();
    router.push("/login");
  }

  return (
    <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur sticky top-0 z-30">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5 font-semibold text-white">
          <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 font-bold">
            CG
          </span>
          <span className="text-lg tracking-tight">CiteGuard</span>
        </Link>

        <nav className="flex items-center gap-3 sm:gap-5 text-sm">
          {user ? (
            <>
              <span className="hidden sm:inline text-slate-400">
                {user.email}
              </span>
              <Link
                href="/dashboard"
                className="rounded-lg px-3 py-1.5 text-slate-200 hover:bg-slate-800 transition"
              >
                Dashboard
              </Link>
              <button
                onClick={handleLogout}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-slate-200 hover:bg-slate-800 transition cursor-pointer"
              >
                Log out
              </button>
            </>
          ) : (
            <>
              <Link
                href="/login"
                className="rounded-lg px-3 py-1.5 text-slate-300 hover:text-white transition"
              >
                Sign in
              </Link>
              <Link
                href="/register"
                className="rounded-lg bg-emerald-500 px-4 py-1.5 font-medium text-slate-950 hover:bg-emerald-400 transition"
              >
                Get Started
              </Link>
            </>
          )}
        </nav>
      </div>
    </header>
  );
}
