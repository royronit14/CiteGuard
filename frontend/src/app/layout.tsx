import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CiteGuard — Citation-Verified Document Intelligence",
  description:
    "Multi-tenant Hybrid RAG & Semantic Cache platform with deterministic citation verification.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased bg-slate-950 text-slate-100">
        {children}
      </body>
    </html>
  );
}
