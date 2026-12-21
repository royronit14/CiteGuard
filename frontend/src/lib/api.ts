export interface UserMetadata {
  id?: string;
  user_id?: string;
  email: string;
  is_platform_admin: boolean;
  role: string;
  tenant_id: string | null;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserMetadata;
}

export interface DocumentInfo {
  filename: string;
  size_bytes: number;
  indexed: boolean;
}

export interface DocumentListResponse {
  documents: DocumentInfo[];
  total_documents: number;
  total_chunks: number;
  corpus_hash: string | null;
}

export interface Citation {
  source_file: string;
  page_number: number;
  chunk_id: string;
  excerpt: string;
}

export interface CitedResponse {
  answer: string;
  citations: Citation[];
  is_supported: boolean;
  confidence_score: number;
  abstention_reason?: string | null;
}

export interface QueryResponse {
  response: CitedResponse;
  cache_hit: boolean;
  latency_ms: number;
  retrieval_ms: number;
  generation_ms: number;
  tokens_used: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  pipeline_mode: "naive" | "hybrid_rerank";
  retrieved_chunk_ids: string[];
}

export interface CacheStats {
  tenant_id: string;
  total_entries?: number;
  total_hits?: number;
}

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) {
    let parsed: URL;
    try {
      parsed = new URL(configured);
    } catch {
      throw new Error(
        `Invalid NEXT_PUBLIC_API_URL "${configured}": must be a valid http(s) URL.`
      );
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error(
        `Invalid NEXT_PUBLIC_API_URL protocol "${parsed.protocol}": must be http: or https:.`
      );
    }
    return configured.replace(/\/+$/, "");
  }

  if (process.env.NODE_ENV === "production") {
    throw new Error(
      "NEXT_PUBLIC_API_URL is required in production builds and must not default to localhost."
    );
  }

  return "http://localhost:8000";
}

const TOKEN_KEY = "citeguard_token";
const USER_KEY = "citeguard_user";

export function getStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser(): UserMetadata | null {
  if (typeof window === "undefined") return null;
  const raw = localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as UserMetadata;
  } catch {
    return null;
  }
}

export function setAuthSession(token: string, user: UserMetadata): void {
  if (typeof window === "undefined") return;
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuthSession(): void {
  if (typeof window === "undefined") return;
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  requireAuth = true
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (requireAuth) {
    const token = getStoredToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 401 && requireAuth) {
    clearAuthSession();
  }

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const message =
      (data && (data.detail || data.error || data.message)) ||
      `Request failed with status ${res.status}`;
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return data as T;
}

export async function login(email: string, password: string): Promise<AuthResponse> {
  return apiFetch<AuthResponse>(
    "/auth/login",
    {
      method: "POST",
      body: JSON.stringify({ email, password }),
    },
    false
  );
}

export async function signup(
  email: string,
  password: string,
  workspaceName?: string
): Promise<AuthResponse> {
  return apiFetch<AuthResponse>(
    "/auth/signup",
    {
      method: "POST",
      body: JSON.stringify({
        email,
        password,
        workspace_name: workspaceName || undefined,
      }),
    },
    false
  );
}

export async function registerWithInvite(
  token: string,
  password: string
): Promise<{ success: boolean; message: string }> {
  return apiFetch(
    "/auth/register",
    {
      method: "POST",
      body: JSON.stringify({ token, password }),
    },
    false
  );
}

export async function fetchMe(): Promise<UserMetadata> {
  return apiFetch<UserMetadata>("/auth/me", { method: "GET" }, true);
}

export async function logout(): Promise<void> {
  try {
    await apiFetch("/auth/logout", { method: "POST" }, true);
  } finally {
    clearAuthSession();
  }
}

export async function listDocuments(): Promise<DocumentListResponse> {
  return apiFetch<DocumentListResponse>("/documents", { method: "GET" }, true);
}

export async function uploadDocuments(files: File[]): Promise<{
  success: boolean;
  filename: string;
  message: string;
  total_chunks: number;
  corpus_updated: boolean;
}> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  return apiFetch("/ingest", { method: "POST", body: formData }, true);
}

export async function deleteDocument(filename: string): Promise<{
  success: boolean;
  filename: string;
  message: string;
  remaining_documents: number;
  total_chunks: number;
}> {
  return apiFetch(
    `/documents/${encodeURIComponent(filename)}`,
    { method: "DELETE" },
    true
  );
}

export async function queryDocuments(
  query: string,
  mode: "hybrid_rerank" | "naive" = "hybrid_rerank",
  useCache = true
): Promise<QueryResponse> {
  return apiFetch<QueryResponse>(
    "/query",
    {
      method: "POST",
      body: JSON.stringify({ query, mode, use_cache: useCache }),
    },
    true
  );
}

export async function getCacheStats(): Promise<CacheStats> {
  return apiFetch<CacheStats>("/cache/stats", { method: "GET" }, true);
}

export async function clearCache(): Promise<{ success: boolean; message: string }> {
  return apiFetch("/cache/clear", { method: "POST" }, true);
}
