import { type AgentTool, createTool, validateWithZod, zodToJsonSchema } from "@cline/shared"
import { z } from "zod"
import { fetch as proxyAwareFetch } from "@/shared/net"

const DEFAULT_MAX_RESULTS = 5
const MAX_RESULTS_LIMIT = 10
const SEARCH_TIMEOUT_MS = 12_000
const MAX_RESPONSE_CHARS = 512 * 1024
const MAX_SNIPPET_CHARS = 280

export const WebSearchInputSchema = z.object({
	query: z.string().min(1).describe("Search keywords/query"),
	max_results: z.coerce
		.number()
		.int()
		.min(1)
		.max(MAX_RESULTS_LIMIT)
		.nullable()
		.optional()
		.describe(`Max results (default ${DEFAULT_MAX_RESULTS}, max ${MAX_RESULTS_LIMIT})`),
})

export type WebSearchInput = z.infer<typeof WebSearchInputSchema>

export interface WebSearchResultItem {
	title: string
	url: string
	snippet: string
}

export interface VscodeWebSearchToolOptions {
	timeoutMs?: number
	/** Test seam: overrides network fetch. */
	fetchImpl?: typeof globalThis.fetch
}

function decodeHtmlEntities(text: string): string {
	return text
		.replace(/<[^>]+>/g, " ")
		.replace(/&nbsp;|&#160;/gi, " ")
		.replace(/&amp;/gi, "&")
		.replace(/&lt;/gi, "<")
		.replace(/&gt;/gi, ">")
		.replace(/&quot;/gi, '"')
		.replace(/&#39;|&apos;/gi, "'")
		.replace(/&#0?183;|&middot;/gi, "·")
		.replace(/&#(\d+);/g, (_, n) => {
			const code = Number.parseInt(n, 10)
			return Number.isFinite(code) ? String.fromCharCode(code) : ""
		})
		.replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
			const code = Number.parseInt(hex, 16)
			return Number.isFinite(code) ? String.fromCharCode(code) : ""
		})
		.replace(/\s+/g, " ")
		.trim()
}

/**
 * Unwraps Bing tracking redirect URLs (`bing.com/ck/a?...&u=a1<base64url>`)
 * and DuckDuckGo `uddg=` redirect URLs back into the real destination URL.
 */
export function decodeSearchResultUrl(rawHref: string): string {
	const href = rawHref.replace(/&amp;/gi, "&").trim()
	if (!href) {
		return ""
	}
	try {
		const parsed = new URL(href, "https://www.bing.com")
		if (parsed.hostname.endsWith("bing.com") && parsed.pathname.startsWith("/ck/")) {
			const uParam = parsed.searchParams.get("u")
			if (uParam) {
				let encoded = uParam.startsWith("a1") ? uParam.slice(2) : uParam
				encoded = encoded.replace(/-/g, "+").replace(/_/g, "/")
				while (encoded.length % 4 !== 0) {
					encoded += "="
				}
				const decoded = Buffer.from(encoded, "base64").toString("utf8")
				if (/^https?:\/\//i.test(decoded)) {
					return decoded
				}
			}
		}
		if (parsed.hostname.includes("duckduckgo.com") && parsed.searchParams.has("uddg")) {
			const target = parsed.searchParams.get("uddg")
			if (target && /^https?:\/\//i.test(target)) {
				return target
			}
		}
		if (parsed.protocol === "http:" || parsed.protocol === "https:") {
			return parsed.toString()
		}
	} catch {
		if (/^https?:\/\//i.test(href)) {
			return href
		}
	}
	return ""
}

export function parseBingSearchHtml(html: string, maxResults: number): WebSearchResultItem[] {
	const blocks = html.split('<li class="b_algo"').slice(1)
	const results: WebSearchResultItem[] = []
	const seen = new Set<string>()

	for (const block of blocks) {
		if (results.length >= maxResults) {
			break
		}
		const linkMatch = /<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i.exec(block)
		if (!linkMatch) {
			continue
		}
		const url = decodeSearchResultUrl(linkMatch[1])
		if (!url || seen.has(url)) {
			continue
		}
		const title = decodeHtmlEntities(linkMatch[2])
		if (!title) {
			continue
		}
		const snippetMatch = /<p(?:\s[^>]*)?>([\s\S]*?)<\/p>/i.exec(block)
		const snippet = decodeHtmlEntities(snippetMatch?.[1] ?? "").slice(0, MAX_SNIPPET_CHARS)
		seen.add(url)
		results.push({ title, url, snippet })
	}

	return results
}

export function parseDuckDuckGoLiteHtml(html: string, maxResults: number): WebSearchResultItem[] {
	if (/anomaly-modal|captcha|Please complete the following challenge/i.test(html)) {
		return []
	}
	const results: WebSearchResultItem[] = []
	const seen = new Set<string>()
	const rx =
		/<a[^>]+href=['"]([^'"]+)['"][^>]+class=['"][^'"]*result(?:-link|__a)[^'"]*['"][^>]*>([\s\S]*?)<\/a>[\s\S]*?<td[^>]+class=['"][^'"]*result-snippet[^'"]*['"][^>]*>([\s\S]*?)<\/td>/gi
	let match = rx.exec(html)
	while (match !== null && results.length < maxResults) {
		const url = decodeSearchResultUrl(match[1])
		const title = decodeHtmlEntities(match[2])
		const snippet = decodeHtmlEntities(match[3]).slice(0, MAX_SNIPPET_CHARS)
		if (url && title && !seen.has(url)) {
			seen.add(url)
			results.push({ title, url, snippet })
		}
		match = rx.exec(html)
	}
	return results
}

async function fetchWithTimeout(
	fetchFn: typeof globalThis.fetch,
	url: string,
	init: RequestInit,
	timeoutMs: number,
	parentSignal?: AbortSignal,
): Promise<string> {
	const controller = new AbortController()
	const timer = setTimeout(() => controller.abort(), timeoutMs)
	const onAbort = () => controller.abort()
	parentSignal?.addEventListener("abort", onAbort, { once: true })
	try {
		const res = await fetchFn(url, { ...init, signal: controller.signal })
		if (!res.ok) {
			throw new Error(`HTTP ${res.status}: ${res.statusText}`)
		}
		const text = await res.text()
		return text.slice(0, MAX_RESPONSE_CHARS)
	} finally {
		clearTimeout(timer)
		parentSignal?.removeEventListener("abort", onAbort)
	}
}

async function searchBing(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const searchUrl = `https://www.bing.com/search?q=${encodeURIComponent(query)}&count=${Math.min(15, maxResults + 3)}`
	const html = await fetchWithTimeout(
		fetchFn,
		searchUrl,
		{
			method: "GET",
			headers: {
				"User-Agent":
					"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
				Accept: "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
				"Accept-Language": "en-US,en;q=0.9",
			},
		},
		timeoutMs,
		signal,
	)
	return parseBingSearchHtml(html, maxResults)
}

async function searchDuckDuckGoLite(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const html = await fetchWithTimeout(
		fetchFn,
		"https://lite.duckduckgo.com/lite/",
		{
			method: "POST",
			headers: {
				"User-Agent":
					"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
				"Content-Type": "application/x-www-form-urlencoded",
			},
			body: new URLSearchParams({ q: query }).toString(),
		},
		timeoutMs,
		signal,
	)
	return parseDuckDuckGoLiteHtml(html, maxResults)
}

function formatSearchResults(query: string, results: WebSearchResultItem[]): string {
	if (results.length === 0) {
		return `No web search results found for: ${query}. Try broader keywords; do not guess URLs repeatedly.`
	}
	const lines = results.map((r, idx) =>
		r.snippet ? `${idx + 1}. ${r.title}\n   URL: ${r.url}\n   ${r.snippet}` : `${idx + 1}. ${r.title}\n   URL: ${r.url}`,
	)
	return `Web search results for "${query}" (${results.length}):\n\n${lines.join("\n\n")}`
}

/**
 * Native zero-API-key `web_search` tool for local / OpenAI-compatible sessions that lack
 * a provider-hosted web search tool. Queries Bing Search (with DuckDuckGo Lite fallback)
 * and returns compact, decoded URLs and snippets so models never need to guess search URLs
 * via `fetch_web_content` or `curl`.
 */
export function createVscodeWebSearchTool(options: VscodeWebSearchToolOptions = {}): AgentTool<WebSearchInput, string> {
	const timeoutMs = options.timeoutMs ?? SEARCH_TIMEOUT_MS
	const fetchFn = options.fetchImpl ?? proxyAwareFetch

	return createTool<WebSearchInput, string>({
		name: "web_search",
		resultPolicy: "cache-oversized",
		description: "Search the web for URLs and snippets (use fetch_web_content to read a returned URL in full).",
		inputSchema: zodToJsonSchema(WebSearchInputSchema),
		timeoutMs: timeoutMs * 2,
		retryable: true,
		maxRetries: 1,
		execute: async (input, context) => {
			const validated = validateWithZod(WebSearchInputSchema, input)
			const query = validated.query.trim()
			const maxResults = validated.max_results ?? DEFAULT_MAX_RESULTS

			let results: WebSearchResultItem[] = []
			let primaryError: Error | undefined
			try {
				results = await searchBing(fetchFn, query, maxResults, timeoutMs, context.signal)
			} catch (err) {
				primaryError = err instanceof Error ? err : new Error(String(err))
			}

			if (results.length === 0 && !context.signal?.aborted) {
				try {
					results = await searchDuckDuckGoLite(fetchFn, query, maxResults, timeoutMs, context.signal)
				} catch (fallbackErr) {
					if (primaryError) {
						throw new Error(`Web search failed: ${primaryError.message}`)
					}
					throw fallbackErr instanceof Error ? fallbackErr : new Error(String(fallbackErr))
				}
			}

			return formatSearchResults(query, results)
		},
	})
}
