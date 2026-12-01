import { type AgentTool, createTool, validateWithZod, zodToJsonSchema } from "@cline/shared"
import { z } from "zod"
import { fetch as proxyAwareFetch } from "@/shared/net"

const DEFAULT_MAX_RESULTS = 5
const MAX_RESULTS_LIMIT = 10
const SEARCH_TIMEOUT_MS = 10_000
const MAX_RESPONSE_CHARS = 512 * 1024
const MAX_SNIPPET_CHARS = 280

export const WebSearchInputSchema = z.object({
	query: z.string().min(1).describe("Short focused search keywords (2-5 terms work best)"),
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
	source?: string
}

export interface VscodeWebSearchToolOptions {
	timeoutMs?: number
	/** Test seam: overrides network fetch. */
	fetchImpl?: typeof globalThis.fetch
	/** Test seam: overrides environment variables for optional API keys. */
	env?: Record<string, string | undefined>
}

const STOP_WORDS = new Set([
	"the",
	"and",
	"for",
	"with",
	"from",
	"that",
	"this",
	"what",
	"where",
	"when",
	"how",
	"why",
	"who",
	"about",
	"into",
	"onto",
	"after",
	"before",
	"does",
	"not",
	"are",
	"was",
	"were",
	"has",
	"have",
	"had",
	"can",
	"could",
	"would",
	"should",
	"find",
	"search",
	"check",
	"get",
	"show",
	"any",
	"all",
	"new",
	"more",
	"della",
	"delle",
	"degli",
	"per",
	"con",
	"che",
	"come",
	"dove",
	"una",
	"uno",
	"gli",
	"nel",
	"nella",
])

/** Generic search-modifier words that should not dominate subject matching or core API queries. */
const GENERIC_MODIFIER_WORDS = new Set([
	"github",
	"gitlab",
	"bitbucket",
	"codeberg",
	"repo",
	"repository",
	"repositories",
	"mirror",
	"mirrors",
	"alternative",
	"alternatives",
	"source",
	"sources",
	"download",
	"link",
	"links",
	"url",
	"page",
	"site",
	"website",
	"takedown",
	"taken",
	"down",
	"removed",
	"deleted",
	"blocked",
	"unavailable",
	"legal",
	"reason",
	"reasons",
	"restriction",
	"restrictions",
	"dmca",
	"451",
	"404",
	"updated",
	"latest",
	"official",
	"archive",
	"archived",
	"discord",
	"invite",
	"server",
	"community",
	"forum",
	"docs",
	"documentation",
	"guide",
	"tutorial",
	"error",
	"fix",
	"issue",
	"issues",
])

const REPO_OR_CODE_INTENT_RE =
	/\b(github|gitlab|bitbucket|codeberg|repo|repository|repositories|fork|forks|mirror|mirrors|open[- ]source|takedown|dmca|recomp|emulator|sdk|cli|npm|pypi|crate|cargo|library|package|issue|pull request|commit|branch|release)\b|[a-z0-9_.-]+\/[a-z0-9_.-]+/i

const TECH_QA_INTENT_RE =
	/\b(error|exception|typescript|javascript|python|rust|golang|csharp|dotnet|react|vite|webpack|docker|linux|windows|powershell|bash|sql|regex|api|http|vitest|jest|node\.js|nodejs|bun|llvm|cuda|gguf|llama)\b/i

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

export function extractQueryTokens(query: string): { all: string[]; subject: string[] } {
	const rawTokens = query
		.toLowerCase()
		.replace(/https?:\/\//g, " ")
		.split(/[^a-z0-9_+-]+/i)
		.map((t) => t.trim())
		.filter((t) => t.length >= 2 && !STOP_WORDS.has(t))

	const all = Array.from(new Set(rawTokens))
	const subject = all.filter(
		(t) => t.length >= 3 && !GENERIC_MODIFIER_WORDS.has(t) && t !== "com" && t !== "org" && t !== "net",
	)
	return { all, subject }
}

/**
 * Collapses long, keyword-stuffed queries into 2-4 core subject tokens for
 * structured search APIs (GitHub, HN Algolia, Wikipedia) that AND every word.
 */
export function buildCoreQuery(query: string, maxTokens = 3): string {
	const { all, subject } = extractQueryTokens(query)
	const picked = (subject.length > 0 ? subject : all).slice(0, maxTokens)
	return picked.length > 0 ? picked.join(" ") : query.trim()
}

/**
 * Filters out poisoned / completely off-topic search results (e.g., when Bing
 * soft-blocks repeated cookie-less requests by returning HTTP 200 with random
 * localized news/portal pages).
 */
export function filterRelevantResults(query: string, items: WebSearchResultItem[]): WebSearchResultItem[] {
	if (items.length === 0) {
		return []
	}
	const { all, subject } = extractQueryTokens(query)
	if (all.length === 0) {
		return items
	}

	const scored = items
		.map((item) => {
			const haystack = `${item.title} ${item.url} ${item.snippet}`.toLowerCase()
			let subjectHits = 0
			for (const tok of subject) {
				if (haystack.includes(tok)) {
					subjectHits++
				}
			}
			let allHits = 0
			for (const tok of all) {
				if (haystack.includes(tok)) {
					allHits++
				}
			}
			const relevant = subject.length > 0 ? subjectHits >= 1 : all.length >= 3 ? allHits >= 2 : allHits >= 1
			return { item, relevant, score: subjectHits * 3 + allHits }
		})
		.filter((entry) => entry.relevant)
		.sort((a, b) => b.score - a.score)

	return scored.map((entry) => entry.item)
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
	// Bing emits a "There are no results for..." banner while still injecting unrelated fallback cards
	if (/class="b_no"|There are no results for|Nessun risultato per/i.test(html)) {
		return []
	}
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
		results.push({ title, url, snippet, source: "bing" })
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
			results.push({ title, url, snippet, source: "ddg" })
		}
		match = rx.exec(html)
	}
	return results
}

async function fetchTextWithTimeout(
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

async function fetchJsonWithTimeout<T>(
	fetchFn: typeof globalThis.fetch,
	url: string,
	init: RequestInit,
	timeoutMs: number,
	parentSignal?: AbortSignal,
): Promise<T> {
	const text = await fetchTextWithTimeout(fetchFn, url, init, timeoutMs, parentSignal)
	return JSON.parse(text) as T
}

// =============================================================================
// Tier 0: Optional Dedicated Search APIs (zero honeypot, configured via env)
// =============================================================================

async function searchTavily(
	fetchFn: typeof globalThis.fetch,
	apiKey: string,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const data = await fetchJsonWithTimeout<{
		results?: Array<{ title?: string; url?: string; content?: string }>
	}>(
		fetchFn,
		"https://api.tavily.com/search",
		{
			method: "POST",
			headers: { "Content-Type": "application/json", Accept: "application/json" },
			body: JSON.stringify({
				api_key: apiKey,
				query,
				max_results: maxResults,
				search_depth: "basic",
			}),
		},
		timeoutMs,
		signal,
	)
	return (data.results ?? [])
		.filter((r) => Boolean(r.url && r.title))
		.slice(0, maxResults)
		.map((r) => ({
			title: String(r.title).trim(),
			url: String(r.url).trim(),
			snippet: String(r.content ?? "")
				.replace(/\s+/g, " ")
				.trim()
				.slice(0, MAX_SNIPPET_CHARS),
			source: "tavily",
		}))
}

async function searchBraveApi(
	fetchFn: typeof globalThis.fetch,
	apiKey: string,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const url = `https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=${maxResults}`
	const data = await fetchJsonWithTimeout<{
		web?: { results?: Array<{ title?: string; url?: string; description?: string }> }
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: {
				Accept: "application/json",
				"X-Subscription-Token": apiKey,
			},
		},
		timeoutMs,
		signal,
	)
	return (data.web?.results ?? [])
		.filter((r) => Boolean(r.url && r.title))
		.slice(0, maxResults)
		.map((r) => ({
			title: decodeHtmlEntities(String(r.title)),
			url: String(r.url).trim(),
			snippet: decodeHtmlEntities(String(r.description ?? "")).slice(0, MAX_SNIPPET_CHARS),
			source: "brave",
		}))
}

async function searchSearxng(
	fetchFn: typeof globalThis.fetch,
	baseUrl: string,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const trimmed = baseUrl.replace(/\/+$/, "")
	const url = `${trimmed}/search?q=${encodeURIComponent(query)}&format=json&language=en`
	const data = await fetchJsonWithTimeout<{
		results?: Array<{ title?: string; url?: string; content?: string }>
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: { Accept: "application/json", "User-Agent": "Cline-Studio/4.2" },
		},
		timeoutMs,
		signal,
	)
	return (data.results ?? [])
		.filter((r) => Boolean(r.url && r.title))
		.slice(0, maxResults)
		.map((r) => ({
			title: decodeHtmlEntities(String(r.title)),
			url: String(r.url).trim(),
			snippet: decodeHtmlEntities(String(r.content ?? "")).slice(0, MAX_SNIPPET_CHARS),
			source: "searxng",
		}))
}

// =============================================================================
// Tier 1 / Fallback: Official Zero-API-Key Public JSON APIs (zero CAPTCHA)
// =============================================================================

async function searchGitHubRepos(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const core = buildCoreQuery(query, 3)
	const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(core)}&per_page=${Math.min(maxResults, 5)}`
	const data = await fetchJsonWithTimeout<{
		items?: Array<{
			full_name?: string
			html_url?: string
			description?: string | null
			stargazers_count?: number
			updated_at?: string
		}>
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: {
				Accept: "application/vnd.github+json",
				"User-Agent": "Cline-Studio-WebSearch/1.0",
			},
		},
		timeoutMs,
		signal,
	)
	return (data.items ?? [])
		.filter((item) => Boolean(item.html_url && item.full_name))
		.map((item) => {
			const stars = typeof item.stargazers_count === "number" ? `★${item.stargazers_count}` : ""
			const updated = item.updated_at ? `updated ${item.updated_at.slice(0, 10)}` : ""
			const meta = [stars, updated].filter(Boolean).join(" · ")
			const desc = item.description ? item.description.replace(/\s+/g, " ").trim() : ""
			const snippet = [meta, desc].filter(Boolean).join(" — ").slice(0, MAX_SNIPPET_CHARS)
			return {
				title: `GitHub: ${item.full_name}`,
				url: String(item.html_url),
				snippet,
				source: "github",
			}
		})
}

async function searchGitHubIssues(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const core = buildCoreQuery(query, 3)
	const url = `https://api.github.com/search/issues?q=${encodeURIComponent(core)}&per_page=${Math.min(maxResults, 3)}`
	const data = await fetchJsonWithTimeout<{
		items?: Array<{
			title?: string
			html_url?: string
			state?: string
			updated_at?: string
		}>
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: {
				Accept: "application/vnd.github+json",
				"User-Agent": "Cline-Studio-WebSearch/1.0",
			},
		},
		timeoutMs,
		signal,
	)
	return (data.items ?? [])
		.filter((item) => Boolean(item.html_url && item.title))
		.map((item) => ({
			title: `GitHub Issue: ${item.title}`,
			url: String(item.html_url),
			snippet: [item.state, item.updated_at?.slice(0, 10)].filter(Boolean).join(" · "),
			source: "github-issues",
		}))
}

async function searchHackerNews(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const core = buildCoreQuery(query, 3)
	const url = `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(core)}&hitsPerPage=${Math.min(maxResults, 4)}`
	const data = await fetchJsonWithTimeout<{
		hits?: Array<{
			title?: string | null
			url?: string | null
			objectID?: string
			points?: number
			created_at?: string
		}>
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: { Accept: "application/json", "User-Agent": "Cline-Studio-WebSearch/1.0" },
		},
		timeoutMs,
		signal,
	)
	return (data.hits ?? [])
		.filter((hit) => Boolean(hit.title && (hit.url || hit.objectID)))
		.map((hit) => ({
			title: String(hit.title),
			url: hit.url ? String(hit.url) : `https://news.ycombinator.com/item?id=${hit.objectID}`,
			snippet: [
				"Hacker News",
				typeof hit.points === "number" ? `${hit.points} pts` : "",
				hit.created_at ? hit.created_at.slice(0, 10) : "",
			]
				.filter(Boolean)
				.join(" · "),
			source: "hn",
		}))
}

async function searchStackExchange(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const core = buildCoreQuery(query, 4)
	const url = `https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&site=stackoverflow&pagesize=${Math.min(maxResults, 3)}&q=${encodeURIComponent(core)}`
	const data = await fetchJsonWithTimeout<{
		items?: Array<{
			title?: string
			link?: string
			score?: number
			answer_count?: number
			tags?: string[]
		}>
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: { Accept: "application/json", "User-Agent": "Cline-Studio-WebSearch/1.0" },
		},
		timeoutMs,
		signal,
	)
	return (data.items ?? [])
		.filter((item) => Boolean(item.link && item.title))
		.map((item) => ({
			title: `StackOverflow: ${decodeHtmlEntities(String(item.title))}`,
			url: String(item.link),
			snippet: [
				typeof item.score === "number" ? `score ${item.score}` : "",
				typeof item.answer_count === "number" ? `${item.answer_count} answers` : "",
				item.tags?.slice(0, 4).join(", ") ?? "",
			]
				.filter(Boolean)
				.join(" · "),
			source: "stackoverflow",
		}))
}

async function searchWikipedia(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const core = buildCoreQuery(query, 3)
	const url = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(core)}&utf8=&format=json&srlimit=${Math.min(maxResults, 3)}`
	const data = await fetchJsonWithTimeout<{
		query?: { search?: Array<{ title?: string; snippet?: string }> }
	}>(
		fetchFn,
		url,
		{
			method: "GET",
			headers: { Accept: "application/json", "User-Agent": "Cline-Studio-WebSearch/1.0" },
		},
		timeoutMs,
		signal,
	)
	return (data.query?.search ?? [])
		.filter((item) => Boolean(item.title))
		.map((item) => {
			const title = String(item.title)
			return {
				title: `Wikipedia: ${title}`,
				url: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`,
				snippet: decodeHtmlEntities(String(item.snippet ?? "")).slice(0, MAX_SNIPPET_CHARS),
				source: "wikipedia",
			}
		})
}

// =============================================================================
// Tier 2: HTML Web Search (strictly filtered against anti-bot poisoning)
// =============================================================================

async function searchBing(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const searchUrl = `https://www.bing.com/search?q=${encodeURIComponent(query)}&count=${Math.min(15, maxResults + 5)}&setlang=en`
	const html = await fetchTextWithTimeout(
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
	// Reject poisoned / off-topic honeypot SERPs before they can pollute context
	return filterRelevantResults(query, parseBingSearchHtml(html, maxResults + 5)).slice(0, maxResults)
}

async function searchDuckDuckGoLite(
	fetchFn: typeof globalThis.fetch,
	query: string,
	maxResults: number,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<WebSearchResultItem[]> {
	const html = await fetchTextWithTimeout(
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
	return filterRelevantResults(query, parseDuckDuckGoLiteHtml(html, maxResults + 3)).slice(0, maxResults)
}

function mergeUniqueResults(groups: WebSearchResultItem[][], maxResults: number): WebSearchResultItem[] {
	const seen = new Set<string>()
	const merged: WebSearchResultItem[] = []
	for (const group of groups) {
		for (const item of group) {
			if (merged.length >= maxResults) {
				return merged
			}
			const key = item.url.replace(/\/+$/, "").toLowerCase()
			if (!key || seen.has(key)) {
				continue
			}
			seen.add(key)
			merged.push(item)
		}
	}
	return merged
}

function formatSearchResults(query: string, results: WebSearchResultItem[], hasConfiguredApi: boolean): string {
	if (results.length === 0) {
		const apiHint = hasConfiguredApi
			? ""
			: " (Tip: set BRAVE_SEARCH_API_KEY, TAVILY_API_KEY, or SEARXNG_URL for dedicated general web search.)"
		return `No relevant web search results found for: "${query}". Try at most ONE shorter 2-3 keyword query; if that also returns no results, STOP searching and report what you already verified to the user.${apiHint}`
	}
	const lines = results.map((r, idx) =>
		r.snippet ? `${idx + 1}. ${r.title}\n   URL: ${r.url}\n   ${r.snippet}` : `${idx + 1}. ${r.title}\n   URL: ${r.url}`,
	)
	return `Web search results for "${query}" (${results.length}):\n\n${lines.join("\n\n")}`
}

/**
 * Native `web_search` tool for local / OpenAI-compatible sessions that lack a
 * provider-hosted web search tool.
 *
 * Strategy:
 *  - Tier 0 (optional): Dedicated API if `TAVILY_API_KEY`, `BRAVE_SEARCH_API_KEY`,
 *    or `SEARXNG_URL` is configured in the environment.
 *  - Tier 1 (repo/code queries) & Tier 3 (fallback): Official zero-CAPTCHA JSON
 *    APIs (GitHub Repositories/Issues, HN Algolia, StackOverflow, Wikipedia)
 *    using focused core keywords.
 *  - Tier 2 (general HTML search): Bing Search + DuckDuckGo Lite with strict
 *    relevance filtering so poisoned/honeypot SERPs are discarded instead of
 *    polluting the model's context.
 */
export function createVscodeWebSearchTool(options: VscodeWebSearchToolOptions = {}): AgentTool<WebSearchInput, string> {
	const timeoutMs = options.timeoutMs ?? SEARCH_TIMEOUT_MS
	const fetchFn = options.fetchImpl ?? proxyAwareFetch
	const env = options.env ?? process.env

	return createTool<WebSearchInput, string>({
		name: "web_search",
		resultPolicy: "cache-oversized",
		description:
			"Search the web and official developer indexes (GitHub, HN, StackOverflow, Wikipedia) for URLs and snippets. Use short 2-5 word queries; stop retrying if results are empty.",
		inputSchema: zodToJsonSchema(WebSearchInputSchema),
		timeoutMs: timeoutMs * 2,
		retryable: true,
		maxRetries: 1,
		execute: async (input, context) => {
			const validated = validateWithZod(WebSearchInputSchema, input)
			const query = validated.query.trim()
			const maxResults = validated.max_results ?? DEFAULT_MAX_RESULTS

			const tavilyKey = env.TAVILY_API_KEY?.trim()
			const braveKey = env.BRAVE_SEARCH_API_KEY?.trim()
			const searxngUrl = env.SEARXNG_URL?.trim()
			const hasConfiguredApi = Boolean(tavilyKey || braveKey || searxngUrl)

			// Tier 0: Configured dedicated web search API
			if (hasConfiguredApi) {
				try {
					let apiResults: WebSearchResultItem[] = []
					if (tavilyKey) {
						apiResults = await searchTavily(fetchFn, tavilyKey, query, maxResults, timeoutMs, context.signal)
					} else if (braveKey) {
						apiResults = await searchBraveApi(fetchFn, braveKey, query, maxResults, timeoutMs, context.signal)
					} else if (searxngUrl) {
						apiResults = await searchSearxng(fetchFn, searxngUrl, query, maxResults, timeoutMs, context.signal)
					}
					if (apiResults.length > 0) {
						return formatSearchResults(query, apiResults, true)
					}
				} catch {
					// Fall through to public backends on transient API error
				}
			}

			const isRepoQuery = REPO_OR_CODE_INTENT_RE.test(query)
			const isTechQaQuery = TECH_QA_INTENT_RE.test(query)

			// Tier 1 + Tier 2: Run HTML search in parallel with GitHub/HN for repo queries
			const primaryPromises: Array<Promise<WebSearchResultItem[]>> = [
				searchBing(fetchFn, query, maxResults, timeoutMs, context.signal).catch(() => []),
			]
			if (isRepoQuery) {
				primaryPromises.push(
					searchGitHubRepos(fetchFn, query, maxResults, timeoutMs, context.signal)
						.then((items) => filterRelevantResults(query, items))
						.catch(() => []),
					searchHackerNews(fetchFn, query, maxResults, timeoutMs, context.signal)
						.then((items) => filterRelevantResults(query, items))
						.catch(() => []),
				)
			}

			const primarySettled = await Promise.all(primaryPromises)
			let merged = mergeUniqueResults(primarySettled, maxResults)

			// Fallback tier when Bing was poisoned/empty or returned too few relevant hits
			if (merged.length < Math.min(2, maxResults) && !context.signal?.aborted) {
				const fallbackPromises: Array<Promise<WebSearchResultItem[]>> = [
					searchDuckDuckGoLite(fetchFn, query, maxResults, timeoutMs, context.signal).catch(() => []),
				]
				if (isRepoQuery) {
					fallbackPromises.push(
						searchGitHubIssues(fetchFn, query, maxResults, timeoutMs, context.signal)
							.then((items) => filterRelevantResults(query, items))
							.catch(() => []),
					)
				} else {
					fallbackPromises.push(
						searchGitHubRepos(fetchFn, query, maxResults, timeoutMs, context.signal)
							.then((items) => filterRelevantResults(query, items))
							.catch(() => []),
						searchHackerNews(fetchFn, query, maxResults, timeoutMs, context.signal)
							.then((items) => filterRelevantResults(query, items))
							.catch(() => []),
					)
				}
				if (isTechQaQuery) {
					fallbackPromises.push(
						searchStackExchange(fetchFn, query, maxResults, timeoutMs, context.signal)
							.then((items) => filterRelevantResults(query, items))
							.catch(() => []),
					)
				}
				fallbackPromises.push(
					searchWikipedia(fetchFn, query, maxResults, timeoutMs, context.signal)
						.then((items) => filterRelevantResults(query, items))
						.catch(() => []),
				)

				const fallbackSettled = await Promise.all(fallbackPromises)
				merged = mergeUniqueResults([merged, ...fallbackSettled], maxResults)
			}

			return formatSearchResults(query, merged, hasConfiguredApi)
		},
	})
}
