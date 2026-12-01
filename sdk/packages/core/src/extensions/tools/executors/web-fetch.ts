/**
 * Web Fetch Executor
 *
 * Built-in implementation for fetching web content using native fetch.
 */

import type { AgentToolContext } from "@cline/shared";
import type { WebFetchExecutor } from "../types";

/**
 * Options for the web fetch executor
 */
export interface WebFetchExecutorOptions {
	/**
	 * Timeout for fetch requests in milliseconds
	 * @default 30000 (30 seconds)
	 */
	timeoutMs?: number;

	/**
	 * Maximum response size in bytes
	 * @default 5_000_000 (5MB)
	 */
	maxResponseBytes?: number;

	/**
	 * User agent string
	 * @default "Mozilla/5.0 (compatible; AgentBot/1.0)"
	 */
	userAgent?: string;

	/**
	 * Additional headers
	 */
	headers?: Record<string, string>;

	/**
	 * Whether to follow redirects
	 * @default true
	 */
	followRedirects?: boolean;

	/**
	 * Maximum number of redirects to follow
	 * @default 5
	 */
	maxRedirects?: number;
}

function decodeHtmlEntities(text: string): string {
	return text
		.replace(/&nbsp;|&#160;/gi, " ")
		.replace(/&amp;/gi, "&")
		.replace(/&lt;/gi, "<")
		.replace(/&gt;/gi, ">")
		.replace(/&quot;/gi, '"')
		.replace(/&apos;|&#39;/gi, "'")
		.replace(/&middot;|&#0?183;/gi, "·")
		.replace(/&mdash;/gi, "—")
		.replace(/&ndash;/gi, "–")
		.replace(/&hellip;/gi, "...")
		.replace(/&rsquo;|&lsquo;/gi, "'")
		.replace(/&rdquo;|&ldquo;/gi, '"')
		.replace(/&#(\d+);/g, (_, n) => {
			const code = Number.parseInt(n, 10);
			return Number.isFinite(code) ? String.fromCharCode(code) : "";
		})
		.replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
			const code = Number.parseInt(hex, 16);
			return Number.isFinite(code) ? String.fromCharCode(code) : "";
		});
}

function resolveAnchorUrl(rawHref: string, baseUrl?: URL): URL | undefined {
	const cleaned = decodeHtmlEntities(rawHref).trim();
	if (
		!cleaned ||
		cleaned.startsWith("#") ||
		/^(?:javascript|mailto|tel|data|blob):/i.test(cleaned)
	) {
		return undefined;
	}
	try {
		const resolved = baseUrl ? new URL(cleaned, baseUrl) : new URL(cleaned);
		if (resolved.protocol !== "http:" && resolved.protocol !== "https:") {
			return undefined;
		}
		return resolved;
	} catch {
		return undefined;
	}
}

/**
 * Extract readable text AND resolved hyperlinks from HTML.
 * Preserves `<a href="...">label</a>` as `label (https://...)` so agents can
 * follow links discovered on a page instead of re-fetching or guessing URLs.
 */
export function htmlToText(html: string, baseUrl?: URL): string {
	const seenInlineUrlCounts = new Map<string, number>();

	const withLinks = html
		// Remove non-content elements
		.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "")
		.replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, "")
		.replace(/<noscript\b[^>]*>[\s\S]*?<\/noscript>/gi, "")
		.replace(/<svg\b[^>]*>[\s\S]*?<\/svg>/gi, "")
		// Remove HTML comments
		.replace(/<!--[\s\S]*?-->/g, "")
		// Preserve meaningful hyperlinks inline before stripping tags
		.replace(
			/<a\b([^>]*)>([\s\S]*?)<\/a>/gi,
			(_match, attrs: string, innerHtml: string) => {
				const hrefMatch =
					/\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/i.exec(attrs);
				const rawHref =
					hrefMatch?.[1] ?? hrefMatch?.[2] ?? hrefMatch?.[3] ?? "";
				const resolved = resolveAnchorUrl(rawHref, baseUrl);
				const innerText = decodeHtmlEntities(innerHtml.replace(/<[^>]+>/g, " "))
					.replace(/\s+/g, " ")
					.trim();

				if (!resolved) {
					return innerText ? ` ${innerText} ` : " ";
				}

				const isSamePage =
					baseUrl !== undefined &&
					resolved.origin === baseUrl.origin &&
					resolved.pathname === baseUrl.pathname &&
					resolved.search === baseUrl.search;

				if (isSamePage) {
					return innerText ? ` ${innerText} ` : " ";
				}

				const resolvedStr = resolved.toString();
				const count = seenInlineUrlCounts.get(resolvedStr) ?? 0;
				seenInlineUrlCounts.set(resolvedStr, count + 1);
				// Avoid repeating identical navbar/footer URLs over and over
				if (count >= 2) {
					return innerText ? ` ${innerText} ` : " ";
				}

				if (innerText) {
					if (innerText.includes(resolvedStr)) {
						return ` ${innerText} `;
					}
					const label =
						innerText.length > 160
							? `${innerText.slice(0, 157)}...`
							: innerText;
					return ` ${label} (${resolvedStr}) `;
				}

				// Icon-only link (e.g., Discord/GitHub SVG button): recover aria-label/title
				const ariaMatch =
					/\b(?:aria-label|title)\s*=\s*(?:"([^"]*)"|'([^']*)')/i.exec(attrs);
				const ariaLabel = decodeHtmlEntities(
					ariaMatch?.[1] ?? ariaMatch?.[2] ?? "",
				)
					.replace(/\s+/g, " ")
					.trim();
				if (ariaLabel) {
					return ` ${ariaLabel} (${resolvedStr}) `;
				}
				if (baseUrl && resolved.origin !== baseUrl.origin) {
					return ` (${resolvedStr}) `;
				}
				return " ";
			},
		);

	return (
		decodeHtmlEntities(
			withLinks
				// Replace block elements with newlines
				.replace(
					/<\/?(p|div|br|hr|h[1-6]|li|tr|section|article|header|footer)\b[^>]*>/gi,
					"\n",
				)
				// Remove all remaining tags
				.replace(/<[^>]+>/g, " "),
		)
			// Normalize horizontal whitespace while keeping paragraph/block newlines
			.replace(/[ \t\r\f\v]+/g, " ")
			.replace(/[ \t]*\n[ \t]*/g, "\n")
			.replace(/\n{3,}/g, "\n\n")
			.trim()
	);
}

function normalizeFetchUrlKey(parsedUrl: URL): string {
	const pathname =
		parsedUrl.pathname.length > 1
			? parsedUrl.pathname.replace(/\/+$/, "")
			: parsedUrl.pathname;
	return `${parsedUrl.protocol}//${parsedUrl.hostname.toLowerCase()}${parsedUrl.port ? `:${parsedUrl.port}` : ""}${pathname}${parsedUrl.search}`;
}

function isPermanentFetchErrorMessage(message: string): boolean {
	return (
		/\bHTTP (?:401|403|404|410|451)\b/i.test(message) ||
		/JS-gated|Search result pages require JavaScript/i.test(message)
	);
}

/**
 * Create a web fetch executor using native fetch
 *
 * @example
 * ```typescript
 * const webFetch = createWebFetchExecutor({
 *   timeoutMs: 15000,
 *   maxResponseBytes: 2_000_000,
 * })
 *
 * const content = await webFetch(
 *   "https://docs.example.com/api",
 *   "Extract the authentication section",
 *   context
 * )
 * ```
 */
function isSearchEngineOrBlockedPage(
	parsedUrl: URL,
	extractedText: string,
): string | undefined {
	const host = parsedUrl.hostname.toLowerCase();

	if (
		((host.includes("google.") ||
			host.includes("bing.com") ||
			host.includes("duckduckgo.com") ||
			host.includes("search.yahoo.com") ||
			host.includes("startpage.com")) &&
			(parsedUrl.searchParams.has("q") ||
				parsedUrl.searchParams.has("p") ||
				parsedUrl.pathname.startsWith("/search"))) ||
		((host.endsWith("reddit.com") ||
			host.endsWith("gitlab.com") ||
			host.endsWith("github.com")) &&
			parsedUrl.pathname.includes("/search"))
	) {
		return "Search result pages require JavaScript or anti-bot verification and cannot be scraped via fetch_web_content. Call the `web_search` tool with your query keywords instead of fetching search URLs.";
	}

	if (
		extractedText.length < 1500 &&
		/enable javascript|please verify you are a human|just a moment\.\.\.|access denied|discord app|invite invalid/i.test(
			extractedText,
		)
	) {
		return "This page is JS-gated, requires login/captcha, or returned no readable content. Do not keep guessing URLs on this site; use `web_search` with specific keywords instead.";
	}

	return undefined;
}

export function createWebFetchExecutor(
	options: WebFetchExecutorOptions = {},
): WebFetchExecutor {
	const {
		timeoutMs = 30000,
		maxResponseBytes = 5_000_000,
		userAgent = "Mozilla/5.0 (compatible; AgentBot/1.0)",
		headers = {},
		followRedirects = true,
		// maxRedirects is available in options but native fetch handles it automatically
	} = options;

	// Per-run URL deduplication so models cannot burn context re-fetching the
	// same URL with slightly tweaked prompts or hammering permanent 404/451 URLs.
	const runUrlCache = new Map<
		string,
		Map<string, { ok: boolean; error?: string }>
	>();
	const MAX_CACHED_RUNS = 20;

	const getRunCache = (
		context: AgentToolContext,
	): Map<string, { ok: boolean; error?: string }> => {
		const runKey =
			context.runId ?? context.conversationId ?? context.sessionId ?? "default";
		let cache = runUrlCache.get(runKey);
		if (!cache) {
			if (runUrlCache.size >= MAX_CACHED_RUNS) {
				const oldestKey = runUrlCache.keys().next().value;
				if (oldestKey !== undefined) {
					runUrlCache.delete(oldestKey);
				}
			}
			cache = new Map();
			runUrlCache.set(runKey, cache);
		}
		return cache;
	};

	return async (
		url: string,
		_prompt: string,
		context: AgentToolContext,
	): Promise<string> => {
		// Validate URL
		let parsedUrl: URL;
		try {
			parsedUrl = new URL(url);
		} catch {
			throw new Error(`Invalid URL: ${url}`);
		}

		// Only allow http and https
		if (!["http:", "https:"].includes(parsedUrl.protocol)) {
			throw new Error(
				`Invalid protocol: ${parsedUrl.protocol}. Only http and https are supported.`,
			);
		}

		const earlySearchReason = isSearchEngineOrBlockedPage(parsedUrl, "");
		if (earlySearchReason) {
			throw new Error(earlySearchReason);
		}

		const urlKey = normalizeFetchUrlKey(parsedUrl);
		const runCache = getRunCache(context);
		const previousAttempt = runCache.get(urlKey);
		if (previousAttempt) {
			if (previousAttempt.ok) {
				return [
					`URL: ${url}`,
					``,
					`[Already fetched earlier in this run — the full text and resolved links are already in your earlier tool result. Changing \`prompt\` does not extract different content. Do NOT fetch this URL again; use what you already read or answer the user.]`,
				].join("\n");
			}
			throw new Error(
				`Already failed fetching ${url} earlier in this run (${previousAttempt.error ?? "failed"}). Do NOT retry this URL or run curl on it; move on or report what you found.`,
			);
		}

		// Create abort controller for timeout
		const controller = new AbortController();
		const timeout = setTimeout(() => controller.abort(), timeoutMs);
		let contextAbortHandler: (() => void) | undefined;

		// Combine with context abort signal
		if (context.signal) {
			contextAbortHandler = () => controller.abort();
			context.signal.addEventListener("abort", contextAbortHandler);
		}

		try {
			const response = await fetch(url, {
				method: "GET",
				headers: {
					"User-Agent": userAgent,
					Accept:
						"text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7",
					"Accept-Language": "en-US,en;q=0.9",
					...headers,
				},
				redirect: followRedirects ? "follow" : "manual",
				signal: controller.signal,
			});

			clearTimeout(timeout);

			// Check for redirect limit (if we're checking manually)
			if (!followRedirects && response.status >= 300 && response.status < 400) {
				const location = response.headers.get("location");
				return `Redirect to: ${location}`;
			}

			// Check response status
			if (!response.ok) {
				throw new Error(`HTTP ${response.status}: ${response.statusText}`);
			}

			// Get content type
			const contentType = response.headers.get("content-type") || "";

			// Read response body with size limit
			const reader = response.body?.getReader();
			if (!reader) {
				throw new Error("Failed to read response body");
			}

			const chunks: Uint8Array[] = [];
			let totalSize = 0;

			while (true) {
				const { done, value } = await reader.read();
				if (done) break;

				totalSize += value.length;
				if (totalSize > maxResponseBytes) {
					// Bun 1.4 rejects cancel() on an already-errored stream; that
					// rejection must not surface as an unhandled rejection.
					reader.cancel().catch(() => {});
					throw new Error(
						`Response too large: exceeded ${maxResponseBytes} bytes`,
					);
				}

				chunks.push(value);
			}

			// Combine chunks
			const buffer = new Uint8Array(totalSize);
			let offset = 0;
			for (const chunk of chunks) {
				buffer.set(chunk, offset);
				offset += chunk.length;
			}

			// Decode as text
			const text = new TextDecoder("utf-8").decode(buffer);

			// Resolve base URL against final redirect destination when available
			let finalBaseUrl = parsedUrl;
			if (response.url) {
				try {
					finalBaseUrl = new URL(response.url);
				} catch {
					finalBaseUrl = parsedUrl;
				}
			}

			// Process content based on type
			let content: string;
			if (
				contentType.includes("text/html") ||
				contentType.includes("application/xhtml")
			) {
				content = htmlToText(text, finalBaseUrl);
				const blockedReason = isSearchEngineOrBlockedPage(
					finalBaseUrl,
					content,
				);
				if (blockedReason) {
					throw new Error(blockedReason);
				}
			} else if (contentType.includes("application/json")) {
				try {
					const json = JSON.parse(text);
					content = JSON.stringify(json, null, 2);
				} catch {
					content = text;
				}
			} else {
				content = text;
			}

			runCache.set(urlKey, { ok: true });

			// Format output with metadata (no misleading Prompt echo — raw text + resolved links)
			const outputLines = [
				`URL: ${response.url || url}`,
				`Content-Type: ${contentType}`,
				`Size: ${totalSize} bytes`,
				``,
				`--- Content ---`,
				content.slice(0, 50000), // Limit content size for output
			];

			if (content.length > 50000) {
				outputLines.push(
					`\n[Content truncated: showing first 50000 of ${content.length} characters]`,
				);
			}

			return outputLines.join("\n");
		} catch (error) {
			clearTimeout(timeout);

			if (error instanceof Error) {
				if (error.name === "AbortError") {
					throw new Error(`Request timed out after ${timeoutMs}ms`);
				}
				if (isPermanentFetchErrorMessage(error.message)) {
					runCache.set(urlKey, { ok: false, error: error.message });
				}
				throw error;
			}
			throw new Error(`Fetch failed: ${String(error)}`);
		} finally {
			if (context.signal && contextAbortHandler) {
				context.signal.removeEventListener("abort", contextAbortHandler);
			}
		}
	};
}
