import type { AgentToolContext } from "@cline/shared"
import { describe, expect, it, vi } from "vitest"
import {
	buildCoreQuery,
	createVscodeWebSearchTool,
	decodeSearchResultUrl,
	filterRelevantResults,
	parseBingSearchHtml,
	parseDuckDuckGoLiteHtml,
} from "./vscode-web-search-tool"

const context: AgentToolContext = { agentId: "agent", iteration: 1 }

describe("decodeSearchResultUrl", () => {
	it("decodes Bing /ck/a base64url tracking links with a1 prefix", () => {
		const target = "https://github.com/Marvisak/VIctory"
		const encoded = `a1${Buffer.from(target, "utf8").toString("base64url")}`
		const trackingUrl = `https://www.bing.com/ck/a?!&&p=abc&u=${encoded}&ntb=1`
		expect(decodeSearchResultUrl(trackingUrl)).toBe(target)
	})

	it("decodes DuckDuckGo uddg redirect links", () => {
		const href = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs&rut=123"
		expect(decodeSearchResultUrl(href)).toBe("https://example.com/docs")
	})

	it("passes normal https URLs through unchanged", () => {
		expect(decodeSearchResultUrl("https://nodejs.org/api/fs.html")).toBe("https://nodejs.org/api/fs.html")
	})
})

describe("parseBingSearchHtml", () => {
	it("extracts title, decoded URL, and clean snippet from Bing algo blocks", () => {
		const encoded = `a1${Buffer.from("https://github.com/Marvisak/VIctory", "utf8").toString("base64url")}`
		const html = `
			<ol id="b_results">
				<li class="b_algo">
					<h2><a href="https://www.bing.com/ck/a?!&amp;&amp;u=${encoded}">GitHub - <strong>VIctory</strong></a></h2>
					<div class="b_caption"><p>Nov 23, 2026&nbsp;&#0183;&#32;Open-source runtime tracker.</p></div>
				</li>
			</ol>
		`
		expect(parseBingSearchHtml(html, 5)).toEqual([
			{
				title: "GitHub - VIctory",
				url: "https://github.com/Marvisak/VIctory",
				snippet: "Nov 23, 2026 · Open-source runtime tracker.",
				source: "bing",
			},
		])
	})

	it("returns empty array when Bing emits a no-results banner", () => {
		const html = `<div class="b_no">There are no results for your query</div><li class="b_algo"><h2><a href="https://it.wikipedia.org/wiki/Random">Random</a></h2></li>`
		expect(parseBingSearchHtml(html, 5)).toEqual([])
	})
})

describe("parseDuckDuckGoLiteHtml", () => {
	it("returns empty array when bot challenge is detected", () => {
		expect(parseDuckDuckGoLiteHtml('<div class="anomaly-modal">Verify</div>', 5)).toEqual([])
	})
})

describe("anti-poisoning relevance filtering and core query builder", () => {
	it("strips generic modifier words when building core API queries", () => {
		expect(buildCoreQuery("Marvisak VIctory github mirror alternative source", 3)).toBe("marvisak victory")
		expect(buildCoreQuery("gta6recomp VIctory github takedown reason legal 451", 3)).toBe("gta6recomp victory")
	})

	it("discards poisoned off-topic Bing results while preserving genuine matches", () => {
		const poisoned = [
			{
				title: "Solved: Displaying emails in inbox - BT Community",
				url: "https://community.bt.com/t5/General-email-queries/2297152",
				snippet: "My inbox shows only 4 emails",
			},
			{
				title: "Data di nascita di Gesù - Wikipedia",
				url: "https://it.m.wikipedia.org/wiki/Data_di_nascita_di_Ges%C3%B9",
				snippet: "Secondo Luca la nascita avvenne quindici mesi dopo",
			},
			{
				title: "VIctory (Marvisak) — GTA 6 PC Native Port Tracker",
				url: "https://gta6recomp.com/victory",
				snippet: "Open-source compatibility layer created by Marvisak",
			},
		]
		const kept = filterRelevantResults("Marvisak VIctory github mirror alternative source", poisoned)
		expect(kept).toHaveLength(1)
		expect(kept[0]?.url).toBe("https://gta6recomp.com/victory")
	})
})

describe("createVscodeWebSearchTool", () => {
	it("discards poisoned Bing SERP and falls back cleanly to GitHub Search API for repo queries", async () => {
		const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
			const url = String(input)
			if (url.startsWith("https://www.bing.com/search")) {
				return new Response(
					`<li class="b_algo"><h2><a href="https://www.tgcom24.mediaset.it/">TGCOM24 News</a></h2><p>Biathlon mondiale</p></li>`,
					{ status: 200 },
				)
			}
			if (url.startsWith("https://api.github.com/search/repositories")) {
				return new Response(
					JSON.stringify({
						items: [
							{
								full_name: "PeixotoDEV/GTA-PC",
								html_url: "https://github.com/PeixotoDEV/GTA-PC",
								description: "Auto mirror of Marvisak/VIctory",
								stargazers_count: 12,
								updated_at: "2026-12-01T10:00:00Z",
							},
						],
					}),
					{ status: 200 },
				)
			}
			return new Response(JSON.stringify({ items: [], hits: [], query: { search: [] } }), { status: 200 })
		}) as unknown as typeof globalThis.fetch

		const tool = createVscodeWebSearchTool({ fetchImpl, env: {} })
		const out = await tool.execute({ query: "Marvisak VIctory github mirror alternative source", max_results: 5 }, context)
		expect(out).not.toContain("TGCOM24")
		expect(out).toContain("GitHub: PeixotoDEV/GTA-PC")
		expect(out).toContain("URL: https://github.com/PeixotoDEV/GTA-PC")
	})

	it("returns formatted Bing results directly and falls back to DuckDuckGo Lite if Bing is empty", async () => {
		const encoded = `a1${Buffer.from("https://example.com/article", "utf8").toString("base64url")}`
		const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
			const url = String(input)
			if (url.startsWith("https://www.bing.com/search")) {
				return new Response('<ol id="b_results"></ol>', { status: 200 })
			}
			if (url.startsWith("https://lite.duckduckgo.com/lite/")) {
				return new Response(
					`<a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fvictory-recomp" class="result-link">Victory Recomp Docs</a><td class="result-snippet">Fallback snippet for victory recomp</td>`,
					{ status: 200 },
				)
			}
			return new Response(JSON.stringify({ items: [], hits: [], query: { search: [] } }), { status: 200 })
		}) as unknown as typeof globalThis.fetch

		const tool = createVscodeWebSearchTool({ fetchImpl, env: {} })
		const out = await tool.execute({ query: "victory recomp", max_results: 3 }, context)
		expect(out).toContain('Web search results for "victory recomp" (1):')
		expect(out).toContain("1. Victory Recomp Docs")
		expect(out).toContain("URL: https://example.com/victory-recomp")

		// Primary path when Bing returns relevant results directly
		const bingFetch = vi.fn(async () => {
			return new Response(
				`<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&u=${encoded}">Example Article</a></h2><p>Direct example snippet</p></li>`,
				{ status: 200 },
			)
		}) as unknown as typeof globalThis.fetch
		const bingTool = createVscodeWebSearchTool({ fetchImpl: bingFetch, env: {} })
		const bingOut = await bingTool.execute({ query: "example article" }, context)
		expect(bingOut).toContain("1. Example Article")
		expect(bingOut).toContain("URL: https://example.com/article")
	})

	it("uses configured BRAVE_SEARCH_API_KEY as Tier 0 dedicated provider", async () => {
		const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
			const url = String(input)
			expect(url).toContain("api.search.brave.com/res/v1/web/search")
			return new Response(
				JSON.stringify({
					web: {
						results: [
							{
								title: "Brave Verified Result",
								url: "https://example.org/verified",
								description: "Clean official API result",
							},
						],
					},
				}),
				{ status: 200 },
			)
		}) as unknown as typeof globalThis.fetch

		const tool = createVscodeWebSearchTool({
			fetchImpl,
			env: { BRAVE_SEARCH_API_KEY: "test-key" },
		})
		const out = await tool.execute({ query: "anything general", max_results: 3 }, context)
		expect(out).toContain("1. Brave Verified Result")
		expect(out).toContain("URL: https://example.org/verified")
		expect(fetchImpl).toHaveBeenCalledTimes(1)
	})

	it("returns clear stop-searching guidance when all sources yield no relevant matches", async () => {
		const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
			const url = String(input)
			if (url.startsWith("https://www.bing.com/search")) {
				return new Response(
					`<li class="b_algo"><h2><a href="https://www.inps.it/">Portale INPS</a></h2><p>Servizi previdenziali</p></li>`,
					{ status: 200 },
				)
			}
			return new Response(JSON.stringify({ items: [], hits: [], query: { search: [] } }), { status: 200 })
		}) as unknown as typeof globalThis.fetch

		const tool = createVscodeWebSearchTool({ fetchImpl, env: {} })
		const out = await tool.execute({ query: "xyzzynonexistentproject999" }, context)
		expect(out).toContain("No relevant web search results found")
		expect(out).toContain("STOP searching")
		expect(out).toContain("BRAVE_SEARCH_API_KEY")
	})
})
