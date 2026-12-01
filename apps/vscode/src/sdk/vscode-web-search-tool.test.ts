import type { AgentToolContext } from "@cline/shared"
import { describe, expect, it, vi } from "vitest"
import {
	createVscodeWebSearchTool,
	decodeSearchResultUrl,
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
			},
		])
	})
})

describe("parseDuckDuckGoLiteHtml", () => {
	it("returns empty array when bot challenge is detected", () => {
		expect(parseDuckDuckGoLiteHtml('<div class="anomaly-modal">Verify</div>', 5)).toEqual([])
	})
})

describe("createVscodeWebSearchTool", () => {
	it("returns formatted Bing search results and falls back to DuckDuckGo Lite if empty", async () => {
		const encoded = `a1${Buffer.from("https://example.com/article", "utf8").toString("base64url")}`
		const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
			const url = String(input)
			if (url.startsWith("https://www.bing.com/search")) {
				return new Response('<ol id="b_results"></ol>', { status: 200 })
			}
			return new Response(
				`<a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fddg" class="result-link">DDG Result</a><td class="result-snippet">Fallback snippet</td>`,
				{ status: 200 },
			)
		}) as unknown as typeof globalThis.fetch

		const tool = createVscodeWebSearchTool({ fetchImpl })
		const out = await tool.execute({ query: "victory recomp", max_results: 3 }, context)
		expect(out).toContain('Web search results for "victory recomp" (1):')
		expect(out).toContain("1. DDG Result")
		expect(out).toContain("URL: https://example.com/ddg")
		expect(out).toContain("Fallback snippet")

		// Primary path when Bing returns results directly
		const bingFetch = vi.fn(async () => {
			return new Response(
				`<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&u=${encoded}">Example Title</a></h2><p>Direct snippet</p></li>`,
				{ status: 200 },
			)
		}) as unknown as typeof globalThis.fetch
		const bingTool = createVscodeWebSearchTool({ fetchImpl: bingFetch })
		const bingOut = await bingTool.execute({ query: "example" }, context)
		expect(bingOut).toContain("1. Example Title")
		expect(bingOut).toContain("URL: https://example.com/article")
	})
})
