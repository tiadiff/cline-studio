import type { AgentToolContext } from "@cline/shared";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createWebFetchExecutor } from "./web-fetch";

const context: AgentToolContext = {
	agentId: "agent-1",
	conversationId: "conv-1",
	iteration: 1,
};

describe("createWebFetchExecutor", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("rejects search engine and site-search URLs and directs models to web_search", async () => {
		const fetchSpy = vi.spyOn(globalThis, "fetch");
		const webFetch = createWebFetchExecutor();

		await expect(
			webFetch("https://www.google.com/search?q=victory+gta+6", "find info", context),
		).rejects.toThrow(/Call the `web_search` tool/);

		await expect(
			webFetch("https://www.reddit.com/r/GTA6/search/?q=victory", "find posts", context),
		).rejects.toThrow(/Call the `web_search` tool/);

		await expect(
			webFetch("https://gitlab.com/search/repositories?q=victory", "find repo", context),
		).rejects.toThrow(/Call the `web_search` tool/);

		expect(fetchSpy).not.toHaveBeenCalled();
	});

	it("rejects JS/bot-gated HTML pages with actionable web_search guidance", async () => {
		vi.spyOn(globalThis, "fetch").mockResolvedValue(
			new Response("<html><body>Please enable JavaScript to view this page.</body></html>", {
				status: 200,
				headers: { "content-type": "text/html; charset=utf-8" },
			}),
		);
		const webFetch = createWebFetchExecutor();

		await expect(
			webFetch("https://discord.gg/victoryrecomp", "read announcements", context),
		).rejects.toThrow(/JS-gated.*use `web_search`/i);
	});

	it("fetches direct article HTML and converts it cleanly", async () => {
		vi.spyOn(globalThis, "fetch").mockResolvedValue(
			new Response("<html><body><h1>Docs</h1><p>Installation steps here.</p></body></html>", {
				status: 200,
				headers: { "content-type": "text/html; charset=utf-8" },
			}),
		);
		const webFetch = createWebFetchExecutor();
		const res = await webFetch("https://example.com/docs", "extract install steps", context);
		expect(res).toContain("Docs");
		expect(res).toContain("Installation steps here.");
	});
});
