import type { AgentToolContext } from "@cline/shared";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createWebFetchExecutor, htmlToText } from "./web-fetch";

const context: AgentToolContext = {
	agentId: "agent-1",
	conversationId: "conv-1",
	runId: "run-1",
	iteration: 1,
};

describe("htmlToText", () => {
	it("preserves resolved absolute, relative, and icon-only links while skipping anchors and javascript", () => {
		const html = `
			<html><body>
				<h1>VIctory</h1>
				<p>
					<a href="https://github.com/Marvisak/VIctory">Marvisak/VIctory on GitHub</a>
					<a href="https://fluxer.gg/jSpifb5D">Join Community on Fluxer</a>
					<a href="/post/victory-first-pc-bootup-gta6">Bootup Devlog</a>
					<a href="#top">Back to top</a>
					<a href="javascript:void(0)">Ignore JS</a>
					<a href="https://discord.gg/abc123" aria-label="Discord Invite"><svg></svg></a>
				</p>
			</body></html>
		`;
		const text = htmlToText(html, new URL("https://gta6recomp.com/victory"));
		expect(text).toContain(
			"Marvisak/VIctory on GitHub (https://github.com/Marvisak/VIctory)",
		);
		expect(text).toContain(
			"Join Community on Fluxer (https://fluxer.gg/jSpifb5D)",
		);
		expect(text).toContain(
			"Bootup Devlog (https://gta6recomp.com/post/victory-first-pc-bootup-gta6)",
		);
		expect(text).toContain("Discord Invite (https://discord.gg/abc123)");
		expect(text).not.toContain("javascript:void(0)");
		expect(text).toContain("\n");
	});
});

describe("createWebFetchExecutor", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("rejects search engine and site-search URLs and directs models to web_search", async () => {
		const fetchSpy = vi.spyOn(globalThis, "fetch");
		const webFetch = createWebFetchExecutor();

		await expect(
			webFetch(
				"https://www.google.com/search?q=victory+gta+6",
				"find info",
				context,
			),
		).rejects.toThrow(/Call the `web_search` tool/);

		await expect(
			webFetch(
				"https://www.reddit.com/r/GTA6/search/?q=victory",
				"find posts",
				context,
			),
		).rejects.toThrow(/Call the `web_search` tool/);

		await expect(
			webFetch(
				"https://gitlab.com/search/repositories?q=victory",
				"find repo",
				context,
			),
		).rejects.toThrow(/Call the `web_search` tool/);

		expect(fetchSpy).not.toHaveBeenCalled();
	});

	it("rejects JS/bot-gated HTML pages with actionable web_search guidance", async () => {
		vi.spyOn(globalThis, "fetch").mockResolvedValue(
			new Response(
				"<html><body>Please enable JavaScript to view this page.</body></html>",
				{
					status: 200,
					headers: { "content-type": "text/html; charset=utf-8" },
				},
			),
		);
		const webFetch = createWebFetchExecutor();

		await expect(
			webFetch(
				"https://discord.gg/victoryrecomp",
				"read announcements",
				context,
			),
		).rejects.toThrow(/JS-gated.*use `web_search`/i);
	});

	it("fetches direct article HTML, preserves links, and omits misleading Prompt echo", async () => {
		vi.spyOn(globalThis, "fetch").mockResolvedValue(
			new Response(
				'<html><body><h1>Docs</h1><p>Installation steps here. <a href="/guide">Read guide</a></p></body></html>',
				{
					status: 200,
					headers: { "content-type": "text/html; charset=utf-8" },
				},
			),
		);
		const webFetch = createWebFetchExecutor();
		const res = await webFetch(
			"https://example.com/docs",
			"extract install steps",
			context,
		);
		expect(res).toContain("Docs");
		expect(res).toContain("Installation steps here.");
		expect(res).toContain("Read guide (https://example.com/guide)");
		expect(res).not.toContain("--- Analysis Request ---");
	});

	it("short-circuits duplicate fetches of the same URL in the same run even with different prompts", async () => {
		const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(
			async () =>
				new Response(
					'<html><body><p>Page body <a href="https://fluxer.gg/jSpifb5D">Fluxer</a></p></body></html>',
					{
						status: 200,
						headers: { "content-type": "text/html; charset=utf-8" },
					},
				),
		);
		const webFetch = createWebFetchExecutor();

		const first = await webFetch(
			"https://gta6recomp.com/victory",
			"Find GitHub link",
			context,
		);
		expect(first).toContain("https://fluxer.gg/jSpifb5D");
		expect(fetchSpy).toHaveBeenCalledTimes(1);

		const second = await webFetch(
			"https://gta6recomp.com/victory/#links",
			"Find Fluxer community link",
			context,
		);
		expect(second).toContain("Already fetched earlier in this run");
		expect(fetchSpy).toHaveBeenCalledTimes(1);

		// A brand-new user turn (different runId) is allowed to re-fetch fresh content
		const freshRun = await webFetch("https://gta6recomp.com/victory", "", {
			...context,
			runId: "run-2",
		});
		expect(freshRun).toContain("https://fluxer.gg/jSpifb5D");
		expect(fetchSpy).toHaveBeenCalledTimes(2);
	});

	it("blocks retrying permanent 404/451 URLs within the same run without hitting the network again", async () => {
		const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
			new Response("Unavailable For Legal Reasons", {
				status: 451,
				statusText: "Unavailable For Legal Reasons",
			}),
		);
		const webFetch = createWebFetchExecutor();

		await expect(
			webFetch("https://github.com/Marvisak/VIctory", "check repo", context),
		).rejects.toThrow(/HTTP 451/);
		expect(fetchSpy).toHaveBeenCalledTimes(1);

		await expect(
			webFetch("https://github.com/Marvisak/VIctory", "try again", context),
		).rejects.toThrow(/Already failed fetching.*Do NOT retry/);
		expect(fetchSpy).toHaveBeenCalledTimes(1);
	});
});
