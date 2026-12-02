import { describe, expect, it } from "vitest";
import {
	LoopDetectionTracker,
	normalizedToolCallSignature,
} from "./loop-detection";

describe("LoopDetectionTracker continuous soft-threshold enforcement", () => {
	it("continues returning soft blocks for every call >= softThreshold until hardThreshold aborts", () => {
		const tracker = new LoopDetectionTracker({
			softThreshold: 3,
			hardThreshold: 5,
		});

		expect(tracker.inspect({ name: "read_files", input: { path: ".git" } }).kind).toBe("ok");
		expect(tracker.inspect({ name: "read_files", input: { path: ".git" } }).kind).toBe("ok");
		// Calls 3 and 4 stay soft-blocked continuously rather than leaking call #4 as "ok"
		expect(tracker.inspect({ name: "read_files", input: { path: ".git" } }).kind).toBe("soft");
		expect(tracker.inspect({ name: "read_files", input: { path: ".git" } }).kind).toBe("soft");
		// Call 5 hits hardThreshold
		expect(tracker.inspect({ name: "read_files", input: { path: ".git" } }).kind).toBe("hard");
	});
});

describe("LoopDetectionTracker web research guards", () => {
	it("normalizes fetch_web_content by URL ignoring prompt variations and stops interleaved refetches", () => {
		const sig1 = normalizedToolCallSignature("fetch_web_content", {
			requests: [
				{ url: "https://gta6recomp.com/victory", prompt: "Find repo URL" },
			],
		});
		const sig2 = normalizedToolCallSignature("fetch_web_content", {
			requests: [
				{
					url: "https://GTA6RECOMP.com/victory/#section",
					prompt: "Find Fluxer link",
				},
			],
		});
		expect(sig1).toBe("web_url:https://gta6recomp.com/victory");
		expect(sig2).toBe(sig1);

		const tracker = new LoopDetectionTracker();
		expect(
			tracker.inspect({
				name: "fetch_web_content",
				input: {
					requests: [
						{ url: "https://gta6recomp.com/victory", prompt: "Prompt 1" },
					],
				},
			}).kind,
		).toBe("ok");

		// Interleave a web_search between identical-URL fetches
		expect(
			tracker.inspect({
				name: "web_search",
				input: { query: "victory mirror" },
			}).kind,
		).toBe("ok");

		expect(
			tracker.inspect({
				name: "fetch_web_content",
				input: {
					requests: [
						{ url: "https://gta6recomp.com/victory", prompt: "Prompt 2" },
					],
				},
			}).kind,
		).toBe("ok");

		expect(
			tracker.inspect({
				name: "web_search",
				input: { query: "victory fluxer" },
			}).kind,
		).toBe("ok");

		const third = tracker.inspect({
			name: "fetch_web_content",
			input: {
				requests: [
					{ url: "https://gta6recomp.com/victory", prompt: "Prompt 3" },
				],
			},
		});
		expect(third.kind).toBe("soft");
		expect(third.message).toMatch(/same URL 3 times/i);

		const fourth = tracker.inspect({
			name: "fetch_web_content",
			input: {
				requests: [
					{ url: "https://gta6recomp.com/victory", prompt: "Prompt 4" },
				],
			},
		});
		expect(fourth.kind).toBe("hard");
		expect(fourth.message).toMatch(/same URL 4 times/i);
	});

	it("detects cross-tool retries switching from fetch_web_content to curl on the same URL", () => {
		const url =
			"https://web.archive.org/timeweb/capture?filename=gta6recomp.com/victory";
		const fetchSig = normalizedToolCallSignature("fetch_web_content", {
			requests: [{ url, prompt: "Find archive" }],
		});
		const curlSig = normalizedToolCallSignature("run_commands", {
			commands: [`curl -s "${url}"`],
		});
		expect(curlSig).toBe(fetchSig);

		const tracker = new LoopDetectionTracker();
		expect(
			tracker.inspect({
				name: "fetch_web_content",
				input: { requests: [{ url }] },
			}).kind,
		).toBe("ok");
		expect(
			tracker.inspect({
				name: "run_commands",
				input: { commands: [`curl -s "${url}"`] },
			}).kind,
		).toBe("ok");
		expect(
			tracker.inspect({
				name: "run_commands",
				input: { commands: [`curl -i "${url}"`] },
			}).kind,
		).toBe("soft");
		expect(
			tracker.inspect({
				name: "run_commands",
				input: { commands: [`Invoke-WebRequest "${url}"`] },
			}).kind,
		).toBe("hard");
	});

	it("normalizes web_search queries regardless of word order or max_results", () => {
		const a = normalizedToolCallSignature("web_search", {
			query: "Marvisak VIctory github mirror",
			max_results: 5,
		});
		const b = normalizedToolCallSignature("web_search", {
			query: "mirror github VIctory Marvisak",
			max_results: 3,
		});
		expect(a).toBe(b);
	});

	it("caps runaway consecutive web research calls and resets on non-web tools", () => {
		const tracker = new LoopDetectionTracker();
		for (let i = 1; i <= 7; i++) {
			expect(
				tracker.inspect({
					name: "web_search",
					input: { query: `unique topic ${i}` },
				}).kind,
			).toBe("ok");
		}
		// 8th consecutive web call triggers soft warning
		const soft = tracker.inspect({
			name: "web_search",
			input: { query: "unique topic 8" },
		});
		expect(soft.kind).toBe("soft");
		expect(soft.message).toMatch(/8 consecutive web/i);

		// A non-web tool resets the consecutive web counter
		expect(
			tracker.inspect({
				name: "read_files",
				input: { files: [{ path: "README.md" }] },
			}).kind,
		).toBe("ok");
		expect(
			tracker.inspect({ name: "web_search", input: { query: "fresh topic 1" } })
				.kind,
		).toBe("ok");

		// Running 12 consecutive web calls hits hard escalation
		const tracker2 = new LoopDetectionTracker();
		for (let i = 1; i <= 11; i++) {
			tracker2.inspect({
				name: "web_search",
				input: { query: `distinct search ${i}` },
			});
		}
		const hard = tracker2.inspect({
			name: "web_search",
			input: { query: "distinct search 12" },
		});
		expect(hard.kind).toBe("hard");
		expect(hard.message).toMatch(/12 consecutive web/i);
	});
});
