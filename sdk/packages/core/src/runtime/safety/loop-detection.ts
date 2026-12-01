/**
 * Repeated tool-call loop detection.
 *
 * @see PLAN.md §3.1 — helpers moved from `packages/agents/src/context/loop-detection.ts`.
 * @see PLAN.md §3.2.3 — public surface of `LoopDetectionTracker`.
 *
 * The pure helpers (`createLoopDetectionState`, `resetLoopDetectionState`,
 * `toolCallSignature`, `checkRepeatedToolCall`) are ported verbatim. The
 * `LoopDetectionTracker` class is a thin wrapper that owns a
 * `LoopDetectionState` and exposes the `inspect()` / `reset()` surface that
 * `SessionRuntime` installs as a `beforeTool` hook per §3.2.3.
 */

import type { LoopDetectionConfig } from "@cline/shared";

// =============================================================================
// Pure helpers (verbatim port)
// =============================================================================

export interface LoopDetectionRecentCall {
	toolName: string;
	signature: string;
	normalizedSignature: string;
}

export interface LoopDetectionState {
	lastToolName: string;
	lastToolSignature: string;
	lastNormalizedSignature?: string;
	consecutiveIdenticalCount: number;
	recentCalls?: LoopDetectionRecentCall[];
	consecutiveWebResearchCount?: number;
	urlCallCounts?: Record<string, number>;
}

export function createLoopDetectionState(): LoopDetectionState {
	return {
		lastToolName: "",
		lastToolSignature: "",
		lastNormalizedSignature: "",
		consecutiveIdenticalCount: 0,
		recentCalls: [],
		consecutiveWebResearchCount: 0,
		urlCallCounts: {},
	};
}

export function resetLoopDetectionState(state: LoopDetectionState): void {
	state.lastToolName = "";
	state.lastToolSignature = "";
	state.lastNormalizedSignature = "";
	state.consecutiveIdenticalCount = 0;
	state.recentCalls = [];
	state.consecutiveWebResearchCount = 0;
	state.urlCallCounts = {};
}

function sortKeys(value: unknown): unknown {
	if (value == null || typeof value !== "object") return value;
	if (Array.isArray(value)) return value.map(sortKeys);
	const sorted: Record<string, unknown> = {};
	for (const key of Object.keys(value as Record<string, unknown>).sort()) {
		sorted[key] = sortKeys((value as Record<string, unknown>)[key]);
	}
	return sorted;
}

export function toolCallSignature(input: unknown): string {
	if (input == null) return "null";
	if (typeof input === "string") return input;
	if (typeof input !== "object") return String(input);
	try {
		return JSON.stringify(sortKeys(input));
	} catch {
		return String(input);
	}
}

function normalizeUrlForLoopCheck(rawUrl: string): string {
	const trimmed = rawUrl.trim();
	try {
		const parsed = new URL(trimmed);
		const pathname =
			parsed.pathname.length > 1
				? parsed.pathname.replace(/\/+$/, "")
				: parsed.pathname;
		return `${parsed.protocol}//${parsed.hostname.toLowerCase()}${parsed.port ? `:${parsed.port}` : ""}${pathname}${parsed.search}`;
	} catch {
		return trimmed.toLowerCase();
	}
}

function extractUrlsFromWebFetchInput(input: unknown): string[] {
	if (!input || typeof input !== "object") {
		return [];
	}
	const record = input as {
		url?: unknown;
		requests?: Array<{ url?: unknown }>;
	};
	const urls: string[] = [];
	if (typeof record.url === "string" && record.url.trim()) {
		urls.push(normalizeUrlForLoopCheck(record.url));
	}
	if (Array.isArray(record.requests)) {
		for (const req of record.requests) {
			if (
				req &&
				typeof req === "object" &&
				typeof req.url === "string" &&
				req.url.trim()
			) {
				urls.push(normalizeUrlForLoopCheck(req.url));
			}
		}
	}
	return urls;
}

const SEARCH_STOP_WORDS = new Set([
	"the",
	"and",
	"for",
	"with",
	"from",
	"that",
	"this",
	"how",
	"why",
	"what",
	"where",
	"when",
	"find",
	"search",
]);

function normalizeSearchQueryForLoopCheck(query: string): string {
	const tokens = Array.from(
		new Set(
			query
				.toLowerCase()
				.split(/[^a-z0-9_+-]+/i)
				.map((t) => t.trim())
				.filter(
					(t) =>
						(t.length >= 2 || /^\d+$/.test(t)) && !SEARCH_STOP_WORDS.has(t),
				),
		),
	).sort();
	return tokens.length > 0 ? tokens.join(" ") : query.trim().toLowerCase();
}

function extractDirectHttpUrlFromShellCommand(cmd: string): string | undefined {
	const trimmed = cmd.trim();
	if (
		!/^(?:curl(?:\.exe)?|wget(?:\.exe)?|iwr|invoke-webrequest|invoke-restmethod|irm)\b/i.test(
			trimmed,
		)
	) {
		return undefined;
	}
	const matches = trimmed.match(/https?:\/\/[^\s"'<>]+/gi);
	if (!matches || matches.length !== 1) {
		return undefined;
	}
	return normalizeUrlForLoopCheck(matches[0]);
}

function normalizeShellCommandForLoopCheck(cmd: string): string {
	return cmd
		.trim()
		.replace(
			/\s+(?:2>&1|2>\s*\$null|>\s*\$null|\*>\s*\$null|2>\s*\/dev\/null|>\s*\/dev\/null)\s*$/gi,
			"",
		)
		.replace(/\s+-(?:erroraction|ea)\s+silentlycontinue\b/gi, "")
		.replace(/\bchocolety\b/gi, "chocolatey")
		.replace(/\bchoco\.exe\b/gi, "chocolatey")
		.replace(/\bchoco\b/gi, "chocolatey")
		.replace(/\bwhere\.exe\b/gi, "where")
		.replace(/\s+/g, " ")
		.toLowerCase();
}

export function normalizedToolCallSignature(
	toolName: string,
	input: unknown,
	rawSignature?: string,
): string {
	const sig = rawSignature ?? toolCallSignature(input);
	if (toolName === "fetch_web_content" || toolName === "web_fetch") {
		const urls = extractUrlsFromWebFetchInput(input);
		if (urls.length === 1) {
			return `web_url:${urls[0]}`;
		}
		if (urls.length > 1) {
			return `web_urls:${JSON.stringify([...urls].sort())}`;
		}
		return sig;
	}
	if (
		toolName === "web_search" &&
		input !== null &&
		typeof input === "object" &&
		typeof (input as { query?: unknown }).query === "string"
	) {
		return `web_search:${normalizeSearchQueryForLoopCheck((input as { query: string }).query)}`;
	}
	if (
		toolName === "run_commands" &&
		input !== null &&
		typeof input === "object" &&
		Array.isArray((input as { commands?: unknown[] }).commands)
	) {
		const cmds = (input as { commands: unknown[] }).commands.map((c) => {
			if (typeof c === "string") {
				return normalizeShellCommandForLoopCheck(c);
			}
			if (
				c &&
				typeof c === "object" &&
				typeof (c as { command?: unknown }).command === "string"
			) {
				const args = Array.isArray((c as { args?: unknown[] }).args)
					? (c as { args: unknown[] }).args.map(String).join(" ")
					: "";
				return normalizeShellCommandForLoopCheck(
					`${(c as { command: string }).command} ${args}`,
				);
			}
			return String(c);
		});
		if (cmds.length === 1) {
			const directUrl = extractDirectHttpUrlFromShellCommand(cmds[0]);
			if (directUrl) {
				return `web_url:${directUrl}`;
			}
		}
		return JSON.stringify(cmds);
	}
	return sig;
}

export interface LoopCheckResult {
	softWarning: boolean;
	hardEscalation: boolean;
	effectiveCount?: number;
	customMessage?: string;
}

const RECENT_CALL_WINDOW = 8;
const WEB_URL_SOFT_LIMIT = 3;
const WEB_URL_HARD_LIMIT = 4;
const WEB_RESEARCH_SOFT_LIMIT = 8;
const WEB_RESEARCH_HARD_LIMIT = 12;

function isWebUrlNormalizedSig(normSig: string): boolean {
	return normSig.startsWith("web_url:") || normSig.startsWith("web_urls:");
}

function isWebResearchCall(toolName: string, normSig: string): boolean {
	return (
		toolName === "web_search" ||
		toolName === "fetch_web_content" ||
		toolName === "web_fetch" ||
		isWebUrlNormalizedSig(normSig)
	);
}

export function checkRepeatedToolCall(
	state: LoopDetectionState,
	toolName: string,
	signature: string,
	config: LoopDetectionConfig,
	normalizedSignature?: string,
): LoopCheckResult {
	const normSig = normalizedSignature ?? signature;
	const crossToolUrlMatch = isWebUrlNormalizedSig(normSig);
	const isConsecutiveMatch =
		(toolName === state.lastToolName || crossToolUrlMatch) &&
		(signature === state.lastToolSignature ||
			(Boolean(state.lastNormalizedSignature) &&
				normSig === state.lastNormalizedSignature));

	if (isConsecutiveMatch) {
		state.consecutiveIdenticalCount++;
	} else {
		state.consecutiveIdenticalCount = 1;
	}
	state.lastToolName = toolName;
	state.lastToolSignature = signature;
	state.lastNormalizedSignature = normSig;

	if (!state.recentCalls) {
		state.recentCalls = [];
	}
	state.recentCalls.push({
		toolName,
		signature,
		normalizedSignature: normSig,
	});
	if (state.recentCalls.length > RECENT_CALL_WINDOW) {
		state.recentCalls.shift();
	}

	const windowMatches = state.recentCalls.filter(
		(c) =>
			(c.toolName === toolName || crossToolUrlMatch) &&
			(c.signature === signature || c.normalizedSignature === normSig),
	).length;
	// NOTE: a previous heuristic counted *any* run_commands call in the window
	// (regardless of command text or outcome) and hard-stopped after 8 in a
	// row, warning after 6. Normal build/test/git workflows legitimately issue
	// many distinct shell commands back to back, so that rule produced false
	// "anti-loop" aborts. Only identical (or normalized-identical) calls count,
	// plus dedicated guards for repeated URL fetches and runaway web research.
	const effectiveCount = Math.max(
		state.consecutiveIdenticalCount,
		windowMatches,
	);

	// Dedicated web-URL repetition guard across the entire session (even when
	// interleaved with web_search or switched from fetch_web_content to curl).
	let urlHard = false;
	let urlSoft = false;
	let urlCount = 0;
	if (crossToolUrlMatch) {
		if (!state.urlCallCounts) {
			state.urlCallCounts = {};
		}
		urlCount = (state.urlCallCounts[normSig] ?? 0) + 1;
		state.urlCallCounts[normSig] = urlCount;
		const urlSoftThreshold = Math.min(config.softThreshold, WEB_URL_SOFT_LIMIT);
		const urlHardThreshold = Math.min(config.hardThreshold, WEB_URL_HARD_LIMIT);
		urlHard = urlCount >= urlHardThreshold;
		urlSoft = !urlHard && urlCount === urlSoftThreshold;
	}

	// Dedicated consecutive web-research thrashing guard (resets on any non-web tool).
	const isWebCall = isWebResearchCall(toolName, normSig);
	state.consecutiveWebResearchCount = isWebCall
		? (state.consecutiveWebResearchCount ?? 0) + 1
		: 0;
	const webCount = state.consecutiveWebResearchCount;
	const webHard = isWebCall && webCount >= WEB_RESEARCH_HARD_LIMIT;
	const webSoft = isWebCall && !webHard && webCount === WEB_RESEARCH_SOFT_LIMIT;

	const baseHard = effectiveCount >= config.hardThreshold;
	const baseSoft =
		state.consecutiveIdenticalCount === config.softThreshold ||
		(effectiveCount === config.softThreshold &&
			state.consecutiveIdenticalCount < config.softThreshold);

	if (baseHard || urlHard || webHard) {
		let customMessage: string | undefined;
		if (urlHard && !baseHard) {
			customMessage = `Requested the same URL ${urlCount} times in this session (changing \`prompt\` or retrying with \`curl\` yields no new content); stopping to avoid a loop. Summarize what you already found for the user.`;
		} else if (webHard && !baseHard) {
			customMessage = `Reached ${webCount} consecutive web search/fetch calls without concluding; stopping to prevent a web research loop. Answer the user now using the facts already verified.`;
		}
		return {
			softWarning: false,
			hardEscalation: true,
			effectiveCount: Math.max(effectiveCount, urlCount, webCount),
			customMessage,
		};
	}

	if (baseSoft || urlSoft || webSoft) {
		let customMessage: string | undefined;
		if (urlSoft && !baseSoft) {
			customMessage = `Requested the same URL ${urlCount} times in this session. Changing \`prompt\` or switching to \`curl\` will not return new content. Do NOT fetch this URL again; answer the user with what you already have or try a different source.`;
		} else if (webSoft && !baseSoft) {
			customMessage = `Made ${webCount} consecutive web search/fetch calls without progressing. Stop guessing URLs or repeating searches — synthesize what you already verified and answer the user now.`;
		}
		return {
			softWarning: true,
			hardEscalation: false,
			effectiveCount: Math.max(effectiveCount, urlCount, webCount),
			customMessage,
		};
	}

	return {
		softWarning: false,
		hardEscalation: false,
		effectiveCount,
	};
}

// =============================================================================
// Class wrapper (new — per PLAN.md §3.2.3)
// =============================================================================

/**
 * Verdict returned by {@link LoopDetectionTracker.inspect}.
 *
 * - `"ok"`   — no repeated call detected.
 * - `"soft"` — soft-warning threshold reached; SessionRuntime may surface a
 *              recovery notice but should not block the call.
 * - `"hard"` — hard-escalation threshold reached; SessionRuntime should
 *              stop the run with the provided `message`.
 */
export interface LoopDetectionVerdict {
	kind: "ok" | "soft" | "hard";
	message?: string;
}

/** Minimal call shape the tracker needs; matches `AgentToolCallPart` subset. */
export interface LoopDetectionCall {
	name: string;
	input: unknown;
}

const DEFAULT_CONFIG: LoopDetectionConfig = {
	softThreshold: 5,
	hardThreshold: 7,
};

/**
 * Per-session repeated-tool-call detector.
 *
 * `SessionRuntime` owns the instance and installs a `beforeTool` hook
 * (see `AgentRuntimeHooks.beforeTool`) that calls `inspect()` to decide
 * whether to return `{ skip, stop, reason }`.
 */
export class LoopDetectionTracker {
	private readonly config: LoopDetectionConfig;
	private readonly state: LoopDetectionState = createLoopDetectionState();

	constructor(config?: Partial<LoopDetectionConfig>) {
		this.config = {
			softThreshold: config?.softThreshold ?? DEFAULT_CONFIG.softThreshold,
			hardThreshold: config?.hardThreshold ?? DEFAULT_CONFIG.hardThreshold,
		};
	}

	inspect(call: LoopDetectionCall): LoopDetectionVerdict {
		const signature = toolCallSignature(call.input);
		const normSig = normalizedToolCallSignature(
			call.name,
			call.input,
			signature,
		);
		const result = checkRepeatedToolCall(
			this.state,
			call.name,
			signature,
			this.config,
			normSig,
		);
		const count = result.effectiveCount ?? this.state.consecutiveIdenticalCount;
		if (result.hardEscalation) {
			return {
				kind: "hard",
				message:
					result.customMessage ??
					`Detected ${count} consecutive identical calls to \`${call.name}\`; stopping to avoid a loop.`,
			};
		}
		if (result.softWarning) {
			return {
				kind: "soft",
				message:
					result.customMessage ??
					`Detected ${count} consecutive identical calls to \`${call.name}\`; consider trying a different approach. Do NOT repeat this command or tool call again.`,
			};
		}
		return { kind: "ok" };
	}

	reset(): void {
		resetLoopDetectionState(this.state);
	}
}
