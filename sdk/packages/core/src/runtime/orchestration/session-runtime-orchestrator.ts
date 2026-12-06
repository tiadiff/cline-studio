/**
 * Per-session `SessionRuntime` orchestrator.
 *
 * Owns all cross-turn state for one logical agent session:
 *
 *   - `ConversationStore`      — message transcript + session-started gate
 *   - `MistakeTracker`         — per-session consecutive-mistake counter
 *   - `LoopDetectionTracker`   — per-session repeated-tool-call detector
 *   - `MessageBuilder`         — provider-message assembly cache
 *   - `AgentRuntimeHooks`      — runtime-native hooks from config/extensions
 *   - `RuntimeEventAdapter`    — per-run stateful `AgentRuntimeEvent`
 *                                → legacy `AgentEvent` translator
 *   - listener registry        — host subscribers see legacy `AgentEvent`s
 *   - pending tool set, abort  — per-run lifecycle housekeeping
 *
 * A fresh `AgentRuntime` is instantiated per run via
 * `createAgentRuntime(createAgentRuntimeConfig({...}))`. All
 * session-level state outlives any one `AgentRuntime`, making
 * OAuth-retry and run replay feasible.
 */

import { randomUUID } from "node:crypto";
import type { AgentRuntime } from "@cline/agents";
import { createAgentRuntime } from "@cline/agents";
import {
	type AgentConfig,
	type AgentEvent,
	type AgentExtension,
	type AgentExtensionRegistry,
	type AgentExtensionRule,
	type AgentFinishReason,
	type AgentMessage,
	type AgentResult,
	type AgentRunResult,
	type AgentRuntimeEvent,
	type AgentRuntimeHooks,
	type AgentRuntimePrepareTurnContext,
	type AgentTool,
	type BasicLogger,
	type ContributionRegistry,
	createContributionRegistry,
	type ITelemetryService,
	isLikelyAuthError,
	type LegacyAgentUsage,
	type LoopDetectionConfig,
	type Message,
	type MessageWithMetadata,
	type ModelInfo,
	mergeModelOptions,
	modelSupportsImageInput,
	modelSupportsToolCalling,
	type ToolCallRecord,
	usesImageGenerationOperation,
} from "@cline/shared";
import { filterDisabledTools } from "../../services/global-settings";
import {
	createAgentModelFromConfig,
	resolveKnownModelsFromConfig,
} from "../../services/llms/handler-factory";
import {
	captureAuthRunRetry,
	captureMistakeLimitReached,
	captureSessionErrorRecorded,
} from "../../services/telemetry/core-events";
import { RunHealthObserver } from "../../services/telemetry/run-health";
import { toPersistedToolResultContent } from "../../session/persisted-tool-result-content";
import {
	DEFAULT_MAX_TOOL_RESULT_CHARS,
	getMessageBuilderOptionsFromEnv,
	MessageBuilder,
} from "../../session/services/message-builder";
import {
	prepareToolResultPreview,
	prepareToolResultRecovery,
	ToolResultCache,
} from "../../session/services/tool-result-cache";
import { ConversationStore } from "../../session/stores/conversation-store";
import {
	agentMessagesToMessages,
	agentMessagesToMessagesWithMetadata,
	messagesToAgentMessages,
} from "../config/agent-message-codec";
import { createAgentRuntimeConfig } from "../config/agent-runtime-config-builder";
import {
	type ConnectionUpdate,
	normalizeConnectionUpdate,
} from "../config/connection-update";
import { LoopDetectionTracker } from "../safety/loop-detection";
import { MistakeTracker } from "../safety/mistake-tracker";
import { RuntimeEventAdapter } from "./runtime-event-adapter";

export const SESSION_RUN_IN_PROGRESS_ERROR_CODE = "session_run_in_progress";

/**
 * A session was asked to shut down while one of its runs was still in flight and
 * no abort had been requested.
 *
 * Carries a code so callers can recognise it structurally after it crosses the
 * hub's JSON boundary, where an `Error` arrives as a bare message. Connectors use
 * it to tell "this thread's session is unusable" apart from a genuine run failure,
 * and to recover by starting a fresh session instead of wedging the thread.
 */
export class SessionRunInProgressError extends Error {
	readonly code = SESSION_RUN_IN_PROGRESS_ERROR_CODE;

	constructor(readonly agentId?: string) {
		super(
			`SessionRuntime.shutdown called while a run is in progress${agentId ? ` (agentId=${agentId})` : ""
			}`,
		);
		this.name = "SessionRunInProgressError";
	}
}

const CONSTRAINED_CONTEXT_WINDOW_MIN = 4_096;
const CONSTRAINED_CONTEXT_WINDOW_MAX = 65_536;

interface ConstrainedContextBudgets {
	maxToolResultChars: number;
	maxFileContentChars: number;
	maxReadOutputChars: number;
	maxReadLines: number;
	minOutdatedRewriteBytes: number;
	staleToolResultAfterMessages: number;
	staleSkillResultAfterMessages: number;
}

function resolveConstrainedContextBudgets(
	contextWindow: number | undefined,
): ConstrainedContextBudgets | undefined {
	if (
		typeof contextWindow !== "number" ||
		!Number.isFinite(contextWindow) ||
		contextWindow < CONSTRAINED_CONTEXT_WINDOW_MIN ||
		contextWindow > CONSTRAINED_CONTEXT_WINDOW_MAX
	) {
		return undefined;
	}
	const isUltraTight = contextWindow <= 16_384;
	return {
		maxToolResultChars: isUltraTight ? 4_000 : 6_000,
		maxFileContentChars: isUltraTight ? 12_000 : 20_000,
		maxReadOutputChars: isUltraTight ? 10_000 : 16_000,
		maxReadLines: isUltraTight ? 250 : 400,
		// Batch stale-read/decay rewrites in larger chunks so local llama.cpp
		// KV-cache prefixes stay warm instead of re-prefilling on every turn.
		minOutdatedRewriteBytes: isUltraTight ? 16_384 : 32_768,
		staleToolResultAfterMessages: isUltraTight ? 12 : 20,
		staleSkillResultAfterMessages: 8,
	};
}

function resolveModelContextWindow(
	modelInfo: ModelInfo | undefined,
	config?: AgentConfig,
): number | undefined {
	const providerModelInfo = (
		config?.providerConfig as
		| { modelInfo?: { maxInputTokens?: number; contextWindow?: number } }
		| undefined
	)?.modelInfo;
	const value =
		modelInfo?.maxInputTokens ??
		modelInfo?.contextWindow ??
		providerModelInfo?.maxInputTokens ??
		providerModelInfo?.contextWindow;
	return typeof value === "number" && Number.isFinite(value) && value > 0
		? value
		: undefined;
}

function formatToolResultError(output: unknown): string {
	if (typeof output === "string") {
		return output;
	}
	if (output instanceof Error) {
		return output.message;
	}
	try {
		return JSON.stringify(output);
	} catch {
		return String(output);
	}
}

async function resolveRuleContent(
	rule: AgentExtensionRule,
): Promise<string | undefined> {
	const content =
		typeof rule.content === "function" ? await rule.content() : rule.content;
	const trimmed = content.trim();
	return trimmed.length > 0 ? trimmed : undefined;
}

function mergeSystemPromptRules(
	systemPrompt: string,
	rules: ReadonlyArray<string>,
): string {
	const base = systemPrompt.trim();
	const additional = rules
		.map((rule) => rule.trim())
		.filter(Boolean)
		.join("\n\n");
	if (base && additional) {
		return `${base}\n\n${additional}`;
	}
	return base || additional;
}

function isToolEnabledByPolicies(
	toolName: string,
	toolPolicies: AgentConfig["toolPolicies"],
): boolean {
	const globalPolicy = toolPolicies?.["*"] ?? {};
	const toolPolicy = toolPolicies?.[toolName] ?? {};
	return (
		{
			...globalPolicy,
			...toolPolicy,
		}.enabled !== false
	);
}

function filterToolsByPolicies(
	tools: AgentTool[],
	toolPolicies: AgentConfig["toolPolicies"],
): AgentTool[] {
	return tools.filter((tool) =>
		isToolEnabledByPolicies(tool.name, toolPolicies),
	);
}

function filterAvailableExtensionTools(
	tools: AgentTool[],
	toolPolicies: AgentConfig["toolPolicies"],
): AgentTool[] {
	return filterDisabledTools(filterToolsByPolicies(tools, toolPolicies));
}

function extractMessageTextKey(msg: Message | MessageWithMetadata): string | undefined {
	if (msg.role !== "user" || !Array.isArray(msg.content) || msg.content.length !== 1) {
		return undefined;
	}
	const first = msg.content[0];
	if (first && typeof first === "object" && "type" in first && first.type === "text" && typeof first.text === "string") {
		return first.text;
	}
	return undefined;
}

function mergeRuntimeHooks(
	layers: Array<Partial<AgentRuntimeHooks> | undefined>,
): Partial<AgentRuntimeHooks> {
	const hooks = layers.filter(
		(layer): layer is Partial<AgentRuntimeHooks> => layer !== undefined,
	);
	if (hooks.length === 0) {
		return {};
	}

	return {
		beforeRun: async (ctx) => {
			let aggregate:
				| Awaited<ReturnType<NonNullable<AgentRuntimeHooks["beforeRun"]>>>
				| undefined;
			for (const hook of hooks) {
				const result = await hook.beforeRun?.(ctx);
				if (!result) continue;
				if (result.stop) return { ...aggregate, ...result };
				const appendContext = [aggregate?.appendContext, result.appendContext]
					.filter((value): value is string => Boolean(value?.trim()))
					.join("\n\n");
				aggregate = {
					...aggregate,
					...result,
					appendContext: appendContext || undefined,
				};
			}
			return aggregate;
		},
		afterRun: async (ctx) => {
			for (const hook of hooks) {
				await hook.afterRun?.(ctx);
			}
		},
		beforeModel: async (ctx) => {
			let request = ctx.request;
			let aggregate:
				| Awaited<ReturnType<NonNullable<AgentRuntimeHooks["beforeModel"]>>>
				| undefined;
			for (const hook of hooks) {
				const result = await hook.beforeModel?.({ ...ctx, request });
				if (!result) continue;
				if (result.stop) return { ...aggregate, ...result };
				aggregate = {
					...aggregate,
					...result,
					options: mergeModelOptions(aggregate?.options, result.options),
				};
				request = {
					...request,
					...(result.messages ? { messages: result.messages } : {}),
					...(result.tools ? { tools: result.tools } : {}),
					...(result.options
						? { options: mergeModelOptions(request.options, result.options) }
						: {}),
				};
			}
			return aggregate;
		},
		afterModel: async (ctx) => {
			for (const hook of hooks) {
				const result = await hook.afterModel?.(ctx);
				if (result?.stop) return result;
			}
			return undefined;
		},
		beforeTool: async (ctx) => {
			let input = ctx.input;
			let aggregate:
				| Awaited<ReturnType<NonNullable<AgentRuntimeHooks["beforeTool"]>>>
				| undefined;
			for (const hook of hooks) {
				const result = await hook.beforeTool?.({ ...ctx, input });
				if (!result) continue;
				if (result.stop || result.skip) return { ...aggregate, ...result };
				aggregate = { ...aggregate, ...result };
				if (Object.hasOwn(result, "input")) {
					input = result.input;
				}
			}
			return aggregate;
		},
		afterTool: async (ctx) => {
			let result = ctx.result;
			let aggregate:
				| Awaited<ReturnType<NonNullable<AgentRuntimeHooks["afterTool"]>>>
				| undefined;
			for (const hook of hooks) {
				const next = await hook.afterTool?.({ ...ctx, result });
				if (!next) continue;
				if (next.stop) return { ...aggregate, ...next };
				aggregate = { ...aggregate, ...next };
				if (next.result) {
					result = next.result;
				}
			}
			return aggregate;
		},
		onEvent: async (event) => {
			for (const hook of hooks) {
				await hook.onEvent?.(event);
			}
		},
	};
}

// =============================================================================
// Public types
// =============================================================================

/**
 * Listener invoked for every legacy `AgentEvent` produced by the
 * session runtime. Use `subscribeEvents(listener)` — it returns an
 * `unsubscribe` function.
 */
export type SessionEventListener = (event: AgentEvent) => void;

/** Subset of host-side deps needed by the session orchestrator. */
export interface SessionRuntimeOrchestratorDeps {
	readonly logger?: BasicLogger;
	readonly telemetry?: ITelemetryService;
	/**
	 * Test hook: override the `AgentRuntime` factory. Production
	 * callers leave this undefined and get the real `createAgentRuntime`.
	 */
	readonly createAgentRuntimeImpl?: (
		config: Parameters<typeof createAgentRuntime>[0],
	) => AgentRuntime;
}

/** Connection overrides applied via `updateConnection`. */
export type ConnectionOverrides = ConnectionUpdate;

/**
 * Inspects a tool result payload for array-shaped batch tools (such as
 * `read_files` or `search_codebase`) whose outer result lacks `isError: true`
 * even though every individual item failed (`success === false`).
 */
function extractAllFailedBatchErrorText(output: unknown): string | undefined {
	if (!Array.isArray(output) || output.length === 0) {
		return undefined;
	}
	const errors: string[] = [];
	for (const item of output) {
		if (!item || typeof item !== "object") {
			return undefined;
		}
		const record = item as { success?: unknown; error?: unknown };
		if (record.success !== false) {
			return undefined;
		}
		if (typeof record.error === "string" && record.error.trim().length > 0) {
			errors.push(record.error.trim());
		}
	}
	return errors.length > 0 ? errors.join("; ") : "All batch operations failed";
}

// =============================================================================
// SessionRuntime orchestrator
// =============================================================================

/**
 * Per-session orchestrator. Construct once per agent session; call
 * `run` / `continue` repeatedly. The class matches the subset of
 * runtime-facing session surface.
 */
export class SessionRuntime {
	private config: AgentConfig;
	private readonly agentId: string;
	private readonly parentAgentId?: string;
	private readonly logger?: BasicLogger;
	// §3.4.4 telemetry parity. Currently consumed by the MistakeTracker's
	// `onLimitTelemetry` hook (task.mistake_limit_reached); most other
	// runtime telemetry is emitted host-side from the agent event stream
	// (services/agent-events.ts).
	readonly telemetry?: ITelemetryService;
	private readonly conversation: ConversationStore;
	private readonly toolResultCache: ToolResultCache;
	private cacheableToolNames = new Set<string>();
	private readonly envMaxToolResultChars: number | undefined;
	private maxCachedResultChars: number;
	private pendingTerminalError:
		| Extract<AgentEvent, { type: "error" }>
		| undefined;
	private readonly mistakeTracker: MistakeTracker;
	private readonly loopTracker: LoopDetectionTracker;
	/**
	 * True when `execution.loopDetection === false` at construction
	 * time. Loop inspection is skipped entirely — the tracker still
	 * exists for API compatibility but is never fed.
	 */
	private readonly loopDetectionDisabled: boolean;
	// Host-owned provider request preparation. This runs immediately
	// before the model call so every loop iteration sees extension
	// message builders and API-safe normalization.
	readonly messageBuilder: MessageBuilder;
	/**
	 * Contribution registry that hosts extension-provided tools,
	 * commands, message builders, and providers. Lazily initialized
	 * on first run (parity with legacy `Agent.ensureExtensionsInitialized`
	 * at `packages/agents/src/agent.ts:1122-1147`).
	 */
	private readonly contributionRegistry: ContributionRegistry<
		AgentExtension,
		AgentTool,
		Message[]
	>;
	private extensionsInitialized = false;
	private readonly listeners = new Set<SessionEventListener>();
	private readonly createAgentRuntimeImpl: (
		config: Parameters<typeof createAgentRuntime>[0],
	) => AgentRuntime;

	/** Stable run id for the active run. */
	private activeRunId: string | null = null;
	/** True while a run is in flight. `canStartRun()` is the negation. */
	private running = false;
	/** True once `abort()` has been requested for the active run. */
	private abortRequested = false;
	/** Last abort reason requested for the active run. */
	private abortReason: string | undefined;
	/** Reference to the current run's `AgentRuntime` so `abort` can forward. */
	private activeRuntime: AgentRuntime | null = null;
	/** Promise returned from the current run so shutdown can await its drain. */
	private activeRunPromise: Promise<AgentResult> | null = null;
	/** Per-run `Agent → AgentEvent` adapter; `reset()` each run. */
	private readonly eventAdapter = new RuntimeEventAdapter();
	/** Session-shutdown gate — rejects late runs. */
	private shutdownCalled = false;
	/** Running tally of tool-call records for `AgentResult.toolCalls`. */
	private currentRunToolCalls: ToolCallRecord[] = [];
	/** Aggregated usage across the current run. */
	private currentRunUsage: LegacyAgentUsage = {
		inputTokens: 0,
		outputTokens: 0,
	};
	/** Tool-start timestamps for `ToolCallRecord.durationMs`. */
	private toolStartedAt = new Map<string, Date>();
	/** Tool-call input snapshot for `ToolCallRecord.input`. */
	private toolInputs = new Map<string, unknown>();
	/** Tracks toolCallIds already inspected by `beforeTool` so `tool-started` does not double-count. */
	private inspectedLoopToolCallIds = new Set<string>();
	/** Tracks toolCallIds that already triggered a hard-loop mistake record in `beforeTool`. */
	private hardLoopHandledToolCallIds = new Set<string>();
	/**
	 * Tracker recovery/stop notices appended to `this.conversation` during the active run,
	 * preserved across runtime snapshot replacements and injected into subsequent model requests.
	 */
	private currentRunNotices: MessageWithMetadata[] = [];
	private pendingModelNotices: MessageWithMetadata[] = [];
	/**
	 * Per-turn tool outcome counters used by the MistakeTracker wiring.
	 * Reset on every `turn-started` event; consumed on `turn-finished`
	 * to feed `mistakeTracker.record` when every tool call erred and no
	 * successful call landed. Matches legacy `agent.ts` tool-failure
	 * mistake-feed path (§3.4.6 + pre-Step-9 oracle lines 972-997).
	 */
	private currentTurnSuccessfulTools = 0;
	private currentTurnFailedTools = 0;
	private currentTurnFailureDetails: string[] = [];
	/**
	 * Serial queue for `MistakeTracker.record(...)` + loop-detection
	 * side-effects fired from the sync `handleRuntimeEvent` stream. The
	 * tracker's `record()` is async but the runtime event stream is
	 * synchronous, so we chain tracker work onto a promise and await it
	 * in `executeRun` before returning the `AgentResult`.
	 */
	private activeTrackerWork: Promise<void> = Promise.resolve();
	/** True when tracker logic has issued an abort for the active run. */
	private trackerAbortInFlight = false;
	/** Why the tracker stopped the run; returned as stop control from the hooks. */
	private trackerStopReason: string | undefined;
	private readonly handleExternalAbort = (): void => {
		this.abort(this.config.abortSignal?.reason);
	};

	constructor(config: AgentConfig, deps: SessionRuntimeOrchestratorDeps = {}) {
		this.config = config;
		this.agentId = `agent_${randomUUID()}`;
		this.parentAgentId = config.parentAgentId;
		this.logger = deps.logger ?? config.logger;
		this.telemetry = deps.telemetry ?? config.telemetry;
		this.createAgentRuntimeImpl =
			deps.createAgentRuntimeImpl ?? createAgentRuntime;

		this.conversation = new ConversationStore(config.initialMessages);
		this.toolResultCache = new ToolResultCache(
			config.sessionId ?? this.agentId,
		);
		const envMessageBuilderOptions = getMessageBuilderOptionsFromEnv();
		this.envMaxToolResultChars = envMessageBuilderOptions.maxToolResultChars;
		const initialBudgets = resolveConstrainedContextBudgets(
			resolveModelContextWindow(tryGetModelInfo(this.config), this.config),
		);
		const messageBuilderOptions = {
			...(initialBudgets
				? {
					maxToolResultChars: initialBudgets.maxToolResultChars,
					maxFileContentChars: initialBudgets.maxFileContentChars,
					// Keep read_files' self-windowed output intact while tightening
					// generic tool results (which now cache oversized payloads).
					maxReadResultChars: initialBudgets.maxFileContentChars,
					minOutdatedRewriteBytes: initialBudgets.minOutdatedRewriteBytes,
					staleToolResultAfterMessages:
						initialBudgets.staleToolResultAfterMessages,
					staleSkillResultAfterMessages:
						initialBudgets.staleSkillResultAfterMessages,
				}
				: {}),
			...envMessageBuilderOptions,
			// If an explicit env cap was supplied for maxToolResultChars, honor its
			// documented behavior of bounding read results too.
			...(envMessageBuilderOptions.maxToolResultChars !== undefined
				? { maxReadResultChars: undefined }
				: {}),
		};
		this.maxCachedResultChars =
			messageBuilderOptions.maxToolResultChars ?? DEFAULT_MAX_TOOL_RESULT_CHARS;
		this.messageBuilder = new MessageBuilder({
			...messageBuilderOptions,
			getToolResultRecovery: (result) =>
				this.cacheableToolNames.has(result.name ?? "")
					? { uri: this.toolResultCache.uriFor(result.tool_use_id) }
					: undefined,
		});
		this.contributionRegistry = createContributionRegistry<
			AgentExtension,
			AgentTool,
			Message[]
		>({
			extensions: config.extensions ? [...config.extensions] : [],
			setupContext: {
				session: config.extensionContext?.session,
				client: config.extensionContext?.client,
				user: config.extensionContext?.user,
				workspaceInfo: config.extensionContext?.workspace,
				automation: config.extensionContext?.automation,
				logger: config.extensionContext?.logger ?? this.logger,
				telemetry: config.extensionContext?.telemetry ?? this.telemetry,
			},
		});
		// Resolve + validate eagerly so `getExtensionRegistry()` is
		// callable before the first run (legacy parity with
		// `Agent` constructor at packages/agents/src/agent.ts:158-159).
		// `setup()` is deferred to `ensureExtensionsInitialized` on
		// the first run so async extension setup can't block the
		// constructor.
		this.contributionRegistry.resolve();
		this.contributionRegistry.validate();

		const maxMistakes = config.execution?.maxConsecutiveMistakes ?? 6;
		this.mistakeTracker = new MistakeTracker({
			maxConsecutiveMistakes: maxMistakes,
			onLimitReached: config.onConsecutiveMistakeLimitReached,
			onLimitTelemetry: (context) => {
				// Read connection fields from `this.config` at fire time so a
				// mid-session `updateConnection` is reflected in the event.
				captureMistakeLimitReached(this.telemetry, {
					ulid: this.config.sessionId ?? this.conversation.getConversationId(),
					model: this.config.modelId,
					provider: this.config.providerId,
					reason: context.reason,
					consecutiveMistakes: context.consecutiveMistakes,
					maxConsecutiveMistakes: context.maxConsecutiveMistakes,
					agentId: this.agentId,
					conversationId: this.conversation.getConversationId(),
					parentAgentId: this.parentAgentId,
					isSubagent: Boolean(this.parentAgentId),
				});
			},
			emit: (event) => this.emitLegacyEvent(event),
			log: (level, message, metadata) =>
				leveledLog(this.logger, level, message, metadata),
			agentId: this.agentId,
			getConversationId: () => this.conversation.getConversationId(),
			getActiveRunId: () => this.activeRunId ?? "",
			appendRecoveryNotice: (message, _reason) => {
				this.appendTrackerNotice(message);
			},
		});
		const loopDetectionInput = config.execution?.loopDetection;
		this.loopDetectionDisabled = loopDetectionInput === false;
		const loopConfig: Partial<LoopDetectionConfig> | undefined =
			loopDetectionInput === false || loopDetectionInput === undefined
				? undefined
				: loopDetectionInput;
		this.loopTracker = new LoopDetectionTracker(loopConfig);
	}

	private appendTrackerNotice(message: string): void {
		const notice: MessageWithMetadata = {
			role: "user",
			content: [{ type: "text", text: message }],
		};
		this.currentRunNotices.push(notice);
		this.pendingModelNotices.push(notice);
		this.conversation.appendMessage(notice);
	}

	private mergePreservedRunNotices(
		messages: MessageWithMetadata[],
	): MessageWithMetadata[] {
		if (this.currentRunNotices.length === 0) {
			return messages;
		}
		const existingUserTexts = new Set<string>();
		for (const msg of messages) {
			const key = extractMessageTextKey(msg);
			if (key !== undefined) {
				existingUserTexts.add(key);
			}
		}
		const missingNotices = this.currentRunNotices.filter((notice) => {
			const key = extractMessageTextKey(notice);
			return key !== undefined && !existingUserTexts.has(key);
		});
		if (missingNotices.length === 0) {
			return messages;
		}
		return [...messages, ...missingNotices];
	}

	// -------------------------------------------------------------------
	// Accessors & state mutators
	// -------------------------------------------------------------------

	getAgentId(): string {
		return this.agentId;
	}

	getConversationId(): string {
		return this.conversation.getConversationId();
	}

	getMessages(): MessageWithMetadata[] {
		return this.conversation.getMessages();
	}

	/** True when no run is currently active and the session is not shut down. */
	canStartRun(): boolean {
		return !this.running && !this.activeRunPromise && !this.shutdownCalled;
	}

	/**
	 * Snapshot of the contribution registry (tools, commands, and other
	 * extension contributions).
	 *
	 * Before the first run, the registry is in the `validate` phase:
	 * extensions are validated but their `setup()` callbacks have not
	 * run yet, so the snapshot only reflects eagerly-declared
	 * contributions. After the first `run()`/`continue()`, the
	 * registry is initialized (§`ensureExtensionsInitialized`), and
	 * the snapshot reflects everything extensions registered via
	 * `api.registerTool` / `registerCommand` / `registerMessageBuilder`
	 * / `registerProvider` / `registerAutomationEventType`.
	 */
	getExtensionRegistry(): AgentExtensionRegistry<AgentTool, Message[]> {
		return this.contributionRegistry.getRegistrySnapshot();
	}

	/** Append additional tools to every subsequent turn's runtime config. */
	addTools(tools: AgentTool[]): void {
		if (tools.length === 0) {
			return;
		}
		const existing = new Set(this.config.tools.map((tool) => tool.name));
		const merged = [...this.config.tools];
		for (const tool of tools) {
			if (!existing.has(tool.name)) {
				merged.push(tool);
				existing.add(tool.name);
			}
		}
		this.config = { ...this.config, tools: merged };
	}

	/** Mutate provider / reasoning fields for subsequent runs. */
	updateConnection(overrides: ConnectionOverrides): void {
		const updates = normalizeConnectionUpdate(overrides);
		const next: AgentConfig = { ...this.config };
		if (updates.providerId !== undefined) next.providerId = updates.providerId;
		if (updates.modelId !== undefined) next.modelId = updates.modelId;
		if (updates.apiKey !== undefined) next.apiKey = updates.apiKey;
		if (updates.baseUrl !== undefined) next.baseUrl = updates.baseUrl;
		if (updates.headers !== undefined) next.headers = updates.headers;
		if (updates.providerConfig !== undefined)
			next.providerConfig = updates.providerConfig;
		if (Object.hasOwn(updates, "reasoningEffort")) {
			next.reasoningEffort = updates.reasoningEffort ?? undefined;
		}
		if (Object.hasOwn(updates, "thinkingBudgetTokens")) {
			next.thinkingBudgetTokens = updates.thinkingBudgetTokens ?? undefined;
		}
		if (Object.hasOwn(updates, "thinking")) {
			next.thinking = updates.thinking ?? undefined;
			if (updates.thinking === false || updates.thinking === null) {
				next.reasoningEffort = undefined;
				next.thinkingBudgetTokens = undefined;
			}
		}
		this.config = next;
	}

	clearHistory(): void {
		this.conversation.clearHistory();
		this.resetConversationBoundaryTrackers();
	}

	restore(messages: readonly MessageWithMetadata[]): void {
		this.conversation.restore(messages);
		this.resetConversationBoundaryTrackers();
	}

	private resetConversationBoundaryTrackers(): void {
		this.toolResultCache.clear();
		this.messageBuilder.resetConversationState();
		this.mistakeTracker.reset();
		this.loopTracker.reset();
	}

	// -------------------------------------------------------------------
	// Event subscription (legacy shape)
	// -------------------------------------------------------------------

	/**
	 * Subscribe to **legacy** `AgentEvent`s. The session runtime
	 * translates the new `AgentRuntimeEvent` stream via
	 * `RuntimeEventAdapter` before fanout, so consumers see the
	 * pre-swap shape.
	 */
	subscribeEvents(listener: SessionEventListener): () => void {
		this.listeners.add(listener);
		return () => {
			this.listeners.delete(listener);
		};
	}

	// -------------------------------------------------------------------
	// Abort / shutdown
	// -------------------------------------------------------------------

	notifyPendingUserMessage(): void {
		this.activeRuntime?.notifyPendingUserMessage();
	}

	abort(reason?: unknown): void {
		const message =
			typeof reason === "string"
				? reason
				: reason instanceof Error
					? reason.message
					: reason === undefined
						? undefined
						: String(reason);
		this.abortRequested = true;
		this.abortReason = message;
		if (this.activeRunPromise) {
			/**
			 * Why this exists in hub mode:
			 *
			 * The TUI and the runtime are not always in the same process. In hub
			 * mode, the visible TUI talks to a shared daemon over websocket. When the
			 * user sends a prompt, the TUI sends a "start this run" command to the
			 * daemon. The daemon starts the AgentRuntime and stores the promise for
			 * that run as `activeRunPromise`.
			 *
			 * If the user presses Escape, the TUI sends a separate "cancel the
			 * current run" command to the daemon. Cancelling a run means aborting the
			 * AgentRuntime. That is supposed to interrupt the provider stream or any
			 * other in-flight async work, and the normal way that interruption shows
			 * up in JavaScript is a rejected promise. That rejection is not a bug by
			 * itself. It is the expected result of the user saying "stop this
			 * request."
			 *
			 * The important detail is that the rejection is already handled by the
			 * code path that started the run. The original "start this run" command
			 * is still awaiting `sessionHost.send(...)`, and that await is what
			 * should eventually turn the run result or run error into a reply/event
			 * for the client.
			 *
			 * The problem we hit was a timing gap inside the daemon process. The
			 * separate cancel command can call `activeRuntime.abort(message)` while
			 * the original start command is still waiting elsewhere. The abort can
			 * make `activeRunPromise` reject immediately. If the runtime reports that
			 * rejection before the original start command observes it, Node/Bun can
			 * briefly classify it as an `unhandledRejection`.
			 *
			 * In the hub daemon, `unhandledRejection` is fatal. That is normally the
			 * right policy because real unhandled errors should not be ignored. But
			 * for this cancellation path it meant Escape could kill the daemon even
			 * though the run error was expected and the original start command was
			 * still responsible for handling it. After the daemon died, the next
			 * prompt looked like it started loading, then silently stalled because
			 * the TUI was talking to a dead runtime process.
			 *
			 * This `.catch()` is not the real application-level error handling. It is
			 * only a local safety observer attached before we trigger the abort, so
			 * the daemon does not mistake an expected cancellation rejection for a
			 * process crash. We do not replace `activeRunPromise`, await this catch,
			 * or convert the rejection into success. The original start command, and
			 * any other caller awaiting `run()` / `continue()`, still receives the
			 * same result or error it would have received without this observer.
			 */
			void this.activeRunPromise.catch(() => { });
		}
		this.activeRuntime?.abort(message);
	}

	/** Shut the session down after any active run drains. */
	async shutdown(_reason?: string, _timeoutMs?: number): Promise<void> {
		if (this.running) {
			if (!this.abortRequested || !this.activeRunPromise) {
				throw new SessionRunInProgressError(this.agentId);
			}
			try {
				await this.activeRunPromise;
			} catch {
				// Draining an aborted run during shutdown must still complete session teardown.
			}
		} else if (this.activeRunPromise) {
			try {
				await this.activeRunPromise;
			} catch {
				// Ignore terminal run rejection while draining final settlement microtasks.
			}
		}
		if (this.shutdownCalled) {
			return;
		}
		this.shutdownCalled = true;
		this.toolResultCache.clear();
	}

	// -------------------------------------------------------------------
	// Run / continue
	// -------------------------------------------------------------------

	run(
		userMessage: string,
		userImages?: string[],
		userFiles?: string[],
	): Promise<AgentResult> {
		const rejection = this.getRunAdmissionError();
		if (rejection) return Promise.reject(rejection);
		this.conversation.resetForRun();
		this.resetConversationBoundaryTrackers();
		return this.executeRun({
			userMessage,
			userImages,
			userFiles,
			isContinue: false,
		});
	}

	continue(
		userMessage?: string,
		userImages?: string[],
		userFiles?: string[],
	): Promise<AgentResult> {
		const rejection = this.getRunAdmissionError();
		if (rejection) return Promise.reject(rejection);
		return this.executeRun({
			userMessage,
			userImages,
			userFiles,
			isContinue: true,
		});
	}

	// -------------------------------------------------------------------
	// Private implementation
	// -------------------------------------------------------------------

	private async composeSystemPrompt(
		availableToolNames: ReadonlySet<string>,
	): Promise<string> {
		const rules: string[] = [];
		for (const rule of this.contributionRegistry.getRegisteredRules()) {
			if (
				rule.whenToolAvailable &&
				!availableToolNames.has(rule.whenToolAvailable)
			) {
				continue;
			}
			const content = await resolveRuleContent(rule);
			if (content) {
				rules.push(content);
			}
		}
		return mergeSystemPromptRules(this.config.systemPrompt, rules);
	}

	private getRunAdmissionError(): Error | undefined {
		if (this.shutdownCalled)
			return new Error(
				`SessionRuntime.run called after shutdown (agentId=${this.agentId})`,
			);
		if (this.running || this.activeRunPromise)
			return new Error(
				`SessionRuntime state is "running"; call canStartRun() first (agentId=${this.agentId})`,
			);
		return undefined;
	}

	private executeRun(input: {
		userMessage?: string;
		userImages?: string[];
		userFiles?: string[];
		isContinue: boolean;
	}): Promise<AgentResult> {
		this.abortRequested = false;
		this.abortReason = undefined;
		let activePromise!: Promise<AgentResult>;
		activePromise = this.executeRunWithAuthRetry(input)
			.then(
				(result) => {
					if (result.finishReason === "error") {
						this.recordTerminalError(result.text, "result");
						return { ...result, messages: this.conversation.getMessages() };
					}
					this.pendingTerminalError = undefined;
					return result;
				},
				(error: unknown) => {
					this.recordTerminalError(
						error instanceof Error ? error.message : String(error),
						"thrown",
					);
					throw error;
				},
			)
			.finally(() => {
				this.abortRequested = false;
				this.abortReason = undefined;
				if (this.activeRunPromise === activePromise) {
					this.activeRunPromise = null;
				}
			});
		this.activeRunPromise = activePromise;
		return activePromise;
	}

	private recordTerminalError(
		message: string,
		source: "result" | "thrown",
	): void {
		this.conversation.appendMessage({
			id: `error_${randomUUID()}`,
			role: "assistant",
			content: [{ type: "text", text: message }],
			ts: Date.now(),
			metadata: { displayOnly: true, displayRole: "error" },
			modelInfo: { id: this.config.modelId, provider: this.config.providerId },
		});
		const event = this.pendingTerminalError;
		this.pendingTerminalError = undefined;
		this.emitLegacyEvent(
			event?.error.message === message
				? event
				: {
					type: "error",
					error: new Error(message),
					recoverable: false,
					iteration: 0,
				},
		);
		// Count terminal visible failures without collecting provider error text,
		// prompts, credentials, or transcript content.
		try {
			captureSessionErrorRecorded(this.telemetry, {
				sessionId: this.config.sessionId,
				provider: this.config.providerId,
				model: this.config.modelId,
				source,
			});
		} catch {
			// Telemetry must not prevent the transcript from being returned/saved.
		}
	}

	/**
	 * Retry a run once when it failed with an auth-like error and the host
	 * refreshed credentials via `config.onAuthError`. The failed attempt's
	 * trail is already persisted to the conversation store, so the retry
	 * continues from where the stream died instead of replaying the run.
	 */
	private async executeRunWithAuthRetry(input: {
		userMessage?: string;
		userImages?: string[];
		userFiles?: string[];
		isContinue: boolean;
	}): Promise<AgentResult> {
		const result = await this.executeRunInternal(input);
		if (
			this.abortRequested ||
			this.shutdownCalled ||
			result.finishReason !== "error" ||
			!this.config.onAuthError ||
			!isLikelyAuthError(result.text)
		) {
			return result;
		}
		const refreshed = await this.config.onAuthError().catch(() => false);
		if (!refreshed || this.abortRequested || this.shutdownCalled) {
			return result;
		}
		const retryResult = await this.executeRunInternal({ isContinue: true });
		captureAuthRunRetry(this.telemetry, this.config.providerId, {
			recovered: retryResult.finishReason !== "error",
		});
		return retryResult;
	}

	private async executeRunInternal(input: {
		userMessage?: string;
		userImages?: string[];
		userFiles?: string[];
		isContinue: boolean;
	}): Promise<AgentResult> {
		if (this.shutdownCalled) {
			throw new Error(
				`SessionRuntime.run called after shutdown (agentId=${this.agentId})`,
			);
		}
		if (this.running) {
			throw new Error(
				`SessionRuntime state is "running"; call canStartRun() first (agentId=${this.agentId})`,
			);
		}
		this.running = true;
		this.activeRunId = `run_${Date.now()}_${Math.random()
			.toString(36)
			.slice(2, 8)}`;

		let unsubscribe: (() => void) | undefined;
		let runHealth: RunHealthObserver | undefined;
		let runResult: AgentRunResult | undefined;
		let thrownError: Error | undefined;
		const startedAt = new Date();

		try {
			// Lazily initialize contribution-registry extensions on the
			// first run, before runtime construction.
			await this.initializeExtensions();
			this.eventAdapter.reset();
			this.pendingTerminalError = undefined;
			this.currentRunToolCalls = [];
			this.currentRunUsage = { inputTokens: 0, outputTokens: 0 };
			this.toolStartedAt.clear();
			this.toolInputs.clear();
			this.inspectedLoopToolCallIds.clear();
			this.hardLoopHandledToolCallIds.clear();
			this.currentRunNotices = [];
			this.pendingModelNotices = [];
			this.currentTurnSuccessfulTools = 0;
			this.currentTurnFailedTools = 0;
			this.currentTurnFailureDetails = [];
			this.activeTrackerWork = Promise.resolve();
			this.trackerAbortInFlight = false;
			this.trackerStopReason = undefined;

			const effectiveUserMessage = input.userMessage;

			// Append the user turn (if any) to the conversation store. This
			// must happen BEFORE we snapshot `initialMessages` below so the
			// runtime sees the user message as part of its seed — we then
			// pass an empty input to `runtime.run()` so the runtime does not
			// append the message a second time (AgentRuntime.execute treats
			// a falsy input as "no additional messages", per
			// packages/agents/src/agent-runtime.ts normalizeInput path).
			if (effectiveUserMessage !== undefined) {
				const content = await buildUserTurnContent(
					effectiveUserMessage,
					input.userImages,
					input.userFiles,
					this.config.userFileContentLoader,
				);
				this.conversation.appendMessage({
					id: randomUUID(),
					role: "user",
					content,
				});
			}

			// Build the AgentRuntime for this turn.
			const agentModel = createAgentModelFromConfig(
				this.config,
				this.logger,
				this.telemetry,
			);
			// Merge extension-contributed tools with the config-declared
			// tools for this turn. Extensions register tools via
			// `api.registerTool` during `setup()` — parity with legacy
			// `Agent.ensureExtensionsInitialized` at pre-Step-9 `agent.ts:1140-1146`
			// which merged `this.contributionRegistry.getRegisteredTools()`
			// into `this.config.tools`. Dedupe by name so a config tool
			// wins over a same-named extension tool (legacy behaviour:
			// `validateTools` rejects duplicates; here we prefer the
			// explicitly-declared config tool).
			const extensionToolsByName = new Map<string, AgentTool>();
			for (const tool of this.contributionRegistry.getRegisteredTools()) {
				extensionToolsByName.set(tool.name, tool);
			}
			const extensionTools = filterAvailableExtensionTools(
				[...extensionToolsByName.values()],
				this.config.toolPolicies,
			);
			const mergedToolsByName = new Map<string, AgentTool>();
			for (const tool of extensionTools) {
				mergedToolsByName.set(tool.name, tool);
			}
			for (const tool of this.config.tools) {
				mergedToolsByName.set(tool.name, tool);
			}
			const conversationId = this.conversation.getConversationId();
			const modelInfo = tryGetModelInfo(this.config);
			const dedicatedImageGeneration = usesImageGenerationOperation(
				modelInfo ?? {},
			);
			const toolCallingDisabled =
				dedicatedImageGeneration || !modelSupportsToolCalling(modelInfo ?? {});
			const availableTools = filterAvailableExtensionTools(
				Array.from(mergedToolsByName.values()),
				this.config.toolPolicies,
			);
			const tools = toolCallingDisabled ? [] : availableTools;
			const systemPrompt = await this.composeSystemPrompt(
				new Set(tools.map((tool) => tool.name)),
			);
			// Seed initialMessages with the full prior transcript (including
			// the user message we just appended) so multi-turn history is
			// preserved across runs. Fixes P1 #1: prior turns were silently
			// lost because `createAgentRuntimeConfig` received no seed and
			// `replaceMessages(runResult.messages)` downstream overwrote the
			// conversation with just the current-turn trail.
			const initialMessages = messagesToAgentMessages(
				this.conversation.getMessages(),
			);
			this.cacheableToolNames = new Set(
				tools
					.filter((tool) => tool.resultPolicy === "cache-oversized")
					.map((tool) => tool.name.toLowerCase()),
			);
			runHealth =
				this.telemetry &&
				new RunHealthObserver(this.telemetry, {
					sessionId: this.config.sessionId,
					isSubagent: Boolean(this.parentAgentId),
					providerId: this.config.providerId,
					modelId: this.config.modelId,
				});
			const turnConstrainedBudgets = resolveConstrainedContextBudgets(
				resolveModelContextWindow(modelInfo, this.config),
			);
			this.maxCachedResultChars =
				this.envMaxToolResultChars ??
				turnConstrainedBudgets?.maxToolResultChars ??
				DEFAULT_MAX_TOOL_RESULT_CHARS;
			const runtimeConfig = createAgentRuntimeConfig({
				agentConfig: this.config,
				sessionId: this.config.sessionId,
				agentId: this.agentId,
				conversationId,
				parentAgentId: this.parentAgentId,
				model: agentModel,
				logger: this.logger,
				telemetry: this.telemetry,
				runEndTelemetryProperties: runHealth
					? () => runHealth!.endProperties()
					: undefined,
				tools,
				toolContextMetadata: {
					modelSupportsImages: modelSupportsImageInput(modelInfo ?? {}),
					...(turnConstrainedBudgets
						? {
							maxReadOutputChars: turnConstrainedBudgets.maxReadOutputChars,
							maxReadLines: turnConstrainedBudgets.maxReadLines,
						}
						: {}),
					...this.config.toolContextMetadata,
					toolResultCache: this.toolResultCache,
				},
				hooks: this.createRuntimeHooks(),
				prepareTurn: this.createRuntimePrepareTurn(modelInfo, tools),
				initialMessages,
				completionPolicy: toolCallingDisabled ? null : undefined,
				systemPrompt,
			});
			const runtime = this.createAgentRuntimeImpl(runtimeConfig);
			this.activeRuntime = runtime;

			// Subscribe to runtime events; fan out legacy events to listeners
			// and keep private book-keeping for tool-call records / usage.
			unsubscribe = runtime.subscribe((event: AgentRuntimeEvent) => {
				// AgentRuntime does not accept abort() until run-started. Retain an abort
				// requested during finite startup and forward it at that existing lifecycle
				// boundary instead of adding a second initialization-cancellation path.
				if (event.type === "run-started" && this.abortRequested) {
					runtime.abort(this.abortReason);
				}
				runHealth?.observe(event);
				this.handleRuntimeEvent(event);
			});
			if (this.config.abortSignal) {
				if (this.config.abortSignal.aborted) {
					this.handleExternalAbort();
				} else {
					this.config.abortSignal.addEventListener(
						"abort",
						this.handleExternalAbort,
						{ once: true },
					);
				}
			}

			try {
				// Pass empty input so AgentRuntime does not duplicate the
				// user message we already seeded via `initialMessages`. The
				// runtime's `normalizeInput` treats `""`/`undefined` as
				// "no extra messages".
				if (input.isContinue) {
					runResult = await runtime.continue(undefined);
				} else {
					runResult = await runtime.run("");
				}
			} catch (error) {
				thrownError = error instanceof Error ? error : new Error(String(error));
			}

			// Drain any in-flight tracker work (mistake/loop side-effects
			// queued from handleRuntimeEvent) before syncing the final transcript
			// so recovery/stop notices are never lost.
			try {
				await this.activeTrackerWork;
			} catch (error) {
				this.logger?.error?.(
					"SessionRuntime tracker work failed during drain",
					{ agentId: this.agentId, error },
				);
			}

			// Persist the runtime's message trail back into the conversation
			// store so later turns see assistant output, while preserving any
			// recovery/stop notices appended by MistakeTracker or LoopDetectionTracker.
			if (runResult && runResult.messages.length > 0) {
				const replacement = this.mergePreservedRunNotices(
					agentMessagesToMessagesWithMetadata(runResult.messages),
				);
				this.conversation.replaceMessages(replacement);
			}
		} finally {
			unsubscribe?.();
			runHealth?.dispose();
			this.config.abortSignal?.removeEventListener(
				"abort",
				this.handleExternalAbort,
			);
			try {
				await this.activeTrackerWork;
			} catch (error) {
				this.logger?.error?.(
					"SessionRuntime tracker work failed during drain",
					{ agentId: this.agentId, error },
				);
			}
			this.activeRuntime = null;
			this.running = false;
		}

		const endedAt = new Date();
		try {
			return this.buildLegacyResult({
				runResult,
				thrownError,
				startedAt,
				endedAt,
			});
		} finally {
			this.activeRunId = null;
		}
	}

	/**
	 * Initialize the contribution registry once per session. Runs
	 * extension `setup()` callbacks so they can `registerTool`,
	 * `registerCommand`, `registerMessageBuilder`, and
	 * `registerProvider`. Matches legacy `Agent.ensureExtensionsInitialized`
	 * at pre-Step-9 `agent.ts:1122-1147`:
	 *
	 *   - on `hookErrorMode === "throw"`, setup failures propagate;
	 *   - otherwise setup failures emit a recoverable `error` event
	 *     via the legacy event channel and leave the registry
	 *     partially initialized.
	 *
	 * Idempotent: subsequent calls are no-ops once the registry has
	 * been activated.
	 */
	private extensionInitialization?: Promise<void>;
	async initializeExtensions(): Promise<void> {
		this.extensionInitialization ??= this.ensureExtensionsInitialized().catch(
			(error) => {
				this.extensionInitialization = undefined;
				throw error;
			},
		);
		return this.extensionInitialization;
	}
	private async ensureExtensionsInitialized(): Promise<void> {
		if (this.extensionsInitialized) {
			return;
		}
		try {
			await this.contributionRegistry.initialize({
				tolerateSetupErrors: this.config.hookErrorMode !== "throw",
			});
		} catch (error) {
			if (this.config.hookErrorMode === "throw") {
				throw error;
			}
			this.emitLegacyEvent({
				type: "error",
				error: error instanceof Error ? error : new Error(String(error)),
				recoverable: true,
				iteration: 0,
			});
		}
		this.extensionsInitialized = true;
	}

	private createRuntimeHooks(): Partial<AgentRuntimeHooks> {
		const hooks = mergeRuntimeHooks([
			this.config.hooks,
			...this.contributionRegistry
				.getValidatedExtensions()
				.map((extension) => extension.hooks),
		]);
		// Mistake-limit decisions run on activeTrackerWork, off the agent loop.
		// Holding each model/tool boundary on it pauses the run while the
		// onConsecutiveMistakeLimitReached callback (e.g. a user prompt) decides;
		// it is already settled in every other turn. Failures are logged by the
		// end-of-run drain, not raised here. A Stop decision is returned as stop
		// control: abort alone does not keep the rest of a tool batch from running.
		const trackerSettled = async () => {
			await this.activeTrackerWork.catch(() => undefined);
			return this.trackerAbortInFlight
				? { stop: true as const, reason: this.trackerStopReason }
				: undefined;
		};
		return {
			...hooks,
			beforeTool: async (ctx) => {
				const stopped = await trackerSettled();
				if (stopped) return stopped;
				if (
					!this.trackerAbortInFlight &&
					!this.loopDetectionDisabled &&
					ctx?.toolCall?.toolName
				) {
					if (ctx.toolCall.toolCallId) {
						this.inspectedLoopToolCallIds.add(ctx.toolCall.toolCallId);
					}
					const verdict = this.loopTracker.inspect({
						name: ctx.toolCall.toolName,
						input: ctx.input ?? ctx.toolCall.input,
					});
					if (verdict.kind === "hard") {
						if (ctx.toolCall.toolCallId) {
							this.hardLoopHandledToolCallIds.add(ctx.toolCall.toolCallId);
						}
						const stopMsg =
							verdict.message ??
							`Detected repeated tool calls to \`${ctx.toolCall.toolName}\`; stopping to avoid a loop.`;
						this.enqueueMistakeRecord({
							iteration: ctx.snapshot?.iteration ?? 0,
							reason: "tool_execution_failed",
							forceAtLimit: true,
							details: stopMsg,
						});
						const afterHard = await trackerSettled();
						if (afterHard) {
							return {
								...afterHard,
								skip: true,
								reason: stopMsg,
							};
						}
						return {
							skip: true,
							reason: stopMsg,
						};
					}
					if (verdict.kind === "soft" && verdict.message) {
						return {
							skip: false,
							appendContext: `[LOOP PREVENTION NOTICE] ${verdict.message}`,
						};
					}
				}
				return hooks.beforeTool?.(ctx);
			},
			afterTool: async (ctx) => {
				const stopped = await trackerSettled();
				if (stopped) return stopped;
				const control = await hooks.afterTool?.(ctx);
				const result = control?.result ?? ctx.result;
				if (ctx.tool.resultPolicy === "cache-oversized") {
					const { text: previewText } = prepareToolResultPreview(
						toPersistedToolResultContent(result.output),
					);
					if (
						typeof previewText === "string" &&
						previewText.length > this.maxCachedResultChars
					) {
						const { text } = prepareToolResultRecovery(result.output);
						if (typeof text === "string")
							this.toolResultCache.store(ctx.toolCall.toolCallId, text);
					}
				}
				return control;
			},
			beforeModel: async (ctx) => {
				const stopped = await trackerSettled();
				if (stopped) return stopped;
				const control = await hooks.beforeModel?.(ctx);
				if (control?.stop) {
					return control;
				}
				let messages = control?.messages ?? ctx.request.messages;
				if (this.pendingModelNotices.length > 0) {
					const noticesToInject = this.pendingModelNotices.splice(0);
					const agentNotices = messagesToAgentMessages(noticesToInject);
					messages = [...messages, ...agentNotices];
				}
				const preparedMessages =
					await this.prepareMessagesForModelRequest(messages);
				return {
					...control,
					messages: preparedMessages,
				};
			},
		};
	}

	private createRuntimePrepareTurn(
		modelInfo: ModelInfo | undefined,
		tools: AgentTool[],
	):
		| ((context: AgentRuntimePrepareTurnContext) => Promise<
			| {
				messages?: readonly AgentMessage[];
				systemPrompt?: string;
			}
			| undefined
		>)
		| undefined {
		const prepareTurn = this.config.prepareTurn;
		if (!prepareTurn) {
			return undefined;
		}

		return async (context) => {
			const messages = agentMessagesToMessagesWithMetadata(context.messages);
			const apiMessages = await this.prepareProviderMessagesForApi(messages);
			const result = await prepareTurn({
				agentId: context.agentId,
				conversationId:
					context.conversationId ?? this.conversation.getConversationId(),
				parentAgentId: context.parentAgentId ?? null,
				iteration: context.iteration,
				messages,
				apiMessages,
				abortSignal: context.signal ?? new AbortController().signal,
				systemPrompt: context.systemPrompt ?? "",
				tools,
				model: {
					id: this.config.modelId,
					provider: this.config.providerId,
					info: modelInfo,
				},
				overflowRecovery: context.overflowRecovery,
				previousRequestInputTokens: context.previousRequestInputTokens,
				emitStatusNotice: context.emitStatusNotice,
			});
			if (!result) {
				return undefined;
			}
			return {
				...(result.messages
					? { messages: messagesToAgentMessages(result.messages) }
					: {}),
				...(result.systemPrompt !== undefined
					? { systemPrompt: result.systemPrompt }
					: {}),
			};
		};
	}

	private async prepareMessagesForModelRequest(
		messages: readonly AgentMessage[],
	): Promise<AgentMessage[]> {
		const providerMessages = await this.prepareProviderMessagesForApi(
			agentMessagesToMessages(messages),
		);
		return messagesToAgentMessages(providerMessages);
	}

	/**
	 * Projects canonical messages into the provider-request shape: extension
	 * message builders, then `MessageBuilder.buildForApi` (tool-result
	 * truncation, repairs). Produces the `apiMessages` given to `prepareTurn`.
	 */
	async prepareProviderMessagesForApi(
		messages: MessageWithMetadata[],
	): Promise<MessageWithMetadata[]> {
		let providerMessages = messages;
		const messageBuilders =
			this.contributionRegistry.getRegistrySnapshot().messageBuilder;
		for (const builder of messageBuilders) {
			providerMessages = await builder.build(providerMessages);
		}
		return this.messageBuilder.buildForApi(providerMessages);
	}

	private handleRuntimeEvent(event: AgentRuntimeEvent): void {
		// Track tool-call records before translation so the timing data
		// is available to observers via `AgentResult.toolCalls`.
		switch (event.type) {
			case "message-added":
			case "assistant-message": {
				this.syncConversationFromRuntimeMessage(event.snapshot.messages, [
					event.message,
				]);
				break;
			}
			case "turn-started": {
				this.toolResultCache.advanceIteration();
				// Reset per-turn tool-outcome counters used by the
				// MistakeTracker wiring. Parity with pre-Step-9
				// agent.ts which accumulates per-iteration success/fail
				// counts and feeds them into recordMistake at the
				// turn boundary.
				this.currentTurnSuccessfulTools = 0;
				this.currentTurnFailedTools = 0;
				this.currentTurnFailureDetails = [];
				break;
			}
			case "tool-started": {
				this.toolStartedAt.set(event.toolCall.toolCallId, new Date());
				this.toolInputs.set(event.toolCall.toolCallId, event.toolCall.input);
				if (
					event.toolCall.execution ||
					this.inspectedLoopToolCallIds.has(event.toolCall.toolCallId)
				) {
					break;
				}
				// Fallback loop-detection inspection for runtimes/tests that emit
				// `tool-started` directly without invoking `beforeTool`.
				this.inspectLoopForToolCall(
					event.toolCall.toolName,
					event.toolCall.input,
					event.iteration,
				);
				break;
			}
			case "tool-finished": {
				const startedAt = this.toolStartedAt.get(event.toolCall.toolCallId);
				const endedAt = new Date();
				const input = this.toolInputs.get(event.toolCall.toolCallId);
				this.toolStartedAt.delete(event.toolCall.toolCallId);
				this.toolInputs.delete(event.toolCall.toolCallId);
				const resultPart = event.message.content.find(
					(part) => part.type === "tool-result",
				);
				const isExplicitError =
					resultPart?.type === "tool-result" && resultPart.isError === true;
				const batchFailureError =
					!isExplicitError && resultPart?.type === "tool-result"
						? extractAllFailedBatchErrorText(resultPart.output)
						: undefined;
				const isError = isExplicitError || batchFailureError !== undefined;
				const errorText = isExplicitError
					? formatToolResultError(
						resultPart?.type === "tool-result"
							? resultPart.output
							: undefined,
					)
					: batchFailureError;
				const record: ToolCallRecord = {
					id: event.toolCall.toolCallId,
					name: event.toolCall.toolName,
					execution: event.toolCall.execution,
					input,
					output:
						resultPart?.type === "tool-result" ? resultPart.output : undefined,
					error: errorText,
					durationMs:
						startedAt === undefined
							? 0
							: endedAt.getTime() - startedAt.getTime(),
					startedAt: startedAt ?? endedAt,
					endedAt,
				};
				this.currentRunToolCalls.push(record);
				if (
					event.toolCall.execution ||
					this.hardLoopHandledToolCallIds.has(event.toolCall.toolCallId)
				) {
					break;
				}
				// Per-turn success/failure bookkeeping for MistakeTracker.
				if (isError) {
					this.currentTurnFailedTools += 1;
					if (errorText) {
						this.currentTurnFailureDetails.push(
							`[${event.toolCall.toolName}] ${errorText}`,
						);
					}
				} else {
					this.currentTurnSuccessfulTools += 1;
				}
				break;
			}
			case "turn-finished": {
				// End-of-turn mistake evaluation: legacy parity (pre-Step-9
				// agent.ts L972-997). When some tool calls failed and the
				// turn had no successful tool calls, record a mistake;
				// reset on productive turns.
				const failed = this.currentTurnFailedTools;
				const succeeded = this.currentTurnSuccessfulTools;
				if (failed > 0 && succeeded === 0) {
					const details = this.currentTurnFailureDetails.join("; ");
					this.enqueueMistakeRecord({
						iteration: event.iteration,
						reason: "tool_execution_failed",
						details: `${failed} tool call(s) failed${details ? `: ${details}` : ""
							}`,
					});
				} else if (succeeded > 0) {
					// Productive turn — reset the tracker so transient
					// failures don't accumulate across unrelated turns.
					this.mistakeTracker.reset();
				}
				break;
			}
			case "usage-updated": {
				this.currentRunUsage = {
					inputTokens: event.usage.inputTokens,
					outputTokens: event.usage.outputTokens,
					cacheReadTokens:
						event.usage.cacheReadTokens > 0
							? event.usage.cacheReadTokens
							: undefined,
					cacheWriteTokens:
						event.usage.cacheWriteTokens > 0
							? event.usage.cacheWriteTokens
							: undefined,
					totalCost: event.usage.totalCost,
				};
				break;
			}
			default:
				break;
		}
		for (const legacy of this.eventAdapter.translate(event)) {
			if (legacy.type === "error" && !legacy.recoverable) {
				// Auth retry is an internal attempt, not a terminal public failure.
				this.pendingTerminalError = legacy;
				continue;
			}
			this.emitLegacyEvent(legacy);
		}
	}

	private syncConversationFromRuntimeMessage(
		snapshotMessages: readonly AgentMessage[],
		fallbackMessages: readonly AgentMessage[],
	): void {
		if (snapshotMessages.length > 0) {
			this.conversation.replaceMessages(
				this.mergePreservedRunNotices(
					agentMessagesToMessagesWithMetadata(snapshotMessages),
				),
			);
			return;
		}
		if (fallbackMessages.length === 0) return;
		const existingIds = new Set(
			this.conversation
				.getMessages()
				.map((message) => message.id)
				.filter((id): id is string => typeof id === "string"),
		);
		const newMessages = agentMessagesToMessagesWithMetadata(
			fallbackMessages,
		).filter((message) => !message.id || !existingIds.has(message.id));
		if (newMessages.length === 0) return;
		this.conversation.replaceMessages(
			this.mergePreservedRunNotices([
				...this.conversation.getMessages(),
				...newMessages,
			]),
		);
	}

	private emitLegacyEvent(event: AgentEvent): void {
		const identifiedEvent: AgentEvent = {
			...event,
			agentId: this.agentId,
			conversationId: this.conversation.getConversationId(),
			parentAgentId: this.parentAgentId ?? null,
		};
		for (const listener of this.listeners) {
			try {
				listener(identifiedEvent);
			} catch (error) {
				this.logger?.error?.("SessionRuntime event listener threw", {
					agentId: this.agentId,
					error,
				});
			}
		}
	}

	/**
	 * Feed the `LoopDetectionTracker` with a tool-call and react to
	 * the returned verdict. Parity with pre-Step-9 agent.ts L917-954:
	 *
	 *   - `"soft"`  → append a recovery notice telling the model to
	 *                 change approach;
	 *   - `"hard"`  → feed `MistakeTracker.record` with
	 *                 `forceAtLimit:true`. When the tracker returns
	 *                 `action: "stop"`, append the stop notice and
	 *                 abort the active runtime.
	 */
	private inspectLoopForToolCall(
		toolName: string,
		input: unknown,
		iteration: number,
	): void {
		if (this.trackerAbortInFlight || this.loopDetectionDisabled) {
			return;
		}
		const verdict = this.loopTracker.inspect({ name: toolName, input });
		if (verdict.kind === "ok") {
			return;
		}
		if (verdict.kind === "soft") {
			if (verdict.message) {
				this.appendTrackerNotice(verdict.message);
			}
			return;
		}
		// Hard escalation.
		this.enqueueMistakeRecord({
			iteration,
			reason: "tool_execution_failed",
			forceAtLimit: true,
			details:
				verdict.message ??
				`Detected repeated tool calls to \`${toolName}\`; stopping to avoid a loop.`,
		});
	}

	/**
	 * Enqueue a mistake-record onto the serial tracker work chain. The
	 * runtime event stream is synchronous but `MistakeTracker.record`
	 * is async — chaining onto a shared promise preserves ordering
	 * (legacy parity) and lets `executeRun` await draining before
	 * returning the `AgentResult`.
	 *
	 * When the tracker returns `action: "stop"`, append the stop notice
	 * to the conversation and abort the active runtime so the run ends
	 * with `finishReason: "aborted"`.
	 */
	private enqueueMistakeRecord(input: {
		iteration: number;
		reason: "api_error" | "invalid_tool_call" | "tool_execution_failed";
		details?: string;
		forceAtLimit?: boolean;
	}): void {
		if (this.trackerAbortInFlight) {
			return;
		}
		this.activeTrackerWork = this.activeTrackerWork.then(async () => {
			if (this.trackerAbortInFlight) {
				return;
			}
			const outcome = await this.mistakeTracker.record(input);
			if (outcome.action === "stop") {
				this.mistakeTracker.reset();
				this.loopTracker.reset();
				this.trackerAbortInFlight = true;
				this.trackerStopReason = outcome.reason ?? outcome.message;
				this.appendTrackerNotice(outcome.message);
				this.activeRuntime?.abort(outcome.reason ?? outcome.message);
			} else if (outcome.limitReached) {
				this.loopTracker.reset();
			}
		});
	}

	private buildLegacyResult(input: {
		runResult: AgentRunResult | undefined;
		thrownError: Error | undefined;
		startedAt: Date;
		endedAt: Date;
	}): AgentResult {
		const { runResult, thrownError, startedAt, endedAt } = input;
		const durationMs = endedAt.getTime() - startedAt.getTime();
		const finishReason: AgentFinishReason = thrownError
			? "error"
			: deriveFinishReason(runResult);
		const text =
			(runResult?.status === "failed" ? runResult.error?.message : undefined) ||
			runResult?.outputText ||
			"";
		const usage: LegacyAgentUsage = runResult
			? {
				inputTokens: runResult.usage.inputTokens,
				outputTokens: runResult.usage.outputTokens,
				cacheReadTokens:
					runResult.usage.cacheReadTokens > 0
						? runResult.usage.cacheReadTokens
						: undefined,
				cacheWriteTokens:
					runResult.usage.cacheWriteTokens > 0
						? runResult.usage.cacheWriteTokens
						: undefined,
				totalCost: runResult.usage.totalCost,
			}
			: this.currentRunUsage;
		const messages = this.conversation.getMessages();
		const modelInfo = tryGetModelInfo(this.config);
		if (thrownError) {
			throw thrownError;
		}
		return {
			text,
			usage,
			messages,
			toolCalls: this.currentRunToolCalls,
			iterations: runResult?.iterations ?? 0,
			finishReason,
			model: {
				id: this.config.modelId,
				provider: this.config.providerId,
				info: modelInfo,
			},
			startedAt,
			endedAt,
			durationMs,
		};
	}
}

// =============================================================================
// Module-level helpers
// =============================================================================

function leveledLog(
	logger: BasicLogger | undefined,
	level: "debug" | "info" | "warn" | "error",
	message: string,
	metadata?: Record<string, unknown>,
): void {
	if (!logger) {
		return;
	}
	if (level === "debug") {
		logger.debug(message, metadata);
		return;
	}
	if (level === "error" && logger.error) {
		logger.error(message, metadata);
		return;
	}
	const severity: "info" | "warn" | "error" =
		level === "warn" ? "warn" : level === "error" ? "error" : "info";
	logger.log(message, { ...metadata, severity });
}

function deriveFinishReason(
	runResult: AgentRunResult | undefined,
): AgentFinishReason {
	if (!runResult) {
		return "error";
	}
	switch (runResult.status) {
		case "completed":
			return "completed";
		case "aborted":
			return "aborted";
		case "failed":
			return "error";
	}
}

async function buildUserTurnContent(
	userMessage: string,
	userImages: string[] | undefined,
	userFiles: string[] | undefined,
	loader: AgentConfig["userFileContentLoader"],
): Promise<Message["content"]> {
	// Import lazily to avoid a circular-import hazard via runtime barrels.
	const { buildInitialUserContent } = await import("./user-input-builder");
	return buildInitialUserContent(userMessage, userImages, userFiles, loader);
}

function tryGetModelInfo(config: AgentConfig): ModelInfo | undefined {
	return resolveKnownModelsFromConfig(config)?.[config.modelId];
}