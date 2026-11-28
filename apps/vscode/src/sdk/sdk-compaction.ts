// Replaces classic manual-condense handling from src/core/task (see origin/main)
//
// Manual context compaction for the VSCode SDK adapter. This mirrors the CLI's
// apps/cli/src/runtime/interactive/compaction.ts (`compactInteractiveMessages`):
// it builds a manual-mode compaction `prepareTurn` via the SDK's
// `createContextCompactionPrepareTurn` and runs it against the current session
// transcript, returning the compacted working-context sidecar state.
//
// The VSCode coordinator persists that sidecar without replacing the canonical
// transcript, so the active session and later resumes use compacted working
// context while saved messages remain intact.

import {
	type CoreSessionConfig,
	createContextCompactionPrepareTurn,
	createSessionCompactionState,
	type SessionCompactionState,
} from "@cline/core"
import type { Message as SdkMessage, ModelInfo as SdkModelInfo } from "@cline/llms"
import { estimateTokens } from "@cline/shared"
import { Logger } from "@/shared/services/Logger"

// When the active model does not declare a context window, fall back to a
// conservative input budget so manual compaction still has a target to shrink
// toward. Matches the CLI's FALLBACK_MANUAL_COMPACTION_MAX_INPUT_TOKENS.
const FALLBACK_MANUAL_COMPACTION_MAX_INPUT_TOKENS = 64_000

export interface OverflowCompactionContext {
	/** Provider-reported total tokens in the rejected request (e.g. 55872). */
	requestedTokens?: number
	/** Provider-reported available context size (e.g. 49152). */
	availableContextTokens?: number
	/** Escalation level for consecutive overflow recoveries (0 = first, 1 = tighter, 2+ = emergency). */
	aggressivenessLevel?: number
}

export interface CompactSessionMessagesInput {
	/** Provider/model/compaction config for the active session. */
	config: Pick<
		CoreSessionConfig,
		"providerConfig" | "providerId" | "modelId" | "knownModels" | "compaction" | "logger" | "telemetry"
	>
	/** The active session id (used for telemetry keying). */
	sessionId: string
	/** The conversation transcript to compact (SDK message shape). */
	messages: SdkMessage[]
	/**
	 * When set, runs deterministic overflow-recovery compaction sized to fit
	 * within the provider's real context limit (accounting for system prompt,
	 * tool schemas, and tokenizer density).
	 */
	overflowContext?: OverflowCompactionContext
	/**
	 * Receives the SDK's compaction status notices (started/completed/skipped
	 * with token + message counters) so the caller can drive progress UI.
	 */
	emitStatusNotice?: (message: string, metadata?: Record<string, unknown>) => void
}

export interface CompactSessionMessagesResult {
	compacted: boolean
	messages: SdkMessage[]
	compactionState?: SessionCompactionState
}

/**
 * Run a manual context compaction over the supplied messages.
 *
 * Returns `{ compacted: false }` (with the original messages) when there is
 * nothing to compact or the configured strategy declines to compact.
 */
export async function compactSessionMessages(input: CompactSessionMessagesInput): Promise<CompactSessionMessagesResult> {
	if (input.messages.length === 0) {
		return { compacted: false, messages: input.messages }
	}

	const modelInfo: SdkModelInfo | undefined = input.config.knownModels?.[input.config.modelId]
	const baseCompactionModelInfo: SdkModelInfo = modelInfo
		? {
				...modelInfo,
				id: modelInfo.id ?? input.config.modelId,
			}
		: {
				id: input.config.modelId,
				maxInputTokens: FALLBACK_MANUAL_COMPACTION_MAX_INPUT_TOKENS,
			}

	const overflow = input.overflowContext
	const availableContextTokens =
		overflow?.availableContextTokens && overflow.availableContextTokens > 0
			? overflow.availableContextTokens
			: undefined
	const compactionModelInfo: SdkModelInfo = availableContextTokens
		? {
				...baseCompactionModelInfo,
				contextWindow: Math.min(
					baseCompactionModelInfo.contextWindow ?? availableContextTokens,
					availableContextTokens,
				),
				maxInputTokens: Math.min(
					baseCompactionModelInfo.maxInputTokens ?? availableContextTokens,
					availableContextTokens,
				),
			}
		: baseCompactionModelInfo

	// Manual/overflow compaction runs with empty systemPrompt/tools here, so
	// requestOverheadTokens is 0. On context-window overflow, reserve generous
	// headroom for system prompt + tool definitions + dense-tokenizer ratio so
	// the compacted transcript actually fits below the provider's real limit.
	let manualTargetRatio: number | undefined
	if (overflow) {
		const effectiveContext =
			availableContextTokens ??
			compactionModelInfo.maxInputTokens ??
			compactionModelInfo.contextWindow ??
			FALLBACK_MANUAL_COMPACTION_MAX_INPUT_TOKENS
		const level = Math.max(0, overflow.aggressivenessLevel ?? 0)
		const share = level === 0 ? 0.22 : level === 1 ? 0.12 : 0.06
		const desiredMessageTokens = Math.max(1_000, Math.floor(effectiveContext * share))
		let estimatedMessageTokens = 0
		for (const msg of input.messages) {
			try {
				estimatedMessageTokens += estimateTokens(JSON.stringify(msg).length)
			} catch {
				estimatedMessageTokens += 1_000
			}
		}
		manualTargetRatio = Math.min(0.45, Math.max(0.05, desiredMessageTokens / Math.max(1, estimatedMessageTokens)))
		Logger.log(
			`[SdkCompaction] Overflow recovery compaction (level=${level}): effectiveContext=${effectiveContext}, estMsgTokens=${estimatedMessageTokens}, desiredMsgTokens=${desiredMessageTokens}, targetRatio=${manualTargetRatio.toFixed(3)}`,
		)
	}

	const compact = createContextCompactionPrepareTurn(
		{
			providerConfig: input.config.providerConfig,
			providerId: input.config.providerId,
			modelId: input.config.modelId,
			// Force-enable compaction for this manual request even when
			// auto-condense is off — the user explicitly asked for it.
			compaction: {
				...input.config.compaction,
				enabled: true,
			},
			logger: input.config.logger,
			// Forward telemetry + sessionId so manual compactions emit
			// `task.compaction_executed` / `task.compaction_skipped` events,
			// matching the CLI and auto-compaction.
			telemetry: input.config.telemetry,
			sessionId: input.sessionId,
		},
		{
			mode: overflow ? "overflow_recovery" : "manual",
			...(manualTargetRatio !== undefined ? { manualTargetRatio } : {}),
		},
	)
	if (!compact) {
		Logger.warn("[SdkCompaction] Compaction prepareTurn unavailable; skipping manual compaction")
		return { compacted: false, messages: input.messages }
	}

	const result = await compact({
		agentId: "cline-vscode",
		conversationId: input.sessionId,
		parentAgentId: null,
		iteration: 0,
		messages: input.messages,
		apiMessages: input.messages,
		abortSignal: new AbortController().signal,
		systemPrompt: "",
		tools: [],
		model: {
			id: input.config.modelId,
			provider: input.config.providerId,
			info: compactionModelInfo,
		},
		...(overflow ? { overflowRecovery: true } : {}),
		...(overflow?.requestedTokens && overflow.requestedTokens > 0
			? { previousRequestInputTokens: overflow.requestedTokens }
			: {}),
		emitStatusNotice: input.emitStatusNotice,
	})
	if (!result) {
		return { compacted: false, messages: input.messages }
	}
	return {
		compacted: true,
		messages: result.messages,
		compactionState: createSessionCompactionState({
			sourceMessages: input.messages,
			compactedMessages: result.messages,
			conversationId: input.sessionId,
			systemPrompt: result.systemPrompt,
		}),
	}
}
