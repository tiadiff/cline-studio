import { Logger } from "@/shared/services/Logger"
import type { OverflowCompactionContext } from "./sdk-compaction"

export interface LocalAiRecoveryOptions {
	freeVramUrl?: string
	maxAttempts?: number
	maxLoopRecoveryAttempts?: number
	maxOverflowRecoveryAttempts?: number
	windowMs?: number
	compactTask: (options?: { overflowContext?: OverflowCompactionContext }) => Promise<void>
	sendAskResponse: (prompt: string) => Promise<void>
	/**
	 * Optional retry trigger (equivalent to clicking the Retry button / yesButtonClicked).
	 * Used on context-overflow recovery so we resume without appending a duplicate
	 * "compact context and resume task" user message to the transcript.
	 */
	sendRetry?: () => Promise<void>
	isLocalProvider?: () => boolean
	isSessionRunning?: () => boolean
	waitForSessionIdle?: () => Promise<void>
}

export interface ParsedContextOverflowError {
	requestedTokens?: number
	availableContextTokens?: number
}

/**
 * Detects context-window overflow errors (llama.cpp, OpenAI, Anthropic, etc.)
 * and extracts requested/available token counts when present.
 */
export function parseContextOverflowError(errorMessage?: string): ParsedContextOverflowError | undefined {
	if (!errorMessage) {
		return undefined
	}
	// llama.cpp: "request (55872 tokens) exceeds the available context size (49152 tokens), try increasing it"
	const llamaMatch = errorMessage.match(
		/request\s*\(\s*(\d+)\s*tokens?\s*\)\s*exceeds\s+(?:the\s+)?(?:available\s+)?context\s*size\s*\(\s*(\d+)\s*tokens?\s*\)/i,
	)
	if (llamaMatch) {
		return {
			requestedTokens: Number(llamaMatch[1]),
			availableContextTokens: Number(llamaMatch[2]),
		}
	}
	// Generic explicit count: "input/prompt (55872 tokens) exceeds maximum context length (49152 tokens)"
	const genericCountMatch = errorMessage.match(
		/(?:input|prompt|request|messages?)\s*(?:of|:)?\s*\(?\s*(\d+)\s*tokens?\s*\)?\s*exceeds?\s+(?:the\s+)?(?:maximum|available)?\s*context\s*(?:length|window|limit|size)\s*(?:of|:)?\s*\(?\s*(\d+)\s*tokens?\s*\)?/i,
	)
	if (genericCountMatch) {
		return {
			requestedTokens: Number(genericCountMatch[1]),
			availableContextTokens: Number(genericCountMatch[2]),
		}
	}
	// Anthropic: "prompt is too long: 213462 tokens > 200000 maximum"
	const anthropicMatch = errorMessage.match(/prompt\s+is\s+too\s+long:\s*(\d+)\s*tokens?\s*>\s*(\d+)/i)
	if (anthropicMatch) {
		return {
			requestedTokens: Number(anthropicMatch[1]),
			availableContextTokens: Number(anthropicMatch[2]),
		}
	}
	// OpenAI / vLLM (single-line or multi-line): "This model's maximum context length is 49152 tokens. However, your messages resulted in 55872 tokens."
	const openAiMatch = errorMessage.match(/maximum\s+context\s+length\s+is\s+(\d+)\s*tokens?[\s\S]*?(\d+)\s*tokens?/i)
	if (openAiMatch) {
		return {
			availableContextTokens: Number(openAiMatch[1]),
			requestedTokens: Number(openAiMatch[2]),
		}
	}
	if (
		/\bexceeds?\s+(?:the\s+)?(?:available\s+)?context\s*(?:length|window|limit|size)\b/i.test(errorMessage) ||
		/\bcontext\s*(?:length|window|limit|size)\s*(?:exceeded|overflow)\b/i.test(errorMessage) ||
		/\bcontext_length_exceeded\b/i.test(errorMessage) ||
		/\b(?:prompt|input)\s+is\s+too\s+long\b/i.test(errorMessage) ||
		/\btoo\s+many\s+tokens\b/i.test(errorMessage) ||
		/\bfailed\s+to\s+find\s+free\s+space\s+in\s+the\s+kv\s+cache\b/i.test(errorMessage) ||
		/\bkv\s+cache\s+(?:is\s+full|overflow)\b/i.test(errorMessage)
	) {
		return {}
	}
	return undefined
}

/**
 * Automatically recovers from LLM / provider generation errors:
 * 1. Frees VRAM / unloads active model via LocalAI Gateway (skipped on context overflow)
 * 2. Condenses / compacts context window (compactTask, with escalating overflow recovery when needed)
 * 3. Resumes the task cleanly (Retry on context overflow; prompt otherwise)
 *
 * Enforces rate limiting: max 5 recovery attempts in a sliding 3-minute window,
 * max 1 recovery attempt for repeated tool-call loop aborts, and max 3 escalating
 * attempts (with zero-progress stall detection) for context-window overflows.
 */
export class LocalAiRecoveryCoordinator {
	private readonly freeVramUrl: string
	private readonly maxAttempts: number
	private readonly maxLoopRecoveryAttempts: number
	private readonly maxOverflowRecoveryAttempts: number
	private readonly windowMs: number
	private attemptTimestamps: number[] = []
	private loopAttemptTimestamps: number[] = []
	private consecutiveOverflowCount = 0
	private lastOverflowRequestedTokens?: number
	private isRecovering = false
	private recoveryGeneration = 0
	private activeFetchAbortController?: AbortController

	constructor(private readonly options: LocalAiRecoveryOptions) {
		this.freeVramUrl = options.freeVramUrl ?? "http://127.0.0.1:8080/_localai/free-vram"
		this.maxAttempts = options.maxAttempts ?? 5
		this.maxLoopRecoveryAttempts = options.maxLoopRecoveryAttempts ?? 1
		this.maxOverflowRecoveryAttempts = options.maxOverflowRecoveryAttempts ?? 3
		this.windowMs = options.windowMs ?? 3 * 60 * 1000 // 3 minutes
	}

	isRecoveryInFlight(): boolean {
		return this.isRecovering
	}

	notifyTurnSucceeded(): void {
		this.consecutiveOverflowCount = 0
		this.lastOverflowRequestedTokens = undefined
	}

	private isGenerationCurrent(gen: number): boolean {
		return this.recoveryGeneration === gen
	}

	async handleTurnError(customPrompt?: string, errorMessage?: string): Promise<boolean> {
		if (this.isRecovering) {
			Logger.log("[LocalAiRecovery] Recovery already in flight; ignoring duplicate error trigger")
			return false
		}

		if (this.options.isLocalProvider && !this.options.isLocalProvider()) {
			return false
		}

		const now = Date.now()
		// Clean up attempts outside sliding window (3 minutes)
		this.attemptTimestamps = this.attemptTimestamps.filter((ts) => now - ts < this.windowMs)
		this.loopAttemptTimestamps = this.loopAttemptTimestamps.filter((ts) => now - ts < this.windowMs)

		const combinedErrorText = `${customPrompt ?? ""}\n${errorMessage ?? ""}`.toLowerCase()
		const isLoopAbort = Boolean(
			(customPrompt || errorMessage) &&
				(combinedErrorText.includes("consecutive identical calls") ||
					combinedErrorText.includes("stopping to avoid a loop") ||
					combinedErrorText.includes("stopped due to repeated errors") ||
					combinedErrorText.includes("identical tool calls") ||
					combinedErrorText.includes("runaway tool loop") ||
					combinedErrorText.includes("mistake_limit_reached")),
		)

		if (isLoopAbort && this.loopAttemptTimestamps.length >= this.maxLoopRecoveryAttempts) {
			Logger.warn(
				`[LocalAiRecovery] Loop recovery already attempted (${this.loopAttemptTimestamps.length}/${this.maxLoopRecoveryAttempts}) within ${this.windowMs / 1000}s. Halting auto-resume to prevent a runaway tool loop.`,
			)
			return false
		}

		const overflowInfo = parseContextOverflowError(errorMessage)
		if (overflowInfo) {
			if (this.consecutiveOverflowCount >= this.maxOverflowRecoveryAttempts) {
				Logger.warn(
					`[LocalAiRecovery] Context overflow persisted after ${this.consecutiveOverflowCount}/${this.maxOverflowRecoveryAttempts} escalating compactions. Halting auto-recovery loop.`,
				)
				return false
			}
			if (
				this.consecutiveOverflowCount >= 2 &&
				overflowInfo.requestedTokens !== undefined &&
				this.lastOverflowRequestedTokens !== undefined &&
				overflowInfo.requestedTokens >= this.lastOverflowRequestedTokens - 100
			) {
				Logger.warn(
					`[LocalAiRecovery] Context overflow did not shrink (${this.lastOverflowRequestedTokens} -> ${overflowInfo.requestedTokens} tokens); halting auto-recovery loop.`,
				)
				return false
			}
		} else {
			this.consecutiveOverflowCount = 0
			this.lastOverflowRequestedTokens = undefined
		}

		if (this.attemptTimestamps.length >= this.maxAttempts) {
			Logger.warn(
				`[LocalAiRecovery] Max recovery attempts (${this.maxAttempts}) reached in ${this.windowMs / 1000}s. Halting automated recovery.`,
			)
			return false
		}

		this.attemptTimestamps.push(now)
		if (isLoopAbort) {
			this.loopAttemptTimestamps.push(now)
		}
		const attemptNumber = this.attemptTimestamps.length
		const overflowAggressivenessLevel = overflowInfo ? this.consecutiveOverflowCount : undefined
		if (overflowInfo) {
			this.consecutiveOverflowCount += 1
			if (overflowInfo.requestedTokens !== undefined) {
				this.lastOverflowRequestedTokens = overflowInfo.requestedTokens
			}
		}

		const myGen = ++this.recoveryGeneration
		this.isRecovering = true

		try {
			Logger.log(
				overflowInfo
					? `[LocalAiRecovery] Starting context-overflow recovery attempt ${attemptNumber}/${this.maxAttempts} (level=${overflowAggressivenessLevel}, req=${overflowInfo.requestedTokens ?? "?"}/${overflowInfo.availableContextTokens ?? "?"})...`
					: `[LocalAiRecovery] Starting auto-recovery attempt ${attemptNumber}/${this.maxAttempts}...`,
			)

			// Step 1: Wait until the active session turn has completely stopped and settled into idle/resumable state.
			// Must happen BEFORE compactTask() and sendAskResponse() because compactTask() refuses to run while
			// activeSession.isRunning is true, and send() while running queues into a dying error turn.
			if (this.options.waitForSessionIdle || this.options.isSessionRunning) {
				await new Promise((resolve) => setTimeout(resolve, 150))
				if (!this.isGenerationCurrent(myGen)) {
					return false
				}
				try {
					await this.options.waitForSessionIdle?.()
				} catch (waitErr) {
					Logger.warn("[LocalAiRecovery] waitForSessionIdle warning:", waitErr)
				}
				if (!this.isGenerationCurrent(myGen)) {
					return false
				}
				let waitCycles = 0
				while (this.options.isSessionRunning?.() && waitCycles < 40) {
					await new Promise((resolve) => setTimeout(resolve, 250))
					if (!this.isGenerationCurrent(myGen)) {
						return false
					}
					waitCycles++
				}
			}

			if (!this.isGenerationCurrent(myGen)) {
				return false
			}

			// Step 2: Free VRAM / unload model from LocalAI Gateway.
			// Skip on pure context-window overflow: the loaded model is healthy and unloading wastes 5-15s.
			if (!overflowInfo) {
				const controller = new AbortController()
				this.activeFetchAbortController = controller
				const timeout = setTimeout(() => controller.abort(), 16000)
				try {
					const res = await fetch(this.freeVramUrl, {
						method: "POST",
						signal: controller.signal,
					})
					if (res.ok) {
						Logger.log("[LocalAiRecovery] Successfully flushed VRAM via LocalAI Gateway")
					}
				} catch (fetchErr) {
					Logger.warn(
						"[LocalAiRecovery] Failed to notify LocalAI Gateway to free VRAM (gateway might be idle/down):",
						fetchErr,
					)
				} finally {
					clearTimeout(timeout)
					if (this.activeFetchAbortController === controller) {
						this.activeFetchAbortController = undefined
					}
				}
			}

			if (!this.isGenerationCurrent(myGen)) {
				return false
			}

			// Step 3: Compact context window (non-fatal: always continue to Step 4 even if compaction is skipped or fails)
			try {
				Logger.log("[LocalAiRecovery] Compacting context window...")
				if (overflowInfo) {
					await this.options.compactTask({
						overflowContext: {
							requestedTokens: overflowInfo.requestedTokens,
							availableContextTokens: overflowInfo.availableContextTokens,
							aggressivenessLevel: overflowAggressivenessLevel,
						},
					})
				} else {
					await this.options.compactTask()
				}
			} catch (compactErr) {
				Logger.warn("[LocalAiRecovery] Compacting context window skipped or failed:", compactErr)
			}

			if (!this.isGenerationCurrent(myGen)) {
				return false
			}

			// Ensure session is still idle after compaction and settle state
			let postCompactCycles = 0
			while (this.options.isSessionRunning?.() && postCompactCycles < 20) {
				await new Promise((resolve) => setTimeout(resolve, 250))
				if (!this.isGenerationCurrent(myGen)) {
					return false
				}
				postCompactCycles++
			}
			await new Promise((resolve) => setTimeout(resolve, 500))

			if (!this.isGenerationCurrent(myGen)) {
				return false
			}

			// Step 4: Automatically resume task.
			// On context overflow with no custom prompt, prefer sendRetry (yesButtonClicked / synthetic
			// [TASK RESUMPTION]) so we don't append repeated user prompts to the canonical transcript.
			if (overflowInfo && !customPrompt && this.options.sendRetry) {
				Logger.log("[LocalAiRecovery] Resuming after overflow compaction via Retry...")
				await this.options.sendRetry()
			} else {
				const resumePrompt = customPrompt ?? "compact context and resume task"
				Logger.log(`[LocalAiRecovery] Sending "${resumePrompt}"...`)
				await this.options.sendAskResponse(resumePrompt)
			}

			Logger.log(`[LocalAiRecovery] Recovery attempt ${attemptNumber} successfully triggered.`)
			return true
		} catch (error) {
			Logger.error("[LocalAiRecovery] Recovery failed with error:", error)
			return false
		} finally {
			if (this.recoveryGeneration === myGen) {
				this.isRecovering = false
			}
		}
	}

	reset(): void {
		this.recoveryGeneration += 1
		if (this.activeFetchAbortController) {
			try {
				this.activeFetchAbortController.abort()
			} catch {}
			this.activeFetchAbortController = undefined
		}
		this.attemptTimestamps = []
		this.loopAttemptTimestamps = []
		this.consecutiveOverflowCount = 0
		this.lastOverflowRequestedTokens = undefined
		this.isRecovering = false
	}
}
