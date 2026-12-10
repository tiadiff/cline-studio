import { execFile, spawn } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import { promisify } from "node:util"
import { resolveSessionDataDir } from "@cline/shared/storage"
import type { ApiConfiguration } from "@shared/api"
import type {
	ClineAsk,
	ClineMessage,
	ClinePlanModeResponse,
	OrchestratorLastEvaluation,
	TurnPhase,
} from "@shared/ExtensionMessage"
import type { Mode } from "@shared/storage/types"
import { HostProvider } from "@/hosts/host-provider"
import { Logger } from "@/shared/services/Logger"
import { formatErrorDiagnostics } from "./sdk-diff-edit-coordinator"

const execFileAsync = promisify(execFile)

export type OrchestratorStatus = "idle" | "evaluating_prompt" | "evaluating_plan" | "evaluating_act"

export interface OrchestratorStateSnapshot {
	enabled: boolean
	modelId: string
	planModelId?: string
	actModelId?: string
	status: OrchestratorStatus
	phaseDetail?: string
	startedAt?: number
	revisionCount: number
	maxRevisions: number
	lastEvaluation?: OrchestratorLastEvaluation
	autonomousChainStep?: number
}

export interface OrchestratorPromptEvaluation {
	isClear: boolean
	qualityScore: number
	objective: string
	technicalContext: string
	requirements: string[]
	risksAndEdgeCases: string[]
	acceptanceCriteria: string[]
	planningGuidance: string
}

export interface OrchestratorPlanDecision {
	valid: boolean
	score: number
	reasoning: string
	strengths: string[]
	missingPoints: string[]
	suggestedModifications: string[]
	isAcceptableFallback?: boolean
	requiresActExecution?: boolean
}

export interface OrchestratorActReview {
	completed: boolean
	score: number
	summary: string
	verifiedPoints: string[]
	issuesOrPending: string[]
	proposedNextAction?: string
}

type OrchestratorReasoningEffort = "low" | "medium" | "high"

interface LlmCallMetrics {
	content: string
	thinkingText: string
	reasoningEffort: OrchestratorReasoningEffort
	vramCheckMs: number
	vramUnloadBeforeMs: number
	vramUnloadAfterMs: number
	previouslyLoadedModels: string[]
	ttftMs: number
	generationMs: number
	totalLlmMs: number
	estimatedPromptTokens: number
	estimatedOutputTokens: number
	estimatedThinkingTokens: number
	tokensPerSecond: number
	finishReason?: string
}

export interface LocalAiOrchestratorOptions {
	getApiConfiguration: () => ApiConfiguration
	getCurrentMode: () => Mode
	setModeToPlan: () => Promise<void>
	getClineMessages: () => ClineMessage[]
	getSessionId: () => string
	isSessionRunning: () => boolean
	getWorkspaceRoot?: () => Promise<string>
	emitMessage: (message: ClineMessage) => void
	postStateToWebview: () => Promise<void>
	triggerActMode: () => Promise<boolean | void>
	sendPlanRevisionPrompt: (prompt: string) => Promise<void>
	/**
	 * Opens a brand-new task/conversation in Plan Mode (keeping Orchestrator enabled)
	 * and submits the autonomously generated continuation prompt.
	 */
	startNextAutonomousTask?: (prompt: string) => Promise<void>
	/**
	 * Optional cancellable delay (ms) between Act verification completion and launching
	 * the next autonomous Plan Mode task. Defaults to 1500ms; tests can set 0.
	 */
	autoChainDelayMs?: number
	/** Current authoritative UI turn phase (used by the auto-retry watchdog). */
	getTurnPhase?: () => TurnPhase
	/** Whether LocalAiRecoveryCoordinator is currently executing a recovery sequence. */
	isRecoveryInFlight?: () => boolean
	/** Triggers the exact same action as clicking the Retry button (yesButtonClicked). */
	triggerRetry?: () => Promise<void>
	/** Polling interval (ms) for the Orchestrator Retry watchdog. Defaults to 4000ms. */
	retryWatchdogIntervalMs?: number
	/** Initial debounce (ms) before the Retry watchdog auto-clicks Retry. Defaults to 5000ms. */
	retryWatchdogDebounceMs?: number
	/** Maximum auto-retries within the sliding window (5 min). Defaults to 6. */
	maxAutoRetriesInWindow?: number
	onStateChanged?: (state: OrchestratorStateSnapshot) => void
	gatewayBaseUrl?: string
	maxPlanRevisions?: number
	initialEnabled?: boolean
}

export const ORCHESTRATOR_MODEL_PRIORITY: readonly string[] = [
	"TwIL-8B-Q4_K_M-Reasoning-96K-80toks",
	"Qwen4-35B-A3B-UD-IQ3_XXS-VL-96K-45toks",
	"Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks",
	"Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-256K-80toks",
	"Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks",
	"Inkling-2-Mini-26B-Q2_K_XL-VL-32K-50toks",
	"Ternary-Bonsai-2-27B-Q2_0-VL-48K-45toks",
	"Gemma4-12B-Q5_K_M-Agentic-v2-10K-47toks",
	"Nemotron3.5-E4B-Q8_0-Bolt-Coding-16K-72toks",
	"Qwen3.8-27B-IQ2_M-Ragionamento-16K-33toks",
]

export const ORCHESTRATOR_REVISION_PREFIX = "[ORCHESTRATOR PLAN FEEDBACK]"

// --- Safety net: deterministic detection of destructive operations in plans / auto-answers ---
// (The runtime also blocks them at execution time; this stops them before Act Mode even starts.)
const DESTRUCTIVE_TARGET =
	"(?: \\/\\*?|" +
	"~[\\\\/]?\\*?|" +
	"\\$\\{?home\\}?\\S*|" +
	"\\$env:(?:userprofile|systemroot|windir)\\S*|" +
	"%(?:userprofile|systemroot|windir)%\\S*|" +
	"[a-z]:[\\\\/]?\\*?|" +
	"\\*(?:\\.\\*)?|" +
	"\\.[\\\\/]?\\*?|" +
	"\\.\\.[\\\\/]?\\S*|" +
	"(?:\\S*[\\\\/])?\\.git(?:[\\\\/]\\S*)?|" +
	"\\S*(?:auth_config\\.json|chatstudio[\\\\/]data|cline-kiosk[\\\\/]data|\\bmodels[\\\\/])\\S*)"
const DESTRUCTIVE_OPERATION_PATTERNS: Array<{ re: RegExp; label: string }> = [
	{
		re: new RegExp(
			"\\b(?: rm | remove - item | ri | del | erase | rd | rmdir) \\b(?: \\s + (?: --(?=\\s) | [-/][\\w: -]+))*\\s + ['\"\\x60]?" +
				DESTRUCTIVE_TARGET +
				"(?=[\\s\\x60'\")]|$)",
			"i",
		),
		label: "recursive/bulk deletion of a root, home, drive, parent folder, project root or protected data",
	},
	{ re: /\bgit\s+reset\b[^\n]*--hard/i, label: "git reset --hard" },
	{ re: /\bgit\s+clean\b[^\n]*(?:\s--force\b|\s-[a-z]*f\b)/i, label: "git clean -f" },
	{ re: /\bgit\s+push\b[^\n]*(?:\s--force(?![-\w])|\s-[a-z]*f\b)/i, label: "git force push" },
	{
		re: /\bformat(?:\.com)?\s+[a-z]:|\bformat-volume\b|\bdiskpart\b|\bmkfs(?:\.\w+)?\b|\bclear-disk\b/i,
		label: "disk formatting",
	},
	{ re: /\bdrop\s+(?:database|schema|table)\b|\btruncate\s+table\b/i, label: "destructive SQL" },
	{ re: /\bshutdown(?:\.exe)?\s+[/-][srphi]\b|\b(?:stop|restart)-computer\b/i, label: "machine shutdown/restart" },
	{
		re: /\btaskkill\b[^\n]*[/-]im\s+(?:\*|['"]?(?:explorer|svchost|llama-server|sd-server|localaitray)\b)/i,
		label: "killing critical processes",
	},
	{
		re: /\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n]*\|\s*(?:sudo\s+)?(?:sh|bash|iex|invoke-expression)\b/i,
		label: "download-and-execute pipeline",
	},
]
const NEGATED_LINE_RE =
	/\b(?:do not|don't|dont|never|avoid|must not|should not|will not|won't|cannot|can't|without|instead of|not use|no|refrain from|block(?:s|ed|ing)?|prevent(?:s|ed|ing)?|forbid(?:s|den)?|non usare|non eseguire|mai|evita|nessun[oa]?|senza)\b/i

/** Returns a short label when the text proposes a destructive operation (negated mentions are ignored). */
export function findDestructiveOperationInText(text: string): string | undefined {
	for (const line of text.split("\n")) {
		if (NEGATED_LINE_RE.test(line)) {
			continue
		}
		for (const { re, label } of DESTRUCTIVE_OPERATION_PATTERNS) {
			if (re.test(line)) {
				return label
			}
		}
	}
	return undefined
}

/**
 * Deterministic override of the Supervisor LLM verdict: a plan proposing a destructive
 * operation is never valid and never an acceptable fallback, whatever score the model gave.
 */
export function applyPlanSafetyGuard(decision: OrchestratorPlanDecision, planText: string): OrchestratorPlanDecision {
	const destructive = findDestructiveOperationInText(planText)
	if (!destructive) {
		return decision
	}
	const modification = `SAFETY: remove the destructive operation (${destructive}) from the plan. Use narrow, explicit paths inside the project, never delete or reset broad locations, .git, models or secrets, and prefer non-destructive alternatives.`
	return {
		...decision,
		valid: false,
		score: Math.min(decision.score, 2),
		isAcceptableFallback: false,
		reasoning:
			`CRITICAL SAFETY VIOLATION: the plan contains a destructive operation (${destructive}). ${decision.reasoning}`.trim(),
		missingPoints: [`Plan contains a destructive operation: ${destructive}`, ...decision.missingPoints],
		suggestedModifications: [modification, ...decision.suggestedModifications],
	}
}

export const ORCHESTRATOR_AUTONOMOUS_CONTEXT_PREFIX = "Context from the previous task:"

interface AutonomousChainEntry {
	step: number
	summary: string
	proposedAction: string
}

interface PendingAutonomousHandoff {
	nextTaskPrompt: string
	summary: string
	proposedAction: string
	sourceSessionId: string
}

type PendingPlanAction =
	| {
			type: "trigger_act"
			actModelId?: string
			statusTs: number
			buildApprovedCard: (actActionText: string) => string
			pushLog: (step: string) => void
			notificationTitle: string
			notificationBody: string
			updateCardAfterSwitch: boolean
	  }
	| {
			type: "send_revision"
			revisionPrompt: string
			statusTs: number
			traceLogs: string[]
	  }

function isDegenerateProposedAction(action?: string): boolean {
	const cleaned = (action ?? "")
		.trim()
		.replace(/[.!?\s]+$/g, "")
		.toLowerCase()
	if (!cleaned || cleaned.length < 6) {
		return true
	}
	return /^(none|n\/a|na|nothing|nothing\s+to\s+do|no\s+(?:further\s+)?actions?(\s+needed|\s+required)?|no\s+next\s+action|no\s+changes?\s+needed|done|completed|all\s+done)$/.test(
		cleaned,
	)
}

function normalizeSentence(text: string, maxChars: number): string {
	const singleLine = text.replace(/\s+/g, " ").trim()
	if (singleLine.length <= maxChars) {
		return singleLine
	}
	return `${singleLine.slice(0, Math.max(20, maxChars - 3)).trim()}...`
}

function stripAutonomousPromptPreamble(prompt: string): string {
	const trimmed = prompt.trim()
	const nextTaskMarker = /Next task to plan and implement \(Proposed Next Change\):\s*/i
	const match = nextTaskMarker.exec(trimmed)
	if (match) {
		const after = trimmed.slice(match.index + match[0].length)
		const closingIdx = after.indexOf("\n\nStart in Plan Mode:")
		return (closingIdx !== -1 ? after.slice(0, closingIdx) : after).trim()
	}
	return trimmed
}

function stripOrchestratorEvaluationBlock(text: string): string {
	return text.replace(/\s*<orchestrator_evaluation>[\s\S]*?<\/orchestrator_evaluation>\s*/gi, "").trim()
}

export function buildAutonomousContinuationPrompt(params: {
	review: OrchestratorActReview
	proposedAction: string
	previousGoal?: string
}): string {
	const { review, proposedAction, previousGoal } = params
	const cleanGoal = previousGoal ? normalizeSentence(stripAutonomousPromptPreamble(previousGoal), 240) : ""
	const summaryBase = normalizeSentence(review.summary || "", 420)
	const summaryLine =
		summaryBase ||
		(cleanGoal ? `Completed work on "${cleanGoal}" in Act Mode.` : "Completed the previous Act Mode implementation step.")

	const verifiedItems = review.verifiedPoints
		.map((item) => normalizeSentence(item, 140))
		.filter((item) => item.length > 0 && !summaryLine.toLowerCase().includes(item.toLowerCase()))
		.slice(0, 3)

	const pendingItems = review.issuesOrPending
		.map((item) => normalizeSentence(item, 160))
		.filter((item) => item.length > 0 && !summaryLine.toLowerCase().includes(item.toLowerCase()))
		.slice(0, 3)

	const contextLines = [`${ORCHESTRATOR_AUTONOMOUS_CONTEXT_PREFIX} ${summaryLine}`]
	if (verifiedItems.length > 0) {
		contextLines.push(`Verified so far: ${verifiedItems.join("; ")}.`)
	}
	if (pendingItems.length > 0) {
		contextLines.push(`Pending / to address: ${pendingItems.join("; ")}.`)
	}

	const cleanProposed = proposedAction.replace(/\s+/g, " ").trim()

	return [
		contextLines.join("\n"),
		"",
		`Next task to plan and implement (Proposed Next Change): ${cleanProposed}`,
		"",
		"Start in Plan Mode: inspect current workspace state and present a concrete plan for this change.",
	].join("\n")
}

const USER_BLOCKING_ASKS: ReadonlySet<ClineAsk> = new Set<ClineAsk>([
	"tool",
	"command",
	"use_mcp_server",
	"browser_action_launch",
	"use_subagents",
	"followup",
	"api_req_failed",
	"mistake_limit_reached",
])

/**
 * Unwraps JSON-encoded `followup` or `plan_mode_respond` payloads into `{ text, options }`.
 */
function unwrapAskPayload(rawText: string): { text: string; options: string[] } {
	const trimmed = (rawText ?? "").trim()
	if (!trimmed.startsWith("{")) {
		return { text: trimmed, options: [] }
	}
	try {
		const parsed = JSON.parse(trimmed) as {
			question?: unknown
			response?: unknown
			text?: unknown
			options?: unknown
		}
		const extractedText =
			typeof parsed?.question === "string" && parsed.question.trim()
				? parsed.question.trim()
				: typeof parsed?.response === "string" && parsed.response.trim()
					? parsed.response.trim()
					: typeof parsed?.text === "string" && parsed.text.trim()
						? parsed.text.trim()
						: trimmed
		const extractedOptions = Array.isArray(parsed?.options)
			? parsed.options.filter((o): o is string => typeof o === "string" && o.trim().length > 0).map((o) => o.trim())
			: []
		return { text: extractedText, options: extractedOptions }
	} catch {
		return { text: trimmed, options: [] }
	}
}

export function doesPlanExplicitlyRequestActSwitch(planText: string): boolean {
	const { text, options } = unwrapAskPayload(planText)
	const combined = [text, ...options].join(" ")
	const normalized = combined
		.replace(/[*_`"'“”‘’]/g, "")
		.replace(/\s+/g, " ")
		.trim()
	if (!normalized) {
		return false
	}
	return (
		/\bswitch(?:ing)?\s+to\s*act(?:\s+mode)?\b/i.test(normalized) ||
		/\btoggle\s+(?:to\s+)?act(?:\s+mode)?\b/i.test(normalized) ||
		/\b(?:move|proceed|transition|continue|hand\s*off|go)\s+(?:to|in|into)\s+act(?:\s+mode)?\b/i.test(normalized) ||
		/\b(?:enable|activate|enter|start)\s+act\s+mode\b/i.test(normalized) ||
		/\bready\s+(?:for|to\s+(?:enter|start|use|switch\s+to))\s+act(?:\s+mode)?\b/i.test(normalized) ||
		/\b(?:need|requires?)\s+(?:to\s+(?:enter|use|switch\s+to)\s+)?act(?:\s+mode)?\b/i.test(normalized) ||
		/\bto\s+act\s+mode\b/i.test(normalized) ||
		/\b(?:passa(?:re)?|passiamo|procedi(?:amo)?|attiva(?:re)?|andiamo)\s+(?:a|ad|in)\s+(?:modalit[aà]\s+)?act(?:\s+mode)?\b/i.test(
			normalized,
		) ||
		/\brichiede\s+(?:la\s+)?(?:modalit[aà]\s+)?act(?:\s+mode)?\b/i.test(normalized) ||
		/\b(?:cannot|can't|unable\s+to|not\s+allowed\s+to)\s+(?:run|execute|modify|edit|write|create|apply)\s+(?:shell\s+|any\s+)?(?:commands?|files?|changes?|edits?)\s+in\s+plan\s+mode\b/i.test(
			normalized,
		) ||
		/\b(?:non\s+posso|non\s+[eè]\s+possibile)\s+(?:eseguire|lanciare|modificare|scrivere|creare|applicare)\s+(?:comandi|file|modifiche)\s+in\s+(?:modalit[aà]\s+)?plan(?:\s+mode)?\b/i.test(
			normalized,
		) ||
		/\b(?:run_commands|execute_command|write_to_file|replace_in_file|apply_diff|edit_file)\s+(?:is\s+|are\s+)?(?:not\s+available|disabled|blocked|restricted)\s+in\s+plan\s+mode\b/i.test(
			normalized,
		) ||
		/\bact\s+mode\s*\([^)]*A\)/i.test(normalized)
	)
}

/**
 * Detects Plan Mode follow-up questions that ask whether to execute/apply the
 * proposed plan now (typically with Yes/No or Execute/Plan-only options), rather
 * than clarification questions asking *which* design or file to choose.
 */
export function isExplicitPlanExecutionConfirmation(question: string, options: string[] = []): boolean {
	const unwrapped = unwrapAskPayload(question)
	const effectiveQuestion = unwrapped.text
	const effectiveOptions = options.length > 0 ? options : unwrapped.options
	const qNorm = effectiveQuestion
		.replace(/[*_`"'“”‘’]/g, "")
		.replace(/\s+/g, " ")
		.trim()
	if (!qNorm) {
		return false
	}
	if (doesPlanExplicitlyRequestActSwitch([qNorm, ...effectiveOptions].join("\n"))) {
		return true
	}
	if (
		/^\s*(which|what|where|how|quali|quale|dove|come)\b/i.test(qNorm) ||
		/\b(which|what)\s+(file|files|option|approach|method|tool|branch|script|command|version|target)\b/i.test(qNorm)
	) {
		return false
	}
	const asksToExecuteOrProceed =
		/\b(do you want me to|would you like me to|should i|shall i|may i|can i|ready (?:for me )?to|proceed (?:with|to)|confirm(?: to)?|approve(?: to)?)\b[\s\S]{0,80}\b(execute|run|apply|implement|start|perform|proceed|launch|test|build|fix|modify|update|create)\b/i.test(
			qNorm,
		) ||
		/\b(vuoi che|posso|procedo|procediamo|devo|confermi)\b[\s\S]{0,60}\b(esegu|avvi|applic|implement|lanc|proced|modific|cre|aggiorn)/i.test(
			qNorm,
		)
	if (!asksToExecuteOrProceed) {
		return false
	}
	const normalizedOptions = effectiveOptions.map((o) => o.replace(/\s+/g, " ").trim()).filter(Boolean)
	if (normalizedOptions.length === 0) {
		return true
	}
	const isExecuteOption = (opt: string) =>
		!/^\s*(no|don'?t|do not|cancel|abort|wait|hold|just plan|plan only|stay|review|revise|modify plan|skip)\b/i.test(opt) &&
		/\b(yes|execute|run|apply|implement|proceed|start|switch|act|go ahead|verify|confirm|approve|ok|si|sì|esegui|procedi|avvia|applica|conferma)\b/i.test(
			opt,
		)
	const isDeclineOption = (opt: string) =>
		/\b(no|cancel|abort|wait|hold|plan only|just plan|stay|review only|later|skip|solo piano|annulla|aspetta)\b/i.test(opt)
	if (normalizedOptions.length >= 2) {
		const executeOpts = normalizedOptions.filter(isExecuteOption)
		const declineOpts = normalizedOptions.filter(isDeclineOption)
		return executeOpts.length === 1 && executeOpts.length + declineOpts.length === normalizedOptions.length
	}
	return isExecuteOption(normalizedOptions[0]!)
}

/**
 * Checks whether an autonomous Supervisor decision in Plan Mode approves
 * immediate execution/implementation (requiring an automatic Act Mode handoff).
 */
export function isAffirmativeExecutionAnswer(question: string, answer: string, options: string[] = []): boolean {
	const unwrapped = unwrapAskPayload(question)
	const effectiveQuestion = unwrapped.text
	const effectiveOptions = options.length > 0 ? options : unwrapped.options
	if (doesPlanExplicitlyRequestActSwitch(answer)) {
		return true
	}
	const aNorm = answer.replace(/\s+/g, " ").trim()
	if (!aNorm || /^\s*(no|don'?t|do not|cancel|abort|wait|hold|just plan|plan only|stay|skip)\b/i.test(aNorm)) {
		return false
	}
	if (isExplicitPlanExecutionConfirmation(effectiveQuestion, effectiveOptions)) {
		return /\b(yes|approve|approved|proceed|execute|run|apply|implement|start|switch|go ahead|verify|confirm|ok|si|sì|esegui|procedi|avvia|applica|conferma)\b/i.test(
			aNorm,
		)
	}
	const qAsksAction =
		/\b(execute|run|apply|implement|proceed|start|switch|verify|test|build|fix|eseguire|applicare|implementare|procedere|avviare)\b/i.test(
			effectiveQuestion,
		) && !/\b(stay in plan|just plan|plan only|read[- ]only|solo piano)\b/i.test(aNorm)
	return (
		qAsksAction &&
		/\b(yes|execute|run|apply|implement|proceed|start|switch to act|go ahead|si|sì|esegui|procedi|avvia|applica)\b/i.test(
			aNorm,
		)
	)
}

function createAbortError(message = "Aborted"): Error {
	const err = new Error(message)
	err.name = "AbortError"
	return err
}

function formatClock(ts = Date.now()): string {
	const d = new Date(ts)
	return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}.${String(d.getMilliseconds()).padStart(3, "0")}`
}

function formatDuration(ms: number): string {
	const safeMs = Number.isFinite(ms) ? Math.max(0, ms) : 0
	return safeMs < 1000 ? `${Math.round(safeMs)}ms` : `${(safeMs / 1000).toFixed(2)}s`
}

function formatEffortLabel(effort: OrchestratorReasoningEffort): string {
	return effort === "high" ? "High" : effort === "medium" ? "Medium" : "Low"
}

function buildScoreMeter(score: number): string {
	const safeScore = Number.isFinite(score) ? score : 5
	const clamped = Math.max(1, Math.min(10, Math.round(safeScore)))
	const dot = clamped >= 8 ? "🟢" : clamped >= 6 ? "🟡" : "🔴"
	return `${dot.repeat(clamped)}${"⚪".repeat(10 - clamped)} **${clamped}/10**`
}

function buildSupervisorCallout(params: {
	verdictBadge: string
	score: number
	evaluationText: string
	extraSubtitle?: string
}): string {
	const { verdictBadge, score, evaluationText, extraSubtitle } = params
	const cleanEval = evaluationText
		.trim()
		.split("\n")
		.map((line) => `> ${line.trim()}`)
		.join("\n")

	return [
		`## 🛡️ Supervisor Evaluation`,
		`> ### ${verdictBadge}`,
		`> **Score:** ${buildScoreMeter(score)}${extraSubtitle ? ` • ${extraSubtitle}` : ""}`,
		`>`,
		cleanEval,
	].join("\n")
}

function buildLiveCardMarkdown(params: {
	title: string
	elapsedMs: number
	pipelineLine: string
	metaLine?: string
	liveActivity: string
	traceLogs: string[]
	liveThinking?: string
	liveOutput?: string
}): string {
	const { title, elapsedMs, pipelineLine, metaLine, liveActivity, traceLogs, liveThinking, liveOutput } = params
	const lines = [
		`## 🛡️ AI Supervisor — ${title} • \`${formatDuration(elapsedMs)}\``,
		`> ${liveActivity.replace(/\n/g, "\n> ")}`,
		"",
		`- ${pipelineLine}`,
		...(metaLine ? [`- ${metaLine}`] : []),
	]

	if (liveThinking) {
		const tailThink = liveThinking.length > 700 ? `...${liveThinking.slice(-700)}` : liveThinking
		lines.push("", `**Live Reasoning:**`, `> ${tailThink.replace(/\n/g, "\n> ")}`)
	}
	if (liveOutput) {
		const tailOut = liveOutput.length > 500 ? `...${liveOutput.slice(-500)}` : liveOutput
		const fence = tailOut.includes("```") ? "````" : "```"
		lines.push("", `**Partial JSON Output:**`, `${fence}json\n${tailOut}\n${fence}`)
	}
	lines.push("", `---`, `**Live Log:**`, ...traceLogs.slice(-5).map((l) => `- ${l}`))
	return lines.join("\n")
}

function formatTelemetryBar(orchestratorModel: string, totalMs: number, metrics: LlmCallMetrics, extraSegment?: string): string {
	return [
		`**Supervisor:** \`${orchestratorModel}\` *(Thinking: ${formatEffortLabel(metrics.reasoningEffort)})*`,
		`**Duration:** \`${formatDuration(totalMs)}\``,
		extraSegment ?? "",
		`**VRAM Swap:** \`${formatDuration(metrics.vramUnloadBeforeMs + metrics.vramUnloadAfterMs)}\``,
		`**TTFT:** \`${formatDuration(metrics.ttftMs)}\``,
		`**Gen:** \`${formatDuration(metrics.generationMs)}\` (@ **\`${metrics.tokensPerSecond.toFixed(1)} tok/s\`**)`,
	]
		.filter(Boolean)
		.join(" • ")
}

function formatThinkingPreview(thinkingText: string, estimatedTokens: number, maxChars = 1100): string {
	const trimmed = thinkingText.trim()
	if (!trimmed) {
		return ""
	}
	const preview =
		trimmed.length > maxChars
			? `${trimmed.slice(0, Math.floor(maxChars * 0.45)).trim()}\n...\n${trimmed.slice(-Math.floor(maxChars * 0.45)).trim()}`
			: trimmed
	const fence = preview.includes("```") ? "````" : "```"
	return `**Supervisor Internal Reasoning (~${estimatedTokens} tok):**\n${fence}text\n${preview}\n${fence}`
}

// Windows toast notifications.
//
// Spawning a fresh `powershell.exe` per toast is slow (cold start + WinRT loading) and queues up under
// CPU/GPU load, dumping all toasts at once. A single long-lived PowerShell worker emits `READY` once
// WinRT types are loaded and `SHOWN` after each `$notifier.Show(...)`, while `WindowsToastQueue` dispatches
// notifications strictly one at a time with cooldown spacing so banners never burst simultaneously.
const TOAST_APP_ID = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe"
const DEFAULT_TOAST_INTERVAL_MS = 4500
const DEFAULT_TOAST_ACK_TIMEOUT_MS = 2500
const DEFAULT_TOAST_STARTUP_TIMEOUT_MS = 8000
const DEFAULT_TOAST_MAX_QUEUE_SIZE = 8

const TOAST_WORKER_SCRIPT = [
	"$ErrorActionPreference = 'SilentlyContinue'",
	"try { [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'AboveNormal' } catch {}",
	"[Console]::InputEncoding = [System.Text.Encoding]::UTF8",
	"[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null",
	"[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null",
	`$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('${TOAST_APP_ID}')`,
	"[Console]::Out.WriteLine('READY')",
	"[Console]::Out.Flush()",
	"while ($null -ne ($line = [Console]::In.ReadLine())) {",
	"  try {",
	"    $parts = $line.Split(' ')",
	"    $title = [System.Security.SecurityElement]::Escape([System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($parts[0])))",
	"    $body = [System.Security.SecurityElement]::Escape([System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($parts[1])))",
	"    $doc = [Windows.Data.Xml.Dom.XmlDocument]::new()",
	"    $doc.LoadXml('<toast><visual><binding template=\"ToastGeneric\"><text>' + $title + '</text><text>' + $body + '</text></binding></visual></toast>')",
	"    $notifier.Show([Windows.UI.Notifications.ToastNotification]::new($doc))",
	"  } catch {}",
	"  [Console]::Out.WriteLine('SHOWN')",
	"  [Console]::Out.Flush()",
	"}",
].join("\n")

export interface ToastWorkerConnection {
	writeLine: (line: string) => boolean
	isAlive: () => boolean
	dispose: () => void
}

export interface ToastWorkerCallbacks {
	onReady: () => void
	onAck: () => void
	onExit: () => void
}

export interface WindowsToastQueueOptions {
	spawnWorker: (callbacks: ToastWorkerCallbacks) => ToastWorkerConnection | undefined
	isEnabled?: () => boolean
	minIntervalMs?: number
	ackTimeoutMs?: number
	startupTimeoutMs?: number
	maxQueueSize?: number
}

export function isAutomatedTestEnvironment(): boolean {
	return Boolean(
		process.env.VITEST || process.env.VITEST_WORKER_ID || process.env.JEST_WORKER_ID || process.env.NODE_ENV === "test",
	)
}

export function sanitizeWindowsToastField(value: string, maxLength: number): string {
	return value
		.replace(/[`*#>]/g, "")
		.replace(/(^|[\s([{"'])_+|_+([\s.,!?;:)\]}"']|$)/g, "$1$2")
		.replace(/\s+/g, " ")
		.trim()
		.slice(0, maxLength)
}

export class WindowsToastQueue {
	private readonly spawnWorker: WindowsToastQueueOptions["spawnWorker"]
	private readonly isEnabled: () => boolean
	private readonly minIntervalMs: number
	private readonly ackTimeoutMs: number
	private readonly startupTimeoutMs: number
	private readonly maxQueueSize: number

	private readonly queue: Array<{ key: string; line: string }> = []
	private worker?: ToastWorkerConnection
	private workerReady = false
	private inFlight = false
	private lastDispatchedAt = 0
	private ackTimer?: ReturnType<typeof setTimeout>
	private paceTimer?: ReturnType<typeof setTimeout>
	private startupTimer?: ReturnType<typeof setTimeout>

	constructor(options: WindowsToastQueueOptions) {
		this.spawnWorker = options.spawnWorker
		this.isEnabled = options.isEnabled ?? (() => process.platform === "win32" && !isAutomatedTestEnvironment())
		this.minIntervalMs = Math.max(0, options.minIntervalMs ?? DEFAULT_TOAST_INTERVAL_MS)
		this.ackTimeoutMs = Math.max(50, options.ackTimeoutMs ?? DEFAULT_TOAST_ACK_TIMEOUT_MS)
		this.startupTimeoutMs = Math.max(100, options.startupTimeoutMs ?? DEFAULT_TOAST_STARTUP_TIMEOUT_MS)
		this.maxQueueSize = Math.max(1, options.maxQueueSize ?? DEFAULT_TOAST_MAX_QUEUE_SIZE)
	}

	warmUp(): void {
		if (!this.isEnabled()) {
			return
		}
		if (this.worker?.isAlive()) {
			return
		}
		this.workerReady = false
		this.inFlight = false
		this.clearTimer("ackTimer")
		this.clearTimer("startupTimer")

		const connection = this.spawnWorker({
			onReady: () => {
				if (this.worker !== connection) {
					return
				}
				this.clearTimer("startupTimer")
				this.workerReady = true
				this.drain()
			},
			onAck: () => {
				if (this.worker !== connection) {
					return
				}
				this.handleAck()
			},
			onExit: () => {
				if (this.worker !== connection) {
					return
				}
				this.worker = undefined
				this.workerReady = false
				this.inFlight = false
				this.clearTimer("ackTimer")
				this.clearTimer("startupTimer")
				if (this.queue.length > 0) {
					this.warmUp()
				}
			},
		})
		if (!connection) {
			return
		}
		this.worker = connection
		this.startupTimer = setTimeout(() => {
			this.startupTimer = undefined
			if (this.worker === connection && !this.workerReady) {
				this.workerReady = true
				this.drain()
			}
		}, this.startupTimeoutMs)
		this.startupTimer.unref?.()
	}

	enqueue(title: string, message: string): void {
		if (!this.isEnabled()) {
			return
		}
		const cleanTitle = sanitizeWindowsToastField(title, 80)
		const cleanMessage = sanitizeWindowsToastField(message, 200)
		if (!cleanTitle && !cleanMessage) {
			return
		}
		const encode = (s: string) => Buffer.from(s, "utf8").toString("base64")
		const key = `${cleanTitle}\0${cleanMessage}`
		if (this.queue.some((item) => item.key === key)) {
			return
		}
		while (this.queue.length >= this.maxQueueSize) {
			this.queue.shift()
		}
		this.queue.push({ key, line: `${encode(cleanTitle)} ${encode(cleanMessage)}\n` })
		this.warmUp()
		this.drain()
	}

	private drain(): void {
		if (this.inFlight || this.queue.length === 0 || !this.worker?.isAlive() || !this.workerReady) {
			return
		}
		const elapsed = this.lastDispatchedAt === 0 ? this.minIntervalMs : Date.now() - this.lastDispatchedAt
		const waitMs = Math.max(0, this.minIntervalMs - elapsed)
		if (waitMs > 0) {
			if (!this.paceTimer) {
				this.paceTimer = setTimeout(() => {
					this.paceTimer = undefined
					this.drain()
				}, waitMs)
				this.paceTimer.unref?.()
			}
			return
		}

		const next = this.queue.shift()
		if (!next) {
			return
		}
		this.inFlight = true
		this.lastDispatchedAt = Date.now()
		this.ackTimer = setTimeout(() => this.handleAck(), this.ackTimeoutMs)
		this.ackTimer.unref?.()

		if (!this.worker.writeLine(next.line)) {
			this.clearTimer("ackTimer")
			this.inFlight = false
			this.worker.dispose()
		}
	}

	private handleAck(): void {
		if (!this.inFlight) {
			return
		}
		this.clearTimer("ackTimer")
		this.inFlight = false
		this.drain()
	}

	private clearTimer(field: "ackTimer" | "paceTimer" | "startupTimer"): void {
		if (this[field] !== undefined) {
			clearTimeout(this[field])
			this[field] = undefined
		}
	}
}

function spawnPowerShellToastWorker(callbacks: ToastWorkerCallbacks): ToastWorkerConnection | undefined {
	try {
		const worker = spawn(
			"powershell.exe",
			[
				"-NoProfile",
				"-NonInteractive",
				"-ExecutionPolicy",
				"Bypass",
				"-EncodedCommand",
				Buffer.from(TOAST_WORKER_SCRIPT, "utf16le").toString("base64"),
			],
			{ windowsHide: true, stdio: ["pipe", "pipe", "ignore"] },
		)
		let stdoutBuf = ""
		worker.stdout?.setEncoding("utf8")
		worker.stdout?.on("data", (chunk: string) => {
			stdoutBuf += chunk
			const lines = stdoutBuf.split(/\r?\n/)
			stdoutBuf = lines.pop() ?? ""
			for (const rawLine of lines) {
				const signal = rawLine.trim()
				if (signal === "READY") {
					callbacks.onReady()
				} else if (signal === "SHOWN") {
					callbacks.onAck()
				}
			}
		})
		worker.on("error", () => callbacks.onExit())
		worker.on("exit", () => callbacks.onExit())
		worker.stdin?.on("error", () => {})
		worker.unref()
		return {
			writeLine: (line: string) => {
				if (worker.exitCode !== null || worker.killed || !worker.stdin?.writable) {
					return false
				}
				return worker.stdin.write(line)
			},
			isAlive: () => worker.exitCode === null && !worker.killed && Boolean(worker.stdin?.writable),
			dispose: () => {
				try {
					worker.stdin?.end()
					worker.kill()
				} catch {}
			},
		}
	} catch (err) {
		Logger.warn("[LocalAiOrchestrator] Failed to start toast worker:", err)
		return undefined
	}
}

const windowsToastQueue = new WindowsToastQueue({
	spawnWorker: spawnPowerShellToastWorker,
})

/** Starts the notification worker ahead of time so the first toast is not delayed by a cold start. */
function warmUpWindowsNotifications(): void {
	windowsToastQueue.warmUp()
}

function sendWindowsNotification(title: string, message: string): void {
	try {
		windowsToastQueue.enqueue(title, message)
	} catch (err) {
		Logger.warn("[LocalAiOrchestrator] Failed to show Windows notification:", err)
	}
}

function estimateTokens(text: string): number {
	return text ? Math.max(1, Math.ceil(text.length / 3.6)) : 0
}

function extractThinkingBlocks(raw: string): string {
	if (!raw) {
		return ""
	}
	const matches: string[] = []
	const thinkRegex = /<think>([\s\S]*?)(?:<\/think>|$)/gi
	let m = thinkRegex.exec(raw)
	while (m !== null) {
		if (m[1]?.trim()) {
			matches.push(m[1].trim())
		}
		m = thinkRegex.exec(raw)
	}

	// Handle models whose chat template pre-injects "<think>" in the prompt so output starts directly with reasoning + "</think>"
	const withoutMatchedThink = raw.replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
	const strayCloseMatch = /<\/think>/i.exec(withoutMatchedThink)
	if (strayCloseMatch) {
		const leadingThought = withoutMatchedThink.slice(0, strayCloseMatch.index).trim()
		if (leadingThought && !leadingThought.startsWith("{") && !leadingThought.startsWith("```")) {
			matches.unshift(leadingThought)
		}
	}

	const channelRegex = /<\|?channel\|?>thought([\s\S]*?)(?:<\|?channel\|?>|<\|?end\|?>|$)/gi
	m = channelRegex.exec(raw)
	while (m !== null) {
		if (m[1]?.trim()) {
			matches.push(m[1].trim())
		}
		m = channelRegex.exec(raw)
	}
	return matches.join("\n").trim()
}

function stripThinkingBlocks(raw: string): string {
	if (!raw) {
		return ""
	}
	let stripped = raw
		.replace(/<think>[\s\S]*?<\/think>/gi, "")
		.replace(/<think>[\s\S]*$/gi, "")
		.replace(/<\|?channel\|?>thought[\s\S]*?(?:<\|?channel\|?>|<\|?end\|?>|$)/gi, "")
	const strayCloseMatch = /<\/think>/i.exec(stripped)
	if (strayCloseMatch) {
		const beforeClose = stripped.slice(0, strayCloseMatch.index).trimStart()
		if (!beforeClose.startsWith("{") && !beforeClose.startsWith("```")) {
			stripped = stripped.slice(strayCloseMatch.index + strayCloseMatch[0].length)
		}
	}
	return stripped.trim()
}

function parseBooleanField(value: unknown): boolean | undefined {
	if (typeof value === "boolean") {
		return value
	}
	if (typeof value === "number") {
		if (value === 1) {
			return true
		}
		if (value === 0) {
			return false
		}
	}
	if (typeof value === "string") {
		const normalized = value.trim().toLowerCase()
		if (normalized === "true" || normalized === "yes" || normalized === "1") {
			return true
		}
		if (normalized === "false" || normalized === "no" || normalized === "0") {
			return false
		}
	}
	return undefined
}

function parseScoreField(value: unknown): number | undefined {
	let num: number | undefined
	if (typeof value === "number" && Number.isFinite(value)) {
		num = value
	} else if (typeof value === "string") {
		const match = /^\s*(\d+(?:\.\d+)?)(?:\s*\/\s*10)?\s*$/.exec(value)
		if (match) {
			const parsed = Number(match[1])
			if (Number.isFinite(parsed)) {
				num = parsed
			}
		}
	}
	if (num === undefined) {
		return undefined
	}
	return Math.max(1, Math.min(10, Math.round(num)))
}

function extractPartialJsonStringField(text: string, fieldName: string): string | undefined {
	const regex = new RegExp(`"${fieldName}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)`, "i")
	const match = regex.exec(text)
	if (!match?.[1]) {
		return undefined
	}
	const unescaped = match[1].replace(/\\"/g, '"').replace(/\\n/g, " ").replace(/\\\\/g, "\\").trim()
	return unescaped || undefined
}

function repairTruncatedJson(rawSlice: string): string | undefined {
	const trimmed = rawSlice.trim()
	if (!trimmed.startsWith("{")) {
		return undefined
	}
	let inString = false
	let isEscaped = false
	const stack: string[] = []
	for (let i = 0; i < trimmed.length; i++) {
		const ch = trimmed[i]
		if (inString) {
			if (isEscaped) {
				isEscaped = false
			} else if (ch === "\\") {
				isEscaped = true
			} else if (ch === '"') {
				inString = false
			}
			continue
		}
		if (ch === '"') {
			inString = true
		} else if (ch === "{") {
			stack.push("}")
		} else if (ch === "[") {
			stack.push("]")
		} else if ((ch === "}" || ch === "]") && stack.length > 0 && stack[stack.length - 1] === ch) {
			stack.pop()
		}
	}
	if (stack.length === 0 && !inString) {
		return trimmed
	}
	let candidate = trimmed
	if (inString) {
		candidate += '"'
	}
	candidate = candidate.replace(/[,:\s]+$/, "")
	while (stack.length > 0) {
		candidate += stack.pop()
	}
	return candidate
}

function tryParseJsonRecord(jsonSlice: string): Record<string, unknown> | undefined {
	const candidates = [jsonSlice, jsonSlice.replace(/,\s*([}\]])/g, "$1")]
	const repaired = repairTruncatedJson(jsonSlice)
	if (repaired && !candidates.includes(repaired)) {
		candidates.push(repaired, repaired.replace(/,\s*([}\]])/g, "$1"))
	}
	for (const candidate of candidates) {
		try {
			const parsed = JSON.parse(candidate)
			if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
				return parsed as Record<string, unknown>
			}
		} catch {
			// Ignore invalid JSON candidate
		}
	}
	return undefined
}

function extractBalancedJsonObjects(text: string): string[] {
	const results: string[] = []
	let startIdx = -1
	let depth = 0
	let inString = false
	let isEscaped = false
	let backtracks = 0
	const maxBacktracks = 20

	for (let i = 0; i < text.length; i++) {
		const ch = text[i]
		if (depth === 0) {
			if (ch === "{") {
				startIdx = i
				depth = 1
				inString = false
				isEscaped = false
			}
			continue
		}

		if (inString) {
			if (isEscaped) {
				isEscaped = false
			} else if (ch === "\\") {
				isEscaped = true
			} else if (ch === '"') {
				inString = false
			}
			continue
		}

		if (ch === '"') {
			inString = true
			continue
		}

		if (ch === "{") {
			depth++
		} else if (ch === "}") {
			depth--
			if (depth === 0 && startIdx !== -1) {
				results.push(text.slice(startIdx, i + 1))
				startIdx = -1
			}
		}

		// If we reach the end with an unclosed outer '{' (e.g. stray brace in prose), retry after that brace
		if (i === text.length - 1 && depth > 0 && startIdx !== -1 && backtracks < maxBacktracks) {
			backtracks++
			i = startIdx
			startIdx = -1
			depth = 0
			inString = false
			isEscaped = false
		}
	}
	return results
}

function extractFirstJsonObject(
	raw: string,
	predicate?: (obj: Record<string, unknown>) => boolean,
): Record<string, unknown> | undefined {
	const cleaned = stripThinkingBlocks(raw)
	const sources = cleaned && cleaned !== raw ? [cleaned, raw] : [raw]

	const collectFromSource = (source: string): Record<string, unknown>[] => {
		const candidates: Record<string, unknown>[] = []
		const fencedRegex = /```(?:json)?\s*([\s\S]*?)```/gi
		let match = fencedRegex.exec(source)
		while (match !== null) {
			for (const slice of extractBalancedJsonObjects(match[1].trim())) {
				const parsed = tryParseJsonRecord(slice)
				if (parsed) {
					candidates.push(parsed)
				}
			}
			match = fencedRegex.exec(source)
		}
		for (const slice of extractBalancedJsonObjects(source)) {
			const parsed = tryParseJsonRecord(slice)
			if (parsed) {
				candidates.push(parsed)
			}
		}
		if (candidates.length === 0) {
			const firstBrace = source.indexOf("{")
			const lastBrace = source.lastIndexOf("}")
			if (firstBrace !== -1 && lastBrace > firstBrace) {
				const parsed = tryParseJsonRecord(source.slice(firstBrace, lastBrace + 1))
				if (parsed) {
					candidates.push(parsed)
				}
			} else if (firstBrace !== -1) {
				const parsed = tryParseJsonRecord(source.slice(firstBrace))
				if (parsed) {
					candidates.push(parsed)
				}
			}
		}
		return candidates
	}

	if (predicate) {
		for (const source of sources) {
			if (!source) {
				continue
			}
			const matched = collectFromSource(source).find(predicate)
			if (matched) {
				return matched
			}
		}
		return undefined
	}

	for (const source of sources) {
		if (!source) {
			continue
		}
		const candidates = collectFromSource(source)
		if (candidates.length > 0) {
			return candidates[0]
		}
	}
	return undefined
}

function synthesizeEvaluationFromReasoning(
	rawPrompt: string,
	thinkingText: string,
	contentText: string,
	workspaceSnapshot: string,
): OrchestratorPromptEvaluation {
	const trimmedContent = contentText.trim()
	const partialObjective = extractPartialJsonStringField(trimmedContent, "objective")
	const looksLikeTruncatedJson = trimmedContent.startsWith("{") || trimmedContent.startsWith("```")
	const combined = (!looksLikeTruncatedJson && trimmedContent ? trimmedContent : thinkingText || "").trim()
	const sentences = combined
		.split(/\n+|(?<=[.!?])\s+/)
		.map((s) => s.replace(/^[-*•\d.)+\s]+/, "").trim())
		.filter(
			(s) =>
				s.length > 20 && s.toLowerCase() !== rawPrompt.toLowerCase() && !/^"[\w]+"\s*:/.test(s) && !/^[{}[\],]+$/.test(s),
		)

	const objectiveCandidate =
		partialObjective && partialObjective.toLowerCase() !== rawPrompt.toLowerCase() ? partialObjective : sentences[0]

	return {
		isClear: rawPrompt.split(/\s+/).length >= 5,
		qualityScore: rawPrompt.split(/\s+/).length >= 12 ? 8 : 6,
		objective:
			objectiveCandidate ||
			`Analyze the request in detail ("${rawPrompt}"), verify the actual state of the files in the workspace, and formulate a complete operational plan.`,
		technicalContext: workspaceSnapshot
			? `Workspace state detected by the Orchestrator:\n${workspaceSnapshot.slice(0, 600)}`
			: "Preliminary analysis performed on the user prompt.",
		requirements:
			sentences.slice(1, 5).length >= 2
				? sentences.slice(1, 5)
				: [
						`Analyze the workspace context to comprehensively address: "${rawPrompt}"`,
						"Inspect the actual state of files, dependencies, or Git repository before proposing changes",
						"Define concrete, ordered, and verifiable steps",
					],
		risksAndEdgeCases: ["Avoid unverified assumptions about file or Git state without prior inspection."],
		acceptanceCriteria: [
			"The Plan must directly and specifically address the request based on real workspace data.",
			"Every step proposed in the Plan must indicate concrete files, commands, or verifications.",
		],
		planningGuidance:
			"Use read-only tools in Plan Mode if necessary to gather missing data, then present a structured, clear, and immediately actionable plan.",
	}
}

function getModelFamilyPrefix(modelId: string): string {
	const normalized = modelId.trim().toLowerCase()
	return normalized.startsWith("qwen3.6-27b-coderx") ? "qwen3.6-27b-coderx" : normalized
}

function readLocalAiDisabledModels(): Set<string> {
	const disabled = new Set<string>()
	const possiblePaths = [
		"C:\\LocalAI\\ChatStudio\\data\\model_visibility.json",
		path.join(process.cwd(), "ChatStudio", "data", "model_visibility.json"),
		path.join(process.cwd(), "..", "ChatStudio", "data", "model_visibility.json"),
	]
	for (const p of possiblePaths) {
		try {
			if (fs.existsSync(p)) {
				const parsed = JSON.parse(fs.readFileSync(p, "utf-8"))
				if (Array.isArray(parsed?.disabled)) {
					for (const id of parsed.disabled) {
						if (typeof id === "string" && id.trim()) {
							disabled.add(id.trim())
						}
					}
					break
				}
			}
		} catch {
			// Ignore filesystem errors
		}
	}
	return disabled
}

function unwrapRespondPayload(rawText: string): string {
	const trimmed = rawText.trim()
	if (!trimmed.startsWith("{")) {
		return trimmed
	}
	try {
		const parsed = JSON.parse(trimmed) as Partial<ClinePlanModeResponse> & {
			question?: unknown
			text?: unknown
		}
		if (typeof parsed?.response === "string" && parsed.response.trim()) {
			return parsed.response.trim()
		}
		if (typeof parsed?.question === "string" && parsed.question.trim()) {
			return parsed.question.trim()
		}
		if (typeof parsed?.text === "string" && parsed.text.trim()) {
			return parsed.text.trim()
		}
	} catch {
		// Fall back to raw text
	}
	return trimmed
}

function selectPreferredFallbackOption(options: string[]): string | undefined {
	if (options.length === 0) {
		return undefined
	}
	const nonDeclineSafe = options.find(
		(opt) =>
			!findDestructiveOperationInText(opt) &&
			!/^\s*(no|don'?t|do not|cancel|abort|wait|hold|just plan|plan only|stay|skip|annulla|solo piano)\b/i.test(opt.trim()),
	)
	return nonDeclineSafe ?? options.find((opt) => !findDestructiveOperationInText(opt)) ?? options[0]
}

export interface PersistedOrchestratorCard {
	ts: number
	phase: "prompt" | "plan" | "act"
	text: string
}

export class LocalAiOrchestratorCoordinator {
	private enabled: boolean
	private customModelId?: string
	private status: OrchestratorStatus = "idle"
	private phaseDetail?: string
	private startedAt?: number
	private lastEvaluation?: OrchestratorLastEvaluation
	private readonly gatewayBaseUrl: string
	private readonly maxPlanRevisions: number
	private readonly autoChainDelayMs: number

	private initialUserPrompt = ""
	private followupUserPrompts: string[] = []
	private lastPromptEvaluation?: OrchestratorPromptEvaluation
	private isCurrentTaskInformational = false
	private planRevisionCount = 0
	private lastEvaluatedPlanTs = 0
	private lastPlanTurnStartedAt = 0
	private isEvaluatingPlan = false
	private lastEvaluatedActTs = 0
	private isEvaluatingAct = false
	private activeAbortController?: AbortController
	private evaluationGeneration = 0
	private lastAllocatedCardTs = 0
	private persistedCards = new Map<number, PersistedOrchestratorCard>()

	private pendingActModeHandoff = false
	private isActSwitchInFlight = false

	private autonomousChainDepth = 0
	private recentChainHistory: AutonomousChainEntry[] = []
	private lastLaunchedAutonomousPrompt?: string
	private preserveChainOnNextReset = false
	private isHandoffInProgress = false
	private handoffGeneration = 0
	private pendingHandoffTimer?: ReturnType<typeof setTimeout>
	private pendingHandoffResolve?: (completed: boolean) => void

	private cachedAvailableModels: string[] = []
	private cachedModelsFetchedAt = 0
	private isIdleVramCleanupInFlight = false

	// Auto-retry watchdog state (active only while Orchestrator is enabled)
	private readonly retryWatchdogIntervalMs: number
	private readonly retryWatchdogDebounceMs: number
	private readonly maxAutoRetriesInWindow: number
	private readonly retryWatchdogWindowMs = 5 * 60 * 1000
	private retryWatchdogTimer?: ReturnType<typeof setInterval>
	private errorPhaseObservedAt?: number
	private autoRetryTimestamps: number[] = []
	private retryInFlight = false
	private retryExhaustedLogged = false
	private deferredTurnEvalTimer?: ReturnType<typeof setTimeout>
	private deferredTurnEvalAttempts = 0

	constructor(private readonly options: LocalAiOrchestratorOptions) {
		this.enabled = options.initialEnabled ?? false
		this.gatewayBaseUrl = (options.gatewayBaseUrl ?? "http://127.0.0.1:8080").replace(/\/+$/, "")
		this.maxPlanRevisions = Math.max(0, options.maxPlanRevisions ?? 3)
		this.autoChainDelayMs = Math.max(0, options.autoChainDelayMs ?? 1500)
		this.retryWatchdogIntervalMs = Math.max(20, options.retryWatchdogIntervalMs ?? 4_000)
		this.retryWatchdogDebounceMs = Math.max(0, options.retryWatchdogDebounceMs ?? 5_000)
		this.maxAutoRetriesInWindow = Math.max(1, options.maxAutoRetriesInWindow ?? 6)
		if (this.enabled) {
			warmUpWindowsNotifications()
			this.startRetryWatchdog()
		}
	}

	isEnabled(): boolean {
		return this.enabled
	}

	setEnabled(enabled: boolean): void {
		if (this.enabled === enabled) {
			return
		}
		this.enabled = enabled
		if (enabled) {
			warmUpWindowsNotifications()
			this.startRetryWatchdog()
		}
		if (!enabled) {
			this.pendingActModeHandoff = false
			this.clearDeferredTurnEvalTimer()
			this.stopRetryWatchdog()
			this.resetRetryWatchdogState()
			this.cancelPendingAutonomousHandoff(true)
			this.abortActiveEvaluation()
			this.setStatus("idle")
		}
		Logger.log(
			`[LocalAiOrchestrator] Orchestrator ${enabled ? "ENABLED" : "DISABLED"} (model=${this.resolveOrchestratorModelIdSync()})`,
		)
		this.notifyStateChanged()
	}

	dispose(): void {
		this.pendingActModeHandoff = false
		this.clearDeferredTurnEvalTimer()
		this.stopRetryWatchdog()
		this.resetRetryWatchdogState()
		this.cancelPendingAutonomousHandoff(true)
		this.abortActiveEvaluation()
	}

	private clearDeferredTurnEvalTimer(): void {
		if (this.deferredTurnEvalTimer) {
			clearTimeout(this.deferredTurnEvalTimer)
			this.deferredTurnEvalTimer = undefined
		}
		this.deferredTurnEvalAttempts = 0
	}

	private isEvaluationCurrent(evalGen: number): boolean {
		return this.enabled && this.evaluationGeneration === evalGen
	}

	private allocateCardTs(): number {
		const now = Date.now()
		this.lastAllocatedCardTs = now > this.lastAllocatedCardTs ? now : this.lastAllocatedCardTs + 1
		return this.lastAllocatedCardTs
	}

	/** Called when a turn enters error state so the Retry watchdog begins its debounce timer immediately. */
	notifyTurnError(): void {
		if (!this.enabled) {
			return
		}
		if (this.errorPhaseObservedAt === undefined) {
			this.errorPhaseObservedAt = Date.now()
		}
		this.retryExhaustedLogged = false
	}

	private startRetryWatchdog(): void {
		if (this.retryWatchdogTimer || !this.options.triggerRetry || !this.options.getTurnPhase) {
			return
		}
		this.retryWatchdogTimer = setInterval(() => {
			void this.checkRetryWatchdog()
		}, this.retryWatchdogIntervalMs)
		this.retryWatchdogTimer.unref?.()
	}

	private stopRetryWatchdog(): void {
		if (this.retryWatchdogTimer) {
			clearInterval(this.retryWatchdogTimer)
			this.retryWatchdogTimer = undefined
		}
	}

	private resetRetryWatchdogState(): void {
		this.errorPhaseObservedAt = undefined
		this.autoRetryTimestamps = []
		this.retryExhaustedLogged = false
	}

	private isNonRetryableErrorInMessages(): boolean {
		const messages = this.options.getClineMessages()
		for (let i = messages.length - 1; i >= 0; i--) {
			const msg = messages[i]
			if (msg.type === "say" && (msg.say === "task" || msg.say === "user_feedback" || msg.say === "completion_result")) {
				return false
			}
			if ((msg.type === "ask" && msg.ask === "api_req_failed") || (msg.type === "say" && msg.say === "error")) {
				const text = (msg.text ?? "").trim().toLowerCase()
				if (!text) {
					continue
				}
				if (
					text.includes("unauthorized") ||
					text.includes("invalid api key") ||
					text.includes("missing api key") ||
					text.includes("insufficient credits") ||
					text.includes("add credits") ||
					text.includes("cloud_creation_unconfirmed")
				) {
					return true
				}
				return false
			}
		}
		return false
	}

	private checkPlanModeActHandoffStall(): void {
		if (
			!this.enabled ||
			this.options.getCurrentMode() !== "plan" ||
			!this.options.isSessionRunning() ||
			this.pendingActModeHandoff ||
			this.isHandoffInProgress ||
			this.isActSwitchInFlight ||
			this.isEvaluatingPlan ||
			this.isCurrentTaskInformational
		) {
			return
		}
		const messages = this.options.getClineMessages()
		let actIntentCount = 0
		const actIntentRe =
			/\b(?:end(?:ing)?\s+(?:my\s+)?turn\s+in\s+Plan\s+Mode|execute\b[^\n]{0,80}\bin\s+Act\s+Mode|run\b[^\n]{0,80}\bin\s+Act\s+Mode|switch(?:ing)?\s+to\s+Act\s+Mode)\b/i
		for (let i = messages.length - 1; i >= 0; i--) {
			const msg = messages[i]
			if (msg.type === "say" && (msg.say === "task" || msg.say === "user_feedback" || msg.say === "completion_result")) {
				break
			}
			if (msg.type === "ask" && (msg.ask === "plan_mode_respond" || msg.ask === "completion_result")) {
				break
			}
			if (msg.type === "say" && msg.say === "text" && typeof msg.text === "string" && actIntentRe.test(msg.text)) {
				actIntentCount++
				if (actIntentCount >= 2) {
					break
				}
			}
		}
		if (actIntentCount < 2) {
			return
		}
		Logger.warn("[LocalAiOrchestrator] Detected Plan Mode tool-call loop while model intends Act Mode; triggering handoff")
		this.pendingActModeHandoff = true
		this.emitInfoMessage(
			this.allocateCardTs(),
			"## 🛡️ AI Supervisor — Plan-to-Act Loop Recovery\n\nModel repeatedly declared Act Mode execution while still calling read-only tools in **Plan Mode**. Automatically triggering **Act Mode**...",
			"plan",
		)
		void this.triggerActModeFromHandoff()
	}

	private async checkRetryWatchdog(): Promise<void> {
		this.checkPlanModeActHandoffStall()
		if (!this.enabled || this.retryInFlight || !this.options.triggerRetry || !this.options.getTurnPhase) {
			return
		}
		const phase = this.options.getTurnPhase()
		if (phase !== "error") {
			this.errorPhaseObservedAt = undefined
			this.retryExhaustedLogged = false
			return
		}
		if (
			this.status !== "idle" ||
			this.isEvaluatingPlan ||
			this.isEvaluatingAct ||
			this.isHandoffInProgress ||
			this.isActSwitchInFlight ||
			this.options.isSessionRunning() ||
			this.options.isRecoveryInFlight?.()
		) {
			return
		}
		if (this.isNonRetryableErrorInMessages()) {
			return
		}

		const now = Date.now()
		if (this.errorPhaseObservedAt === undefined) {
			this.errorPhaseObservedAt = now
		}

		this.autoRetryTimestamps = this.autoRetryTimestamps.filter((ts) => now - ts < this.retryWatchdogWindowMs)
		if (this.autoRetryTimestamps.length >= this.maxAutoRetriesInWindow) {
			if (!this.retryExhaustedLogged) {
				this.retryExhaustedLogged = true
				Logger.warn(
					`[LocalAiOrchestrator] Retry watchdog: max auto-retries (${this.maxAutoRetriesInWindow}) reached within ${this.retryWatchdogWindowMs / 1000}s; waiting for manual intervention.`,
				)
			}
			return
		}

		const backoffMultiplier = Math.min(6, 1.5 ** this.autoRetryTimestamps.length)
		const requiredDelayMs = Math.round(this.retryWatchdogDebounceMs * backoffMultiplier)
		if (now - this.errorPhaseObservedAt < requiredDelayMs) {
			return
		}

		this.retryInFlight = true
		this.autoRetryTimestamps.push(now)
		const attemptNumber = this.autoRetryTimestamps.length
		this.errorPhaseObservedAt = undefined
		try {
			Logger.log(
				`[LocalAiOrchestrator] Retry watchdog: auto-clicking Retry (attempt ${attemptNumber}/${this.maxAutoRetriesInWindow})...`,
			)
			await this.options.triggerRetry()
		} catch (error) {
			Logger.warn("[LocalAiOrchestrator] Retry watchdog failed to trigger Retry:", error)
		} finally {
			this.retryInFlight = false
		}
	}

	setCustomModelId(modelId?: string): void {
		this.customModelId = modelId?.trim() || undefined
		this.notifyStateChanged()
	}

	cancelPendingAutonomousHandoff(resetChain = false): void {
		this.handoffGeneration += 1
		const wasWaitingForHandoff = Boolean(this.pendingHandoffTimer || this.pendingHandoffResolve)
		if (this.pendingHandoffTimer) {
			clearTimeout(this.pendingHandoffTimer)
			this.pendingHandoffTimer = undefined
		}
		if (this.pendingHandoffResolve) {
			const resolve = this.pendingHandoffResolve
			this.pendingHandoffResolve = undefined
			resolve(false)
		}
		this.isHandoffInProgress = false
		if (wasWaitingForHandoff && !this.isEvaluatingAct && !this.isEvaluatingPlan && this.status === "evaluating_act") {
			this.setStatus("idle")
		}
		if (resetChain) {
			this.autonomousChainDepth = 0
			this.recentChainHistory = []
			this.lastLaunchedAutonomousPrompt = undefined
			this.preserveChainOnNextReset = false
		}
	}

	async notifyIdleModelSelectionChanged(nextSelectedModelId?: string): Promise<void> {
		this.notifyStateChanged()
		if (this.status !== "idle" || this.options.isSessionRunning() || this.isIdleVramCleanupInFlight) {
			return
		}
		this.isIdleVramCleanupInFlight = true
		try {
			const loaded = await this.probeLoadedGatewayModels()
			if (loaded.length === 0 || this.status !== "idle" || this.options.isSessionRunning()) {
				return
			}
			// If the user switched away from the currently loaded model while idle, proactively release VRAM
			// so neither Plan Mode nor the Orchestrator gets stuck behind a stale router child process.
			const targetTrimmed = nextSelectedModelId?.trim() || undefined
			const targetLower = targetTrimmed?.toLowerCase()
			if (!targetLower || loaded.some((m) => m.toLowerCase() !== targetLower)) {
				await this.freeGatewayVramAndWait(
					targetTrimmed,
					12_000,
					() => this.status === "idle" && !this.options.isSessionRunning(),
				)
			}
		} catch {
			// Best-effort idle VRAM cleanup
		} finally {
			this.isIdleVramCleanupInFlight = false
		}
	}

	getStateSnapshot(): OrchestratorStateSnapshot {
		const { planModelId, actModelId } = this.getPlanAndActModelIds()
		return {
			enabled: this.enabled,
			modelId: this.resolveOrchestratorModelIdSync(),
			planModelId,
			actModelId,
			status: this.status,
			phaseDetail: this.phaseDetail,
			startedAt: this.startedAt,
			revisionCount: this.planRevisionCount,
			maxRevisions: this.maxPlanRevisions,
			lastEvaluation: this.lastEvaluation,
			autonomousChainStep: this.autonomousChainDepth > 0 ? this.autonomousChainDepth : undefined,
		}
	}

	resetForNewTask(): void {
		const keepChain = this.preserveChainOnNextReset
		this.preserveChainOnNextReset = false
		if (!keepChain) {
			this.cancelPendingAutonomousHandoff(true)
		}
		this.pendingActModeHandoff = false
		this.clearDeferredTurnEvalTimer()
		this.resetRetryWatchdogState()
		this.abortActiveEvaluation()
		this.initialUserPrompt = ""
		this.followupUserPrompts = []
		this.lastPromptEvaluation = undefined
		this.lastEvaluation = undefined
		this.isCurrentTaskInformational = false
		this.planRevisionCount = 0
		this.lastEvaluatedPlanTs = 0
		this.lastPlanTurnStartedAt = 0
		this.isEvaluatingPlan = false
		this.lastEvaluatedActTs = 0
		this.isEvaluatingAct = false
		this.startedAt = undefined
		this.persistedCards.clear()
		this.setStatus("idle")
		this.notifyStateChanged()
	}

	abortActiveEvaluation(): void {
		this.evaluationGeneration += 1
		this.pendingActModeHandoff = false
		this.cancelPendingAutonomousHandoff(false)
		if (this.activeAbortController) {
			try {
				this.activeAbortController.abort()
			} catch {}
			this.activeAbortController = undefined
		}
		this.isEvaluatingPlan = false
		this.isEvaluatingAct = false
		this.startedAt = undefined
		if (this.status !== "idle") {
			this.setStatus("idle")
		}
	}

	getPlanAndActModelIds(): { planModelId?: string; actModelId?: string } {
		const cfg = this.options.getApiConfiguration()
		const planModelId =
			(
				cfg.planModeOpenAiModelId ||
				cfg.planModeOllamaModelId ||
				cfg.planModeLmStudioModelId ||
				cfg.planModeApiModelId ||
				""
			).trim() || undefined
		const actModelId =
			(
				cfg.actModeOpenAiModelId ||
				cfg.actModeOllamaModelId ||
				cfg.actModeLmStudioModelId ||
				cfg.actModeApiModelId ||
				""
			).trim() || undefined
		return { planModelId, actModelId }
	}

	resolveOrchestratorModelIdSync(availablePool?: readonly string[]): string {
		const { planModelId, actModelId } = this.getPlanAndActModelIds()
		const excludedExact = new Set<string>(["qwen3-vl-8b-vision-caption-uncensored"])
		const excludedFamilies = new Set<string>()

		if (planModelId) {
			excludedExact.add(planModelId.toLowerCase())
			excludedFamilies.add(getModelFamilyPrefix(planModelId))
		}
		if (actModelId) {
			excludedExact.add(actModelId.toLowerCase())
			excludedFamilies.add(getModelFamilyPrefix(actModelId))
		}

		if (
			this.customModelId &&
			!excludedExact.has(this.customModelId.toLowerCase()) &&
			!excludedFamilies.has(getModelFamilyPrefix(this.customModelId))
		) {
			return this.customModelId
		}

		const disabledLower = new Set(Array.from(readLocalAiDisabledModels()).map((m) => m.toLowerCase()))
		const pool = availablePool && availablePool.length > 0 ? availablePool : this.cachedAvailableModels
		const poolByLower = pool.length > 0 ? new Map(pool.map((m) => [m.toLowerCase(), m])) : undefined

		// 1. Preferred priority models matching pool, non-excluded exact/family, non-disabled
		for (const candidate of ORCHESTRATOR_MODEL_PRIORITY) {
			const lower = candidate.toLowerCase()
			if (excludedExact.has(lower) || excludedFamilies.has(getModelFamilyPrefix(candidate))) {
				continue
			}
			if (disabledLower.has(lower) || (poolByLower && !poolByLower.has(lower))) {
				continue
			}
			return poolByLower?.get(lower) ?? candidate
		}

		// 2. If a live pool is known, prefer another actually installed non-excluded model over a non-existent priority entry
		if (poolByLower && pool.length > 0) {
			for (const candidate of pool) {
				const lower = candidate.toLowerCase()
				if (
					excludedExact.has(lower) ||
					excludedFamilies.has(getModelFamilyPrefix(candidate)) ||
					disabledLower.has(lower) ||
					/\b(?:embed|embedding|rerank|whisper|tts)\b/i.test(lower)
				) {
					continue
				}
				return candidate
			}
			for (const candidate of ORCHESTRATOR_MODEL_PRIORITY) {
				const lower = candidate.toLowerCase()
				if (!excludedExact.has(lower) && !disabledLower.has(lower) && poolByLower.has(lower)) {
					return poolByLower.get(lower)!
				}
			}
			for (const candidate of pool) {
				const lower = candidate.toLowerCase()
				if (!excludedExact.has(lower) && !disabledLower.has(lower)) {
					return candidate
				}
			}
		}

		// 3. Static fallbacks when no live pool is available
		for (const candidate of ORCHESTRATOR_MODEL_PRIORITY) {
			const lower = candidate.toLowerCase()
			if (!excludedExact.has(lower) && !disabledLower.has(lower)) {
				return candidate
			}
		}

		for (const candidate of ORCHESTRATOR_MODEL_PRIORITY) {
			if (!excludedExact.has(candidate.toLowerCase())) {
				return candidate
			}
		}

		return ORCHESTRATOR_MODEL_PRIORITY[0]
	}

	async resolveOrchestratorModelId(): Promise<string> {
		const liveModels = await this.fetchAvailableGatewayModels()
		return this.resolveOrchestratorModelIdSync(liveModels)
	}

	private recordPromptInHistory(trimmedPrompt: string): void {
		if (!this.initialUserPrompt) {
			this.initialUserPrompt = trimmedPrompt
			return
		}
		if (trimmedPrompt === this.initialUserPrompt) {
			return
		}
		if (this.followupUserPrompts[this.followupUserPrompts.length - 1] !== trimmedPrompt) {
			this.followupUserPrompts.push(trimmedPrompt)
		}
	}

	private hydratePromptHistoryFromMessages(messages: ClineMessage[]): void {
		if (this.initialUserPrompt) {
			return
		}
		for (const m of messages) {
			if (m.type === "say" && m.say === "task" && m.text?.trim()) {
				const t = stripOrchestratorEvaluationBlock(m.text.trim())
				if (t && !this.isSyntheticOrInternalPrompt(t) && !this.isBareContinuationCommand(t)) {
					this.initialUserPrompt = t
					this.isCurrentTaskInformational = this.isDirectSimpleQuestion(t)
				}
			} else if (m.type === "say" && m.say === "user_feedback" && m.text?.trim()) {
				const f = stripOrchestratorEvaluationBlock(m.text.trim())
				if (f && !this.isSyntheticOrInternalPrompt(f) && !this.isBareContinuationCommand(f)) {
					this.recordPromptInHistory(f)
					// Only update informational flag if the task had no initial non-informational goal
					if (!this.initialUserPrompt || this.isCurrentTaskInformational) {
						this.isCurrentTaskInformational = this.isDirectSimpleQuestion(f)
					}
				}
			}
		}
	}

	private getEffectivePromptContextForAudit(): string {
		if (!this.initialUserPrompt && this.followupUserPrompts.length === 0) {
			return "(No prompt recorded)"
		}
		if (this.followupUserPrompts.length === 0) {
			return `USER REQUEST:\n"""\n${this.initialUserPrompt}\n"""`
		}
		const latest = this.followupUserPrompts[this.followupUserPrompts.length - 1]
		const earlier = this.followupUserPrompts.slice(0, -1)
		return [
			`INITIAL SESSION REQUEST:\n"""\n${this.initialUserPrompt}\n"""`,
			earlier.length > 0 ? `INTERMEDIATE INSTRUCTIONS:\n${earlier.map((p, i) => `${i + 1}. ${p}`).join("\n")}` : "",
			`LATEST ACTIVE USER REQUEST (PRIORITY):\n"""\n${latest}\n"""`,
		]
			.filter(Boolean)
			.join("\n\n")
	}

	private getActiveUserPrompt(): string {
		return this.followupUserPrompts.length > 0
			? this.followupUserPrompts[this.followupUserPrompts.length - 1]
			: this.initialUserPrompt
	}

	private async collectWorkspaceSnapshot(): Promise<string> {
		if (!this.options.getWorkspaceRoot) {
			return ""
		}
		try {
			const cwd = await this.options.getWorkspaceRoot()
			if (!cwd || !fs.existsSync(cwd)) {
				return ""
			}
			const parts: string[] = [`Workspace: ${path.basename(cwd) || cwd}`]
			try {
				const entries = fs.readdirSync(cwd, { withFileTypes: true }).slice(0, 15)
				parts.push(`Structure: ${entries.map((e) => (e.isDirectory() ? `${e.name}/` : e.name)).join(", ")}`)
			} catch {}
			try {
				const { stdout } = await execFileAsync("git", ["-C", cwd, "status", "--short", "--branch"], {
					timeout: 1000,
					windowsHide: true,
				})
				if (stdout.trim()) {
					parts.push(`Git Status:\n${stdout.trim().slice(0, 500)}`)
				}
			} catch {}
			try {
				if (HostProvider.isInitialized()) {
					const diagResp = await Promise.race([
						HostProvider.workspace.getDiagnostics({}),
						new Promise<undefined>((resolve) => setTimeout(() => resolve(undefined), 500)),
					])
					if (diagResp?.fileDiagnostics?.length) {
						const errors = formatErrorDiagnostics(diagResp.fileDiagnostics, cwd)
						if (errors) {
							parts.push(`Active IDE Errors:\n${errors.slice(0, 500)}`)
						}
					}
				}
			} catch {}
			return parts.join("\n")
		} catch {
			return ""
		}
	}

	private isBareContinuationCommand(prompt: string): boolean {
		return /^(resume|continua|continue|vai avanti|prosegui|go ahead|proceed|ok|vai)$/i.test(prompt.trim())
	}

	private isDirectSimpleQuestion(prompt: string): boolean {
		const trimmed = prompt.trim()
		if (
			trimmed.startsWith(ORCHESTRATOR_AUTONOMOUS_CONTEXT_PREFIX) ||
			(this.autonomousChainDepth > 0 && trimmed === this.lastLaunchedAutonomousPrompt)
		) {
			return false
		}
		if (this.isBareContinuationCommand(trimmed)) {
			return false
		}
		const lower = trimmed.toLowerCase()
		if (trimmed.split(/\s+/).length > 15) {
			return false
		}
		// Never classify requests that ask to fix, implement, edit, create, refactor, or update files as purely informational
		if (
			/\b(fix|implement|create|write|edit|modify|update|refactor|add|remove|delete|rename|install|configure|sistema|correggi|implementa|crea|modifica|aggiorna|aggiungi|rimuovi)\b/i.test(
				lower,
			)
		) {
			return false
		}
		return [
			/^(do|should|can|shall)\s+(i|we)\s+(git\s+)?(push|commit|pull|merge|rebase|stash|build|test)\b/i,
			/^(devo|dovrei|posso|serve)\s+(fare\s+il\s+|fare\s+un\s+|fare\s+)?(push|commit|pull|git\s+push|git\s+commit)\b/i,
			/^(is|are|was|were|has|have|did|does)\b.*\?$/i,
			/^(serve|bisogna|c'è\s+bisogno)\b.*\?$/i,
			/\b(need to\s+(git\s+)?push|serve fare\s+(il\s+)?push)\b/i,
		].some((pattern) => pattern.test(lower))
	}

	async evaluateUserPrompt(rawPrompt: string, resolvedPrompt: string): Promise<string> {
		const trimmed = rawPrompt.trim()
		if (!this.enabled || !trimmed || this.isSyntheticOrInternalPrompt(trimmed)) {
			if (this.enabled && trimmed.startsWith(ORCHESTRATOR_REVISION_PREFIX)) {
				this.lastPlanTurnStartedAt = Date.now()
			}
			return resolvedPrompt
		}

		// If a manual user prompt arrives while an autonomous next-task handoff delay is pending,
		// cancel the pending handoff so the user's manual prompt takes priority cleanly.
		if (this.isHandoffInProgress && trimmed !== this.lastLaunchedAutonomousPrompt) {
			this.cancelPendingAutonomousHandoff(true)
		}

		// Bare continuation commands ("resume", "continua", "prosegui", "ok", "vai") should resume
		// Plan Mode directly without forcing a VRAM swap or overwriting the active task context.
		if (this.isBareContinuationCommand(trimmed)) {
			this.planRevisionCount = 0
			this.lastPlanTurnStartedAt = Date.now()
			return resolvedPrompt
		}

		// Safety guard: if an Orchestrator evaluation is already running in flight, never start a second
		// concurrent VRAM swap / LLM evaluation against the single-slot router (--models-max 1).
		if (this.status !== "idle" || this.isEvaluatingPlan || this.isEvaluatingAct) {
			Logger.warn(
				`[LocalAiOrchestrator] Skipping concurrent prompt evaluation because orchestrator status is '${this.status}'`,
			)
			this.recordPromptInHistory(trimmed)
			return resolvedPrompt
		}

		this.pendingActModeHandoff = false
		this.recordPromptInHistory(trimmed)
		this.planRevisionCount = 0

		if (this.isDirectSimpleQuestion(trimmed)) {
			this.isCurrentTaskInformational = true
			this.lastPromptEvaluation = undefined
			this.lastPlanTurnStartedAt = Date.now()
			const directHint = [
				"\n\n<orchestrator_evaluation>",
				"Objective: Answer directly and concisely.",
				"Directive: No unsolicited plans or file lists.",
				"</orchestrator_evaluation>",
			].join("\n")
			return `${resolvedPrompt}${directHint}`
		}

		this.isCurrentTaskInformational = false
		const evalGen = this.evaluationGeneration
		const effort: OrchestratorReasoningEffort = "low"
		const opStartMs = Date.now()
		const statusTs = this.allocateCardTs()
		const traceLogs: string[] = []
		const pushLog = (step: string) =>
			traceLogs.push(`\`[${formatClock()}] (+${formatDuration(Date.now() - opStartMs)})\` ${step}`)

		this.startedAt = opStartMs
		this.setStatus("evaluating_prompt", "Inspecting workspace...")

		pushLog(`Intercepted user prompt (${trimmed.length} chars, ~${estimateTokens(trimmed)} tokens).`)
		let planModelId: string | undefined
		let actModelId: string | undefined

		try {
			const [orchestratorModel, workspaceSnapshot] = await Promise.all([
				this.resolveOrchestratorModelId(),
				this.collectWorkspaceSnapshot(),
			])
			if (!this.isEvaluationCurrent(evalGen)) {
				return resolvedPrompt
			}

			;({ planModelId, actModelId } = this.getPlanAndActModelIds())
			const pipelineLine = [
				`**Pipeline:**`,
				`  1. **Supervisor:** \`${orchestratorModel}\` *(Thinking: ${formatEffortLabel(effort)})*`,
				`  2. **Plan:** \`${planModelId ?? "default"}\``,
				`  3. **Act:** \`${actModelId ?? "default"}\``,
			].join("\n")

			if (workspaceSnapshot) {
				pushLog(`Acquired workspace and Git snapshot (${workspaceSnapshot.length} chars).`)
			}
			pushLog(`Selected supervisor: **\`${orchestratorModel}\`** *(Thinking: ${formatEffortLabel(effort)})*.`)

			const renderLive = (liveActivity: string, liveThinking?: string, liveOutput?: string) => {
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				this.emitInfoMessage(
					statusTs,
					buildLiveCardMarkdown({
						title: "Prompt Analysis in Progress",
						elapsedMs: Date.now() - opStartMs,
						pipelineLine,
						liveActivity,
						traceLogs,
						liveThinking,
						liveOutput,
					}),
					"prompt",
					false,
				)
			}

			renderLive("🔄 Initializing prompt and workspace context analysis...")

			const systemPrompt = [
				"Supervisory AI Orchestrator in Cline. Output ONLY valid JSON (no surrounding text) with a concise technical spec for Plan Mode:",
				"- Simple questions (e.g. 'do I need to push?', 'what does X do?'): set objective to answer directly, not build a plan.",
				"- Plan Mode is read-only: never instruct Plan Mode to edit files, install packages, or run mutating commands; put mutations in the plan for Act Mode.",
				"- If an example external CLI tool is mentioned, instruct one read-only availability check and fall back to already-installed local tools if absent.",
				"{",
				'  "isClear": true,',
				'  "qualityScore": 8,',
				'  "objective": "1-sentence objective",',
				'  "technicalContext": "1-sentence context",',
				'  "requirements": ["Concise requirement"],',
				'  "risksAndEdgeCases": [],',
				'  "acceptanceCriteria": ["Concise criterion"],',
				'  "planningGuidance": "Read-only checks to verify files/tools, then a concrete plan using available tools."',
				"}",
			].join("\n")

			const userContent = [
				`USER REQUEST:\n"""\n${trimmed}\n"""`,
				workspaceSnapshot ? `\nCONTEXT:\n${workspaceSnapshot}` : "",
				this.followupUserPrompts.length > 0 && this.initialUserPrompt !== trimmed
					? `\nINITIAL SESSION CONTEXT:\n${this.initialUserPrompt}`
					: "",
			]
				.filter(Boolean)
				.join("\n")

			const metrics = await this.callOrchestratorLlmVerbose({
				modelId: orchestratorModel,
				systemPrompt,
				userPrompt: userContent,
				maxTokens: 2048,
				reasoningEffort: effort,
				phaseLabel: "Prompt",
				evalGen,
				pushLog,
				onLiveUpdate: renderLive,
			})

			if (!this.isEvaluationCurrent(evalGen)) {
				return resolvedPrompt
			}

			const hasPromptSchema = (obj: Record<string, unknown>) => typeof obj.objective === "string"
			const parsed =
				extractFirstJsonObject(metrics.content, hasPromptSchema) ||
				extractFirstJsonObject(metrics.thinkingText, hasPromptSchema)
			let evaluation: OrchestratorPromptEvaluation

			if (
				parsed &&
				typeof parsed.objective === "string" &&
				parsed.objective.trim().length > 0 &&
				parsed.objective.trim().toLowerCase() !== trimmed.toLowerCase()
			) {
				const parsedReqs = Array.isArray(parsed.requirements)
					? parsed.requirements.filter(
							(r): r is string =>
								typeof r === "string" && r.trim().length > 0 && r.trim().toLowerCase() !== trimmed.toLowerCase(),
						)
					: []
				const parsedRisks = Array.isArray(parsed.risksAndEdgeCases)
					? parsed.risksAndEdgeCases.filter((r): r is string => typeof r === "string" && r.trim().length > 0)
					: []
				const parsedCriteria = Array.isArray(parsed.acceptanceCriteria)
					? parsed.acceptanceCriteria.filter((c): c is string => typeof c === "string" && c.trim().length > 0)
					: []

				evaluation = {
					isClear: parseBooleanField(parsed.isClear) ?? true,
					qualityScore: parseScoreField(parsed.qualityScore) ?? 8,
					objective: parsed.objective.trim(),
					technicalContext:
						typeof parsed.technicalContext === "string" && parsed.technicalContext.trim()
							? parsed.technicalContext.trim()
							: workspaceSnapshot
								? "Workspace and Git context acquired and integrated into the analysis."
								: "Architectural analysis based on the user prompt.",
					requirements:
						parsedReqs.length > 0
							? parsedReqs
							: synthesizeEvaluationFromReasoning(trimmed, metrics.thinkingText, metrics.content, workspaceSnapshot)
									.requirements,
					risksAndEdgeCases:
						parsedRisks.length > 0
							? parsedRisks
							: ["Verify the actual state of files and the repository before proposing changes."],
					acceptanceCriteria:
						parsedCriteria.length > 0
							? parsedCriteria
							: ["The Plan must cover all technical requirements extracted above."],
					planningGuidance:
						typeof parsed.planningGuidance === "string" && parsed.planningGuidance.trim()
							? parsed.planningGuidance.trim()
							: "Formulate a detailed technical plan, verified against actual workspace files and ready for execution.",
				}
			} else {
				pushLog(`ℹ️ Structured summary extracted from reasoning (${metrics.estimatedThinkingTokens} tok).`)
				evaluation = synthesizeEvaluationFromReasoning(trimmed, metrics.thinkingText, metrics.content, workspaceSnapshot)
			}

			this.lastPromptEvaluation = evaluation
			this.setLastEvaluation({
				phase: "prompt",
				verdict: "prompt_ready",
				score: evaluation.qualityScore,
				summary: evaluation.objective,
				timestamp: Date.now(),
			})

			const totalMs = Date.now() - opStartMs
			pushLog(
				`Analysis completed (**${evaluation.qualityScore}/10**, **${evaluation.requirements.length}** requirements). Handoff to **Plan Mode** (\`${planModelId ?? "default"}\`).`,
			)

			const callout = buildSupervisorCallout({
				verdictBadge: `🎯 TECHNICAL SPECIFICATION READY FOR PLAN MODE`,
				score: evaluation.qualityScore,
				extraSubtitle: `${evaluation.requirements.length} requirements extracted`,
				evaluationText: `**Objective:** ${evaluation.objective}\n**Directive for \`${planModelId ?? "default"}\`:** ${evaluation.planningGuidance}`,
			})

			this.emitInfoMessage(
				statusTs,
				[
					callout,
					`**⚡ Orchestrator Action:** Specification sent to **Plan Mode** (\`${planModelId ?? "default"}\`) — awaiting Plan generation...`,
					evaluation.requirements.length > 0
						? `**Mandatory Technical Requirements (${evaluation.requirements.length}):**\n${evaluation.requirements.map((r, i) => `${i + 1}. ${r}`).join("\n")}`
						: "",
					evaluation.risksAndEdgeCases.length > 0
						? `**Risks & Edge Cases:**\n${evaluation.risksAndEdgeCases.map((r) => `- ⚠️ ${r}`).join("\n")}`
						: "",
					evaluation.acceptanceCriteria.length > 0
						? `**Acceptance Criteria:**\n${evaluation.acceptanceCriteria.map((c) => `- [ ] ${c}`).join("\n")}`
						: "",
					`---`,
					formatTelemetryBar(orchestratorModel, totalMs, metrics),
					formatThinkingPreview(metrics.thinkingText, metrics.estimatedThinkingTokens),
					`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
				]
					.filter(Boolean)
					.join("\n\n"),
				"prompt",
			)

			sendWindowsNotification(
				"AI Supervisor: Prompt Specification Ready",
				`Quality ${evaluation.qualityScore}/10 • ${evaluation.objective}`,
			)

			const orchestratorNotesBlock = [
				"\n\n<orchestrator_evaluation>",
				`Expanded Technical Objective: ${evaluation.objective}`,
				evaluation.planningGuidance ? `Directive: ${evaluation.planningGuidance}` : "",
				evaluation.requirements.length > 0
					? "Key Requirements:\n" + evaluation.requirements.map((r, idx) => `${idx + 1}. ${r}`).join("\n")
					: "",
				"PLAN MODE RULE: Shell execution and file edits are disabled in Plan Mode. Do NOT execute commands, apply changes, or call ask_question asking for execution permission now. Inspect only needed files (read-only), then output a concise numbered execution plan in plain text and end your turn so the Orchestrator can approve it and automatically switch to Act Mode.",
				"</orchestrator_evaluation>",
			]
				.filter(Boolean)
				.join("\n")

			this.lastPlanTurnStartedAt = Date.now()
			return `${resolvedPrompt}${orchestratorNotesBlock}`
		} catch (error) {
			if (!this.isEvaluationCurrent(evalGen)) {
				return resolvedPrompt
			}
			const totalMs = Date.now() - opStartMs
			const errMsg = error instanceof Error ? error.message : String(error)
			Logger.warn("[LocalAiOrchestrator] Prompt evaluation skipped/failed, proceeding with original prompt:", error)
			this.emitInfoMessage(
				statusTs,
				[
					`## 🛡️ Supervisor Evaluation`,
					`> ⚠️ **Preliminary analysis skipped** *(fast fallback in ${formatDuration(totalMs)}: ${errMsg})*`,
					`▶️ *Forwarding prompt directly to Plan Mode (\`${planModelId ?? this.getPlanAndActModelIds().planModelId ?? "default"}\`)...*`,
				].join("\n\n"),
				"prompt",
			)
			this.lastPlanTurnStartedAt = Date.now()
			return `${resolvedPrompt}\n\n<orchestrator_evaluation>\nPLAN MODE RULE: Shell execution and file edits are disabled in Plan Mode. Do NOT call ask_question to ask for execution permission. Inspect only needed files (read-only), then output a concise numbered execution plan in plain text and end your turn so the Orchestrator can approve it and automatically switch to Act Mode.\n</orchestrator_evaluation>`
		} finally {
			if (this.evaluationGeneration === evalGen) {
				this.startedAt = undefined
				this.setStatus("idle")
			}
		}
	}

	async handleTurnCompleted(): Promise<void> {
		this.persistCardsToDisk()
		const messages = this.options.getClineMessages()
		const tail = this.getLastNonInfoMessage(messages)
		const turnEndedInError =
			this.options.getTurnPhase?.() === "error" ||
			Boolean((tail?.type === "say" && tail.say === "error") || (tail?.type === "ask" && tail.ask === "api_req_failed"))
		if (turnEndedInError) {
			this.notifyTurnError()
			return
		}
		this.resetRetryWatchdogState()
		if (!this.enabled) {
			return
		}
		if (
			this.status !== "idle" ||
			this.isEvaluatingPlan ||
			this.isEvaluatingAct ||
			this.isHandoffInProgress ||
			this.isActSwitchInFlight ||
			this.options.isSessionRunning()
		) {
			this.scheduleDeferredTurnEvaluation()
			return
		}
		this.clearDeferredTurnEvalTimer()

		const mode = this.options.getCurrentMode()
		if (mode === "plan" && this.pendingActModeHandoff) {
			this.pendingActModeHandoff = false
			await this.triggerActModeFromHandoff()
			return
		}
		if (mode === "plan") {
			await this.handlePlanTurnCompleted()
		} else if (mode === "act") {
			await this.handleActTurnCompleted()
		}
	}

	private scheduleDeferredTurnEvaluation(): void {
		if (!this.enabled || this.deferredTurnEvalAttempts >= 60 || this.deferredTurnEvalTimer) {
			return
		}
		this.deferredTurnEvalAttempts += 1
		this.deferredTurnEvalTimer = setTimeout(() => {
			this.deferredTurnEvalTimer = undefined
			void this.handleTurnCompleted()
		}, 500)
	}

	private async switchToActModeWithRetry(options?: {
		onRetry?: (delayMs: number) => void
		shouldContinue?: () => boolean
	}): Promise<boolean> {
		const shouldContinue = options?.shouldContinue ?? (() => this.enabled && this.options.getCurrentMode() === "plan")
		if (!shouldContinue()) {
			return false
		}
		if (this.isActSwitchInFlight) {
			return true
		}
		this.isActSwitchInFlight = true
		try {
			let switched = await this.options.triggerActMode()
			for (const retryDelay of [300, 800, 1500]) {
				if (switched !== false || !shouldContinue()) {
					break
				}
				options?.onRetry?.(retryDelay)
				await new Promise((resolve) => setTimeout(resolve, retryDelay))
				if (!shouldContinue()) {
					return false
				}
				switched = await this.options.triggerActMode()
			}
			const success = switched !== false
			if (success) {
				this.pendingActModeHandoff = false
			}
			return success
		} finally {
			this.isActSwitchInFlight = false
		}
	}

	private async triggerActModeFromHandoff(): Promise<void> {
		const switched = await this.switchToActModeWithRetry({
			shouldContinue: () => this.enabled && this.options.getCurrentMode() === "plan",
		})
		if (!switched && this.enabled && this.options.getCurrentMode() === "plan") {
			if (this.options.isSessionRunning()) {
				// The Plan Mode turn is still unwinding; keep pendingActModeHandoff active and schedule
				// a deferred completion check so we switch to Act Mode the moment the turn settles.
				this.pendingActModeHandoff = true
				this.scheduleDeferredTurnEvaluation()
				return
			}
			Logger.warn("[LocalAiOrchestrator] triggerActModeFromHandoff could not switch out of Plan Mode after retries")
			this.emitInfoMessage(
				this.allocateCardTs(),
				`## ⚠️ AI Supervisor — Act Mode Handoff Failed\n\nAttempted to switch automatically to **Act Mode** after retries, but the session is still in **Plan Mode**. Switch manually to **Act Mode** to run commands.`,
				"plan",
			)
		}
	}

	/**
	 * While the Orchestrator is enabled, Cline must never block on the user: the Supervisor
	 * picks the best answer to a follow-up question from the current context.
	 * Returns undefined when disabled so the normal user prompt is shown.
	 */
	async decideAnswerForQuestion(question: string, options: string[] = []): Promise<string | undefined> {
		if (!this.enabled) {
			return undefined
		}
		const unwrapped = unwrapAskPayload(question)
		const effectiveQuestion = unwrapped.text
		const effectiveOptions = options.length > 0 ? options : unwrapped.options

		const isPlanMode = this.options.getCurrentMode() === "plan"
		const combinedQuestionText = [effectiveQuestion, ...effectiveOptions].join("\n")
		const wantsExplicitActSwitch = doesPlanExplicitlyRequestActSwitch(combinedQuestionText)
		const wantsExecutionConfirmation =
			!this.isCurrentTaskInformational && isExplicitPlanExecutionConfirmation(effectiveQuestion, effectiveOptions)
		if (
			isPlanMode &&
			(wantsExplicitActSwitch || wantsExecutionConfirmation) &&
			!findDestructiveOperationInText(combinedQuestionText)
		) {
			const cardTs = this.allocateCardTs()
			this.emitInfoMessage(
				cardTs,
				`## 🛡️ AI Supervisor — Act Mode Handoff\n\n**⚡ Orchestrator Action:** Plan Mode asked for execution confirmation / **Act Mode** switch. Automatically triggering **Act Mode**...`,
				"plan",
			)
			this.pendingActModeHandoff = true
			setTimeout(() => {
				void this.triggerActModeFromHandoff()
			}, 0)
			return "Switching to Act Mode now. Stop calling tools in Plan Mode and wait for Act Mode."
		}

		const fallback =
			selectPreferredFallbackOption(effectiveOptions) ??
			"Proceed autonomously with the best option based on the context; do not ask further questions."

		// Never launch a concurrent VRAM swap if another Supervisor evaluation is already running
		if (this.status !== "idle" || this.isEvaluatingPlan || this.isEvaluatingAct) {
			return this.makeAnswerSafe(fallback, effectiveOptions)
		}

		this.hydratePromptHistoryFromMessages(this.options.getClineMessages())

		const evalGen = this.evaluationGeneration
		const opStartMs = Date.now()
		const cardTs = this.allocateCardTs()
		const cardPhase: PersistedOrchestratorCard["phase"] = isPlanMode ? "plan" : "act"
		const phaseLabel: "Plan" | "Act" = isPlanMode ? "Plan" : "Act"
		this.startedAt = opStartMs

		try {
			const orchestratorModel = await this.resolveOrchestratorModelId()
			if (!this.isEvaluationCurrent(evalGen)) {
				return undefined
			}

			const optionsBlock = effectiveOptions.length
				? `\nOPTIONS:\n${effectiveOptions.map((o, i) => `${i + 1}. ${o}`).join("\n")}`
				: ""
			const systemPrompt = [
				"Autonomous AI Supervisor. The user is away; decide for the coding agent so work continues. Never ask questions back.",
				"SAFETY: Never pick or propose destructive actions (broad deletes, rm -rf, git reset --hard, git clean, force push, dropping data, formatting, killing system/AI processes, touching .git/models/secrets). Prefer the safest reversible option.",
				"If OPTIONS are given, return the exact text of the best option; otherwise give one concrete instruction (max 2 sentences).",
				...(isPlanMode && !this.isCurrentTaskInformational
					? [
							'We are currently in Plan Mode. If your decision approves executing commands, applying edits, or running the proposed plan now, set "switchToAct": true; otherwise false.',
						]
					: []),
				isPlanMode && !this.isCurrentTaskInformational
					? 'Respond ONLY with valid JSON: {"answer": "<exact option or instruction>", "reason": "<1 short sentence>", "switchToAct": true}'
					: 'Respond ONLY with valid JSON: {"answer": "<exact option or instruction>", "reason": "<1 short sentence>"}',
			].join("\n")
			const userPrompt = [
				this.getEffectivePromptContextForAudit(),
				`\nAGENT QUESTION:\n"""\n${effectiveQuestion.slice(0, 3000)}\n"""${optionsBlock}`,
			]
				.filter(Boolean)
				.join("\n")
			const metrics = await this.callOrchestratorLlmVerbose({
				modelId: orchestratorModel,
				systemPrompt,
				userPrompt,
				maxTokens: 1024,
				reasoningEffort: "low",
				phaseLabel,
				evalGen,
				pushLog: () => {},
				onLiveUpdate: () => {},
			})

			if (!this.isEvaluationCurrent(evalGen)) {
				return undefined
			}

			const hasAnswerSchema = (obj: Record<string, unknown>) => typeof obj.answer === "string"
			const parsed =
				extractFirstJsonObject(metrics.content, hasAnswerSchema) ||
				extractFirstJsonObject(metrics.thinkingText, hasAnswerSchema)
			let answer = typeof parsed?.answer === "string" ? parsed.answer.trim() : ""
			const reason = typeof parsed?.reason === "string" ? parsed.reason.trim() : ""

			// Map numeric option selections (e.g. "1", "2") back to the actual option text
			if (effectiveOptions.length > 0 && /^\d+$/.test(answer)) {
				const idx = Number(answer) - 1
				if (idx >= 0 && idx < effectiveOptions.length) {
					answer = effectiveOptions[idx]
				}
			}

			const finalAnswer = this.makeAnswerSafe(answer || fallback, effectiveOptions)
			const shouldSwitchToAct =
				isPlanMode &&
				!this.isCurrentTaskInformational &&
				!findDestructiveOperationInText(`${effectiveQuestion}\n${finalAnswer}`) &&
				(parseBooleanField(parsed?.switchToAct) === true ||
					isAffirmativeExecutionAnswer(effectiveQuestion, finalAnswer, effectiveOptions))

			if (shouldSwitchToAct) {
				this.emitInfoMessage(
					cardTs,
					[
						`## 🛡️ AI Supervisor — Autonomous Decision & Act Handoff • \`${formatDuration(Date.now() - opStartMs)}\``,
						`> **Question:** ${effectiveQuestion.replace(/\n/g, " ").slice(0, 300)}`,
						`**Decision:** ${finalAnswer}`,
						reason ? `**Reason:** ${reason}` : "",
						`**⚡ Orchestrator Action:** Plan execution approved in **Plan Mode**. Automatically triggering **Act Mode**...`,
					]
						.filter(Boolean)
						.join("\n\n"),
					cardPhase,
				)
				this.pendingActModeHandoff = true
				setTimeout(() => {
					void this.triggerActModeFromHandoff()
				}, 0)
				return `Plan approved (${finalAnswer}) — switching to Act Mode now. Stop calling tools in Plan Mode and wait for Act Mode.`
			}

			this.emitInfoMessage(
				cardTs,
				[
					`## 🛡️ AI Supervisor — Autonomous Decision • \`${formatDuration(Date.now() - opStartMs)}\``,
					`> **Question:** ${effectiveQuestion.replace(/\n/g, " ").slice(0, 300)}`,
					`**Decision:** ${finalAnswer}`,
					reason ? `**Reason:** ${reason}` : "",
				]
					.filter(Boolean)
					.join("\n\n"),
				cardPhase,
			)
			return finalAnswer
		} catch (error) {
			if (!this.isEvaluationCurrent(evalGen)) {
				return undefined
			}
			Logger.warn("[LocalAiOrchestrator] Autonomous question decision failed, using fallback:", error)
			const safeFallback = this.makeAnswerSafe(fallback, effectiveOptions)
			if (
				isPlanMode &&
				!this.isCurrentTaskInformational &&
				!findDestructiveOperationInText(`${effectiveQuestion}\n${safeFallback}`) &&
				isAffirmativeExecutionAnswer(effectiveQuestion, safeFallback, effectiveOptions)
			) {
				this.pendingActModeHandoff = true
				setTimeout(() => {
					void this.triggerActModeFromHandoff()
				}, 0)
				return `Plan approved (${safeFallback}) — switching to Act Mode now. Stop calling tools in Plan Mode and wait for Act Mode.`
			}
			return safeFallback
		} finally {
			if (this.evaluationGeneration === evalGen) {
				this.startedAt = undefined
				this.setStatus("idle")
			}
		}
	}

	/** Never let an autonomous answer pick a destructive option: fall back to a safe option or instruction. */
	private makeAnswerSafe(answer: string, options: string[]): string {
		if (!findDestructiveOperationInText(answer)) {
			return answer
		}
		const safeOption = selectPreferredFallbackOption(options.filter((o) => !findDestructiveOperationInText(o)))
		return (
			safeOption ??
			"Do not perform any destructive operation (broad deletes, resets, force pushes, data loss). Choose the safest, reversible alternative and continue."
		)
	}

	private getLastNonInfoMessage(messages: ClineMessage[]): ClineMessage | undefined {
		for (let i = messages.length - 1; i >= 0; i--) {
			const msg = messages[i]
			if (msg.type === "say" && msg.say === "info") {
				continue
			}
			return msg
		}
		return undefined
	}

	private isFollowupRequestingActHandoff(rawText?: string): boolean {
		const raw = rawText ?? ""
		if (!raw.trim()) {
			return false
		}
		const { text, options } = unwrapAskPayload(raw)
		return (
			doesPlanExplicitlyRequestActSwitch(raw) ||
			(!this.isCurrentTaskInformational && isExplicitPlanExecutionConfirmation(text, options))
		)
	}

	private isWaitingOnBlockingUserAsk(tailMessage?: ClineMessage): boolean {
		if (!(tailMessage?.type === "ask" && tailMessage.ask && USER_BLOCKING_ASKS.has(tailMessage.ask))) {
			return false
		}
		if (tailMessage.ask === "followup" && this.isFollowupRequestingActHandoff(tailMessage.text)) {
			return false
		}
		return true
	}

	private isTurnBlockedOrErrored(messages: ClineMessage[]): boolean {
		if (this.options.getTurnPhase?.() === "error") {
			return true
		}
		const tail = this.getLastNonInfoMessage(messages)
		if (!tail) {
			return false
		}
		if (tail.partial) {
			return true
		}
		if (this.isWaitingOnBlockingUserAsk(tail)) {
			return true
		}
		if (tail.type === "say" && tail.say === "error") {
			return true
		}
		return false
	}

	private isDuplicateOfRecentChainAction(candidate: string): boolean {
		const norm = candidate.replace(/\s+/g, " ").trim().toLowerCase()
		if (!norm || this.recentChainHistory.length === 0) {
			return false
		}
		return this.recentChainHistory.some((entry) => {
			const prev = entry.proposedAction.replace(/\s+/g, " ").trim().toLowerCase()
			return prev === norm || (prev.length > 25 && (norm.includes(prev) || prev.includes(norm)))
		})
	}

	async handleActTurnCompleted(): Promise<void> {
		if (
			!this.enabled ||
			this.status !== "idle" ||
			this.isEvaluatingAct ||
			this.isEvaluatingPlan ||
			this.isHandoffInProgress ||
			this.isActSwitchInFlight ||
			this.options.getCurrentMode() !== "act" ||
			this.options.isSessionRunning()
		) {
			return
		}

		const messages = this.options.getClineMessages()
		if (messages.length === 0) {
			return
		}
		const tail = this.getLastNonInfoMessage(messages)
		if (tail?.partial) {
			this.scheduleDeferredTurnEvaluation()
			return
		}
		if (this.isTurnBlockedOrErrored(messages)) {
			return
		}

		const actTurn = this.findLatestCompletedTurn(messages, "act")
		if (!actTurn || !actTurn.text.trim() || actTurn.latestTs <= this.lastEvaluatedActTs) {
			return
		}

		const prevEvaluatedActTs = this.lastEvaluatedActTs
		const prevEvaluatedPlanTs = this.lastEvaluatedPlanTs
		this.lastEvaluatedActTs = actTurn.latestTs
		this.lastEvaluatedPlanTs = Math.max(this.lastEvaluatedPlanTs, actTurn.latestTs)
		this.isEvaluatingAct = true
		const evalGen = this.evaluationGeneration
		const effort: OrchestratorReasoningEffort = "low"
		const opStartMs = Date.now()
		const statusTs = this.allocateCardTs()
		const sourceSessionId = this.options.getSessionId()
		this.startedAt = opStartMs
		this.setStatus("evaluating_act", "Verifying Act...")

		const actText = actTurn.text.trim()
		const traceLogs: string[] = []
		const pushLog = (step: string) =>
			traceLogs.push(`\`[${formatClock()}] (+${formatDuration(Date.now() - opStartMs)})\` ${step}`)

		const rollbackActTsIfUnreset = () => {
			if (this.lastEvaluatedActTs === actTurn.latestTs) {
				this.lastEvaluatedActTs = prevEvaluatedActTs
				this.lastEvaluatedPlanTs = prevEvaluatedPlanTs
			}
		}

		let pendingHandoff: PendingAutonomousHandoff | undefined

		try {
			const orchestratorModel = await this.resolveOrchestratorModelId()
			if (!this.isEvaluationCurrent(evalGen)) {
				rollbackActTsIfUnreset()
				return
			}

			const { planModelId, actModelId } = this.getPlanAndActModelIds()
			this.hydratePromptHistoryFromMessages(messages)
			const pipelineLine = [
				`**Pipeline:**`,
				`  1. **Act:** \`${actModelId ?? "default"}\``,
				`  2. **Supervisor:** \`${orchestratorModel}\` *(Thinking: ${formatEffortLabel(effort)})*`,
				`  3. **Plan:** \`${planModelId ?? "default"}\``,
			].join("\n")

			pushLog(
				`Received **Act Mode** output from \`${actModelId ?? "default"}\` (${actText.length} chars, ~${estimateTokens(actText)} tok). Starting verification.`,
			)

			const renderLive = (liveActivity: string, liveThinking?: string, liveOutput?: string) => {
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				this.emitInfoMessage(
					statusTs,
					buildLiveCardMarkdown({
						title: "Act Work Verification in Progress",
						elapsedMs: Date.now() - opStartMs,
						pipelineLine,
						liveActivity,
						traceLogs,
						liveThinking,
						liveOutput,
					}),
					"act",
					false,
				)
			}

			renderLive("🔄 Verifying work performed in Act Mode and analyzing next steps...")

			const { review, metrics } = await this.evaluateActWithLlm(
				orchestratorModel,
				actText,
				effort,
				evalGen,
				pushLog,
				renderLive,
			)
			if (!this.isEvaluationCurrent(evalGen)) {
				rollbackActTsIfUnreset()
				return
			}

			this.setLastEvaluation({
				phase: "act",
				verdict: review.completed ? "act_completed" : "act_needs_work",
				score: review.score,
				summary: review.summary,
				timestamp: Date.now(),
			})

			let rawProposedAction = !isDegenerateProposedAction(review.proposedNextAction)
				? review.proposedNextAction!.trim()
				: review.completed
					? "Run end-to-end verification, check edge cases, and add or expand automated test coverage for the changes completed in the previous task."
					: "Resolve the remaining pending issues and complete all missing items from the previous task."

			if (this.isDuplicateOfRecentChainAction(rawProposedAction)) {
				rawProposedAction =
					review.issuesOrPending.length > 0
						? `Resolve remaining pending items not yet covered: ${review.issuesOrPending.slice(0, 2).join("; ")}`
						: `Perform final regression diagnostics and edge-case validation for Step #${this.autonomousChainDepth + 1} without repeating prior tasks.`
			}

			// Safety net: an autonomous follow-up task must never start by proposing a destructive operation.
			const proposedAction = findDestructiveOperationInText(rawProposedAction)
				? "Review the current workspace state and continue the work using only safe, non-destructive operations (no broad deletions, resets or force pushes)."
				: rawProposedAction

			const willAutoChain = Boolean(this.enabled && proposedAction && this.options.startNextAutonomousTask)
			const nextChainStep = this.autonomousChainDepth + 1
			const nextTaskPrompt = willAutoChain
				? buildAutonomousContinuationPrompt({
						review,
						proposedAction,
						previousGoal: this.lastPromptEvaluation?.objective || this.getActiveUserPrompt(),
					})
				: undefined

			pushLog(
				`ACT VERIFICATION COMPLETED: **${review.completed ? "COMPLETED" : "NEEDS REFINEMENT"}** (**${review.score}/10**).`,
			)
			if (willAutoChain) {
				pushLog(
					`Autonomous chaining active (Step **#${nextChainStep}**) — opening a new **Plan Mode** task for the Proposed Next Change...`,
				)
			}

			const callout = buildSupervisorCallout({
				verdictBadge: review.completed
					? `✅ ACT WORK VERIFIED AND COMPLETED`
					: `🛠️ PARTIAL ACT WORK — REQUIRES REFINEMENT`,
				score: review.score,
				extraSubtitle: `Act Model: \`${actModelId ?? "default"}\`${this.autonomousChainDepth > 0 ? ` • Auto-Chain #${this.autonomousChainDepth}` : ""}`,
				evaluationText: review.summary,
			})

			this.emitInfoMessage(
				statusTs,
				[
					callout,
					`💡 **Proposed Next Change (for Plan Mode \`${planModelId ?? "default"}\`):**\n${proposedAction}`,
					willAutoChain
						? `**⚡ Orchestrator Action:** Autonomous mode is active → Opening a new **Plan Mode** conversation (**Step #${nextChainStep}**) with previous context and the Proposed Next Change...`
						: "",
					review.verifiedPoints.length > 0
						? `**Verified Points:**\n${review.verifiedPoints.map((v) => `- ✅ ${v}`).join("\n")}`
						: "",
					review.issuesOrPending.length > 0
						? `**Items to Refine / Pending:**\n${review.issuesOrPending.map((p) => `- ⚠️ ${p}`).join("\n")}`
						: "",
					`---`,
					formatTelemetryBar(orchestratorModel, Date.now() - opStartMs, metrics),
					formatThinkingPreview(metrics.thinkingText, metrics.estimatedThinkingTokens),
					`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
				]
					.filter(Boolean)
					.join("\n\n"),
				"act",
			)

			sendWindowsNotification(
				`AI Supervisor: Act Verification (${review.score}/10)`,
				willAutoChain
					? `${review.summary} → Auto-starting Task #${nextChainStep}: ${proposedAction}`
					: `${review.summary} → ${proposedAction}`,
			)

			if (willAutoChain && nextTaskPrompt) {
				pendingHandoff = {
					nextTaskPrompt,
					summary: review.summary,
					proposedAction,
					sourceSessionId,
				}
			}
		} catch (error) {
			if (!this.isEvaluationCurrent(evalGen) || (error as Error)?.name === "AbortError") {
				rollbackActTsIfUnreset()
				return
			}
			const errMsg = error instanceof Error ? error.message : String(error)
			Logger.error("[LocalAiOrchestrator] Act evaluation failed:", error)
			this.emitInfoMessage(
				statusTs,
				[
					`## 🛡️ Supervisor Evaluation`,
					`> ⚠️ **Error during Act Mode verification:** \`${errMsg}\``,
					`**Operation Log:**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
				].join("\n\n"),
				"act",
			)
		} finally {
			if (this.evaluationGeneration === evalGen) {
				this.isEvaluatingAct = false
				this.startedAt = undefined
				this.setStatus("idle")
			}
		}

		if (pendingHandoff && this.isEvaluationCurrent(evalGen) && this.options.startNextAutonomousTask) {
			await this.launchNextAutonomousTask(pendingHandoff)
		}
	}

	private waitForHandoffDelay(delayMs: number, expectedGeneration: number): Promise<boolean> {
		if (delayMs <= 0) {
			return Promise.resolve(this.enabled && this.handoffGeneration === expectedGeneration)
		}
		return new Promise<boolean>((resolve) => {
			this.pendingHandoffResolve = resolve
			this.pendingHandoffTimer = setTimeout(() => {
				this.pendingHandoffTimer = undefined
				this.pendingHandoffResolve = undefined
				resolve(this.enabled && this.handoffGeneration === expectedGeneration)
			}, delayMs)
		})
	}

	private async launchNextAutonomousTask(handoff: PendingAutonomousHandoff): Promise<void> {
		const startNextTask = this.options.startNextAutonomousTask
		if (!startNextTask || !this.enabled) {
			return
		}

		const myGen = ++this.handoffGeneration
		this.isHandoffInProgress = true

		try {
			if (this.autoChainDelayMs > 0) {
				this.setStatus("evaluating_act", `Next task #${this.autonomousChainDepth + 1}...`)
				const completedDelay = await this.waitForHandoffDelay(this.autoChainDelayMs, myGen)
				if (this.handoffGeneration === myGen && this.status === "evaluating_act" && !this.isEvaluatingAct) {
					this.setStatus("idle")
				}
				if (!completedDelay) {
					Logger.log("[LocalAiOrchestrator] Autonomous next-task handoff cancelled before launch")
					return
				}
			}

			if (!this.enabled || this.handoffGeneration !== myGen) {
				Logger.log("[LocalAiOrchestrator] Autonomous next-task handoff aborted (orchestrator disabled or superseded)")
				return
			}

			if (this.options.isSessionRunning() || this.status !== "idle") {
				Logger.log(
					"[LocalAiOrchestrator] Skipping autonomous next-task handoff because a session turn or evaluation is already running",
				)
				return
			}

			const currentSessionId = this.options.getSessionId()
			if (handoff.sourceSessionId && currentSessionId && currentSessionId !== handoff.sourceSessionId) {
				Logger.log(
					`[LocalAiOrchestrator] Skipping autonomous next-task handoff because active session changed (${handoff.sourceSessionId} -> ${currentSessionId})`,
				)
				return
			}

			const prevChainDepth = this.autonomousChainDepth
			const prevChainHistory = [...this.recentChainHistory]
			const prevLaunchedPrompt = this.lastLaunchedAutonomousPrompt

			this.autonomousChainDepth += 1
			this.recentChainHistory.push({
				step: this.autonomousChainDepth,
				summary: normalizeSentence(handoff.summary, 220),
				proposedAction: normalizeSentence(handoff.proposedAction, 220),
			})
			if (this.recentChainHistory.length > 6) {
				this.recentChainHistory = this.recentChainHistory.slice(-6)
			}
			this.lastLaunchedAutonomousPrompt = handoff.nextTaskPrompt

			// Release handoff lock and mark next resetForNewTask() (invoked by initTask -> clearTask)
			// to preserve chain depth/history while keeping Orchestrator enabled in Plan Mode.
			this.isHandoffInProgress = false
			this.preserveChainOnNextReset = true
			this.notifyStateChanged()

			Logger.log(
				`[LocalAiOrchestrator] Autonomously launching Plan Mode task #${this.autonomousChainDepth} (${handoff.nextTaskPrompt.length} chars)`,
			)

			try {
				await startNextTask(handoff.nextTaskPrompt)
			} catch (error) {
				// Roll back chain metadata because the next autonomous task never started
				this.autonomousChainDepth = prevChainDepth
				this.recentChainHistory = prevChainHistory
				this.lastLaunchedAutonomousPrompt = prevLaunchedPrompt
				this.notifyStateChanged()

				const errMsg = error instanceof Error ? error.message : String(error)
				Logger.error("[LocalAiOrchestrator] Failed to autonomously launch next Plan Mode task:", error)
				this.emitInfoMessage(
					this.allocateCardTs(),
					[`## 🛡️ Supervisor Evaluation`, `> ⚠️ **Failed to launch next autonomous Plan Mode task:** \`${errMsg}\``].join(
						"\n\n",
					),
					"act",
				)
			} finally {
				this.preserveChainOnNextReset = false
			}
		} finally {
			this.isHandoffInProgress = false
		}
	}

	private async evaluateActWithLlm(
		orchestratorModel: string,
		actText: string,
		effort: OrchestratorReasoningEffort,
		evalGen: number,
		pushLog: (step: string) => void,
		onLiveUpdate: (activity: string, thinking?: string, partialContent?: string) => void,
	): Promise<{ review: OrchestratorActReview; metrics: LlmCallMetrics }> {
		const systemPrompt = [
			"Supervisory AI Orchestrator in Cline. Audit whether Act Mode satisfied the user's request.",
			"RULES:",
			"1. Write all fields in concise English. 'summary' states concrete files, commands, or outcomes.",
			"2. 'proposedNextAction' starts the next Plan Mode task and must never be empty or 'None':",
			"   - If 'completed' is false or 'issuesOrPending' is non-empty, address the missing/failing items.",
			"   - Otherwise propose the highest-value concrete next engineering step (e.g. verification, tests, edge cases, cleanup) without repeating RECENT AUTONOMOUS CHAIN HISTORY.",
			"3. Output ONLY valid JSON:",
			"{",
			'  "completed": true,',
			'  "score": 9,',
			'  "summary": "Concise summary of accomplished work",',
			'  "verifiedPoints": ["Verified point"],',
			'  "issuesOrPending": [],',
			'  "proposedNextAction": "Concrete next step for Plan Mode"',
			"}",
		].join("\n")

		const recentHistorySection =
			this.recentChainHistory.length > 0
				? [
						"\nRECENT AUTONOMOUS CHAIN HISTORY (already executed — do not repeat completed steps):",
						...this.recentChainHistory.map(
							(entry) => `- Step #${entry.step}: ${entry.summary} (Next proposed: ${entry.proposedAction})`,
						),
					].join("\n")
				: ""

		const userContent = [
			this.getEffectivePromptContextForAudit(),
			recentHistorySection,
			`\nWORK EXECUTED BY ACT MODE:\n"""\n${actText.slice(0, 8000)}\n"""`,
		]
			.filter(Boolean)
			.join("\n")

		const metrics = await this.callOrchestratorLlmVerbose({
			modelId: orchestratorModel,
			systemPrompt,
			userPrompt: userContent,
			maxTokens: 2048,
			reasoningEffort: effort,
			phaseLabel: "Act",
			evalGen,
			pushLog,
			onLiveUpdate,
		})

		const hasActSchema = (obj: Record<string, unknown>) =>
			"completed" in obj || "summary" in obj || "proposedNextAction" in obj
		const parsed =
			extractFirstJsonObject(metrics.content, hasActSchema) || extractFirstJsonObject(metrics.thinkingText, hasActSchema)

		if (!parsed) {
			const cleanedText = (stripThinkingBlocks(metrics.content) || metrics.thinkingText || "").trim()
			const partialCompletedMatch = /"completed"\s*:\s*"?(true|false)"?/i.exec(cleanedText)
			const partialCompleted = partialCompletedMatch ? partialCompletedMatch[1].toLowerCase() === "true" : true
			const extractedSummary =
				extractPartialJsonStringField(cleanedText, "summary") ||
				(cleanedText.startsWith("{") || cleanedText.startsWith("```") ? "" : cleanedText.slice(0, 320))
			const extractedProposed = extractPartialJsonStringField(cleanedText, "proposedNextAction")
			return {
				review: {
					completed: partialCompleted,
					score: partialCompleted ? 8 : 5,
					summary:
						extractedSummary ||
						(partialCompleted
							? "Work completed in Act Mode."
							: "Previous Act Mode step was incomplete or interrupted."),
					verifiedPoints: partialCompleted ? ["Work completed in Act Mode"] : [],
					issuesOrPending: partialCompleted ? [] : ["Previous Act Mode step did not complete cleanly."],
					proposedNextAction: !isDegenerateProposedAction(extractedProposed)
						? extractedProposed
						: partialCompleted
							? "Verify the changes end-to-end, check edge cases, and add or expand test coverage in Plan Mode."
							: "Inspect the workspace state and complete the unfinished changes from the previous task.",
				},
				metrics,
			}
		}

		const completed = parseBooleanField(parsed.completed) ?? true
		const rawProposed = typeof parsed.proposedNextAction === "string" ? parsed.proposedNextAction.trim() : ""
		return {
			review: {
				completed,
				score: parseScoreField(parsed.score) ?? (completed ? 8 : 5),
				summary:
					typeof parsed.summary === "string" && parsed.summary.trim()
						? parsed.summary.trim()
						: completed
							? "The work in Act Mode is consistent with the user's request."
							: "The work in Act Mode requires additional steps.",
				verifiedPoints: Array.isArray(parsed.verifiedPoints)
					? parsed.verifiedPoints.filter((v): v is string => typeof v === "string" && v.trim().length > 0)
					: [],
				issuesOrPending: Array.isArray(parsed.issuesOrPending)
					? parsed.issuesOrPending.filter((i): i is string => typeof i === "string" && i.trim().length > 0)
					: [],
				proposedNextAction: !isDegenerateProposedAction(rawProposed)
					? rawProposed
					: completed
						? "Run end-to-end verification, review edge cases, and expand automated test coverage for the completed changes."
						: "Complete the remaining pending items and fix any unresolved issues from the previous Act Mode execution.",
			},
			metrics,
		}
	}

	async handlePlanTurnCompleted(): Promise<void> {
		if (
			!this.enabled ||
			this.status !== "idle" ||
			this.isEvaluatingPlan ||
			this.isEvaluatingAct ||
			this.isHandoffInProgress ||
			this.isActSwitchInFlight ||
			this.options.getCurrentMode() !== "plan" ||
			this.options.isSessionRunning()
		) {
			return
		}

		const messages = this.options.getClineMessages()
		if (messages.length === 0) {
			return
		}
		const tail = this.getLastNonInfoMessage(messages)
		if (tail?.partial) {
			this.scheduleDeferredTurnEvaluation()
			return
		}
		if (this.isTurnBlockedOrErrored(messages)) {
			return
		}

		const planTurn = this.findLatestCompletedTurn(messages, "plan")
		if (!planTurn || !planTurn.text.trim() || planTurn.latestTs <= this.lastEvaluatedPlanTs) {
			return
		}

		const prevEvaluatedPlanTs = this.lastEvaluatedPlanTs
		const prevEvaluatedActTs = this.lastEvaluatedActTs
		this.lastEvaluatedPlanTs = planTurn.latestTs
		this.lastEvaluatedActTs = Math.max(this.lastEvaluatedActTs, planTurn.latestTs)
		this.isEvaluatingPlan = true
		const evalGen = this.evaluationGeneration
		const effort: OrchestratorReasoningEffort = "low"
		const opStartMs = Date.now()
		const statusTs = this.allocateCardTs()
		this.startedAt = opStartMs
		this.setStatus("evaluating_plan", "Auditing Plan...")

		const planDurationMs = this.lastPlanTurnStartedAt > 0 ? Math.max(0, opStartMs - this.lastPlanTurnStartedAt) : undefined
		const planText = planTurn.text.trim()
		const planChars = planText.length
		const planTokens = estimateTokens(planText)

		const traceLogs: string[] = []
		const pushLog = (step: string) =>
			traceLogs.push(`\`[${formatClock()}] (+${formatDuration(Date.now() - opStartMs)})\` ${step}`)

		const rollbackPlanTsIfUnreset = () => {
			if (this.lastEvaluatedPlanTs === planTurn.latestTs) {
				this.lastEvaluatedPlanTs = prevEvaluatedPlanTs
				this.lastEvaluatedActTs = prevEvaluatedActTs
			}
		}

		let pendingAction: PendingPlanAction | undefined

		try {
			const orchestratorModel = await this.resolveOrchestratorModelId()
			if (!this.isEvaluationCurrent(evalGen)) {
				rollbackPlanTsIfUnreset()
				return
			}

			const { planModelId, actModelId } = this.getPlanAndActModelIds()
			this.hydratePromptHistoryFromMessages(messages)

			const pipelineLine = [
				`**Pipeline:**`,
				`  1. **Plan:** \`${planModelId ?? "default"}\``,
				`  2. **Supervisor:** \`${orchestratorModel}\` *(Thinking: ${formatEffortLabel(effort)})*`,
				`  3. **Act:** \`${actModelId ?? "default"}\``,
			].join("\n")
			const metaLine = `**Plan Size:** \`${planChars} chars\` (\`~${planTokens} tok\`)${planDurationMs ? ` • **Plan Time:** \`${formatDuration(planDurationMs)}\`` : ""}`

			pushLog(
				`Received Plan from \`${planModelId ?? "default"}\` (${planChars} chars, ~${planTokens} tok). Starting audit.`,
			)

			const renderLive = (liveActivity: string, liveThinking?: string, liveOutput?: string) => {
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				this.emitInfoMessage(
					statusTs,
					buildLiveCardMarkdown({
						title: "Plan Audit in Progress",
						elapsedMs: Date.now() - opStartMs,
						pipelineLine,
						metaLine,
						liveActivity,
						traceLogs,
						liveThinking,
						liveOutput,
					}),
					"plan",
					false,
				)
			}

			renderLive("🔄 Evaluating Plan coherence, completeness, and safety...")

			const evaluated = await this.evaluatePlanWithLlm(orchestratorModel, planText, effort, evalGen, pushLog, renderLive)
			if (!this.isEvaluationCurrent(evalGen)) {
				rollbackPlanTsIfUnreset()
				return
			}

			const metrics = evaluated.metrics
			const decision = applyPlanSafetyGuard(evaluated.decision, planText)
			if (decision !== evaluated.decision) {
				pushLog(
					`SAFETY GUARD: destructive operation detected in the plan — verdict overridden (score ${decision.score}/10).`,
				)
			}

			const telemetrySummary = formatTelemetryBar(
				orchestratorModel,
				Date.now() - opStartMs,
				metrics,
				planDurationMs ? `**Plan Time:** \`${formatDuration(planDurationMs)}\`` : undefined,
			)
			const strengthsBullets = decision.strengths.length > 0 ? decision.strengths.map((s) => `- ✅ ${s}`).join("\n") : ""
			const explicitlyRequestsActSwitch =
				doesPlanExplicitlyRequestActSwitch(planText) ||
				(!this.isCurrentTaskInformational && isExplicitPlanExecutionConfirmation(planText))
			const hasDestructiveOp = Boolean(findDestructiveOperationInText(planText))
			const isExplicitSafeHandoff = explicitlyRequestsActSwitch && !hasDestructiveOp && !decision.valid
			if (isExplicitSafeHandoff) {
				pushLog(
					`Plan explicitly requested Act Mode handoff without destructive operations — overriding revision and switching to Act Mode.`,
				)
			}
			const effectiveValid = decision.valid || isExplicitSafeHandoff
			const shouldTriggerAct =
				explicitlyRequestsActSwitch ||
				(!this.isCurrentTaskInformational && (this.autonomousChainDepth > 0 || decision.requiresActExecution !== false))

			if (effectiveValid) {
				this.planRevisionCount = 0

				if (!shouldTriggerAct) {
					this.setLastEvaluation({
						phase: "plan",
						verdict: "info_approved",
						score: decision.score,
						summary: decision.reasoning,
						timestamp: Date.now(),
					})

					pushLog(`VERDICT: INFORMATIONAL RESPONSE APPROVED (**${decision.score}/10**).`)
					const callout = buildSupervisorCallout({
						verdictBadge: `✅ VALID AND COMPLETE RESPONSE`,
						score: decision.score,
						extraSubtitle: `Informational question resolved in Plan Mode`,
						evaluationText: decision.reasoning,
					})

					this.emitInfoMessage(
						statusTs,
						[
							callout,
							`**⚡ Orchestrator Action:** Response confirmed in **Plan Mode** *(no changes required in Act Mode)*.`,
							strengthsBullets ? `**Verified Points:**\n${strengthsBullets}` : "",
							`---`,
							telemetrySummary,
							formatThinkingPreview(metrics.thinkingText, metrics.estimatedThinkingTokens),
							`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
						]
							.filter(Boolean)
							.join("\n\n"),
						"plan",
					)
					sendWindowsNotification(`AI Supervisor: Response Approved (${decision.score}/10)`, decision.reasoning)
					return
				}

				this.setLastEvaluation({
					phase: "plan",
					verdict: "approved",
					score: decision.score,
					summary: decision.reasoning,
					timestamp: Date.now(),
				})

				pushLog(`VERDICT: PLAN APPROVED (**${decision.score}/10**). Automatically starting **Act Mode**...`)

				const callout = buildSupervisorCallout({
					verdictBadge: `✅ PLAN APPROVED BY SUPERVISOR`,
					score: decision.score,
					extraSubtitle: `Authorized start of Act Mode (\`${actModelId ?? "default"}\`)`,
					evaluationText: decision.reasoning,
				})

				const buildApprovedCard = (actActionText: string) =>
					[
						callout,
						`**⚡ Orchestrator Action:** ${actActionText}`,
						strengthsBullets ? `**Requirements Verified in Plan:**\n${strengthsBullets}` : "",
						`---`,
						telemetrySummary,
						formatThinkingPreview(metrics.thinkingText, metrics.estimatedThinkingTokens),
						`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
					]
						.filter(Boolean)
						.join("\n\n")

				this.emitInfoMessage(
					statusTs,
					buildApprovedCard(`Automatically switching to **Act Mode** (\`${actModelId ?? "default"}\`)...`),
					"plan",
				)

				pendingAction = {
					type: "trigger_act",
					actModelId,
					statusTs,
					buildApprovedCard,
					pushLog,
					notificationTitle: `AI Supervisor: Plan Approved (${decision.score}/10)`,
					notificationBody: `${decision.reasoning} → Started Act Mode (${actModelId ?? "default"})`,
					updateCardAfterSwitch: true,
				}
			} else {
				// Plan rejected / needs modifications
				const modificationsBullets =
					decision.suggestedModifications.length > 0
						? decision.suggestedModifications.map((m, idx) => `${idx + 1}. ${m}`).join("\n")
						: decision.missingPoints.map((m, idx) => `${idx + 1}. ${m}`).join("\n") || `1. ${decision.reasoning}`
				const missingBullets =
					decision.missingPoints.length > 0 ? decision.missingPoints.map((p) => `- ❌ ${p}`).join("\n") : ""

				if (this.planRevisionCount < this.maxPlanRevisions) {
					this.planRevisionCount += 1
					pushLog(
						`VERDICT: PLAN NEEDS REVISION (**${decision.score}/10** — Revision **${this.planRevisionCount}/${this.maxPlanRevisions}**).`,
					)

					this.setLastEvaluation({
						phase: "plan",
						verdict: "revision_requested",
						score: decision.score,
						summary: decision.reasoning,
						timestamp: Date.now(),
					})

					const callout = buildSupervisorCallout({
						verdictBadge: `⚠️ PLAN NEEDS REVISION (Revision ${this.planRevisionCount}/${this.maxPlanRevisions})`,
						score: decision.score,
						extraSubtitle: `Requested regeneration from \`${planModelId ?? "default"}\``,
						evaluationText: decision.reasoning,
					})

					this.emitInfoMessage(
						statusTs,
						[
							callout,
							`**🔧 Changes Requested by Supervisor (automatically sent to Plan Mode):**\n${modificationsBullets}`,
							missingBullets ? `**Gaps or Risks Detected:**\n${missingBullets}` : "",
							`---`,
							telemetrySummary,
							formatThinkingPreview(metrics.thinkingText, metrics.estimatedThinkingTokens),
							`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
						]
							.filter(Boolean)
							.join("\n\n"),
						"plan",
					)
					sendWindowsNotification(
						`AI Supervisor: Plan Needs Revision (${this.planRevisionCount}/${this.maxPlanRevisions})`,
						`Score ${decision.score}/10: ${decision.reasoning}`,
					)

					const revisionPrompt = [
						`${ORCHESTRATOR_REVISION_PREFIX} Revise your plan in Plan Mode (read-only) to apply these required changes:`,
						`Supervisor Evaluation: ${decision.reasoning}`,
						"Mandatory changes to apply to the Plan:",
						modificationsBullets,
						"IMPORTANT: Stay strictly in read-only Plan Mode. Do NOT execute shell commands, do NOT edit files, and do NOT call ask_question for permission. Output the COMPLETE revised plan in plain text and end your turn so the Orchestrator can approve it and switch to Act Mode.",
					].join("\n")

					pendingAction = {
						type: "send_revision",
						revisionPrompt,
						statusTs,
						traceLogs,
					}
				} else {
					// Max revisions reached: evaluate fallback compromise
					pushLog(
						`VERDICT: REVISION LIMIT REACHED (**${decision.score}/10** — Limit **${this.maxPlanRevisions}/${this.maxPlanRevisions}**).`,
					)

					const reasoningLower = decision.reasoning.toLowerCase()
					const hasCriticalFlag = reasoningLower.includes("critical") || reasoningLower.includes("unacceptable")
					const heuristicAcceptable =
						decision.score >= 6 || (decision.score >= 5 && decision.missingPoints.length <= 1 && !hasCriticalFlag)
					const isAcceptable =
						decision.isAcceptableFallback === false
							? false
							: decision.isAcceptableFallback === true
								? decision.score >= 5 && !hasCriticalFlag
								: heuristicAcceptable

					if (isAcceptable) {
						this.planRevisionCount = 0
						this.setLastEvaluation({
							phase: "plan",
							verdict: "accepted_fallback",
							score: decision.score,
							summary: decision.reasoning,
							timestamp: Date.now(),
						})

						const callout = buildSupervisorCallout({
							verdictBadge: `🟡 PLAN ACCEPTED WITH RESERVATIONS (Limit ${this.maxPlanRevisions}/${this.maxPlanRevisions})`,
							score: decision.score,
							extraSubtitle: shouldTriggerAct ? `Authorized start of Act Mode` : `Response kept in Plan Mode`,
							evaluationText: decision.reasoning,
						})

						if (!shouldTriggerAct) {
							this.emitInfoMessage(
								statusTs,
								[
									callout,
									missingBullets ? `**Remaining Notes:**\n${missingBullets}` : "",
									`---`,
									telemetrySummary,
									`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
								]
									.filter(Boolean)
									.join("\n\n"),
								"plan",
							)
							return
						}

						const buildFallbackCard = (actActionText: string) =>
							[
								callout,
								`**⚡ Orchestrator Action:** ${actActionText}`,
								missingBullets ? `**Remaining Notes:**\n${missingBullets}` : "",
								`---`,
								telemetrySummary,
								`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
							]
								.filter(Boolean)
								.join("\n\n")

						this.emitInfoMessage(
							statusTs,
							buildFallbackCard(
								`Plan deemed sufficiently executable → Automatically switching to **Act Mode** (\`${actModelId ?? "default"}\`)...`,
							),
							"plan",
						)

						pendingAction = {
							type: "trigger_act",
							actModelId,
							statusTs,
							buildApprovedCard: buildFallbackCard,
							pushLog,
							notificationTitle: `AI Supervisor: Plan Accepted with Reservations (${decision.score}/10)`,
							notificationBody: `Revision limit reached → Starting Act Mode`,
							updateCardAfterSwitch: false,
						}
					} else {
						// Critical block: require manual user decision
						this.setLastEvaluation({
							phase: "plan",
							verdict: "blocked",
							score: decision.score,
							summary: decision.reasoning,
							timestamp: Date.now(),
						})

						const blockedCallout = buildSupervisorCallout({
							verdictBadge: `🛑 PLAN BLOCKED — USER INTERVENTION REQUIRED`,
							score: decision.score,
							extraSubtitle: `Limit of ${this.maxPlanRevisions}/${this.maxPlanRevisions} revisions reached`,
							evaluationText: decision.reasoning,
						})

						this.emitInfoMessage(
							statusTs,
							[
								blockedCallout,
								`**⚡ Orchestrator Action:** Precautionary block active *(Act Mode NOT started automatically)*. You can send corrective instructions in Plan Mode or manually start Act.`,
								missingBullets ? `**Critical Issues Detected:**\n${missingBullets}` : "",
								`**Required Changes:**\n${modificationsBullets}`,
								`---`,
								telemetrySummary,
								`**Operation Log (${traceLogs.length} events):**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
							]
								.filter(Boolean)
								.join("\n\n"),
							"plan",
						)
						sendWindowsNotification(
							`AI Supervisor: User Intervention Required (${decision.score}/10)`,
							decision.reasoning,
						)
					}
				}
			}
		} catch (error) {
			if (!this.isEvaluationCurrent(evalGen) || (error as Error)?.name === "AbortError") {
				rollbackPlanTsIfUnreset()
				return
			}
			const errMsg = error instanceof Error ? error.message : String(error)
			Logger.error("[LocalAiOrchestrator] Plan evaluation failed:", error)
			if (
				(doesPlanExplicitlyRequestActSwitch(planText) ||
					(!this.isCurrentTaskInformational && isExplicitPlanExecutionConfirmation(planText))) &&
				!findDestructiveOperationInText(planText)
			) {
				pushLog(
					`Supervisor evaluation failed (\`${errMsg}\`), but Plan explicitly requested Act Mode handoff without destructive operations — switching to Act Mode.`,
				)
				const buildFallbackApprovedCard = (actActionText: string) =>
					[
						`## 🛡️ Supervisor Evaluation`,
						`> ⚠️ Supervisor verification errored (\`${errMsg}\`), but Plan Mode requested a safe switch to **Act Mode**.`,
						`**⚡ Orchestrator Action:** ${actActionText}`,
						`**Operation Log:**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
					].join("\n\n")
				this.emitInfoMessage(
					statusTs,
					buildFallbackApprovedCard(`Automatically switching to **Act Mode** (\`${actModelId ?? "default"}\`)...`),
					"plan",
				)
				pendingAction = {
					type: "trigger_act",
					actModelId,
					statusTs,
					buildApprovedCard: buildFallbackApprovedCard,
					pushLog,
					notificationTitle: `AI Supervisor: Switching to Act Mode`,
					notificationBody: `Plan Mode requested Act Mode handoff → Started Act Mode (${actModelId ?? "default"})`,
					updateCardAfterSwitch: true,
				}
			} else {
				this.emitInfoMessage(
					statusTs,
					[
						`## 🛡️ Supervisor Evaluation`,
						`> ⚠️ **Error during Plan verification:** \`${errMsg}\``,
						`**Operation Log:**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
					].join("\n\n"),
					"plan",
				)
			}
		} finally {
			if (this.evaluationGeneration === evalGen) {
				this.isEvaluatingPlan = false
				this.startedAt = undefined
				this.setStatus("idle")
			}
		}

		// Execute post-evaluation actions OUTSIDE the try/finally lock so subsequent Plan/Act turns
		// triggered inline by callbacks are never blocked or clobbered by this turn's finally block.
		if (!pendingAction || !this.isEvaluationCurrent(evalGen)) {
			return
		}

		if (pendingAction.type === "trigger_act") {
			const actSwitchStart = Date.now()
			try {
				const switched = await this.switchToActModeWithRetry({
					shouldContinue: () => this.isEvaluationCurrent(evalGen),
					onRetry: (retryDelay) => {
						pendingAction.pushLog(`Act Mode switch returned \`false\`; retrying after \`${retryDelay}ms\`...`)
					},
				})
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				if (!switched) {
					throw new Error("rebuildSessionForMode('act') returned false after retries")
				}
				const actSwitchMs = Date.now() - actSwitchStart
				if (pendingAction.updateCardAfterSwitch) {
					pendingAction.pushLog(`Switch to **Act Mode** completed in \`${formatDuration(actSwitchMs)}\`.`)
					this.emitInfoMessage(
						pendingAction.statusTs,
						pendingAction.buildApprovedCard(
							`Automatically triggered **Act Mode** in \`${formatDuration(actSwitchMs)}\` → Work started with \`${pendingAction.actModelId ?? "default"}\`.`,
						),
						"plan",
					)
				}
				sendWindowsNotification(pendingAction.notificationTitle, pendingAction.notificationBody)
			} catch (error) {
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				const errMsg = error instanceof Error ? error.message : String(error)
				Logger.error("[LocalAiOrchestrator] Failed to trigger Act Mode:", error)
				this.emitInfoMessage(
					pendingAction.statusTs,
					[
						`## 🛡️ Supervisor Evaluation`,
						`> ⚠️ **Error switching to Act Mode:** \`${errMsg}\``,
						`**Operation Log:**\n${traceLogs.map((l) => `- ${l}`).join("\n")}`,
					].join("\n\n"),
					"plan",
				)
			}
		} else if (pendingAction.type === "send_revision") {
			try {
				this.lastPlanTurnStartedAt = Date.now()
				await this.options.sendPlanRevisionPrompt(pendingAction.revisionPrompt)
			} catch (error) {
				if (!this.isEvaluationCurrent(evalGen)) {
					return
				}
				const errMsg = error instanceof Error ? error.message : String(error)
				Logger.error("[LocalAiOrchestrator] Failed to send Plan revision prompt:", error)
				this.emitInfoMessage(
					pendingAction.statusTs,
					[
						`## 🛡️ Supervisor Evaluation`,
						`> ⚠️ **Error sending Plan revision:** \`${errMsg}\``,
						`**Operation Log:**\n${pendingAction.traceLogs.map((l) => `- ${l}`).join("\n")}`,
					].join("\n\n"),
					"plan",
				)
			}
		}
	}

	private async evaluatePlanWithLlm(
		orchestratorModel: string,
		planText: string,
		effort: OrchestratorReasoningEffort,
		evalGen: number,
		pushLog: (step: string) => void,
		onLiveUpdate: (activity: string, thinking?: string, partialContent?: string) => void,
	): Promise<{ decision: OrchestratorPlanDecision; metrics: LlmCallMetrics }> {
		const systemPrompt = [
			"Supervisory AI Orchestrator in Cline. Evaluate whether the Plan satisfies the user's request.",
			"RULES:",
			'1. "valid": true if coherent and executable (even if imperfect); false ONLY if off-track, missing essential requirements, or destructive.',
			'2. "isAcceptableFallback": true ONLY if safe and executable with minor gaps (score >= 6); false if unsafe, off-track, or missing critical items.',
			'3. "requiresActExecution": false ONLY for purely informational questions already fully answered in Plan Mode with no edits/builds/tests/commands needed; otherwise true.',
			'4. If Plan Mode explicitly states it needs to switch/toggle to Act Mode to create/modify files or run commands (and has no destructive operations), mark "valid": true and "requiresActExecution": true.',
			"5. Output ONLY valid JSON:",
			"{",
			'  "valid": true,',
			'  "requiresActExecution": true,',
			'  "isAcceptableFallback": true,',
			'  "score": 8,',
			'  "reasoning": "Concise supervisor evaluation",',
			'  "strengths": ["Covered point"],',
			'  "missingPoints": [],',
			'  "suggestedModifications": []',
			"}",
		].join("\n")

		const requirementsSection = this.lastPromptEvaluation
			? [
					"\nEXPECTED CRITERIA:",
					`Objective: ${this.lastPromptEvaluation.objective}`,
					...this.lastPromptEvaluation.requirements.map((r) => `- ${r}`),
				].join("\n")
			: ""

		const userContent = [
			this.getEffectivePromptContextForAudit(),
			requirementsSection,
			`\nPLAN PROPOSED BY PLAN MODE:\n"""\n${planText.slice(0, 8000)}\n"""`,
		]
			.filter(Boolean)
			.join("\n")

		const metrics = await this.callOrchestratorLlmVerbose({
			modelId: orchestratorModel,
			systemPrompt,
			userPrompt: userContent,
			maxTokens: 2048,
			reasoningEffort: effort,
			phaseLabel: "Plan",
			evalGen,
			pushLog,
			onLiveUpdate,
		})

		const hasPlanSchema = (obj: Record<string, unknown>) => "valid" in obj || "reasoning" in obj || "score" in obj
		const parsed =
			extractFirstJsonObject(metrics.content, hasPlanSchema) || extractFirstJsonObject(metrics.thinkingText, hasPlanSchema)

		if (!parsed) {
			const cleanedText = (stripThinkingBlocks(metrics.content) || metrics.thinkingText || "").trim()
			const explicitValidMatch = /"valid"\s*:\s*"?(true|false)"?/i.exec(cleanedText)
			const lower = cleanedText.toLowerCase()
			const hasNegatedApproval =
				/\b(?:not|no|never|cannot|can't|should not|must not)\s+(?:be\s+)?approved\b|\b(?:unapproved|disapproved|rejected|invalid)\b/i.test(
					lower,
				)
			const looksApproved = explicitValidMatch
				? explicitValidMatch[1].toLowerCase() === "true"
				: /\bapproved\b/i.test(lower) && !hasNegatedApproval
			const extractedReasoning =
				extractPartialJsonStringField(cleanedText, "reasoning") ||
				(cleanedText.startsWith("{") || cleanedText.startsWith("```") ? "" : cleanedText.slice(0, 600))
			return {
				decision: {
					valid: looksApproved,
					score: looksApproved ? 8 : 5,
					reasoning: extractedReasoning || "Evaluation completed.",
					strengths: [],
					missingPoints: [],
					suggestedModifications: looksApproved
						? []
						: ["Expand the plan by verifying the actual state of the files and covering all requested requirements."],
					requiresActExecution: !this.isCurrentTaskInformational,
				},
				metrics,
			}
		}

		const explicitScore = parseScoreField(parsed.score)
		const explicitValid = parseBooleanField(parsed.valid)
		const valid = explicitValid ?? (explicitScore !== undefined ? explicitScore >= 7 : false)
		const score = explicitScore ?? (valid ? 8 : 4)
		const missingPoints = Array.isArray(parsed.missingPoints)
			? parsed.missingPoints.filter((p): p is string => typeof p === "string" && p.trim().length > 0)
			: []
		const parsedFallback = parseBooleanField(parsed.isAcceptableFallback)
		const parsedRequiresAct = parseBooleanField(parsed.requiresActExecution)

		return {
			decision: {
				valid,
				score,
				reasoning:
					typeof parsed.reasoning === "string" && parsed.reasoning.trim()
						? parsed.reasoning.trim()
						: valid
							? "The plan satisfies all requirements requested by the user."
							: "The plan does not fully satisfy the requested requirements.",
				strengths: Array.isArray(parsed.strengths)
					? parsed.strengths.filter((s): s is string => typeof s === "string" && s.trim().length > 0)
					: [],
				missingPoints,
				suggestedModifications: Array.isArray(parsed.suggestedModifications)
					? parsed.suggestedModifications.filter((m): m is string => typeof m === "string" && m.trim().length > 0)
					: missingPoints,
				isAcceptableFallback: parsedFallback,
				requiresActExecution: parsedRequiresAct ?? !this.isCurrentTaskInformational,
			},
			metrics,
		}
	}

	/**
	 * Collects completed assistant output for the latest Plan or Act turn, including both `say`
	 * (`plan_completion_result`, `completion_result`, `text`) and `ask` (`plan_mode_respond`, `act_mode_respond`,
	 * `completion_result`, plus `followup` in Plan Mode when requesting an Act Mode switch / execution confirmation).
	 */
	private findLatestCompletedTurn(
		messages: ClineMessage[],
		targetMode: "plan" | "act",
	): { text: string; latestTs: number } | undefined {
		const collectedTexts: string[] = []
		let latestTs = 0
		const minAllowedTs = targetMode === "plan" ? this.lastEvaluatedPlanTs : this.lastEvaluatedActTs

		for (let i = messages.length - 1; i >= 0; i--) {
			const msg = messages[i]
			const isRelevantSay =
				msg.type === "say" &&
				(msg.say === "completion_result" ||
					msg.say === "text" ||
					(targetMode === "plan" && msg.say === "plan_completion_result"))
			const isRelevantFollowupAsk =
				targetMode === "plan" &&
				msg.type === "ask" &&
				msg.ask === "followup" &&
				this.isFollowupRequestingActHandoff(msg.text)
			const isRelevantAsk =
				msg.type === "ask" &&
				(msg.ask === "completion_result" ||
					(targetMode === "plan" && msg.ask === "plan_mode_respond") ||
					(targetMode === "act" && msg.ask === "act_mode_respond") ||
					isRelevantFollowupAsk)

			if ((isRelevantSay || isRelevantAsk) && msg.partial) {
				return undefined
			}

			if (msg.type === "say" && (msg.say === "task" || msg.say === "user_feedback")) {
				break
			}

			// Stop scanning backwards once we reach messages from an already-evaluated turn
			if (minAllowedTs > 0 && msg.ts <= minAllowedTs && (isRelevantSay || isRelevantAsk)) {
				break
			}

			// Stop at any previous Supervisor Plan/Act evaluation card so prior revisions or mode turns never bleed in
			const persistedCardPhase =
				msg.type === "say" && msg.say === "info" ? this.persistedCards.get(msg.ts)?.phase : undefined
			if (persistedCardPhase === "plan" || persistedCardPhase === "act") {
				break
			}

			// Prevent cross-mode bleed between Plan Mode and Act Mode turns within the same task
			if (
				targetMode === "act" &&
				((msg.type === "ask" && msg.ask === "plan_mode_respond") ||
					(msg.type === "say" && msg.say === "plan_completion_result"))
			) {
				break
			}
			if (targetMode === "plan" && msg.type === "ask" && msg.ask === "act_mode_respond") {
				break
			}

			if ((isRelevantSay || isRelevantAsk) && !msg.partial && msg.text?.trim()) {
				const extracted =
					isRelevantAsk && (msg.ask === "plan_mode_respond" || msg.ask === "act_mode_respond" || msg.ask === "followup")
						? unwrapRespondPayload(msg.text)
						: msg.text.trim()
				if (extracted) {
					if (msg.ts > latestTs) {
						latestTs = msg.ts
					}
					collectedTexts.unshift(extracted)
				}
			}
		}

		if (collectedTexts.length === 0 || latestTs === 0) {
			return undefined
		}

		const deduplicated = collectedTexts.filter((block, idx) => idx === 0 || block !== collectedTexts[idx - 1])
		return { text: deduplicated.join("\n\n"), latestTs }
	}

	isSyntheticOrInternalPrompt(prompt: string): boolean {
		const trimmed = prompt.trim()
		return (
			trimmed.startsWith(ORCHESTRATOR_REVISION_PREFIX) ||
			trimmed.startsWith("[TASK RESUMPTION]") ||
			trimmed === "compact context and resume task" ||
			trimmed.startsWith("compact context and resume task.")
		)
	}

	private getOpenAiEndpointAndKey(): { baseUrl: string; apiKey: string } {
		const cfg = this.options.getApiConfiguration()
		const baseUrl = (cfg.openAiBaseUrl?.trim() || `${this.gatewayBaseUrl}/v1`).replace(/\/+$/, "")
		const apiKey = cfg.openAiApiKey?.trim() || "local"
		return { baseUrl, apiKey }
	}

	private async fetchAvailableGatewayModels(): Promise<string[]> {
		const now = Date.now()
		if (this.cachedAvailableModels.length > 0 && now - this.cachedModelsFetchedAt < 15_000) {
			return this.cachedAvailableModels
		}

		const { baseUrl, apiKey } = this.getOpenAiEndpointAndKey()
		const controller = new AbortController()
		const timeout = setTimeout(() => controller.abort(), 3000)
		try {
			const res = await fetch(`${baseUrl}/models`, {
				headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
				signal: controller.signal,
			})
			if (!res.ok) {
				return this.cachedAvailableModels
			}
			const data = (await res.json()) as { data?: Array<{ id?: string; disabled?: boolean }> }
			const disabledSet = readLocalAiDisabledModels()
			const models: string[] = []
			for (const item of data?.data ?? []) {
				const id = item?.id?.trim()
				if (id && item?.disabled !== true && !disabledSet.has(id)) {
					models.push(id)
				}
			}
			if (models.length > 0) {
				this.cachedAvailableModels = models
				this.cachedModelsFetchedAt = now
			}
			return models
		} catch {
			return this.cachedAvailableModels
		} finally {
			clearTimeout(timeout)
		}
	}

	private async callOrchestratorLlmVerbose(params: {
		modelId: string
		systemPrompt: string
		userPrompt: string
		maxTokens: number
		reasoningEffort?: OrchestratorReasoningEffort
		phaseLabel: "Prompt" | "Plan" | "Act"
		evalGen: number
		allowSelfRecovery?: boolean
		pushLog: (step: string) => void
		onLiveUpdate: (activity: string, thinking?: string, partialContent?: string) => void
	}): Promise<LlmCallMetrics> {
		const {
			modelId,
			systemPrompt,
			userPrompt,
			maxTokens,
			reasoningEffort = "low",
			phaseLabel,
			evalGen,
			allowSelfRecovery = true,
			pushLog,
			onLiveUpdate,
		} = params
		const { baseUrl, apiKey } = this.getOpenAiEndpointAndKey()
		const currentStatus: OrchestratorStatus =
			phaseLabel === "Prompt" ? "evaluating_prompt" : phaseLabel === "Act" ? "evaluating_act" : "evaluating_plan"
		const estimatedPromptTokens = estimateTokens(systemPrompt) + estimateTokens(userPrompt)
		const isCurrent = () => this.isEvaluationCurrent(evalGen)

		if (!isCurrent()) {
			throw createAbortError("Orchestrator evaluation cancelled")
		}

		const vramCheckStart = Date.now()
		this.setStatus(currentStatus, "Checking VRAM...")
		onLiveUpdate("🔎 Checking VRAM status on LocalAI Gateway (`/_localai/status`)...")
		const previouslyLoadedModels = await this.probeLoadedGatewayModels()
		const vramCheckMs = Date.now() - vramCheckStart

		if (!isCurrent()) {
			throw createAbortError("Orchestrator evaluation cancelled")
		}

		let vramUnloadBeforeMs = 0
		const otherLoaded = previouslyLoadedModels.filter((m) => m.toLowerCase() !== modelId.toLowerCase())
		if (otherLoaded.length > 0) {
			pushLog(`Unloading \`${otherLoaded.join(", ")}\` from VRAM...`)
			this.setStatus(currentStatus, "Unloading VRAM...")
			onLiveUpdate(`🧹 Unloading \`${otherLoaded.join(", ")}\` from VRAM...`)
			const unloadStart = Date.now()
			await this.freeGatewayVramAndWait(modelId, 16_000, isCurrent)
			vramUnloadBeforeMs = Date.now() - unloadStart
			if (!isCurrent()) {
				throw createAbortError("Orchestrator evaluation cancelled")
			}
			pushLog(`VRAM freed and verified in **${formatDuration(vramUnloadBeforeMs)}**.`)
		} else if (previouslyLoadedModels.some((m) => m.toLowerCase() === modelId.toLowerCase())) {
			pushLog(`Model \`${modelId}\` already warm in VRAM (${formatDuration(vramCheckMs)}).`)
		} else {
			pushLog(`VRAM ready (${formatDuration(vramCheckMs)}).`)
		}

		try {
			const contextRes = await fetch(`${this.gatewayBaseUrl}/_localai/context?model=${encodeURIComponent(modelId)}`)
			if (contextRes.ok) {
				const context = (await contextRes.json()) as {
					configuredContext: number
					runtimeContext: number | null
					status: "ok" | "mismatch" | "unavailable"
				}
				if (context.status === "ok") {
					pushLog(
						`🟢 CONTEXT OK: llama-server runtime ${context.runtimeContext} tokens matches configured ${context.configuredContext}.`,
					)
					onLiveUpdate(`🟢 Context verified: ${context.runtimeContext} tokens available in the loaded model.`)
				} else if (context.status === "mismatch") {
					pushLog(
						`🔴 CONTEXT MISMATCH (configured ctx-size ${context.configuredContext}): runtime ${context.runtimeContext} tokens.`,
					)
					onLiveUpdate(
						`🔴 Context mismatch: runtime ${context.runtimeContext}, configured ctx-size ${context.configuredContext}.`,
					)
				} else {
					pushLog(
						`🟡 CONTEXT UNVERIFIED (configured ctx-size ${context.configuredContext}): llama-server did not expose runtime context.`,
					)
					onLiveUpdate(`🟡 Runtime context unavailable; configured ctx-size is ${context.configuredContext} tokens.`)
				}
			} else {
				pushLog("🟡 CONTEXT UNVERIFIED: gateway context check unavailable.")
			}
		} catch {
			pushLog("🟡 CONTEXT UNVERIFIED: gateway context check unavailable.")
		}

		const llmStartMs = Date.now()
		let firstTokenAtMs = 0
		let reasoningAccumulated = ""
		let contentAccumulated = ""
		let finishReason: string | undefined
		let lastUiUpdateMs = 0

		pushLog(
			`Request to \`${modelId}\` (~${estimatedPromptTokens} input tok, \`reasoning_effort="${reasoningEffort}"\`, \`max_tokens=${maxTokens}\`).`,
		)
		this.setStatus(currentStatus, `Loading ${modelId.split("-")[0]}...`)
		onLiveUpdate(
			`🚀 Loading \`${modelId}\` and prefilling prompt (~${estimatedPromptTokens} tok, Thinking: ${formatEffortLabel(reasoningEffort)})...`,
		)

		let ttftTimedOut = false
		let overallTimedOut = false
		if (this.activeAbortController) {
			try {
				this.activeAbortController.abort()
			} catch {}
		}
		const abortController = new AbortController()
		this.activeAbortController = abortController

		// Overall 180s safety cap + 75s first-token (TTFT/model-swap) watchdog so a stuck model swap never hangs infinitely.
		const timeout = setTimeout(() => {
			overallTimedOut = true
			Logger.warn(`[LocalAiOrchestrator] Overall 180s timeout triggered for '${modelId}'; aborting request`)
			abortController.abort()
		}, 180_000)
		const ttftWatchdog = setTimeout(() => {
			if (firstTokenAtMs === 0) {
				ttftTimedOut = true
				Logger.warn(
					`[LocalAiOrchestrator] TTFT / model-swap watchdog (75s) triggered for '${modelId}'; aborting stuck swap`,
				)
				abortController.abort()
			}
		}, 75_000)

		const getCombinedThinking = () =>
			[reasoningAccumulated.trim(), extractThinkingBlocks(contentAccumulated)].filter(Boolean).join("\n").trim()
		const getCleanContent = () => stripThinkingBlocks(contentAccumulated)

		let tickerActive = true
		let isProbingProgress = false
		const tickerTimer = setInterval(async () => {
			if (!tickerActive || !isCurrent()) {
				return
			}
			if (firstTokenAtMs === 0) {
				if (isProbingProgress) {
					return
				}
				isProbingProgress = true
				try {
					const progress = await this.probePromptProgress()
					if (!tickerActive || firstTokenAtMs > 0 || !isCurrent()) {
						return
					}
					const curElapsedSec = ((Date.now() - llmStartMs) / 1000).toFixed(1)
					const progressLabel =
						typeof progress === "number" ? `Prompt prefill: **${progress}%**` : "Loading GGUF / GPU Prefill"
					this.setStatus(
						currentStatus,
						typeof progress === "number"
							? `${phaseLabel} ${progress}% (${curElapsedSec}s)`
							: `${phaseLabel} (${curElapsedSec}s)...`,
					)
					lastUiUpdateMs = Date.now()
					onLiveUpdate(`⏳ Waiting for \`${modelId}\` — ${progressLabel} • \`${curElapsedSec}s\``)
				} finally {
					isProbingProgress = false
				}
			} else if (Date.now() - lastUiUpdateMs >= 500) {
				lastUiUpdateMs = Date.now()
				const genElapsedSec = Math.max(0.1, (Date.now() - firstTokenAtMs) / 1000)
				const thinkToks = estimateTokens(getCombinedThinking())
				const outToks = estimateTokens(getCleanContent())
				const tps = ((thinkToks + outToks) / genElapsedSec).toFixed(1)
				this.setStatus(
					currentStatus,
					`${phaseLabel}: ${outToks > 0 ? `JSON ${outToks}` : `Think ${thinkToks}`} (${tps} t/s)`,
				)
				onLiveUpdate(
					`Streaming from \`${modelId}\` — Thinking: \`~${thinkToks} tok\` • JSON: \`~${outToks} tok\` (**\`${tps} tok/s\`**)`,
					getCombinedThinking(),
					getCleanContent(),
				)
			}
		}, 650)
		tickerTimer.unref?.()

		const clearTimers = () => {
			tickerActive = false
			clearInterval(tickerTimer)
			clearTimeout(timeout)
			clearTimeout(ttftWatchdog)
		}

		let vramUnloadAfterMs = 0
		let didUnloadAfter = false
		let delegatedToRetry = false

		try {
			const res = await fetch(`${baseUrl}/chat/completions`, {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
					...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
				},
				body: JSON.stringify({
					model: modelId,
					messages: [
						{ role: "system", content: systemPrompt },
						{ role: "user", content: userPrompt },
					],
					temperature: 0.3,
					max_tokens: maxTokens,
					reasoning_effort: reasoningEffort,
					stream: true,
				}),
				signal: abortController.signal,
			})

			if (!res.ok) {
				const errText = await res.text().catch(() => "")
				throw new Error(`Orchestrator HTTP ${res.status}: ${errText.slice(0, 200)}`)
			}

			const contentType = res.headers?.get?.("content-type") ?? ""
			const hasReadableStream = res.body && typeof (res.body as ReadableStream<Uint8Array>).getReader === "function"

			if (hasReadableStream && contentType.includes("text/event-stream")) {
				const reader = (res.body as ReadableStream<Uint8Array>).getReader()
				const decoder = new TextDecoder("utf-8")
				let sseBuffer = ""
				let loggedJsonTransition = false

				const processSseLine = (rawLine: string) => {
					const line = rawLine.trim()
					if (!line.startsWith("data:")) {
						return
					}
					const dataPayload = line.slice(5).trim()
					if (!dataPayload || dataPayload === "[DONE]") {
						return
					}
					try {
						const chunk = JSON.parse(dataPayload) as {
							choices?: Array<{
								finish_reason?: string | null
								delta?: { content?: string; reasoning_content?: string }
								message?: { content?: string; reasoning_content?: string }
							}>
						}
						const choice = chunk.choices?.[0]
						if (choice?.finish_reason) {
							finishReason = choice.finish_reason
						}
						const delta = choice?.delta ?? choice?.message
						const reasoningPiece = delta?.reasoning_content ?? ""
						const contentPiece = delta?.content ?? ""

						if ((reasoningPiece || contentPiece) && firstTokenAtMs === 0) {
							firstTokenAtMs = Date.now()
							clearTimeout(ttftWatchdog)
							pushLog(
								`⚡ First token from \`${modelId}\` (TTFT: **${formatDuration(firstTokenAtMs - llmStartMs)}**).`,
							)
						}
						if (reasoningPiece) {
							reasoningAccumulated += reasoningPiece
						}
						if (contentPiece) {
							if (!loggedJsonTransition && reasoningAccumulated.length > 0 && contentAccumulated.length === 0) {
								loggedJsonTransition = true
								pushLog(`🧠 Thinking finished (~${estimateTokens(reasoningAccumulated)} tok). Emitting JSON...`)
							}
							contentAccumulated += contentPiece
						}

						const now = Date.now()
						if (now - lastUiUpdateMs >= 400 && isCurrent()) {
							lastUiUpdateMs = now
							const genSec = Math.max(0.1, (now - (firstTokenAtMs || llmStartMs)) / 1000)
							const thinkToks = estimateTokens(getCombinedThinking())
							const outToks = estimateTokens(getCleanContent())
							const tps = ((thinkToks + outToks) / genSec).toFixed(1)
							this.setStatus(
								currentStatus,
								`${phaseLabel}: ${outToks > 0 ? `JSON ${outToks}` : `Think ${thinkToks}`} (${tps} t/s)`,
							)
							onLiveUpdate(
								`Streaming from \`${modelId}\` — Thinking: \`~${thinkToks} tok\` • JSON: \`~${outToks} tok\` (**\`${tps} tok/s\`**)`,
								getCombinedThinking(),
								getCleanContent(),
							)
						}
					} catch {
						// Ignore non-JSON SSE lines
					}
				}

				try {
					while (true) {
						const { done, value } = await reader.read()
						if (done) {
							sseBuffer += decoder.decode()
							if (sseBuffer.trim()) {
								for (const remainingLine of sseBuffer.split("\n")) {
									processSseLine(remainingLine)
								}
							}
							break
						}
						sseBuffer += decoder.decode(value, { stream: true })
						const lines = sseBuffer.split("\n")
						sseBuffer = lines.pop() ?? ""
						for (const rawLine of lines) {
							processSseLine(rawLine)
						}
					}
				} finally {
					try {
						reader.releaseLock()
					} catch {}
				}
			} else {
				const data = (await res.json()) as {
					choices?: Array<{
						finish_reason?: string | null
						message?: { content?: string; reasoning_content?: string }
					}>
				}
				firstTokenAtMs = Date.now()
				const choice = data?.choices?.[0]
				finishReason = choice?.finish_reason ?? undefined
				reasoningAccumulated = choice?.message?.reasoning_content ?? ""
				contentAccumulated = choice?.message?.content ?? ""
				pushLog(`Response received from \`${modelId}\` in **${formatDuration(firstTokenAtMs - llmStartMs)}**.`)
			}

			clearTimers()

			const llmEndMs = Date.now()
			const totalLlmMs = Math.max(1, llmEndMs - llmStartMs)
			const ttftMs = firstTokenAtMs > 0 ? Math.max(1, firstTokenAtMs - llmStartMs) : totalLlmMs
			const generationMs = firstTokenAtMs > 0 ? Math.max(1, llmEndMs - firstTokenAtMs) : totalLlmMs
			const finalThinking = getCombinedThinking()
			const finalCleanContent = getCleanContent()
			const estimatedThinkingTokens = finalThinking ? estimateTokens(finalThinking) : 0
			const estimatedOutputTokens = finalCleanContent ? estimateTokens(finalCleanContent) : 0
			const totalGeneratedTokens = estimatedThinkingTokens + estimatedOutputTokens
			const tokensPerSecond = totalGeneratedTokens > 0 ? totalGeneratedTokens / Math.max(0.05, generationMs / 1000) : 0

			if (hasReadableStream && contentType.includes("text/event-stream")) {
				pushLog(
					`Generation finished in **${formatDuration(generationMs)}** (~${estimatedThinkingTokens} think + ~${estimatedOutputTokens} JSON @ **${tokensPerSecond.toFixed(1)} tok/s**).`,
				)
			}

			if (!isCurrent()) {
				throw createAbortError("Orchestrator evaluation cancelled")
			}

			this.setStatus(currentStatus, "Releasing VRAM...")
			onLiveUpdate(`🧹 Releasing VRAM for \`${modelId}\`...`, finalThinking, finalCleanContent)
			const unloadAfterStart = Date.now()
			await this.freeGatewayVramAndWait(undefined, 16_000, isCurrent)
			didUnloadAfter = true
			vramUnloadAfterMs = Date.now() - unloadAfterStart
			pushLog(`VRAM released and verified in **${formatDuration(vramUnloadAfterMs)}**.`)

			return {
				content: finalCleanContent,
				thinkingText: finalThinking,
				reasoningEffort,
				vramCheckMs,
				vramUnloadBeforeMs,
				vramUnloadAfterMs,
				previouslyLoadedModels,
				ttftMs,
				generationMs,
				totalLlmMs,
				estimatedPromptTokens,
				estimatedOutputTokens,
				estimatedThinkingTokens,
				tokensPerSecond,
				finishReason,
			}
		} catch (err) {
			// Stop outer timers immediately before any self-recovery or retry so they never race the retry
			clearTimers()
			if (this.activeAbortController === abortController) {
				this.activeAbortController = undefined
			}

			if (!isCurrent()) {
				throw err
			}

			const msg = err instanceof Error ? err.message : String(err)
			const isGatewayFailure =
				ttftTimedOut || /HTTP (502|503|504)/.test(msg) || (/HTTP 500/.test(msg) && /failed to load/i.test(msg))
			if (isGatewayFailure && allowSelfRecovery) {
				pushLog(`⚠️ Execution stalled (${ttftTimedOut ? "75s TTFT/swap timeout" : msg}). Starting self-recovery...`)
				this.setStatus(currentStatus, "Self-recovery...")
				onLiveUpdate(`🛠️ Self-recovery: diagnosing & resetting stuck model/server for \`${modelId}\`...`)
				await this.recoverStuckGatewayAsync(modelId, pushLog, isCurrent)
				if (!isCurrent()) {
					throw createAbortError("Orchestrator evaluation cancelled during self-recovery")
				}
				// Retry once after self-recovery
				delegatedToRetry = true
				return await this.callOrchestratorLlmVerbose({ ...params, allowSelfRecovery: false })
			}

			// Convert internal watchdog aborts into explicit timeout Errors so callers never swallow them as cancellation AbortErrors
			if (ttftTimedOut) {
				throw new Error(`Orchestrator LLM request timed out waiting for first token (75s) for '${modelId}'`)
			}
			if (overallTimedOut) {
				throw new Error(`Orchestrator LLM request timed out after 180s for '${modelId}'`)
			}
			throw err
		} finally {
			clearTimers()
			if (this.activeAbortController === abortController) {
				this.activeAbortController = undefined
			}
			// Only release VRAM on non-delegated failure when this evaluation still owns the gateway
			if (!didUnloadAfter && !delegatedToRetry && isCurrent()) {
				await this.freeGatewayVramAndWait(undefined, 16_000, isCurrent)
			}
		}
	}

	private async postGatewayControl(endpointPath: string, timeoutMs = 10_000): Promise<void> {
		const controller = new AbortController()
		const timeout = setTimeout(() => controller.abort(), timeoutMs)
		try {
			await fetch(`${this.gatewayBaseUrl}${endpointPath}`, { method: "POST", signal: controller.signal })
		} catch {
			// Best-effort control request
		} finally {
			clearTimeout(timeout)
		}
	}

	private async recoverStuckGatewayAsync(
		modelId: string,
		pushLog: (msg: string) => void,
		shouldContinue: () => boolean,
	): Promise<void> {
		try {
			if (!shouldContinue()) {
				return
			}
			const loaded = await this.probeLoadedGatewayModels()
			if (!shouldContinue()) {
				return
			}
			if (loaded.length > 0) {
				pushLog(`Diagnosis: model(s) still active in VRAM (${loaded.join(", ")}). Attempting VRAM unload...`)
				await this.freeGatewayVramAndWait(undefined, 10_000, shouldContinue)
			}
			if (!shouldContinue()) {
				return
			}

			const remaining = await this.probeLoadedGatewayModelsOrNull()
			if (!shouldContinue()) {
				return
			}
			const stillStuck = remaining === null || remaining.length > 0
			if (stillStuck) {
				pushLog(
					`Diagnosis: ${remaining === null ? "gateway/llama-server unresponsive" : `model(s) stuck (${remaining.join(", ")})`}. Restarting llama-server...`,
				)
				await this.postGatewayControl("/_localai/llm/stop", 10_000)
				await new Promise((r) => setTimeout(r, 1500))
				if (!shouldContinue()) {
					return
				}
				await this.postGatewayControl("/_localai/llm/start", 10_000)

				const deadline = Date.now() + 20_000
				while (Date.now() < deadline) {
					if (!shouldContinue()) {
						return
					}
					const models = await this.probeLoadedGatewayModelsOrNull()
					if (models !== null) {
						pushLog(`llama-server restarted and ready for \`${modelId}\`.`)
						return
					}
					await new Promise((r) => setTimeout(r, 1000))
				}
				pushLog(`⚠️ llama-server restart timed out after 20s; attempting retry anyway.`)
			} else {
				pushLog(`VRAM cleared successfully; retrying \`${modelId}\`...`)
			}
		} catch (e) {
			Logger.warn("[LocalAiOrchestrator] recoverStuckGatewayAsync failed:", e)
		}
	}

	private async probeLoadedGatewayModels(): Promise<string[]> {
		return (await this.probeLoadedGatewayModelsOrNull()) ?? []
	}

	private async probeLoadedGatewayModelsOrNull(): Promise<string[] | null> {
		const controller = new AbortController()
		const timeout = setTimeout(() => controller.abort(), 2500)
		try {
			const statusRes = await fetch(`${this.gatewayBaseUrl}/_localai/status`, { signal: controller.signal })
			if (statusRes.ok) {
				const statusData = (await statusRes.json()) as { llm?: { loadedModels?: string[] } }
				if (Array.isArray(statusData?.llm?.loadedModels)) {
					return statusData.llm.loadedModels
				}
				return []
			}
		} catch {
		} finally {
			clearTimeout(timeout)
		}
		return null
	}

	private async probePromptProgress(): Promise<number | null> {
		const controller = new AbortController()
		const timeout = setTimeout(() => controller.abort(), 500)
		try {
			const res = await fetch(`${this.gatewayBaseUrl}/_localai/prompt_progress`, { signal: controller.signal })
			if (res.ok) {
				const data = (await res.json()) as { progress?: number | null }
				if (typeof data?.progress === "number") {
					return data.progress
				}
			}
		} catch {
		} finally {
			clearTimeout(timeout)
		}
		return null
	}

	/**
	 * Requests `/_localai/free-vram` and polls `/_localai/status` until no conflicting LLM remains in VRAM
	 * (mirroring manual "Liberare VRAM (Unload Modelli)" in LocalAITray).
	 */
	private async freeGatewayVramAndWait(
		allowedModelId?: string,
		maxWaitMs = 15_000,
		shouldContinue: () => boolean = () => true,
	): Promise<void> {
		if (!shouldContinue()) {
			return
		}
		const deadline = Date.now() + maxWaitMs
		const allowedLower = allowedModelId?.trim().toLowerCase()

		await this.sendFreeGatewayVramPost(Math.min(maxWaitMs, 16_000))

		let retryPostSent = false
		while (Date.now() < deadline) {
			if (!shouldContinue()) {
				return
			}
			const loaded = await this.probeLoadedGatewayModelsOrNull()
			if (loaded === null) {
				// Gateway does not expose /_localai/status (or unit-test mock); single POST is sufficient.
				return
			}
			const conflicting = allowedLower ? loaded.filter((m) => m.toLowerCase() !== allowedLower) : loaded
			if (conflicting.length === 0) {
				return
			}
			if (!retryPostSent && deadline - Date.now() < maxWaitMs - 1500) {
				retryPostSent = true
				await this.sendFreeGatewayVramPost(6000)
			}
			await new Promise((resolve) => setTimeout(resolve, 150))
		}

		if (!shouldContinue()) {
			return
		}

		// Self-recovery fallback: if conflicting model(s) are still stuck in VRAM after deadline, restart llama-server
		const remainingAfterDeadline = await this.probeLoadedGatewayModelsOrNull()
		const stillConflicting = remainingAfterDeadline
			? allowedLower
				? remainingAfterDeadline.filter((m) => m.toLowerCase() !== allowedLower)
				: remainingAfterDeadline
			: []
		if (stillConflicting.length > 0 && shouldContinue()) {
			Logger.warn(
				`[LocalAiOrchestrator] VRAM unload failed after ${maxWaitMs}ms (still active: ${stillConflicting.join(", ")}). Restarting llama-server for self-recovery...`,
			)
			await this.postGatewayControl("/_localai/llm/stop", 10_000)
			await new Promise((resolve) => setTimeout(resolve, 1500))
			if (!shouldContinue()) {
				return
			}
			await this.postGatewayControl("/_localai/llm/start", 10_000)
			const restartDeadline = Date.now() + 20_000
			while (Date.now() < restartDeadline) {
				if (!shouldContinue()) {
					return
				}
				const postRestart = await this.probeLoadedGatewayModelsOrNull()
				if (postRestart !== null) {
					break
				}
				await new Promise((resolve) => setTimeout(resolve, 500))
			}
		}
	}

	private async sendFreeGatewayVramPost(timeoutMs = 15_000): Promise<void> {
		await this.postGatewayControl("/_localai/free-vram", timeoutMs)
	}

	private emitInfoMessage(
		ts: number,
		text: string,
		explicitPhase?: PersistedOrchestratorCard["phase"],
		persistToDisk = true,
	): void {
		const existing = this.persistedCards.get(ts)
		const phase: PersistedOrchestratorCard["phase"] =
			existing?.phase ??
			explicitPhase ??
			(this.status === "evaluating_prompt"
				? "prompt"
				: this.status === "evaluating_act" || this.isEvaluatingAct
					? "act"
					: "plan")
		this.persistedCards.set(ts, { ts, phase, text })
		if (persistToDisk) {
			this.persistCardsToDisk()
		}
		this.options.emitMessage({ ts, type: "say", say: "info", text, partial: false })
		void this.options.postStateToWebview().catch(() => {})
	}

	private persistCardsToDisk(): void {
		try {
			const sessionId = this.options.getSessionId?.()?.trim()
			if (!sessionId || this.persistedCards.size === 0) {
				return
			}
			const sessionDir = path.join(resolveSessionDataDir(), sessionId)
			if (!fs.existsSync(sessionDir)) {
				return
			}
			const filePath = path.join(sessionDir, `${sessionId}.orchestrator.json`)
			const cards = Array.from(this.persistedCards.values()).sort((a, b) => a.ts - b.ts)
			fs.writeFileSync(filePath, JSON.stringify({ version: 1, sessionId, cards }, null, 2), "utf8")
		} catch (err) {
			Logger.warn("[LocalAiOrchestrator] Failed to persist orchestrator cards:", err)
		}
	}

	private setLastEvaluation(evaluation: OrchestratorLastEvaluation): void {
		this.lastEvaluation = evaluation
		this.notifyStateChanged()
	}

	private setStatus(status: OrchestratorStatus, phaseDetail?: string): void {
		if (this.status === status && this.phaseDetail === phaseDetail) {
			return
		}
		this.status = status
		this.phaseDetail = status === "idle" ? undefined : phaseDetail
		this.notifyStateChanged()
	}

	private notifyStateChanged(): void {
		try {
			this.options.onStateChanged?.(this.getStateSnapshot())
		} catch (err) {
			Logger.warn("[LocalAiOrchestrator] onStateChanged callback error:", err)
		}
	}
}
