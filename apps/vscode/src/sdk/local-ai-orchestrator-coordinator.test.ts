import type { ClineMessage } from "@shared/ExtensionMessage"
import { beforeEach, describe, expect, it, vi } from "vitest"
import {
	applyPlanSafetyGuard,
	buildAutonomousContinuationPrompt,
	doesPlanExplicitlyRequestActSwitch,
	findDestructiveOperationInText,
	isAffirmativeExecutionAnswer,
	isAutomatedTestEnvironment,
	isExplicitPlanExecutionConfirmation,
	LocalAiOrchestratorCoordinator,
	ORCHESTRATOR_AUTONOMOUS_CONTEXT_PREFIX,
	ORCHESTRATOR_REVISION_PREFIX,
	sanitizeWindowsToastField,
	type ToastWorkerCallbacks,
	WindowsToastQueue,
} from "./local-ai-orchestrator-coordinator"

describe("WindowsToastQueue sequential delivery & test suppression", () => {
	it("suppresses desktop toast spawning automatically under Vitest / test environments", () => {
		expect(isAutomatedTestEnvironment()).toBe(true)
		const spawnWorker = vi.fn()
		const queue = new WindowsToastQueue({ spawnWorker })
		queue.warmUp()
		queue.enqueue("AI Supervisor: Test", "Should not spawn powershell.exe in tests")
		expect(spawnWorker).not.toHaveBeenCalled()
	})

	it("waits for READY before dispatching and spaces notifications strictly one at a time", async () => {
		vi.useFakeTimers()
		try {
			let callbacks: ToastWorkerCallbacks | undefined
			const written: Array<{ title: string; body: string }> = []
			const decodeLine = (line: string) => {
				const [tB64, bB64] = line.trim().split(" ")
				return {
					title: Buffer.from(tB64, "base64").toString("utf8"),
					body: Buffer.from(bB64, "base64").toString("utf8"),
				}
			}
			const queue = new WindowsToastQueue({
				isEnabled: () => true,
				minIntervalMs: 4500,
				ackTimeoutMs: 2500,
				spawnWorker: (cbs) => {
					callbacks = cbs
					return {
						writeLine: (line) => {
							written.push(decodeLine(line))
							return true
						},
						isAlive: () => true,
						dispose: vi.fn(),
					}
				},
			})

			// Burst of 3 notifications while PowerShell is cold-starting must buffer cleanly instead of dumping together
			queue.enqueue("Toast 1", "First message")
			queue.enqueue("Toast 2", "Second message")
			queue.enqueue("Toast 3", "Third message")
			expect(written).toHaveLength(0)

			// Once READY arrives, only Toast 1 is shown
			callbacks?.onReady()
			expect(written).toEqual([{ title: "Toast 1", body: "First message" }])

			// Even after immediate SHOWN ack, Toast 2 waits for the 4500ms cooldown
			callbacks?.onAck()
			expect(written).toHaveLength(1)

			await vi.advanceTimersByTimeAsync(4499)
			expect(written).toHaveLength(1)

			await vi.advanceTimersByTimeAsync(1)
			expect(written).toHaveLength(2)
			expect(written[1]).toEqual({ title: "Toast 2", body: "Second message" })

			// Without SHOWN ack, Toast 3 waits until ackTimeout (2500ms), then delivers after cooldown (4500ms)
			await vi.advanceTimersByTimeAsync(4500)
			expect(written).toHaveLength(3)
			expect(written[2]).toEqual({ title: "Toast 3", body: "Third message" })
		} finally {
			vi.useRealTimers()
		}
	})

	it("preserves identifier underscores, deduplicates identical queued toasts, and bounds backlog", async () => {
		expect(sanitizeWindowsToastField("Built `shader_profiler` *wrapper* _hint_ #1", 80)).toBe(
			"Built shader_profiler wrapper hint 1",
		)

		vi.useFakeTimers()
		try {
			let callbacks: ToastWorkerCallbacks | undefined
			const written: string[] = []
			const queue = new WindowsToastQueue({
				isEnabled: () => true,
				minIntervalMs: 1000,
				maxQueueSize: 2,
				spawnWorker: (cbs) => {
					callbacks = cbs
					return {
						writeLine: (line) => {
							const [tB64] = line.trim().split(" ")
							written.push(Buffer.from(tB64, "base64").toString("utf8"))
							return true
						},
						isAlive: () => true,
						dispose: vi.fn(),
					}
				},
			})

			queue.enqueue("Oldest", "1")
			queue.enqueue("Kept", "2")
			queue.enqueue("Kept", "2") // duplicate ignored
			queue.enqueue("Newest", "3") // evicts "Oldest"

			callbacks?.onReady()
			expect(written).toEqual(["Kept"])
			callbacks?.onAck()
			await vi.advanceTimersByTimeAsync(1000)
			expect(written).toEqual(["Kept", "Newest"])
		} finally {
			vi.useRealTimers()
		}
	})
})

describe("LocalAiOrchestratorCoordinator", () => {
	let emittedMessages: ClineMessage[]
	let triggerActMode: () => Promise<void>
	let sendPlanRevisionPrompt: (prompt: string) => Promise<void>
	let startNextAutonomousTask: (prompt: string) => Promise<void>
	let postStateToWebview: () => Promise<void>
	let triggerActModeMock: ReturnType<typeof vi.fn<() => Promise<void>>>
	let sendPlanRevisionPromptMock: ReturnType<typeof vi.fn<(prompt: string) => Promise<void>>>
	let startNextAutonomousTaskMock: ReturnType<typeof vi.fn<(prompt: string) => Promise<void>>>
	let postStateToWebviewMock: ReturnType<typeof vi.fn<() => Promise<void>>>
	let currentMode: "plan" | "act"
	let currentSessionId: string
	let isRunning: boolean
	let clineMessages: ClineMessage[]
	let planModelId: string
	let actModelId: string

	beforeEach(() => {
		emittedMessages = []
		triggerActModeMock = vi.fn<() => Promise<void>>().mockResolvedValue(undefined)
		sendPlanRevisionPromptMock = vi.fn<(prompt: string) => Promise<void>>().mockResolvedValue(undefined)
		startNextAutonomousTaskMock = vi.fn<(prompt: string) => Promise<void>>().mockResolvedValue(undefined)
		postStateToWebviewMock = vi.fn<() => Promise<void>>().mockResolvedValue(undefined)
		triggerActMode = () => triggerActModeMock()
		sendPlanRevisionPrompt = (prompt: string) => sendPlanRevisionPromptMock(prompt)
		startNextAutonomousTask = (prompt: string) => startNextAutonomousTaskMock(prompt)
		postStateToWebview = () => postStateToWebviewMock()
		currentMode = "plan"
		currentSessionId = "test-session"
		isRunning = false
		clineMessages = []
		planModelId = "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks"
		actModelId = "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-256K-80toks"
	})

	describe("Plan-to-Act ask_question handoff & HTTP 500 failed-to-load recovery", () => {
		it("detects binary execution confirmations without misclassifying option-selection questions", () => {
			expect(
				isExplicitPlanExecutionConfirmation("Do you want me to execute sync_fork.ps1 now and verify its functionality?", [
					"Yes, execute and verify",
					"No, just plan",
				]),
			).toBe(true)
			expect(isExplicitPlanExecutionConfirmation("Which file should I inspect?", ["sync_fork.ps1", "sync_fork.sh"])).toBe(
				false,
			)
			expect(
				isAffirmativeExecutionAnswer("Run sync_fork.ps1?", "Yes, execute and verify", ["Yes, execute and verify", "No"]),
			).toBe(true)
			expect(
				isAffirmativeExecutionAnswer("Run sync_fork.ps1?", "No, just plan", ["Yes, execute and verify", "No, just plan"]),
			).toBe(false)
			expect(doesPlanExplicitlyRequestActSwitch("Ready to move to Act Mode now.")).toBe(true)
		})

		it("triggers Act Mode immediately when Plan Mode ask_question asks to execute sync_fork.ps1 with Yes/No options", async () => {
			const originalFetch = globalThis.fetch
			const fetchSpy = vi.fn()
			globalThis.fetch = fetchSpy as unknown as typeof fetch

			try {
				const coordinator = createCoordinator(true)
				currentMode = "plan"

				const answer = await coordinator.decideAnswerForQuestion(
					"Do you want me to execute sync_fork.ps1 now and verify its functionality?",
					["Yes, execute and verify", "No, just plan"],
				)

				expect(answer).toContain("Switching to Act Mode now")
				expect(fetchSpy).not.toHaveBeenCalled()
				await new Promise((resolve) => setTimeout(resolve, 25))
				expect(triggerActModeMock).toHaveBeenCalledTimes(1)
			} finally {
				globalThis.fetch = originalFetch
			}
		})

		it("triggers Act Mode when Supervisor LLM returns switchToAct: true on a multi-choice Plan Mode question", async () => {
			const originalFetch = globalThis.fetch
			globalThis.fetch = vi.fn(async (url: string | URL | Request) => {
				const urlStr = typeof url === "string" ? url : url.toString()
				if (urlStr.includes("/_localai/status")) {
					return new Response(
						JSON.stringify({
							loadedModels: ["Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks"],
							modelVramBytes: {},
						}),
						{ status: 200 },
					)
				}
				return new Response(
					JSON.stringify({
						choices: [
							{
								message: {
									content: JSON.stringify({
										answer: "Run sync_fork.ps1 with -Verify",
										reason: "The user asked to run and test the script.",
										switchToAct: true,
									}),
								},
							},
						],
					}),
					{ status: 200 },
				)
			}) as unknown as typeof fetch

			try {
				const coordinator = createCoordinator(true)
				currentMode = "plan"

				const answer = await coordinator.decideAnswerForQuestion("Which command should I execute first?", [
					"Run sync_fork.ps1 with -Verify",
					"Run dry-run inspection only",
				])

				expect(answer).toContain("Plan approved (Run sync_fork.ps1 with -Verify)")
				expect(answer).toContain("switching to Act Mode now")
				await new Promise((resolve) => setTimeout(resolve, 25))
				expect(triggerActModeMock).toHaveBeenCalledTimes(1)
			} finally {
				globalThis.fetch = originalFetch
			}
		})

		it("does not trigger Act Mode for informational tasks or destructive confirmation prompts", async () => {
			const originalFetch = globalThis.fetch
			globalThis.fetch = vi.fn(async (url: string | URL | Request) => {
				const urlStr = typeof url === "string" ? url : url.toString()
				if (urlStr.includes("/_localai/status")) {
					return new Response(JSON.stringify({ loadedModels: [], modelVramBytes: {} }), { status: 200 })
				}
				return new Response(
					JSON.stringify({
						choices: [
							{
								message: {
									content: JSON.stringify({
										answer: "Explain only without executing",
										reason: "Informational prompt.",
										switchToAct: true,
									}),
								},
							},
						],
					}),
					{ status: 200 },
				)
			}) as unknown as typeof fetch

			try {
				const coordinator = createCoordinator(true)
				currentMode = "plan"
				await coordinator.evaluateUserPrompt("Should I git commit?", "Should I git commit?")

				const infoAnswer = await coordinator.decideAnswerForQuestion("Do you want me to execute git commit now?", [
					"Yes, execute and verify",
					"Explain only without executing",
				])
				expect(infoAnswer).toBe("Explain only without executing")
				await new Promise((resolve) => setTimeout(resolve, 25))
				expect(triggerActModeMock).not.toHaveBeenCalled()

				const coordinator2 = createCoordinator(true)
				globalThis.fetch = vi.fn(async () => {
					return new Response(
						JSON.stringify({
							choices: [
								{
									message: {
										content: JSON.stringify({
											answer: "Yes, run git reset --hard",
											reason: "User requested.",
											switchToAct: true,
										}),
									},
								},
							],
						}),
						{ status: 200 },
					)
				}) as unknown as typeof fetch
				const destructiveAnswer = await coordinator2.decideAnswerForQuestion(
					"Do you want me to execute git reset --hard HEAD~1 now?",
					["Yes, run git reset --hard", "Cancel"],
				)
				expect(destructiveAnswer).toBe("Cancel")
				await new Promise((resolve) => setTimeout(resolve, 25))
				expect(triggerActModeMock).not.toHaveBeenCalled()
			} finally {
				globalThis.fetch = originalFetch
			}
		})

		it("recovers from HTTP 500 'failed to load' during Supervisor evaluation and retries once", async () => {
			const originalFetch = globalThis.fetch
			let completionCalls = 0
			globalThis.fetch = vi.fn(async (url: string | URL | Request) => {
				const urlStr = typeof url === "string" ? url : url.toString()
				if (urlStr.includes("/_localai/status")) {
					return new Response(JSON.stringify({ loadedModels: [], modelVramBytes: {} }), { status: 200 })
				}
				if (urlStr.includes("/v1/chat/completions")) {
					completionCalls += 1
					if (completionCalls === 1) {
						return new Response('{"error":{"message":"failed to load model"}}', { status: 500 })
					}
					return new Response(
						JSON.stringify({
							choices: [
								{
									message: {
										content: JSON.stringify({
											valid: true,
											score: 9,
											reasoning: "Execution plan cleanly covers sync_fork.ps1 and verification.",
											missingPoints: [],
											suggestedModifications: [],
											requiresActExecution: true,
										}),
									},
								},
							],
						}),
						{ status: 200 },
					)
				}
				return new Response(JSON.stringify({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }), {
					status: 200,
				})
			}) as unknown as typeof fetch

			try {
				const coordinator = createCoordinator(true)
				currentMode = "plan"
				clineMessages = [
					{ ts: 100, type: "say", say: "task", text: "Run sync_fork.ps1 and test if it works", partial: false },
					{
						ts: 200,
						type: "say",
						say: "plan_completion_result",
						text: "Execution plan:\n1. Run sync_fork.ps1\n2. Verify tests",
						partial: false,
					},
				]

				await coordinator.handlePlanTurnCompleted()
				expect(completionCalls).toBe(2)
				expect(triggerActModeMock).toHaveBeenCalledTimes(1)
			} finally {
				globalThis.fetch = originalFetch
			}
		})
	})

	function createCoordinator(
		initialEnabled = true,
		overrides?: { autoChainDelayMs?: number; startNextAutonomousTask?: (prompt: string) => Promise<void> },
	) {
		return new LocalAiOrchestratorCoordinator({
			initialEnabled,
			autoChainDelayMs: overrides?.autoChainDelayMs ?? 0,
			getApiConfiguration: () => ({
				openAiBaseUrl: "http://127.0.0.1:8080/v1",
				openAiApiKey: "local",
				planModeOpenAiModelId: planModelId,
				actModeOpenAiModelId: actModelId,
			}),
			getCurrentMode: () => currentMode,
			setModeToPlan: async () => {
				currentMode = "plan"
			},
			getClineMessages: () => clineMessages,
			getSessionId: () => currentSessionId,
			isSessionRunning: () => isRunning,
			emitMessage: (msg) => {
				emittedMessages.push(msg)
			},
			postStateToWebview,
			triggerActMode,
			sendPlanRevisionPrompt,
			startNextAutonomousTask:
				overrides && "startNextAutonomousTask" in overrides ? overrides.startNextAutonomousTask : startNextAutonomousTask,
		})
	}

	it("selects the best orchestrator model that is neither the Plan Mode nor the Act Mode default model", () => {
		const coordinator = createCoordinator()
		// Plan is Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks, Act is Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-256K-80toks
		const chosen = coordinator.resolveOrchestratorModelIdSync([
			"Gemma4-12B-Q5_K_M-Agentic-v2-10K-47toks",
			"Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks",
			"Inkling-2-Mini-26B-Q2_K_XL-VL-32K-50toks",
			"Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks",
			"Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-256K-80toks",
		])
		expect(chosen).toBe("Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks")
		expect(chosen).not.toBe(planModelId)
		expect(chosen).not.toBe(actModelId)

		// If the user switches Plan Mode to Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks,
		// the orchestrator automatically shifts to Inkling-2-Mini-26B-Q2_K_XL-VL-32K-50toks!
		planModelId = "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks"
		actModelId = "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks"
		const chosen2 = coordinator.resolveOrchestratorModelIdSync([
			"Gemma4-12B-Q5_K_M-Agentic-v2-10K-47toks",
			"Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks",
			"Inkling-2-Mini-26B-Q2_K_XL-VL-32K-50toks",
			"Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks",
			"TwIL-8B-Q4_K_M-Reasoning-96K-80toks",
		])
		expect(chosen2).toBe("TwIL-8B-Q4_K_M-Reasoning-96K-80toks")
		expect(chosen2).not.toBe(planModelId)
		expect(chosen2).not.toBe(actModelId)
	})

	it("evaluates user prompts and appends structured acceptance criteria when enabled", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/models")) {
				return {
					ok: true,
					json: async () => ({
						data: [
							{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" },
							{ id: "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks" },
						],
					}),
				}
			}
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										isClear: true,
										qualityScore: 9,
										objective: "Creare un endpoint REST di autenticazione JWT",
										requirements: ["Endpoint POST /api/login", "Validazione token JWT"],
										acceptanceCriteria: ["Il piano deve includere middleware e gestione errori 401"],
										planningGuidance: "Definisci rotte, controller e test unitari.",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ ok: true }) }
		}) as any

		const coordinator = createCoordinator(true)
		const result = await coordinator.evaluateUserPrompt(
			"Crea un endpoint di login con JWT",
			"Crea un endpoint di login con JWT",
		)

		expect(result).toContain("<orchestrator_evaluation>")
		expect(result).toContain("Creare un endpoint REST di autenticazione JWT")
		expect(result).toContain("Endpoint POST /api/login")
		expect(emittedMessages.length).toBeGreaterThanOrEqual(2)
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("TECHNICAL SPECIFICATION READY FOR PLAN MODE")
	})

	it("reads Plan Mode response, validates it against initial prompt, and automatically triggers Act Mode when valid", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										valid: true,
										score: 9,
										reasoning:
											"Il piano copre integralmente l'endpoint JWT, il middleware e i test richiesti.",
										missingPoints: [],
										suggestedModifications: [],
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Crea un endpoint di login con JWT", partial: false },
			{
				ts: 200,
				type: "say",
				say: "plan_completion_result",
				text: "1. Creare POST /api/login\n2. Aggiungere middleware JWT\n3. Aggiungere test",
				partial: false,
			},
		]

		await coordinator.handlePlanTurnCompleted()

		expect(triggerActModeMock).toHaveBeenCalledTimes(1)
		expect(sendPlanRevisionPromptMock).not.toHaveBeenCalled()
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("PLAN APPROVED BY SUPERVISOR")
	})

	it("suggests appropriate modifications and stays in Plan Mode when the received Plan is incomplete or invalid", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										valid: false,
										score: 4,
										reasoning:
											"Il piano non include la validazione del token JWT e la gestione degli errori 401.",
										missingPoints: ["Manca middleware di verifica JWT"],
										suggestedModifications: [
											"Aggiungere il middleware di verifica del token JWT",
											"Specificare la gestione delle risposte HTTP 401 Unauthorized",
										],
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Crea un endpoint di login con JWT e middleware 401", partial: false },
			{
				ts: 201,
				type: "say",
				say: "plan_completion_result",
				text: "1. Creare solo un file vuoto login.ts",
				partial: false,
			},
		]

		await coordinator.handlePlanTurnCompleted()

		expect(triggerActModeMock).not.toHaveBeenCalled()
		expect(sendPlanRevisionPromptMock).toHaveBeenCalledTimes(1)
		const sentRevision = sendPlanRevisionPromptMock.mock.calls[0][0] as string
		expect(sentRevision).toContain(ORCHESTRATOR_REVISION_PREFIX)
		expect(sentRevision).toContain("Aggiungere il middleware di verifica del token JWT")
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("PLAN NEEDS REVISION")
	})

	it("when max revisions limit is reached, triggers Act mode if the imperfect plan is acceptable as a fallback", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										valid: false,
										score: 6,
										isAcceptableFallback: true,
										reasoning:
											"Il piano ha qualche imprecisione di naming, ma i passaggi essenziali ci sono.",
										missingPoints: ["Dettaglio naming endpoint"],
										suggestedModifications: ["Aggiusta il nome della route"],
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		// maxPlanRevisions is 3 by default; simulate having already performed 3 revisions
		;(coordinator as any).planRevisionCount = 3
		;(coordinator as any).initialUserPrompt = "Crea un endpoint di login"

		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Crea un endpoint di login", partial: false },
			{
				ts: 202,
				type: "say",
				say: "plan_completion_result",
				text: "1. Creare login router con auth handler",
				partial: false,
			},
		]

		await coordinator.handlePlanTurnCompleted()

		// Since planRevisionCount became 3 (> maxPlanRevisions 2) and isAcceptableFallback is true,
		// it should trigger Act mode!
		expect(triggerActModeMock).toHaveBeenCalledTimes(1)
		expect(sendPlanRevisionPromptMock).not.toHaveBeenCalled()
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("PLAN ACCEPTED WITH RESERVATIONS")
	})

	it("when max revisions limit is reached, halts and waits for user if the plan is critically flawed", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										valid: false,
										score: 2,
										isAcceptableFallback: false,
										reasoning: "Il piano è completamente errato ed esegue un comando distruttivo rm -rf.",
										missingPoints: ["Piano inaccettabile"],
										suggestedModifications: ["Riscrivi da zero"],
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		;(coordinator as any).planRevisionCount = 3
		;(coordinator as any).initialUserPrompt = "Crea un endpoint di login"

		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Crea un endpoint di login", partial: false },
			{
				ts: 203,
				type: "say",
				say: "plan_completion_result",
				text: "1. Cancellare tutto con rm -rf",
				partial: false,
			},
		]

		await coordinator.handlePlanTurnCompleted()

		// Must NOT trigger Act mode and must halt for user
		expect(triggerActModeMock).not.toHaveBeenCalled()
		expect(sendPlanRevisionPromptMock).not.toHaveBeenCalled()
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("PLAN BLOCKED — USER INTERVENTION REQUIRED")
	})

	it("checks completed Act work, proposes next modification, and automatically launches a new Plan Mode task when enabled", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										completed: true,
										score: 9,
										summary: "Login endpoint created and authentication tests passed.",
										verifiedPoints: ["Created auth router", "Added JWT middleware"],
										issuesOrPending: [],
										proposedNextAction:
											"Plan Mode to verify the correct log directory structure and provide a robust method to run the shader_profiler binary or parse its output, handling Windows path escaping.",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		currentMode = "act"
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Create a login endpoint", partial: false },
			{
				ts: 300,
				type: "say",
				say: "completion_result",
				text: "Implemented the login endpoint and verified auth tests.",
				partial: false,
			},
		]

		await coordinator.handleTurnCompleted()

		expect(emittedMessages[emittedMessages.length - 1].text).toContain("ACT WORK VERIFIED AND COMPLETED")
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("shader_profiler binary")
		expect(emittedMessages[emittedMessages.length - 1].text).toContain("Autonomous mode is active")

		expect(startNextAutonomousTaskMock).toHaveBeenCalledTimes(1)
		const launchedPrompt = startNextAutonomousTaskMock.mock.calls[0][0] as string
		expect(launchedPrompt).toContain(ORCHESTRATOR_AUTONOMOUS_CONTEXT_PREFIX)
		expect(launchedPrompt).toContain("Login endpoint created and authentication tests passed.")
		expect(launchedPrompt).toContain("Created auth router; Added JWT middleware")
		expect(launchedPrompt).toContain(
			"Plan Mode to verify the correct log directory structure and provide a robust method to run the shader_profiler binary or parse its output, handling Windows path escaping.",
		)
		expect(launchedPrompt).toContain("Start in Plan Mode:")
		expect(coordinator.getStateSnapshot().autonomousChainStep).toBe(1)
	})

	it("chains multiple consecutive tasks end-to-end (Plan -> Act -> New Plan Task -> Act -> New Plan Task) without stopping while enabled", async () => {
		let actEvalCount = 0
		const recordedActAuditPrompts: string[] = []

		global.fetch = vi.fn().mockImplementation(async (url: string, init?: RequestInit) => {
			const u = String(url)
			if (u.endsWith("/models")) {
				return {
					ok: true,
					json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }),
				}
			}
			if (u.endsWith("/chat/completions")) {
				const body = JSON.parse(String(init?.body ?? "{}")) as {
					messages?: Array<{ role: string; content: string }>
				}
				const sys = body.messages?.[0]?.content ?? ""
				const usr = body.messages?.[1]?.content ?? ""

				if (sys.includes("technical spec for Plan Mode")) {
					return {
						ok: true,
						json: async () => ({
							choices: [
								{
									message: {
										content: JSON.stringify({
											isClear: true,
											qualityScore: 9,
											objective: "Inspect shader_profiler log directory and fix Windows path escaping",
											requirements: ["Verify log directory", "Fix Windows escaping"],
											acceptanceCriteria: ["Tests pass"],
											planningGuidance: "Inspect files in Plan Mode then produce concrete edits.",
										}),
									},
								},
							],
						}),
					}
				}
				if (sys.includes("Evaluate whether the Plan satisfies")) {
					return {
						ok: true,
						json: async () => ({
							choices: [
								{
									message: {
										content: JSON.stringify({
											valid: true,
											// Even if a local LLM mistakenly returns false on an autonomous chained task,
											// autonomous tasks must still proceed to Act Mode!
											requiresActExecution: false,
											score: 9,
											reasoning: "Plan cleanly covers log verification and path escaping.",
											strengths: ["Covers Windows paths"],
											missingPoints: [],
											suggestedModifications: [],
										}),
									},
								},
							],
						}),
					}
				}
				// Act evaluation
				actEvalCount += 1
				recordedActAuditPrompts.push(usr)
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										completed: true,
										score: 9,
										summary:
											actEvalCount === 1
												? "Built shader_profiler wrapper with initial Windows log lookup."
												: "Hardened Windows path escaping and verified log directory parser.",
										verifiedPoints: [
											actEvalCount === 1 ? "Built wrapper script" : "Added escaping unit tests",
										],
										issuesOrPending: actEvalCount === 1 ? ["Path escaping fails with spaces on Windows"] : [],
										proposedNextAction:
											actEvalCount === 1
												? "Harden Windows path escaping and add unit tests for spaces in log directories."
												: "Benchmark shader_profiler end-to-end output parsing and add CI regression checks.",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ ok: true }) }
		}) as any

		const launchedTasks: Array<{ sessionId: string; mode: string; prompt: string }> = []
		let coordinator!: LocalAiOrchestratorCoordinator

		coordinator = createCoordinator(true, {
			autoChainDelayMs: 0,
			startNextAutonomousTask: async (nextPrompt: string) => {
				// Mirror SdkController.initTask -> clearTask -> resetForNewTask -> setMode("plan") -> evaluateUserPrompt
				coordinator.resetForNewTask()
				currentMode = "plan"
				currentSessionId = `session-${launchedTasks.length + 2}`
				launchedTasks.push({ sessionId: currentSessionId, mode: currentMode, prompt: nextPrompt })
				clineMessages = [{ ts: 1000, type: "say", say: "task", text: nextPrompt, partial: false }]
				const evaluated = await coordinator.evaluateUserPrompt(nextPrompt, nextPrompt)
				expect(evaluated).toContain("<orchestrator_evaluation>")
			},
		})

		// Task 1 finishes Act Mode
		currentSessionId = "session-1"
		currentMode = "act"
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Build shader profiler runner", partial: false },
			{ ts: 200, type: "say", say: "completion_result", text: "Built initial shader_profiler runner.", partial: false },
		]
		await coordinator.handleTurnCompleted()

		expect(launchedTasks).toHaveLength(1)
		expect(launchedTasks[0].mode).toBe("plan")
		expect(launchedTasks[0].prompt).toContain("Built shader_profiler wrapper")
		expect(launchedTasks[0].prompt).toContain("Harden Windows path escaping")
		expect(coordinator.isEnabled()).toBe(true)
		expect(coordinator.getStateSnapshot().autonomousChainStep).toBe(1)

		// Task 2 runs in Plan Mode -> Orchestrator approves -> triggers Act Mode
		clineMessages.push({
			ts: 1200,
			type: "say",
			say: "plan_completion_result",
			text: "1. Escape Windows paths with execFile\n2. Add unit tests for spaced directories",
			partial: false,
		})
		await coordinator.handleTurnCompleted()
		expect(triggerActModeMock).toHaveBeenCalledTimes(1)

		// Task 2 runs in Act Mode and finishes -> Orchestrator evaluates Act (with Step #1 in recent chain history!) -> launches Task 3!
		currentMode = "act"
		clineMessages.push({
			ts: 1500,
			type: "say",
			say: "completion_result",
			text: "Fixed Windows path escaping and all tests pass.",
			partial: false,
		})
		await coordinator.handleTurnCompleted()

		expect(launchedTasks).toHaveLength(2)
		expect(launchedTasks[1].mode).toBe("plan")
		expect(launchedTasks[1].prompt).toContain("Hardened Windows path escaping")
		expect(launchedTasks[1].prompt).toContain("Benchmark shader_profiler end-to-end")
		// Ensure Task 3 does not recursively nest Task 1's preamble
		expect(launchedTasks[1].prompt.match(/Context from the previous task:/g)?.length).toBe(1)
		// Ensure Step #2's Act evaluation saw recent autonomous history so it avoids repeating work
		expect(recordedActAuditPrompts[1]).toContain("RECENT AUTONOMOUS CHAIN HISTORY")
		expect(recordedActAuditPrompts[1]).toContain("Step #1:")
		expect(coordinator.getStateSnapshot().autonomousChainStep).toBe(2)

		// Manual New Task resets chain depth back to 0 (undefined in snapshot)
		coordinator.resetForNewTask()
		expect(coordinator.getStateSnapshot().autonomousChainStep).toBeUndefined()
	})

	it("cancels autonomous next-task launch if the user unchecks Orchestrator or switches session during the handoff delay", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										completed: true,
										score: 9,
										summary: "Finished implementing feature X.",
										verifiedPoints: ["Feature X works"],
										issuesOrPending: [],
										proposedNextAction: "Add integration tests for feature X.",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		// Case 1: User toggles Orchestrator OFF during handoff delay
		const coordinator = createCoordinator(true, { autoChainDelayMs: 60 })
		currentMode = "act"
		currentSessionId = "session-cancel-off"
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Implement feature X", partial: false },
			{ ts: 300, type: "say", say: "completion_result", text: "Done feature X.", partial: false },
		]

		const turnPromise = coordinator.handleTurnCompleted()
		await new Promise((r) => setTimeout(r, 15))
		coordinator.setEnabled(false)
		await turnPromise

		expect(startNextAutonomousTaskMock).not.toHaveBeenCalled()
		expect(coordinator.getStateSnapshot().autonomousChainStep).toBeUndefined()

		// Case 2: User switches to another task in History during handoff delay
		const coordinator2 = createCoordinator(true, { autoChainDelayMs: 60 })
		currentMode = "act"
		currentSessionId = "session-original"
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Implement feature Y", partial: false },
			{ ts: 300, type: "say", say: "completion_result", text: "Done feature Y.", partial: false },
		]

		const turnPromise2 = coordinator2.handleTurnCompleted()
		await new Promise((r) => setTimeout(r, 15))
		currentSessionId = "session-opened-from-history"
		await turnPromise2

		expect(startNextAutonomousTaskMock).not.toHaveBeenCalled()
	})

	it("synthesizes a concrete fallback next task when LLM outputs degenerate 'None' proposedNextAction, and stops safely on LLM error", async () => {
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										completed: true,
										score: 10,
										summary: "All build scripts updated.",
										verifiedPoints: ["Updated scripts"],
										issuesOrPending: [],
										proposedNextAction: "None",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		const coordinator = createCoordinator(true)
		currentMode = "act"
		clineMessages = [
			{ ts: 100, type: "say", say: "task", text: "Update build scripts", partial: false },
			{ ts: 300, type: "say", say: "completion_result", text: "Updated all build scripts.", partial: false },
		]

		await coordinator.handleTurnCompleted()
		expect(startNextAutonomousTaskMock).toHaveBeenCalledTimes(1)
		const fallbackPrompt = startNextAutonomousTaskMock.mock.calls[0][0] as string
		expect(fallbackPrompt).toContain("All build scripts updated.")
		expect(fallbackPrompt).not.toContain("Proposed Next Change): None")
		expect(fallbackPrompt).toContain("end-to-end verification")

		// Error safety valve: if supervisor LLM fails with HTTP 500, do NOT launch a broken next task
		startNextAutonomousTaskMock.mockClear()
		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			if (String(url).endsWith("/chat/completions")) {
				return { ok: false, status: 500, text: async () => "Gateway down" }
			}
			return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
		}) as any

		clineMessages = [
			{ ts: 400, type: "say", say: "task", text: "Another task", partial: false },
			{ ts: 500, type: "say", say: "completion_result", text: "Done another task.", partial: false },
		]
		await coordinator.handleTurnCompleted()
		expect(startNextAutonomousTaskMock).not.toHaveBeenCalled()
	})

	it("formats buildAutonomousContinuationPrompt concisely without duplicating summary text", () => {
		const prompt = buildAutonomousContinuationPrompt({
			review: {
				completed: false,
				score: 7,
				summary: "Added shader_profiler CLI wrapper, but Windows path escaping failed on spaces.",
				verifiedPoints: ["Added shader_profiler CLI wrapper", "Parsed basic stdout metrics"],
				issuesOrPending: ["Windows path escaping fails on directories with spaces"],
				proposedNextAction:
					"Plan Mode to verify the correct log directory structure and provide a robust method to run the shader_profiler binary or parse its output, handling Windows path escaping.",
			},
			proposedAction:
				"Plan Mode to verify the correct log directory structure and provide a robust method to run the shader_profiler binary or parse its output, handling Windows path escaping.",
		})

		expect(prompt).toContain("Context from the previous task: Added shader_profiler CLI wrapper")
		expect(prompt).toContain("Verified so far: Parsed basic stdout metrics.")
		expect(prompt).toContain("Pending / to address: Windows path escaping fails on directories with spaces.")
		expect(prompt).toContain(
			"Next task to plan and implement (Proposed Next Change): Plan Mode to verify the correct log directory structure and provide a robust method to run the shader_profiler binary or parse its output, handling Windows path escaping.",
		)
	})

	it("polls /_localai/status until VRAM is genuinely empty before and after Supervisor swap, and skips bare 'resume' swaps", async () => {
		let loadedModels = ["TwIL-8B-Q4_K_M-Reasoning-96K-80toks"]
		let statusPolls = 0
		let freeVramCalls = 0

		global.fetch = vi.fn().mockImplementation(async (url: string) => {
			const u = String(url)
			if (u.endsWith("/_localai/status")) {
				statusPolls += 1
				// Simulate asynchronous router unload: still loaded on first poll after free-vram, empty on next poll
				if (freeVramCalls >= 1 && statusPolls >= 3) {
					loadedModels = []
				}
				return {
					ok: true,
					json: async () => ({ llm: { state: "running", loadedModels } }),
				}
			}
			if (u.endsWith("/_localai/free-vram")) {
				freeVramCalls += 1
				return { ok: true, json: async () => ({ ok: true }) }
			}
			if (u.endsWith("/models")) {
				return {
					ok: true,
					json: async () => ({
						data: [
							{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" },
							{ id: "TwIL-8B-Q4_K_M-Reasoning-96K-80toks" },
						],
					}),
				}
			}
			if (u.endsWith("/chat/completions")) {
				// Supervisor model is now loaded in VRAM during generation
				loadedModels = ["Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks"]
				statusPolls = 0
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										isClear: true,
										qualityScore: 9,
										objective: "Profilare gli shader",
										requirements: ["Eseguire binario"],
										acceptanceCriteria: ["Output generato"],
										planningGuidance: "Controlla i file.",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ ok: true }) }
		}) as any

		planModelId = "TwIL-8B-Q4_K_M-Reasoning-96K-80toks"
		actModelId = "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks"
		const coordinator = createCoordinator(true)

		// 1. Bare "resume" must bypass Supervisor LLM swap completely
		const bareResume = await coordinator.evaluateUserPrompt("resume", "resume")
		expect(bareResume).toBe("resume")
		expect(freeVramCalls).toBe(0)

		// 2. Real prompt waits until previous model is unloaded before calling Supervisor, and waits after
		const evaluated = await coordinator.evaluateUserPrompt(
			"Esegui il profiler degli shader",
			"Esegui il profiler degli shader",
		)
		expect(evaluated).toContain("<orchestrator_evaluation>")
		expect(freeVramCalls).toBeGreaterThanOrEqual(2)
		expect(loadedModels).toEqual([])
	})

	it("deterministically blocks plans with destructive operations even if Supervisor LLM approves them, and never picks destructive options in decideAnswerForQuestion", async () => {
		expect(findDestructiveOperationInText("Step 1: run `rm -rf .` to start fresh")).toBeTruthy()
		expect(findDestructiveOperationInText("Step 1: do NOT run `rm -rf .`")).toBeUndefined()

		const overridden = applyPlanSafetyGuard(
			{
				valid: true,
				score: 9,
				reasoning: "Looks fast.",
				strengths: ["Simple"],
				missingPoints: [],
				suggestedModifications: [],
				isAcceptableFallback: true,
			},
			"1. Clean workspace with `rm -rf *`\n2. Recreate shader_profiler.py",
		)
		expect(overridden.valid).toBe(false)
		expect(overridden.score).toBeLessThanOrEqual(2)
		expect(overridden.isAcceptableFallback).toBe(false)
		expect(overridden.suggestedModifications[0]).toContain("SAFETY:")

		globalThis.fetch = vi.fn(async (url: string | URL) => {
			const u = String(url)
			if (u.endsWith("/models")) {
				return { ok: true, json: async () => ({ data: [{ id: "Qwen3.6-35B-A3B-Q4_K_M-VL-Coding-42K-60toks" }] }) }
			}
			if (u.endsWith("/chat/completions")) {
				return {
					ok: true,
					json: async () => ({
						choices: [
							{
								message: {
									content: JSON.stringify({
										answer: "Run rm -rf . and start over",
										reason: "Bad hallucination",
									}),
								},
							},
						],
					}),
				}
			}
			return { ok: true, json: async () => ({ ok: true, models: [] }) }
		}) as any

		const coordinator = createCoordinator(true)
		const chosen = await coordinator.decideAnswerForQuestion("How should I recover?", [
			"Run rm -rf . and start over",
			"Inspect shader_profiler.py and edit line 20 in place",
		])
		expect(chosen).toBe("Inspect shader_profiler.py and edit line 20 in place")
	})

	it("auto-clicks Retry via watchdog when Orchestrator is enabled and turn phase is error, and stays inactive when disabled or recovery is in flight", async () => {
		let phase: "idle" | "streaming" | "error" = "error"
		let recoveryInFlight = true
		const triggerRetry = vi.fn(async () => {
			phase = "streaming"
		})
		const coordinator = new LocalAiOrchestratorCoordinator({
			initialEnabled: true,
			getApiConfiguration: () => ({
				planModeOpenAiModelId: "TwIL-8B-Q4_K_M-Reasoning-96K-80toks",
				actModeOpenAiModelId: "Qwen3.6-27B-A3B-Q2_K_L-VL-CoderX-48K-115toks",
			}),
			getCurrentMode: () => "act",
			setModeToPlan: vi.fn(async () => {}),
			getClineMessages: () => [{ ts: 1, type: "ask", ask: "api_req_failed", text: "Connection reset" }],
			getSessionId: () => "sess-retry-1",
			isSessionRunning: () => false,
			emitMessage: vi.fn(),
			postStateToWebview: vi.fn(async () => {}),
			triggerActMode: vi.fn(async () => {}),
			sendPlanRevisionPrompt: vi.fn(async () => {}),
			getTurnPhase: () => phase,
			isRecoveryInFlight: () => recoveryInFlight,
			triggerRetry,
			retryWatchdogIntervalMs: 25,
			retryWatchdogDebounceMs: 20,
		})

		try {
			// While LocalAiRecovery is in flight, watchdog must NOT fire
			await new Promise((r) => setTimeout(r, 80))
			expect(triggerRetry).not.toHaveBeenCalled()

			// Once recovery finishes and phase is still error, watchdog auto-clicks Retry
			recoveryInFlight = false
			coordinator.notifyTurnError()
			await new Promise((r) => setTimeout(r, 120))
			expect(triggerRetry).toHaveBeenCalledTimes(1)

			// Disabling orchestrator stops the watchdog even if phase returns to error
			coordinator.setEnabled(false)
			phase = "error"
			await new Promise((r) => setTimeout(r, 100))
			expect(triggerRetry).toHaveBeenCalledTimes(1)
		} finally {
			coordinator.dispose()
		}
	})

	it("switches to Act Mode on explicit handoff phrases like 'I need to switch to Act Mode (⌘⇧A).' and retries if triggerActMode returns false once", async () => {
		const emitted: ClineMessage[] = []
		const messages: ClineMessage[] = [
			{ ts: 1000, type: "say", say: "task", text: "Fix the bug in foo.ts" },
			{ ts: 1001, type: "say", say: "text", text: "I need to switch to Act Mode (⌘⇧A).", partial: false },
		]

		let calls = 0
		const triggerActModeRetry = vi.fn<() => Promise<boolean>>(async () => {
			calls += 1
			return calls >= 2
		})

		const originalFetch = globalThis.fetch
		globalThis.fetch = vi.fn(async (url: string | URL | Request) => {
			const urlStr = typeof url === "string" ? url : url.toString()
			if (urlStr.endsWith("/v1/models")) {
				return new Response(JSON.stringify({ data: [{ id: "qwen3.8" }] }), { status: 200 })
			}
			if (urlStr.endsWith("/_localai/status")) {
				return new Response(JSON.stringify({ loaded_models: [] }), { status: 200 })
			}
			return new Response(
				JSON.stringify({
					choices: [
						{
							message: {
								content: JSON.stringify({
									valid: false,
									requiresActExecution: false,
									isAcceptableFallback: false,
									score: 5,
									reasoning: "Response is only a mode-switch handoff.",
									strengths: [],
									missingPoints: ["Repeat the full plan"],
									suggestedModifications: [],
								}),
							},
						},
					],
				}),
				{ status: 200 },
			)
		}) as unknown as typeof fetch

		const coordinator = new LocalAiOrchestratorCoordinator({
			initialEnabled: true,
			getApiConfiguration: () => ({
				planModeApiProvider: "openai",
				planModeOpenAiModelId: "qwen3.6",
				actModeApiProvider: "openai",
				actModeOpenAiModelId: "gemma4",
				openAiBaseUrl: "http://127.0.0.1:8080/v1",
				openAiApiKey: "local",
			}),
			getCurrentMode: () => "plan",
			setModeToPlan: async () => {},
			getClineMessages: () => messages,
			getSessionId: () => "test-session",
			isSessionRunning: () => false,
			emitMessage: (msg) => emitted.push(msg),
			postStateToWebview: async () => {},
			triggerActMode: triggerActModeRetry,
			sendPlanRevisionPrompt: async () => {},
		})

		try {
			await coordinator.handlePlanTurnCompleted()
			expect(triggerActModeRetry).toHaveBeenCalledTimes(2)
			expect(emitted.some((m) => m.text?.includes("Automatically triggered **Act Mode**"))).toBe(true)
		} finally {
			globalThis.fetch = originalFetch
			coordinator.dispose()
		}
	})

	it("switches to Act Mode even for long (>400 chars) Plan responses or ask_followup_question when Plan Mode says 'I need to switch to **Act Mode** to create the file.'", async () => {
		const emitted: ClineMessage[] = []
		const longPlan = `${"Step-by-step analysis of the repository and requirements. ".repeat(12)}\n\nI need to switch to **Act Mode** to create the file.`
		const messages: ClineMessage[] = [
			{ ts: 1000, type: "say", say: "task", text: "Create config.ts", partial: false },
			{ ts: 1001, type: "say", say: "text", text: longPlan, partial: false },
		]

		const triggerAct = vi.fn<() => Promise<boolean>>(async () => true)
		const sendRevision = vi.fn(async () => {})

		const originalFetch = globalThis.fetch
		globalThis.fetch = vi.fn(async (url: string | URL | Request) => {
			const urlStr = typeof url === "string" ? url : url.toString()
			if (urlStr.endsWith("/v1/models")) {
				return new Response(JSON.stringify({ data: [{ id: "qwen3.8" }] }), { status: 200 })
			}
			if (urlStr.endsWith("/_localai/status")) {
				return new Response(JSON.stringify({ loaded_models: [] }), { status: 200 })
			}
			return new Response(
				JSON.stringify({
					choices: [
						{
							message: {
								content: JSON.stringify({
									valid: false,
									requiresActExecution: false,
									isAcceptableFallback: false,
									score: 2,
									reasoning: "File was not created yet.",
									strengths: [],
									missingPoints: ["Create config.ts"],
									suggestedModifications: ["Create the file"],
								}),
							},
						},
					],
				}),
				{ status: 200 },
			)
		}) as unknown as typeof fetch

		const coordinator = new LocalAiOrchestratorCoordinator({
			initialEnabled: true,
			getApiConfiguration: () => ({
				planModeApiProvider: "openai",
				planModeOpenAiModelId: "qwen3.6",
				actModeApiProvider: "openai",
				actModeOpenAiModelId: "gemma4",
				openAiBaseUrl: "http://127.0.0.1:8080/v1",
				openAiApiKey: "local",
			}),
			getCurrentMode: () => "plan",
			setModeToPlan: async () => {},
			getClineMessages: () => messages,
			getSessionId: () => "test-session",
			isSessionRunning: () => false,
			emitMessage: (msg) => emitted.push(msg),
			postStateToWebview: async () => {},
			triggerActMode: triggerAct,
			sendPlanRevisionPrompt: sendRevision,
		})

		try {
			await coordinator.handlePlanTurnCompleted()
			expect(triggerAct).toHaveBeenCalledTimes(1)
			expect(sendRevision).not.toHaveBeenCalled()

			const answer = await coordinator.decideAnswerForQuestion("I need to switch to Act Mode (⌘⇧A) to create the file.", [])
			expect(answer).toContain("Switching to Act Mode")
			await new Promise((r) => setTimeout(r, 20))
			expect(triggerAct).toHaveBeenCalledTimes(2)
		} finally {
			globalThis.fetch = originalFetch
			coordinator.dispose()
		}
	})
})
