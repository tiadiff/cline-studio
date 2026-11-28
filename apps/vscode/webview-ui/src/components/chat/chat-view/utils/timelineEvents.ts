import type { ClineMessage } from "@shared/ExtensionMessage"

export type TimelineEventKind = "task" | "user" | "model" | "plan" | "act" | "supervisor" | "done" | "error"

export interface TimelineEvent {
	/** Stable key (message ts + kind). */
	key: string
	ts: number
	/** Index of the row (message or message group) in the rendered list. */
	groupIndex: number
	kind: TimelineEventKind
	label: string
}

const ACT_SWITCH_RE = /(Authorized start of|Automatically triggered|Switching to)\s+\*{0,2}Act Mode/i
const PLAN_SWITCH_RE = /(sent to|Switching to|restarted in)\s+\*{0,2}Plan Mode/i
const SUPERVISOR_TITLE_RE = /AI Supervisor\s+[—-]\s+([^•\n`]+)/

function isOrchestratorInfo(text: string): boolean {
	return (
		text.includes("Orchestratore AI") ||
		text.includes("Supervisor Evaluation") ||
		text.includes("AI Supervisor") ||
		text.includes("Orchestrator Action") ||
		text.includes("AI Orchestrator")
	)
}

function parseModelId(text: string | undefined): string | undefined {
	if (!text || !text.includes("modelId")) {
		return undefined
	}
	try {
		const parsed = JSON.parse(text) as { modelId?: unknown }
		return typeof parsed.modelId === "string" && parsed.modelId.trim() ? parsed.modelId.trim() : undefined
	} catch {
		return undefined
	}
}

function shortLabel(text: string, max = 60): string {
	const flat = text.replace(/\s+/g, " ").trim()
	return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat
}

/**
 * Derives the "important moments" of a conversation (task start, model changes, plan/act
 * switches, supervisor verdicts, completions, errors) from the rendered rows so the chat can
 * offer one-click jumps to them.
 */
export function extractTimelineEvents(groupedMessages: (ClineMessage | ClineMessage[])[]): TimelineEvent[] {
	const events: TimelineEvent[] = []
	const seen = new Set<string>()
	let lastModel: string | undefined

	const push = (message: ClineMessage, groupIndex: number, kind: TimelineEventKind, label: string) => {
		const key = `${message.ts}:${kind}`
		if (seen.has(key)) {
			return
		}
		seen.add(key)
		events.push({ key, ts: message.ts, groupIndex, kind, label })
	}

	groupedMessages.forEach((row, groupIndex) => {
		const messages = Array.isArray(row) ? row : [row]
		for (const message of messages) {
			if (message.type === "say") {
				switch (message.say) {
					case "task":
						push(message, groupIndex, "task", "Task started")
						break
					case "user_feedback":
						push(message, groupIndex, "user", `You: ${shortLabel(message.text ?? "message", 50)}`)
						break
					case "api_req_started": {
						const modelId = parseModelId(message.text)
						if (modelId && modelId !== lastModel) {
							push(message, groupIndex, "model", lastModel ? `Model changed: ${modelId}` : `Model: ${modelId}`)
							lastModel = modelId
						}
						break
					}
					case "plan_completion_result":
						push(message, groupIndex, "plan", "Plan ready")
						break
					case "completion_result":
						push(message, groupIndex, "done", "Task completed")
						break
					case "error":
						push(message, groupIndex, "error", `Error: ${shortLabel(message.text ?? "", 50)}`)
						break
					case "info": {
						const text = message.text ?? ""
						if (!isOrchestratorInfo(text)) {
							break
						}
						if (ACT_SWITCH_RE.test(text)) {
							push(message, groupIndex, "act", "Switched to Act Mode")
						} else if (PLAN_SWITCH_RE.test(text)) {
							push(message, groupIndex, "plan", "Sent to Plan Mode")
						} else {
							const title = SUPERVISOR_TITLE_RE.exec(text)?.[1]?.trim()
							push(message, groupIndex, "supervisor", title ? `Supervisor: ${title}` : "Supervisor")
						}
						break
					}
				}
			} else if (message.type === "ask") {
				switch (message.ask) {
					case "plan_mode_respond":
						push(message, groupIndex, "plan", "Plan ready")
						break
					case "completion_result":
						push(message, groupIndex, "done", "Task completed")
						break
					case "api_req_failed":
					case "mistake_limit_reached":
						push(message, groupIndex, "error", "Error")
						break
				}
			}
		}
	})

	return events
}
