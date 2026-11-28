import type { ClineMessage } from "@shared/ExtensionMessage"
import { describe, expect, it } from "vitest"
import { extractTimelineEvents } from "./timelineEvents"

const say = (ts: number, sayType: ClineMessage["say"], text?: string): ClineMessage => ({
	ts,
	type: "say",
	say: sayType,
	text,
})

describe("extractTimelineEvents", () => {
	it("detects task start, model changes, plan/act switches and completion with row indexes", () => {
		const rows: (ClineMessage | ClineMessage[])[] = [
			say(1, "task", "do it"),
			say(2, "api_req_started", JSON.stringify({ modelId: "model-a" })),
			say(3, "api_req_started", JSON.stringify({ modelId: "model-a" })),
			[say(4, "info", "## 🛡️ AI Supervisor — Plan Audit • `3s`\n**Orchestrator Action:** Automatically triggered **Act Mode**")],
			say(5, "api_req_started", JSON.stringify({ modelId: "model-b" })),
			say(6, "info", "## 🛡️ AI Supervisor — Autonomous Decision • `1s`"),
			{ ts: 7, type: "ask", ask: "completion_result", text: "done" },
		]

		const events = extractTimelineEvents(rows)

		expect(events.map((e) => [e.kind, e.groupIndex, e.label])).toEqual([
			["task", 0, "Task started"],
			["model", 1, "Model: model-a"],
			["act", 3, "Switched to Act Mode"],
			["model", 4, "Model changed: model-b"],
			["supervisor", 5, "Supervisor: Autonomous Decision"],
			["done", 6, "Task completed"],
		])
	})

	it("ignores unrelated info rows and malformed api_req_started payloads", () => {
		const events = extractTimelineEvents([say(1, "info", "plain info"), say(2, "api_req_started", "{not json modelId")])
		expect(events).toEqual([])
	})
})
