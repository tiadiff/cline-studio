import * as path from "path"
import { describe, expect, it } from "vitest"
import { appendCompactIdeContext, collectCompactIdeContext } from "./ide-context"

describe("collectCompactIdeContext / appendCompactIdeContext", () => {
	const workspaceRoot = path.resolve("/workspace/localai")

	it("formats active file with cursor line and visible workspace tabs", async () => {
		const active = path.join(workspaceRoot, "apps", "vscode", "src", "app.ts")
		const other1 = path.join(workspaceRoot, "README.md")
		const outside = path.resolve("/outside/secret.txt")

		const block = await collectCompactIdeContext(workspaceRoot, {
			getActiveEditorPath: async () => active,
			getActiveEditorLine: () => 42,
			getVisibleTabPaths: async () => [active, other1, outside],
		})

		expect(block).toBe("<ide_context>Active file: apps/vscode/src/app.ts (L42); Visible tabs: README.md</ide_context>")
	})

	it("returns undefined when no workspace files are open", async () => {
		const block = await collectCompactIdeContext(workspaceRoot, {
			getActiveEditorPath: async () => undefined,
			getVisibleTabPaths: async () => [],
		})
		expect(block).toBeUndefined()
	})

	it("skips synthetic and orchestrator prompts without calling HostBridge", async () => {
		let called = false
		const deps = {
			getActiveEditorPath: async () => {
				called = true
				return path.join(workspaceRoot, "a.ts")
			},
		}
		expect(await appendCompactIdeContext("[TASK RESUMPTION] continue", workspaceRoot, deps)).toBe(
			"[TASK RESUMPTION] continue",
		)
		expect(await appendCompactIdeContext("[ORCHESTRATOR PLAN FEEDBACK] fix", workspaceRoot, deps)).toBe(
			"[ORCHESTRATOR PLAN FEEDBACK] fix",
		)
		expect(called).toBe(false)
	})
})
