import type { AgentToolContext } from "@cline/shared"
import * as path from "path"
import { describe, expect, it, vi } from "vitest"
import { createVscodeCodeSymbolsTool, resolveSymbolCharacter } from "./vscode-code-symbols-tool"

const context: AgentToolContext = { agentId: "agent", iteration: 1 }

describe("resolveSymbolCharacter", () => {
	it("prefers explicit 1-based character column", () => {
		expect(resolveSymbolCharacter("export function computeTotal(x: number)", { character: 17 })).toBe(16)
	})

	it("locates an explicit symbol by whole-word match", () => {
		const line = "const total = computeTotal(totalItems)"
		expect(resolveSymbolCharacter(line, { symbol: "computeTotal" })).toBe(line.indexOf("computeTotal"))
	})

	it("skips leading keywords to find the first identifier when symbol is omitted", () => {
		const line = "export async function fetchOrders() {"
		expect(resolveSymbolCharacter(line, {})).toBe(line.indexOf("fetchOrders"))
	})
})

describe("createVscodeCodeSymbolsTool", () => {
	const cwd = path.resolve("/workspace/demo")

	it("formats hierarchical outline with 1-based line ranges and flushes dirty buffers", async () => {
		const saveOpenDocumentIfDirty = vi.fn(async () => {})
		const tool = createVscodeCodeSymbolsTool({
			cwd,
			saveOpenDocumentIfDirty,
			getDocumentSymbols: async () => [
				{
					name: "OrderService",
					kind: 4, // class
					startLine: 10,
					endLine: 85,
					children: [
						{ name: "createOrder", kind: 5, startLine: 20, endLine: 45 },
						{ name: "cancelOrder", kind: 5, startLine: 50, endLine: 72 },
					],
				},
			],
		})

		const result = await tool.execute({ mode: "outline", path: "src/order.ts" }, context)
		expect(saveOpenDocumentIfDirty).toHaveBeenCalledWith(path.resolve(cwd, "src/order.ts"))
		expect(result).toContain("Symbols in src/order.ts (3):")
		expect(result).toContain("class OrderService (L10-L85)")
		expect(result).toContain("  method createOrder (L20-L45)")
		expect(result).toContain("  method cancelOrder (L50-L72)")
	})

	it("returns helpful fallback when LSP returns no symbols", async () => {
		const tool = createVscodeCodeSymbolsTool({
			cwd,
			saveOpenDocumentIfDirty: async () => {},
			getDocumentSymbols: async () => [],
		})
		const result = await tool.execute({ mode: "outline", path: "notes.txt" }, context)
		expect(result).toContain("No LSP symbols returned for notes.txt")
	})

	it("resolves definitions and references with compact line previews", async () => {
		const targetFile = path.resolve(cwd, "src/order.ts")
		const callerFile = path.resolve(cwd, "src/app.ts")
		const getDefinitions = vi.fn(async () => [{ fsPath: targetFile, line: 2, character: 17 }])
		const getReferences = vi.fn(async () => [
			{ fsPath: targetFile, line: 2, character: 17 },
			{ fsPath: callerFile, line: 1, character: 8 },
		])
		const tool = createVscodeCodeSymbolsTool({
			cwd,
			saveOpenDocumentIfDirty: async () => {},
			readFileLines: async (fp) =>
				fp === targetFile ? ["// header", "export function createOrder() {}"] : ["const r = createOrder()"],
			getDefinitions,
			getReferences,
		})

		const defOut = await tool.execute({ mode: "definition", path: "src/app.ts", line: 1, symbol: "createOrder" }, context)
		expect(getDefinitions).toHaveBeenCalledWith(callerFile, 0, 10)
		expect(defOut).toContain("Definitions (1):")
		expect(defOut).toContain("src/order.ts:L2:17  export function createOrder() {}")

		const refOut = await tool.execute({ mode: "references", path: "src/order.ts", line: 2, symbol: "createOrder" }, context)
		expect(getReferences).toHaveBeenCalledWith(targetFile, 1, 16)
		expect(refOut).toContain("References (2):")
		expect(refOut).toContain("src/app.ts:L1:8  const r = createOrder()")
	})

	it("rejects definition/references calls missing line", async () => {
		const tool = createVscodeCodeSymbolsTool({
			cwd,
			saveOpenDocumentIfDirty: async () => {},
		})
		await expect(tool.execute({ mode: "references", path: "src/order.ts" }, context)).rejects.toThrow(
			"`line` (1-based) is required",
		)
	})
})
