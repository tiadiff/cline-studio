import * as path from "path"
import { HostProvider } from "@/hosts/host-provider"
import { getVscodeActiveEditorLine } from "@/hosts/vscode/lspSymbols"

const IDE_CONTEXT_TIMEOUT_MS = 300
const MAX_VISIBLE_TABS = 4
const MAX_IDE_CONTEXT_CHARS = 220

export interface CompactIdeContextDeps {
	getActiveEditorPath?: () => Promise<string | undefined>
	getActiveEditorLine?: (expectedFilePath: string) => number | undefined
	getVisibleTabPaths?: () => Promise<string[]>
}

function isSyntheticPrompt(prompt: string): boolean {
	const trimmed = prompt.trim()
	return (
		trimmed.length === 0 ||
		trimmed.startsWith("[TASK RESUMPTION]") ||
		trimmed.startsWith("[ORCHESTRATOR") ||
		trimmed.startsWith("<mode_notice>") ||
		trimmed.startsWith("<ide_context>") ||
		trimmed.includes("<ide_context>") ||
		trimmed === "compact context and resume task" ||
		trimmed.startsWith("compact context and resume task.")
	)
}

function toWorkspaceRelative(filePath: string | undefined, workspaceRoot: string): string | undefined {
	if (!filePath || !workspaceRoot) {
		return undefined
	}
	const trimmed = filePath.trim()
	if (!trimmed) {
		return undefined
	}
	const rel = path.relative(workspaceRoot, trimmed).replace(/\\/g, "/")
	if (!rel || rel === "." || rel.startsWith("..") || path.isAbsolute(rel)) {
		return undefined
	}
	return rel
}

async function withTimeout<T>(promise: Promise<T>, fallback: T): Promise<T> {
	return Promise.race([
		promise.catch(() => fallback),
		new Promise<T>((resolve) => setTimeout(() => resolve(fallback), IDE_CONTEXT_TIMEOUT_MS)),
	])
}

/**
 * Collects a tiny (~15-25 token) snapshot of the user's active VS Code editor and
 * visible workspace tabs so the model starts with immediate IDE awareness without
 * spending exploratory turns. Returns undefined if no workspace files are open.
 */
export async function collectCompactIdeContext(
	workspaceRoot: string,
	deps: CompactIdeContextDeps = {},
): Promise<string | undefined> {
	if (!workspaceRoot?.trim()) {
		return undefined
	}
	const hasCustomDeps = Boolean(deps.getActiveEditorPath || deps.getVisibleTabPaths)
	if (!hasCustomDeps && !HostProvider.isInitialized()) {
		return undefined
	}

	const getActive = deps.getActiveEditorPath ?? (async () => (await HostProvider.window.getActiveEditor({})).filePath)
	const getVisible = deps.getVisibleTabPaths ?? (async () => (await HostProvider.window.getVisibleTabs({})).paths ?? [])
	const getLine = deps.getActiveEditorLine ?? getVscodeActiveEditorLine

	const [activePath, visiblePaths] = await Promise.all([
		withTimeout(getActive(), undefined),
		withTimeout(getVisible(), [] as string[]),
	])

	const activeRel = toWorkspaceRelative(activePath, workspaceRoot)
	const activeLine = activePath && activeRel ? getLine(activePath) : undefined

	const otherTabs: string[] = []
	const seen = new Set<string>()
	if (activeRel) {
		seen.add(activeRel.toLowerCase())
	}
	for (const tabPath of visiblePaths) {
		const rel = toWorkspaceRelative(tabPath, workspaceRoot)
		if (!rel) continue
		const key = rel.toLowerCase()
		if (seen.has(key)) continue
		seen.add(key)
		otherTabs.push(rel)
		if (otherTabs.length >= MAX_VISIBLE_TABS) break
	}

	const parts: string[] = []
	if (activeRel) {
		parts.push(`Active file: ${activeRel}${activeLine ? ` (L${activeLine})` : ""}`)
	}
	if (otherTabs.length > 0) {
		parts.push(`Visible tabs: ${otherTabs.join(", ")}`)
	}
	if (parts.length === 0) {
		return undefined
	}

	let summary = parts.join("; ")
	if (summary.length > MAX_IDE_CONTEXT_CHARS) {
		summary = `${summary.slice(0, MAX_IDE_CONTEXT_CHARS - 3)}...`
	}
	return `<ide_context>${summary}</ide_context>`
}

/**
 * Appends `<ide_context>` to an initial user prompt when workspace editors are open.
 * Skips synthetic/resumption/orchestrator prompts and never throws.
 */
export async function appendCompactIdeContext(
	prompt: string,
	workspaceRoot: string,
	deps: CompactIdeContextDeps = {},
): Promise<string> {
	if (isSyntheticPrompt(prompt)) {
		return prompt
	}
	const ideBlock = await collectCompactIdeContext(workspaceRoot, deps)
	if (!ideBlock) {
		return prompt
	}
	return `${prompt}\n\n${ideBlock}`
}
