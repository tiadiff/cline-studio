import { type AgentTool, createTool, validateWithZod, zodToJsonSchema } from "@cline/shared"
import * as path from "path"
import { z } from "zod"
import { HostProvider } from "@/hosts/host-provider"
import {
	getVscodeDefinitions,
	getVscodeDocumentSymbols,
	getVscodeReferences,
	type NormalizedLocation,
	type NormalizedSymbolNode,
	readVscodeDocumentLines,
} from "@/hosts/vscode/lspSymbols"

export type { NormalizedLocation, NormalizedSymbolNode }

const MAX_OUTLINE_SYMBOLS = 150
const MAX_OUTLINE_DEPTH = 3
const MAX_DEFINITIONS = 15
const MAX_REFERENCES = 50
const MAX_LINE_PREVIEW_CHARS = 120
const SAVE_DIRTY_TIMEOUT_MS = 500

export const CodeSymbolsInputSchema = z.object({
	mode: z
		.enum(["outline", "definition", "references"])
		.describe("outline: file symbol tree with line ranges; definition/references: LSP lookup at path+line"),
	path: z.string().min(1).describe("Target file path (relative to workspace or absolute)"),
	line: z.coerce
		.number()
		.int()
		.positive()
		.nullable()
		.optional()
		.describe("1-based line number (required for definition/references)"),
	symbol: z.string().nullable().optional().describe("Optional symbol name on that line to locate column"),
	character: z.coerce.number().int().positive().nullable().optional().describe("Optional 1-based column if symbol omitted"),
})

export type CodeSymbolsInput = z.infer<typeof CodeSymbolsInputSchema>

export interface VscodeCodeSymbolsToolOptions {
	cwd: string
	/** Test seam: saves dirty open document if modified in editor. */
	saveOpenDocumentIfDirty?: (filePath: string) => Promise<void>
	/** Test seam: reads lines of a file (0-based array). Defaults to VS Code openTextDocument / fs. */
	readFileLines?: (filePath: string) => Promise<string[]>
	/** Test seam: executes DocumentSymbolProvider. */
	getDocumentSymbols?: (filePath: string) => Promise<NormalizedSymbolNode[]>
	/** Test seam: executes DefinitionProvider. */
	getDefinitions?: (filePath: string, lineZeroBased: number, charZeroBased: number) => Promise<NormalizedLocation[]>
	/** Test seam: executes ReferenceProvider. */
	getReferences?: (filePath: string, lineZeroBased: number, charZeroBased: number) => Promise<NormalizedLocation[]>
}

const SYMBOL_KIND_LABELS: Record<number, string> = {
	0: "file",
	1: "module",
	2: "ns",
	3: "pkg",
	4: "class",
	5: "method",
	6: "prop",
	7: "field",
	8: "ctor",
	9: "enum",
	10: "interface",
	11: "fn",
	12: "var",
	13: "const",
	14: "string",
	15: "number",
	16: "bool",
	17: "array",
	18: "obj",
	19: "key",
	20: "null",
	21: "enumMember",
	22: "struct",
	23: "event",
	24: "op",
	25: "typeParam",
}

const SKIPPED_KEYWORDS = new Set([
	"abstract",
	"async",
	"await",
	"case",
	"catch",
	"class",
	"const",
	"continue",
	"def",
	"default",
	"do",
	"else",
	"enum",
	"export",
	"extends",
	"final",
	"finally",
	"fn",
	"for",
	"from",
	"function",
	"if",
	"impl",
	"implements",
	"import",
	"in",
	"interface",
	"internal",
	"let",
	"mut",
	"namespace",
	"new",
	"override",
	"private",
	"protected",
	"pub",
	"public",
	"readonly",
	"record",
	"return",
	"sealed",
	"static",
	"struct",
	"switch",
	"throw",
	"try",
	"type",
	"using",
	"var",
	"virtual",
	"void",
	"while",
])

function resolveFilePath(cwd: string, inputPath: string): string {
	const trimmed = inputPath.trim()
	return path.isAbsolute(trimmed) ? path.normalize(trimmed) : path.resolve(cwd, trimmed)
}

function formatDisplayPath(absolutePath: string, cwd: string): string {
	const rel = path.relative(cwd, absolutePath).replace(/\\/g, "/")
	return rel && !rel.startsWith("..") && !path.isAbsolute(rel) ? rel : absolutePath.replace(/\\/g, "/")
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
}

/**
 * Resolves a 0-based character column on a source line from explicit `character` (1-based),
 * explicit `symbol` name, or the first non-keyword identifier on the line.
 */
export function resolveSymbolCharacter(lineText: string, options: { character?: number | null; symbol?: string | null }): number {
	if (typeof options.character === "number" && Number.isInteger(options.character) && options.character >= 1) {
		return Math.min(Math.max(0, options.character - 1), Math.max(0, lineText.length - 1))
	}
	const symbol = options.symbol?.trim()
	if (symbol) {
		const wordRe = new RegExp(`\\b${escapeRegExp(symbol)}\\b`)
		const wordMatch = wordRe.exec(lineText)
		if (wordMatch) {
			return wordMatch.index
		}
		const exactIdx = lineText.indexOf(symbol)
		if (exactIdx >= 0) {
			return exactIdx
		}
	}
	const identRe = /[A-Za-z_$][A-Za-z0-9_$]*/g
	let match = identRe.exec(lineText)
	let firstIdentIdx: number | undefined
	while (match !== null) {
		if (firstIdentIdx === undefined) {
			firstIdentIdx = match.index
		}
		if (!SKIPPED_KEYWORDS.has(match[0])) {
			return match.index
		}
		match = identRe.exec(lineText)
	}
	return firstIdentIdx ?? 0
}

async function defaultSaveDirtyDocument(filePath: string): Promise<void> {
	if (!HostProvider.isInitialized()) {
		return
	}
	try {
		await Promise.race([
			HostProvider.workspace.saveOpenDocumentIfDirty({ filePath }),
			new Promise<void>((resolve) => setTimeout(resolve, SAVE_DIRTY_TIMEOUT_MS)),
		])
	} catch {
		// Best-effort only
	}
}

function formatOutlineTree(nodes: NormalizedSymbolNode[], displayPath: string): string {
	if (nodes.length === 0) {
		return `No LSP symbols returned for ${displayPath} (language server may not be active for this file type; use read_files or search_codebase).`
	}
	const lines: string[] = []
	let truncated = false

	const visit = (items: NormalizedSymbolNode[], depth: number) => {
		const sorted = [...items].sort((a, b) => a.startLine - b.startLine || a.endLine - b.endLine)
		for (const item of sorted) {
			if (lines.length >= MAX_OUTLINE_SYMBOLS) {
				truncated = true
				return
			}
			const indent = "  ".repeat(depth)
			const kind = SYMBOL_KIND_LABELS[item.kind] ?? "sym"
			const range = item.endLine > item.startLine ? `L${item.startLine}-L${item.endLine}` : `L${item.startLine}`
			lines.push(`${indent}${kind} ${item.name} (${range})`)
			if (item.children && item.children.length > 0 && depth + 1 < MAX_OUTLINE_DEPTH) {
				visit(item.children, depth + 1)
			}
		}
	}

	visit(nodes, 0)
	const header = `Symbols in ${displayPath} (${lines.length}${truncated ? "+" : ""}):`
	const footer = truncated
		? `\n[Truncated at ${MAX_OUTLINE_SYMBOLS} symbols; use read_files with start_line/end_line to inspect specific sections.]`
		: ""
	return `${header}\n${lines.join("\n")}${footer}`
}

async function formatLocationsResult(
	label: string,
	locations: NormalizedLocation[],
	cwd: string,
	limit: number,
	readLines: (filePath: string) => Promise<string[]>,
): Promise<string> {
	if (locations.length === 0) {
		return `No ${label.toLowerCase()} found.`
	}
	const deduped: NormalizedLocation[] = []
	const seen = new Set<string>()
	for (const loc of locations) {
		const key = `${loc.fsPath.toLowerCase()}:${loc.line}:${loc.character}`
		if (seen.has(key)) continue
		seen.add(key)
		deduped.push(loc)
	}

	const slice = deduped.slice(0, limit)
	const lineCache = new Map<string, string[] | null>()
	const rendered: string[] = []
	for (const loc of slice) {
		let fileLines = lineCache.get(loc.fsPath)
		if (fileLines === undefined) {
			try {
				fileLines = await readLines(loc.fsPath)
			} catch {
				fileLines = null
			}
			lineCache.set(loc.fsPath, fileLines)
		}
		const rawLine = fileLines?.[loc.line - 1]?.trim() ?? ""
		const preview = rawLine.length > MAX_LINE_PREVIEW_CHARS ? `${rawLine.slice(0, MAX_LINE_PREVIEW_CHARS)}...` : rawLine
		const rel = formatDisplayPath(loc.fsPath, cwd)
		rendered.push(preview ? `${rel}:L${loc.line}:${loc.character}  ${preview}` : `${rel}:L${loc.line}:${loc.character}`)
	}

	const footer = deduped.length > limit ? `\n[Showing ${limit} of ${deduped.length} ${label.toLowerCase()}.]` : ""
	return `${label} (${deduped.length}):\n${rendered.join("\n")}${footer}`
}

/**
 * Native VS Code LSP `code_symbols` tool.
 * Gives constrained-context models instant file outlines (line numbers of classes/functions/methods),
 * go-to-definition, and find-references via VS Code's already-running language servers.
 */
export function createVscodeCodeSymbolsTool(options: VscodeCodeSymbolsToolOptions): AgentTool<CodeSymbolsInput, string> {
	const saveDirty = options.saveOpenDocumentIfDirty ?? defaultSaveDirtyDocument
	const readLines = options.readFileLines ?? readVscodeDocumentLines
	const getDocSymbols = options.getDocumentSymbols ?? getVscodeDocumentSymbols
	const getDefs = options.getDefinitions ?? getVscodeDefinitions
	const getRefs = options.getReferences ?? getVscodeReferences

	return createTool<CodeSymbolsInput, string>({
		name: "code_symbols",
		resultPolicy: "cache-oversized",
		description:
			"Query VS Code LSP for a file symbol outline (names + line ranges before read_files), go-to-definition, or references.",
		inputSchema: zodToJsonSchema(CodeSymbolsInputSchema),
		timeoutMs: 15_000,
		retryable: true,
		maxRetries: 1,
		execute: async (input) => {
			const validated = validateWithZod(CodeSymbolsInputSchema, input)
			const filePath = resolveFilePath(options.cwd, validated.path)
			const displayPath = formatDisplayPath(filePath, options.cwd)
			await saveDirty(filePath)

			if (validated.mode === "outline") {
				const symbols = await getDocSymbols(filePath)
				return formatOutlineTree(symbols, displayPath)
			}

			if (validated.line == null) {
				throw new Error(`\`line\` (1-based) is required for mode="${validated.mode}".`)
			}

			const fileLines = await readLines(filePath)
			if (validated.line < 1 || validated.line > fileLines.length) {
				throw new Error(`Line ${validated.line} is out of range for ${displayPath} (1-${fileLines.length}).`)
			}
			const lineZeroBased = validated.line - 1
			const charZeroBased = resolveSymbolCharacter(fileLines[lineZeroBased] ?? "", {
				character: validated.character,
				symbol: validated.symbol,
			})

			if (validated.mode === "definition") {
				const defs = await getDefs(filePath, lineZeroBased, charZeroBased)
				return formatLocationsResult("Definitions", defs, options.cwd, MAX_DEFINITIONS, readLines)
			}

			const refs = await getRefs(filePath, lineZeroBased, charZeroBased)
			return formatLocationsResult("References", refs, options.cwd, MAX_REFERENCES, readLines)
		},
	})
}
