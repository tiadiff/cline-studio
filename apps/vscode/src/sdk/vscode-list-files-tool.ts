import { type AgentTool, createTool, validateWithZod, zodToJsonSchema } from "@cline/shared"
import * as fs from "fs/promises"
import * as path from "path"
import { z } from "zod"
import { listFiles } from "@/services/glob/list-files"

const DEFAULT_LIST_FILES_LIMIT = 200
const MAX_LIST_FILES_LIMIT = 500

export const ListFilesInputSchema = z.object({
	path: z
		.string()
		.nullable()
		.optional()
		.describe("Optional directory path (relative to workspace root or absolute); omit or null for workspace root"),
	recursive: z
		.boolean()
		.nullable()
		.optional()
		.describe("List files recursively (respects .gitignore and skips build/dependency folders); defaults to false"),
	limit: z.coerce
		.number()
		.int()
		.min(1)
		.max(MAX_LIST_FILES_LIMIT)
		.nullable()
		.optional()
		.describe(
			`Optional maximum number of entries to return (default ${DEFAULT_LIST_FILES_LIMIT}, max ${MAX_LIST_FILES_LIMIT})`,
		),
})

export type ListFilesInput = z.infer<typeof ListFilesInputSchema>

export interface VscodeListFilesToolOptions {
	cwd: string
	/** Injectable for tests; defaults to `@/services/glob/list-files#listFiles`. */
	listFilesImpl?: typeof listFiles
}

function resolveTargetDirectory(cwd: string, inputPath?: string | null): string {
	const trimmed = inputPath?.trim()
	if (!trimmed || trimmed === "." || trimmed === "./") {
		return path.normalize(cwd)
	}
	return path.isAbsolute(trimmed) ? path.normalize(trimmed) : path.resolve(cwd, trimmed)
}

function formatEntryPath(entryPath: string, baseDir: string): string {
	const isDir = entryPath.endsWith("/") || entryPath.endsWith("\\")
	const stripped = isDir ? entryPath.slice(0, -1) : entryPath
	const rel = path.relative(baseDir, stripped).replace(/\\/g, "/")
	const display = rel && !rel.startsWith("..") ? rel : stripped.replace(/\\/g, "/")
	return isDir ? `${display}/` : display
}

/**
 * Native `list_files` tool backed by VS Code's `.gitignore`-aware BFS globbing service.
 * Exposed in both Plan and Act modes so models can explore workspace structure directly
 * instead of spawning shell `Get-ChildItem`/`ls` commands.
 */
export function createVscodeListFilesTool(options: VscodeListFilesToolOptions): AgentTool<ListFilesInput, string> {
	const listImpl = options.listFilesImpl ?? listFiles

	return createTool<ListFilesInput, string>({
		name: "list_files",
		resultPolicy: "cache-oversized",
		description:
			"List files and directories at a path (respects .gitignore and excludes node_modules/.git/dist/build/bin/obj). " +
			"Prefer this over shell commands like Get-ChildItem/ls/dir. Use recursive=false for a quick top-level overview or recursive=true on a specific subfolder.",
		inputSchema: zodToJsonSchema(ListFilesInputSchema),
		timeoutMs: 15_000,
		retryable: true,
		maxRetries: 1,
		execute: async (input) => {
			const validated = validateWithZod(ListFilesInputSchema, input ?? {})
			const targetDir = resolveTargetDirectory(options.cwd, validated.path)
			const recursive = validated.recursive === true
			const limit = validated.limit ?? DEFAULT_LIST_FILES_LIMIT

			let stat: Awaited<ReturnType<typeof fs.stat>>
			try {
				stat = await fs.stat(targetDir)
			} catch {
				throw new Error(`Directory not found: ${validated.path ?? options.cwd}`)
			}
			if (!stat.isDirectory()) {
				throw new Error(`Path is not a directory: ${validated.path ?? options.cwd}`)
			}

			const [entries, didHitLimit] = await listImpl(targetDir, recursive, limit)
			const formatted = entries
				.map((entry) => formatEntryPath(entry, options.cwd))
				.filter((entry) => entry.length > 0)
				.sort((a, b) => {
					const aDir = a.endsWith("/")
					const bDir = b.endsWith("/")
					if (aDir !== bDir) return aDir ? -1 : 1
					return a.localeCompare(b)
				})

			if (formatted.length === 0) {
				return "(empty directory)"
			}

			const header = `Listed ${formatted.length} entr${formatted.length === 1 ? "y" : "ies"} in ${path.relative(options.cwd, targetDir).replace(/\\/g, "/") || "."}:`
			const footer = didHitLimit
				? `\n\n[Truncated at ${limit} entries. Target a subdirectory or set recursive=false to narrow results.]`
				: ""
			return `${header}\n${formatted.join("\n")}${footer}`
		},
	})
}
