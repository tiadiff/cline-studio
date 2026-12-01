import { createDefaultExecutors, type ToolExecutors } from "@cline/core"
import * as path from "path"
import { HostProvider } from "@/hosts/host-provider"

type FileReadExecutor = NonNullable<ToolExecutors["readFile"]>

const SAVE_DIRTY_TIMEOUT_MS = 500

export interface WorkspaceFileReadExecutorOptions {
	/** Test seam: saves a dirty open editor buffer before reading from disk. */
	saveOpenDocumentIfDirty?: (filePath: string) => Promise<void>
	/** Test seam: overrides the underlying SDK file reader. */
	readFile?: FileReadExecutor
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
		// Best-effort only: a failed/unavailable HostBridge save must never block reading.
	}
}

/**
 * `read_files` executor override that resolves relative paths against the workspace
 * root and flushes dirty open VS Code buffers before delegating to the SDK's file reader.
 *
 * The built-in executor resolves relative paths against `process.cwd()`, which in a
 * VS Code extension host is usually "/" — not the workspace — so every relative-path
 * read failed with ENOENT and pushed the model into terminal fallbacks. Flushing
 * dirty open documents also avoids silently reading stale on-disk content when the
 * user has unsaved edits open in VS Code.
 */
export function createWorkspaceFileReadExecutor(
	getWorkspaceRoot: () => Promise<string>,
	options: WorkspaceFileReadExecutorOptions = {},
): FileReadExecutor {
	const readFile = options.readFile ?? createDefaultExecutors().readFile
	if (!readFile) {
		throw new Error("SDK default executors did not provide a readFile executor")
	}
	const saveDirty = options.saveOpenDocumentIfDirty ?? defaultSaveDirtyDocument
	return async (request, context) => {
		if (request.path.startsWith("cline://cache/")) {
			return readFile(request, context)
		}
		const resolvedPath = path.isAbsolute(request.path)
			? path.normalize(request.path)
			: path.resolve(await getWorkspaceRoot(), request.path)
		await saveDirty(resolvedPath)
		return readFile(resolvedPath === request.path ? request : { ...request, path: resolvedPath }, context)
	}
}
