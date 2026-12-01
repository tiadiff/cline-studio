import * as fs from "fs/promises"
import * as os from "os"
import * as path from "path"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { createVscodeListFilesTool } from "./vscode-list-files-tool"

describe("createVscodeListFilesTool", () => {
	let tempDir: string

	beforeEach(async () => {
		tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "vscode-list-files-"))
		await fs.mkdir(path.join(tempDir, "src"), { recursive: true })
		await fs.writeFile(path.join(tempDir, "README.md"), "# demo", "utf-8")
		await fs.writeFile(path.join(tempDir, "src", "index.ts"), "export const x = 1\n", "utf-8")
	})

	afterEach(async () => {
		await fs.rm(tempDir, { recursive: true, force: true })
	})

	it("lists entries formatted relative to workspace root with directories first", async () => {
		const listFilesImpl = vi
			.fn()
			.mockResolvedValue([[path.join(tempDir, "README.md"), `${path.join(tempDir, "src")}/`], false])
		const tool = createVscodeListFilesTool({ cwd: tempDir, listFilesImpl })

		const result = await tool.execute({}, { agentId: "a", iteration: 1 })

		expect(listFilesImpl).toHaveBeenCalledWith(path.normalize(tempDir), false, 200)
		expect(result).toContain("Listed 2 entries in .:")
		const lines = result.split("\n")
		expect(lines[1]).toBe("src/")
		expect(lines[2]).toBe("README.md")
	})

	it("supports subdirectory scoping, recursive flag, and truncation notice", async () => {
		const subDir = path.join(tempDir, "src")
		const listFilesImpl = vi.fn().mockResolvedValue([[path.join(subDir, "index.ts")], true])
		const tool = createVscodeListFilesTool({ cwd: tempDir, listFilesImpl })

		const result = await tool.execute({ path: "src", recursive: true, limit: 1 }, { agentId: "a", iteration: 1 })

		expect(listFilesImpl).toHaveBeenCalledWith(path.normalize(subDir), true, 1)
		expect(result).toContain("Listed 1 entry in src:")
		expect(result).toContain("src/index.ts")
		expect(result).toContain("[Truncated at 1 entries.")
	})

	it("throws a clear error when path does not exist or is a file", async () => {
		const tool = createVscodeListFilesTool({ cwd: tempDir, listFilesImpl: vi.fn() })

		await expect(tool.execute({ path: "missing-dir" }, { agentId: "a", iteration: 1 })).rejects.toThrow(
			"Directory not found: missing-dir",
		)
		await expect(tool.execute({ path: "README.md" }, { agentId: "a", iteration: 1 })).rejects.toThrow(
			"Path is not a directory: README.md",
		)
	})
})
