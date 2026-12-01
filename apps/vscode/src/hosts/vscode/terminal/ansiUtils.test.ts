import { describe, expect, it } from "vitest"
import { stripAnsi } from "./ansiUtils"

describe("stripAnsi", () => {
	it("strips standard CSI color escape codes", () => {
		expect(stripAnsi("\x1b[32mPASS\x1b[0m src/app.test.ts")).toBe("PASS src/app.test.ts")
	})

	it("strips Windows PowerShell 7 OSC window-title sequences containing spaces and backslashes", () => {
		const raw = "master\n\x1b]0;C:\\Program Files\\PowerShell\\7\\pwsh.exe\x1b\\"
		expect(stripAnsi(raw)).toBe("master\n")
	})

	it("strips BEL-terminated OSC titles and OSC 8 hyperlinks cleanly", () => {
		const raw = "\x1b]0;Administrator: Windows PowerShell\x07ok\n\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\"
		expect(stripAnsi(raw)).toBe("ok\nlink")
	})

	it("strips orphaned ST terminators left behind by truncated OSC sequences", () => {
		expect(stripAnsi("output\x1b\\")).toBe("output")
	})
})
