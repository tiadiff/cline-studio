import { DEFAULT_AUTO_APPROVAL_SETTINGS } from "@shared/AutoApprovalSettings"
import { describe, expect, it } from "vitest"
import { buildToolPolicies, isToolAutoApproved } from "./sdk-tool-policies"

describe("isToolAutoApproved", () => {
	it("does not auto-approve command tools by default", () => {
		expect(isToolAutoApproved("run_commands", DEFAULT_AUTO_APPROVAL_SETTINGS)).toBe(false)
	})

	it("uses executeSafeCommands as the single command approval flag", () => {
		const settings = {
			...DEFAULT_AUTO_APPROVAL_SETTINGS,
			actions: {
				...DEFAULT_AUTO_APPROVAL_SETTINGS.actions,
				executeSafeCommands: false,
				executeAllCommands: true,
			},
		}

		expect(isToolAutoApproved("run_commands", settings)).toBe(false)
	})

	it("auto-approves all MCP tools when the Use MCP servers toggle is on", () => {
		const settings = {
			...DEFAULT_AUTO_APPROVAL_SETTINGS,
			actions: { ...DEFAULT_AUTO_APPROVAL_SETTINGS.actions, useMcp: true },
		}

		expect(isToolAutoApproved("firecrawl__scrape", settings)).toBe(true)
	})

	it("prompts for MCP tools when the Use MCP servers toggle is off", () => {
		const settings = {
			...DEFAULT_AUTO_APPROVAL_SETTINGS,
			actions: { ...DEFAULT_AUTO_APPROVAL_SETTINGS.actions, useMcp: false },
		}

		expect(isToolAutoApproved("firecrawl__scrape", settings)).toBe(false)
	})

	it("auto-approves code_symbols under readFiles and disables fetch_web_content when requested", () => {
		const readOn = {
			...DEFAULT_AUTO_APPROVAL_SETTINGS,
			actions: { ...DEFAULT_AUTO_APPROVAL_SETTINGS.actions, readFiles: true },
		}
		expect(isToolAutoApproved("code_symbols", readOn)).toBe(true)

		const policies = buildToolPolicies(DEFAULT_AUTO_APPROVAL_SETTINGS, undefined, { disableWebFetch: true })
		expect(policies.code_symbols).toEqual({ autoApprove: false })
		expect(policies.fetch_web_content).toEqual({ enabled: false, autoApprove: false })
	})

	it("disables run_commands and execute_command when disableRunCommands is requested (Orchestrator Plan Mode)", () => {
		const policies = buildToolPolicies(DEFAULT_AUTO_APPROVAL_SETTINGS, undefined, { disableRunCommands: true })
		expect(policies.run_commands).toEqual({ enabled: false, autoApprove: false })
		expect(policies.execute_command).toEqual({ enabled: false, autoApprove: false })
	})
})
