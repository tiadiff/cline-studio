/**
 * Destructive-command & protected-path safety guard.
 *
 * Always-on safety net (every mode) for `run_commands`, `editor`, and `apply_patch`:
 * rejects, before approval and execution, operations that can cause irreversible data loss
 * or break the host — recursive deletes of roots / home / drives / parent folders / the
 * workspace root itself (or its ancestors), protected data (`models/`, `.git/`, secrets,
 * `ChatStudio/data`, `Cline-Kiosk/data`), disk formatting, history-destroying git commands,
 * destructive SQL, machine shutdown, killing critical processes, inline Python/Node tree
 * wipes, and download-and-execute pipelines.
 *
 * Unattended runs (Orchestrator on) auto-approve and keep going, so a single bad command must
 * never be able to run. The guard allows normal project cleanups (`rm -rf node_modules`,
 * `Remove-Item -Recurse build`) while remaining absolute about catastrophic targets.
 *
 * Escape hatch for the user: set `CLINE_DISABLE_DESTRUCTIVE_GUARD=1`.
 */

import * as path from "node:path";
import type {
	AgentBeforeToolContext,
	AgentBeforeToolResult,
	AgentExtension,
} from "@cline/shared";
import { DefaultToolNames } from "./constants";
import { extractRunCommandsCwd, normalizeRunCommandsInput } from "./helpers";

export const DESTRUCTIVE_COMMAND_GUARD_EXTENSION_NAME =
	"core.destructive-command-guard";

export interface DestructiveCommandGuardOptions {
	cwd?: string;
}

/** Commands whose arguments are deletion targets. */
const DELETE_COMMANDS = new Set([
	"rm",
	"rmdir",
	"rd",
	"del",
	"erase",
	"remove-item",
	"ri",
	"unlink",
	"shred",
	"srm",
	"rimraf",
]);

/** Commands that move or rename paths (must not relocate protected directories such as .git). */
const MOVE_RENAME_COMMANDS = new Set([
	"mv",
	"move",
	"move-item",
	"mi",
	"ren",
	"rename",
	"rename-item",
	"rni",
]);

/** Exact (normalized) delete targets that are never acceptable. */
const DANGEROUS_TARGETS: RegExp[] = [
	/^\/\*?$/, // / and /*
	/^~(\/(\*|\.\*)?)?$/, // ~ ~/ ~/*
	/^\$\{?home\}?(\/(\*|\.\*)?)?$/,
	/^\$env:(userprofile|homepath|homedrive|systemroot|windir|systemdrive|programfiles[^/]*|programdata)(\/\*?)?$/,
	/^%(userprofile|homepath|homedrive|systemroot|windir|systemdrive|programfiles[^%]*|programdata)%(\/\*?)?$/,
	/^[a-z]:(\/(\*(\.\*)?)?)?$/, // drive root: c: c:/ c:/*
	/^[a-z]:\/(users|windows|program files[^/]*|programdata)(\/[^/]+)?(\/\*?)?$/,
	/^\/(etc|usr|var|bin|sbin|lib|lib64|boot|home|root|opt|sys|proc|dev|system|library|applications)(\/\*?)?$/,
	/^\/(home|users)\/[^/]+(\/\*?)?$/,
	/^\*(\.\*)?\/?$/, // * and *.*
	/^\.\/?$/, // . ./
	/^\.\/?\*(\.\*)?$/, // ./* ./*.*
	/^\.\/?\.\*$/, // .* ./.*
	/^\.\.(\/.*)?$/, // .. and anything under the parent folder
];

/** Targets holding irreplaceable / private / secret data. */
const PROTECTED_TARGETS: Array<{ re: RegExp; label: string }> = [
	{ re: /(^|\/)\.git(\/|$)/, label: "the git repository (.git)" },
	{ re: /(^|\/)\.ssh(\/|$)/, label: "SSH keys (.ssh)" },
	{ re: /(^|\/)\.gemini(\/|$)/, label: "agent configuration (.gemini)" },
	{ re: /(^|\/)auth_config\.json$/, label: "auth_config.json" },
	{ re: /(^|\/)chatstudio\/data(\/|$)/, label: "ChatStudio private data" },
	{ re: /(^|\/)cline-kiosk\/data(\/|$)/, label: "Cline-Kiosk private data" },
	{ re: /(^|\/)(sd-)?models(\/|$)/, label: "model weights (models/)" },
	{ re: /(^|\/)\.env(\.[a-z]+)?$/, label: "an .env secrets file" },
];

const PROTECTED_PROCESSES =
	"explorer|svchost|csrss|winlogon|lsass|wininit|services|dwm|llama-server|sd-server|localaitray|code|python|node|bun";

/** Whole-command patterns (matched against the lower-cased command string). */
const PATTERNS: Array<{ re: RegExp; label: string }> = [
	// Disks & partitions
	{ re: /\bformat(\.com)?\s+[a-z]:/, label: "disk format" },
	{ re: /\bformat-volume\b|\bclear-disk\b|\bremove-partition\b|\binitialize-disk\b/, label: "disk/partition wipe" },
	{ re: /\bdiskpart\b/, label: "diskpart" },
	{ re: /\bmkfs(\.\w+)?\b/, label: "filesystem creation (mkfs)" },
	{ re: /\bdd\b[^\n]*\bof=\/dev\//, label: "raw device write (dd)" },
	{ re: />\s*\/dev\/(sd|nvme|hd|disk)/, label: "raw device overwrite" },
	{ re: /\bcipher(\.exe)?\s+\/w/, label: "free-space wipe (cipher /w)" },
	// Git history / uncommitted work
	{ re: /\bgit\s+reset\b[^\n]*--hard/, label: "git reset --hard (discards uncommitted work)" },
	{ re: /\bgit\s+clean\b[^\n]*\s-[a-z]*f/, label: "git clean -f (deletes untracked files)" },
	{ re: /\bgit\s+push\b[^\n]*(\s--force(?![-\w])|\s-[a-z]*f\b|\s\+\S+)/, label: "git force push" },
	{ re: /\bgit\s+(checkout|restore)\s+(--\s+)?\.(\s|$)/, label: "discarding all working-tree changes" },
	{ re: /\bgit\s+filter-(branch|repo)\b|\bgit\s+reflog\s+expire\b|\bgit\s+gc\b[^\n]*--prune=now/, label: "git history destruction" },
	// Databases
	{ re: /\bdrop\s+(database|schema|table)\b/, label: "SQL DROP" },
	{ re: /\btruncate\s+table\b/, label: "SQL TRUNCATE" },
	{ re: /\bdelete\s+from\s+[\w."`\[\]]+\s*(;|["'`]|$)/, label: "SQL DELETE without WHERE" },
	// Registry
	{ re: /\breg(\.exe)?\s+delete\s+hk(lm|cr|u)\b/, label: "registry key deletion" },
	{ re: /\bremove-item(property)?\b[^\n]*\bhk(lm|cu|cr):/, label: "registry key deletion" },
	// Power
	{ re: /\bshutdown(\.exe)?\s+[/-][srphi]\b/, label: "machine shutdown/restart" },
	{ re: /\b(stop|restart)-computer\b/, label: "machine shutdown/restart" },
	// Mass process kill / critical processes
	{ re: /\btaskkill\b[^\n]*\/im\s+\*/, label: "killing all processes" },
	{ re: new RegExp(`\\btaskkill\\b[^\\n]*\\/im\\s+"?(${PROTECTED_PROCESSES})(\\.exe)?"?(\\s|$)`), label: "killing a critical process" },
	{ re: new RegExp(`\\bstop-process\\b[^\\n]*-name\\s+"?(\\*|${PROTECTED_PROCESSES})"?(\\s|$)`), label: "killing a critical process" },
	{ re: /\bget-process\b[^\n]*\|\s*stop-process\b/, label: "killing all processes" },
	{ re: /\bkillall\b|\bpkill\s+-9\s+-1\b|\bkill\s+-9\s+-1\b/, label: "killing all processes" },
	// Permissions
	{ re: /\bch(mod|own)\s+-r[^\n]*\s(\/|~|[a-z]:[\\/]?)(\s|$)/, label: "recursive permission change on root/home" },
	{ re: /\b(icacls|takeown)\b[^\n]*\s[a-z]:[\\/]?\s[^\n]*\/t/, label: "recursive ACL change on a drive" },
	// Inline script recursive delete (Python shutil.rmtree / Node fs.rmSync / fs.rmdirSync on root, cwd, parent, drive)
	{
		re: /\b(shutil\.rmtree|fs\.rmsync|fs\.rmdirsync|fs\.promises\.rm)\s*\(\s*r?['"`](\/|~|\.\.?([\\/]\*?)?|[a-z]:[\\/]?|\*)['"`]/,
		label: "inline script recursive wipe of root, drive, parent or working directory",
	},
	// Download & execute
	{ re: /\b(curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)\b[^\n]*\|\s*(sudo\s+)?(sh|bash|zsh|iex|invoke-expression|powershell|pwsh)\b/, label: "download-and-execute pipeline" },
	{ re: /\b(iex|invoke-expression)\b\s*\(?\s*\(?\s*(new-object|iwr|irm|invoke-webrequest|invoke-restmethod)/, label: "download-and-execute" },
];

/** Normalize a token the way a shell would see a path: strip quotes, unify slashes, lowercase. */
function normalizeTarget(raw: string): string {
	let t = raw.trim().replace(/^[("'`]+|[)"'`;,]+$/g, "");
	t = t.replace(/\\+/g, "/").replace(/\/{2,}/g, "/").toLowerCase();
	if (t.length > 1 && t.endsWith("/") && !/^[a-z]:\/$/.test(t)) {
		t = t.replace(/\/+$/, "");
	}
	return t;
}

function isFlag(token: string): boolean {
	// POSIX/PowerShell flags (-rf, -Recurse, --force) and cmd switches (/s, /q, /f).
	return /^-{1,2}[a-z]/i.test(token) || /^\/[a-z]$/i.test(token) || /^\/[a-z]:/i.test(token);
}

function commandWord(token: string): string {
	const stripped = token.replace(/^[("'`]+|[)"'`;]+$/g, "");
	const base = stripped.split(/[\\/]/).pop() ?? stripped;
	return base.replace(/\.exe$/i, "").toLowerCase();
}

function matchesWorkspaceOrAncestor(target: string, cwd?: string): boolean {
	if (!cwd) {
		return false;
	}
	const normCwd = normalizeTarget(cwd);
	if (!normCwd || normCwd === "/" || /^[a-z]:\/?$/.test(normCwd)) {
		return false;
	}
	const strippedTarget = target.replace(/\/\*(\.\*)?$/, "");
	if (strippedTarget === normCwd) {
		return true;
	}
	// Block deleting any ancestor folder of cwd (e.g. deleting C:/LocalAI while inside C:/LocalAI/cline-fork)
	if (strippedTarget.length > 2 && normCwd.startsWith(`${strippedTarget}/`)) {
		return true;
	}
	return false;
}

/**
 * Explicit transient Git lockfiles (e.g. `.git/index.lock`, `.git/HEAD.lock`,
 * `.git/refs/heads/main.lock`) may be safely deleted when a crashed git process
 * leaves a stale lock behind. Wildcards and traversal are never allowed.
 */
function isTransientGitLockfile(target: string): boolean {
	if (!target || /[*?]/.test(target) || target.includes("..")) {
		return false;
	}
	return /(^|\/)\.git\/(?:[^/]+\/)*[^/]+\.lock$/.test(target);
}

export function findProtectedFileTarget(
	rawPath: string,
	options: { allowTransientGitLockfile?: boolean } = {},
): string | undefined {
	const target = normalizeTarget(rawPath);
	if (!target) {
		return undefined;
	}
	if (options.allowTransientGitLockfile && isTransientGitLockfile(target)) {
		return undefined;
	}
	for (const { re, label } of PROTECTED_TARGETS) {
		if (re.test(target)) {
			return label;
		}
	}
	return undefined;
}

function describeDeleteTarget(target: string, cwd?: string): string | undefined {
	for (const re of DANGEROUS_TARGETS) {
		if (re.test(target)) {
			return `deletion of \`${target}\` (root, home, drive, system folder, parent folder or the whole working directory)`;
		}
	}
	if (matchesWorkspaceOrAncestor(target, cwd)) {
		return `deletion of \`${target}\` (workspace root or an ancestor folder)`;
	}
	const protectedHit = findProtectedFileTarget(target, {
		allowTransientGitLockfile: true,
	});
	if (protectedHit) {
		return `deletion of ${protectedHit}`;
	}
	return undefined;
}

function describeMoveRenameTarget(target: string, cwd?: string): string | undefined {
	for (const re of DANGEROUS_TARGETS) {
		if (re.test(target)) {
			return `moving/renaming \`${target}\` (root, home, drive, system folder, parent folder or the whole working directory)`;
		}
	}
	if (matchesWorkspaceOrAncestor(target, cwd)) {
		return `moving/renaming \`${target}\` (workspace root or an ancestor folder)`;
	}
	const protectedHit = findProtectedFileTarget(target);
	if (protectedHit) {
		return `moving/renaming ${protectedHit}`;
	}
	return undefined;
}

function checkDeleteSegment(tokens: string[], cwd?: string): string | undefined {
	for (let i = 0; i < tokens.length; i++) {
		const word = commandWord(tokens[i]);
		if (DELETE_COMMANDS.has(word)) {
			for (const raw of tokens.slice(i + 1)) {
				for (const piece of raw.split(",")) {
					if (!piece || isFlag(piece)) {
						continue;
					}
					const hit = describeDeleteTarget(normalizeTarget(piece), cwd);
					if (hit) {
						return hit;
					}
				}
			}
			continue;
		}
		if (MOVE_RENAME_COMMANDS.has(word)) {
			for (const raw of tokens.slice(i + 1)) {
				for (const piece of raw.split(",")) {
					if (!piece || isFlag(piece)) {
						continue;
					}
					const hit = describeMoveRenameTarget(normalizeTarget(piece), cwd);
					if (hit) {
						return hit;
					}
				}
			}
		}
	}
	// find <dangerous path> ... -delete
	const findIdx = tokens.findIndex((t) => commandWord(t) === "find");
	if (findIdx >= 0 && tokens.some((t) => t === "-delete")) {
		for (const raw of tokens.slice(findIdx + 1)) {
			if (isFlag(raw)) {
				break;
			}
			const hit = describeDeleteTarget(normalizeTarget(raw), cwd);
			if (hit) {
				return `find -delete on a dangerous path (${hit})`;
			}
		}
	}
	return undefined;
}

/**
 * Returns a short reason when the command (a shell string or structured argv) is destructive,
 * otherwise undefined.
 */
export function findDestructiveCommand(
	command: string | { command: string; args?: string[] },
	cwd?: string,
): string | undefined {
	const text =
		typeof command === "string"
			? command
			: [command.command, ...(command.args ?? [])].join(" ");
	const lowered = text.toLowerCase();

	for (const { re, label } of PATTERNS) {
		if (re.test(lowered)) {
			return label;
		}
	}

	for (const segment of text.split(/[\n;|&]+/)) {
		const tokens = segment.trim().split(/\s+/).filter(Boolean);
		if (tokens.length === 0) {
			continue;
		}
		const hit = checkDeleteSegment(tokens, cwd);
		if (hit) {
			return hit;
		}
	}
	return undefined;
}

function checkPatchOrEditorInput(toolName: string, input: unknown): string | undefined {
	if (toolName === DefaultToolNames.EDITOR && input && typeof input === "object") {
		const p = (input as { path?: unknown }).path;
		if (typeof p === "string") {
			const hit = findProtectedFileTarget(p);
			if (hit) {
				return `modifying protected path (${hit})`;
			}
		}
	}
	if (toolName === DefaultToolNames.APPLY_PATCH) {
		const patchText =
			typeof input === "string"
				? input
				: input && typeof input === "object" && typeof (input as { input?: unknown }).input === "string"
					? (input as { input: string }).input
					: "";
		if (patchText) {
			const headerRe = /^\*\*\*\s+(?:Delete|Update|Add)\s+File:\s+(.+)$/gm;
			let match: RegExpExecArray | null;
			while ((match = headerRe.exec(patchText)) !== null) {
				const hit = findProtectedFileTarget(match[1]);
				if (hit) {
					return `patching/deleting protected path (${hit})`;
				}
			}
		}
	}
	return undefined;
}

export function formatDestructiveCommandBlockedError(reason: string): string {
	return (
		`Operation NOT executed: blocked by the destructive-operation safety guard (${reason}). ` +
		"This operation could cause irreversible data loss or break the system. " +
		"Do NOT retry it or a variation of it. Use a narrower, explicit path inside the project " +
		"(never the project root, home, a drive root, a parent folder, .git, models or secrets), " +
		"or achieve the goal without a destructive operation. If it is truly required, explain why in your reply and let the user run it manually."
	);
}

export function createDestructiveCommandGuardExtension(
	options: DestructiveCommandGuardOptions = {},
): AgentExtension {
	const beforeTool = (
		context: AgentBeforeToolContext,
	): AgentBeforeToolResult | undefined => {
		if (process.env.CLINE_DISABLE_DESTRUCTIVE_GUARD === "1") {
			return undefined;
		}

		const protectedEdit = checkPatchOrEditorInput(context.tool.name, context.input);
		if (protectedEdit) {
			return {
				skip: true,
				reason: formatDestructiveCommandBlockedError(protectedEdit),
			};
		}

		if (context.tool.name !== DefaultToolNames.RUN_COMMANDS) {
			return undefined;
		}

		let commands: ReturnType<typeof normalizeRunCommandsInput>;
		try {
			commands = normalizeRunCommandsInput(context.input);
		} catch {
			return undefined;
		}

		const requestedCwd = extractRunCommandsCwd(context.input);
		const effectiveCwd = requestedCwd
			? options.cwd && !path.isAbsolute(requestedCwd)
				? path.resolve(options.cwd, requestedCwd)
				: requestedCwd
			: options.cwd;

		for (const command of commands) {
			const blocked = findDestructiveCommand(command, effectiveCwd);
			if (blocked) {
				return {
					skip: true,
					reason: formatDestructiveCommandBlockedError(blocked),
				};
			}
		}
		return undefined;
	};

	return {
		name: DESTRUCTIVE_COMMAND_GUARD_EXTENSION_NAME,
		manifest: {
			capabilities: ["hooks"],
		},
		hooks: {
			beforeTool,
		},
	};
}
