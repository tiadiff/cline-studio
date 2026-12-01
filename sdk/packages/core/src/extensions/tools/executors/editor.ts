/**
 * Editor Executor
 *
 * Built-in implementation for filesystem editing operations.
 */

import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { AgentToolContext } from "@cline/shared";
import type { EditFileInput } from "../schemas";
import type { EditorExecutor } from "../types";
import {
	detectLineEnding,
	normalizeLineEndings,
	normalizeNewFileLineEndings,
} from "./line-endings";

/**
 * Options for the editor executor
 */
export interface EditorExecutorOptions {
	/**
	 * File encoding used for read/write operations
	 * @default "utf-8"
	 */
	encoding?: BufferEncoding;

	/**
	 * Restrict relative-path file operations to paths inside cwd.
	 * Absolute paths are always accepted as-is.
	 * @default true
	 */
	restrictToCwd?: boolean;

	/**
	 * Maximum number of diff lines in str_replace output
	 * @default 200
	 */
	maxDiffLines?: number;
}

function resolveFilePath(
	cwd: string,
	inputPath: string,
	restrictToCwd: boolean,
): string {
	const isAbsoluteInput = path.isAbsolute(inputPath);
	const resolved = isAbsoluteInput
		? path.normalize(inputPath)
		: path.resolve(cwd, inputPath);
	if (!restrictToCwd) {
		return resolved;
	}

	// Absolute paths are accepted directly; cwd restriction applies to relative inputs.
	if (isAbsoluteInput) {
		return resolved;
	}

	const rel = path.relative(cwd, resolved);
	if (rel.startsWith("..") || path.isAbsolute(rel)) {
		throw new Error(`Path must stay within cwd: ${inputPath}`);
	}
	return resolved;
}

function countOccurrences(content: string, needle: string): number {
	if (needle.length === 0) return 0;
	return content.split(needle).length - 1;
}

const MAX_CLOSEST_HINT_LINES = 6;
const MAX_CLOSEST_HINT_CHARS = 500;
const MIN_SIMILARITY_HINT_SCORE = 0.35;

function findOccurrenceLines(
	content: string,
	needle: string,
	maxMatches = 5,
): number[] {
	if (needle.length === 0) return [];
	const lineNumbers: number[] = [];
	let searchFrom = 0;
	let currentLine = 1;
	let countedUpTo = 0;

	while (lineNumbers.length < maxMatches) {
		const idx = content.indexOf(needle, searchFrom);
		if (idx === -1) break;
		for (let i = countedUpTo; i < idx; i++) {
			if (content[i] === "\n") currentLine++;
		}
		countedUpTo = idx;
		lineNumbers.push(currentLine);
		searchFrom = idx + needle.length;
	}
	return lineNumbers;
}

function tokenizeForSimilarity(line: string): Set<string> {
	const tokens = line.toLowerCase().match(/[a-z0-9_]+/g);
	return new Set(tokens ?? []);
}

function lineSimilarity(a: string, b: string): number {
	const ta = a.trim();
	const tb = b.trim();
	if (!ta || !tb) return 0;
	if (ta === tb) return 1;
	if (tb.includes(ta) || ta.includes(tb)) {
		return Math.min(ta.length, tb.length) / Math.max(ta.length, tb.length);
	}
	const setA = tokenizeForSimilarity(ta);
	const setB = tokenizeForSimilarity(tb);
	if (setA.size === 0 || setB.size === 0) return 0;
	let shared = 0;
	for (const tok of setA) {
		if (setB.has(tok)) shared++;
	}
	return shared / (setA.size + setB.size - shared);
}

function formatHintSnippet(
	fileLines: string[],
	startZero: number,
	endExclusiveZero: number,
	note?: string,
): string {
	const clampedStart = Math.max(0, startZero);
	const clampedEnd = Math.min(
		fileLines.length,
		clampedStart + MAX_CLOSEST_HINT_LINES,
		endExclusiveZero,
	);
	const rendered: string[] = [];
	let totalChars = 0;
	for (let i = clampedStart; i < clampedEnd; i++) {
		const lineStr = `L${i + 1}: ${fileLines[i]}`;
		if (
			rendered.length > 0 &&
			totalChars + lineStr.length + 1 > MAX_CLOSEST_HINT_CHARS
		) {
			break;
		}
		rendered.push(lineStr);
		totalChars += lineStr.length + 1;
	}
	const headerSuffix = note ? ` (${note})` : "";
	const rangeLabel =
		rendered.length > 1
			? `lines ${clampedStart + 1}-${clampedStart + rendered.length}`
			: `line ${clampedStart + 1}`;
	return `Closest match in file (${rangeLabel}${headerSuffix}):\n${rendered.join("\n")}`;
}

/**
 * Finds the closest matching lines in `content` when an exact `old_text` match fails.
 * Pass 1 checks whitespace-trimmed exact line sequences (catches indentation mismatches);
 * Pass 2 falls back to token/substring similarity over non-empty needle lines.
 */
function findClosestMatchHint(
	content: string,
	needle: string,
): string | undefined {
	const fileLines = content.split(/\r\n|\n/);
	const needleLines = needle.split(/\r\n|\n/);
	const trimmedNeedle = needleLines.map((l) => l.trim());
	const nonEmptyNeedle = trimmedNeedle.filter((l) => l.length > 0);
	if (fileLines.length === 0 || nonEmptyNeedle.length === 0) {
		return undefined;
	}

	// Pass 1: exact trimmed line-sequence match (indentation/trailing-whitespace mismatch).
	if (needleLines.length <= fileLines.length) {
		for (let i = 0; i <= fileLines.length - needleLines.length; i++) {
			let allMatch = true;
			for (let j = 0; j < needleLines.length; j++) {
				if (fileLines[i + j].trim() !== trimmedNeedle[j]) {
					allMatch = false;
					break;
				}
			}
			if (allMatch) {
				return formatHintSnippet(
					fileLines,
					i,
					i + needleLines.length,
					"indentation/whitespace differs",
				);
			}
		}
	}

	// Pass 2: anchor on up to 3 distinctive non-empty lines from needle and score windows.
	const anchor = nonEmptyNeedle.reduce(
		(best, cur) => (cur.length > best.length ? cur : best),
		nonEmptyNeedle[0],
	);
	const sampleNeedles = nonEmptyNeedle.slice(0, 4);
	let bestScore = 0;
	let bestStart = -1;
	const windowLen = Math.min(MAX_CLOSEST_HINT_LINES, Math.max(1, needleLines.length));

	for (let i = 0; i < fileLines.length; i++) {
		const anchorScore = lineSimilarity(anchor, fileLines[i]);
		if (anchorScore < 0.25) continue;
		const winStart = Math.max(0, i - Math.floor(windowLen / 2));
		const winEnd = Math.min(fileLines.length, winStart + windowLen);
		let sum = 0;
		for (const nl of sampleNeedles) {
			let bestLine = 0;
			for (let k = winStart; k < winEnd; k++) {
				const s = lineSimilarity(nl, fileLines[k]);
				if (s > bestLine) bestLine = s;
			}
			sum += bestLine;
		}
		const avgScore = sum / sampleNeedles.length;
		if (avgScore > bestScore) {
			bestScore = avgScore;
			bestStart = winStart;
		}
	}

	if (bestStart === -1 || bestScore < MIN_SIMILARITY_HINT_SCORE) {
		return undefined;
	}
	return formatHintSnippet(
		fileLines,
		Math.max(0, bestStart - 1),
		bestStart + windowLen + 1,
	);
}

// Reads produced via readline strip "\r", so models emit LF-only text even
// for CRLF files; edits must be normalized to the file's own EOL (see
// ./line-endings) or they create mixed line endings and break subsequent
// exact-match replacements.

function createLineDiff(
	oldContent: string,
	newContent: string,
	maxLines: number,
): string {
	const oldLines = oldContent.split(/\r\n|\n/);
	const newLines = newContent.split(/\r\n|\n/);

	// Trim the common prefix and suffix so only the changed region is emitted;
	// a naive positional compare would mispair every line after an edit that
	// changes the line count.
	let start = 0;
	while (
		start < oldLines.length &&
		start < newLines.length &&
		oldLines[start] === newLines[start]
	) {
		start++;
	}
	let oldEnd = oldLines.length;
	let newEnd = newLines.length;
	while (
		oldEnd > start &&
		newEnd > start &&
		oldLines[oldEnd - 1] === newLines[newEnd - 1]
	) {
		oldEnd--;
		newEnd--;
	}

	// Split the line budget between removals and additions so neither side is
	// silently dropped when the other alone would exhaust maxLines.
	const removedCount = oldEnd - start;
	const addedCount = newEnd - start;
	let removedBudget = removedCount;
	let addedBudget = addedCount;
	if (removedCount + addedCount > maxLines) {
		removedBudget = Math.min(
			removedCount,
			Math.max(Math.ceil(maxLines / 2), maxLines - addedCount),
		);
		addedBudget = Math.min(addedCount, maxLines - removedBudget);
	}

	const out: string[] = ["```diff"];
	for (let i = start; i < start + removedBudget; i++) {
		out.push(`-${i + 1}: ${oldLines[i]}`);
	}
	for (let i = start; i < start + addedBudget; i++) {
		out.push(`+${i + 1}: ${newLines[i]}`);
	}

	const omittedRemoved = removedCount - removedBudget;
	const omittedAdded = addedCount - addedBudget;
	if (omittedRemoved > 0 || omittedAdded > 0) {
		out.push(
			`... diff truncated (${omittedRemoved} more removed, ${omittedAdded} more added lines) ...`,
		);
	}

	out.push("```");
	return out.join("\n");
}

async function createFile(
	filePath: string,
	fileText: string,
	encoding: BufferEncoding,
): Promise<string> {
	await fs.mkdir(path.dirname(filePath), { recursive: true });
	await fs.writeFile(filePath, normalizeNewFileLineEndings(fileText), {
		encoding,
	});
	return `File created successfully at: ${filePath}`;
}

async function fileExists(filePath: string): Promise<boolean> {
	try {
		await fs.access(filePath);
		return true;
	} catch {
		return false;
	}
}

async function replaceInFile(
	filePath: string,
	oldStr: string,
	newStr: string | null | undefined,
	encoding: BufferEncoding,
	maxDiffLines: number,
	replaceAll = false,
): Promise<string> {
	const content = await fs.readFile(filePath, encoding);
	const eol = detectLineEnding(content);
	const normalizedOldStr = normalizeLineEndings(oldStr, eol);
	const normalizedNewStr = normalizeLineEndings(newStr ?? "", eol);
	if (normalizedOldStr === normalizedNewStr) {
		throw new Error(
			`No replacement performed: \`old_text\` and \`new_text\` are identical in ${filePath}. Provide a different \`new_text\` that actually modifies the code.`,
		);
	}
	const occurrences = countOccurrences(content, normalizedOldStr);

	if (occurrences === 0) {
		const hint = findClosestMatchHint(content, normalizedOldStr);
		const hintSuffix = hint ? `\n${hint}` : "";
		throw new Error(
			`No replacement performed: text not found in ${filePath}.${hintSuffix}`,
		);
	}

	if (occurrences > 1 && !replaceAll) {
		const matchLines = findOccurrenceLines(content, normalizedOldStr);
		const linesNote =
			matchLines.length > 0
				? ` Matches at line(s) ${matchLines.join(", ")}${occurrences > matchLines.length ? ", ..." : ""}. Add surrounding context or set replace_all=true.`
				: " Add surrounding context or set replace_all=true.";
		throw new Error(
			`No replacement performed: multiple occurrences of text found in ${filePath}.${linesNote}`,
		);
	}

	// Avoid String.replace "$"-sequence expansion ($&, $', $`, $$, $n).
	const updated = replaceAll
		? content.split(normalizedOldStr).join(normalizedNewStr)
		: content.replace(normalizedOldStr, () => normalizedNewStr);
	await fs.writeFile(filePath, updated, { encoding });

	const diff = createLineDiff(content, updated, maxDiffLines);
	const countSuffix =
		replaceAll && occurrences > 1
			? ` (replaced ${occurrences} occurrences)`
			: "";
	return `Edited ${filePath}${countSuffix}\n${diff}`;
}

async function insertInFile(
	filePath: string,
	insertLineOneBased: number,
	newStr: string,
	encoding: BufferEncoding,
): Promise<string> {
	const content = await fs.readFile(filePath, encoding);
	const eol = detectLineEnding(content);
	const lines = content.split(/\r\n|\n/);
	const maxBoundaryLine = lines.length + 1;

	if (insertLineOneBased < 1 || insertLineOneBased > maxBoundaryLine) {
		throw new Error(
			`Invalid insert_line: ${insertLineOneBased}. insert_line must be a positive one-based boundary line in the range 1-${maxBoundaryLine}. Use ${maxBoundaryLine} to append at EOF.`,
		);
	}

	const insertLine = insertLineOneBased - 1;
	lines.splice(insertLine, 0, ...newStr.split(/\r\n|\n/));
	await fs.writeFile(filePath, lines.join(eol), { encoding });

	return `Inserted content at line ${insertLineOneBased} in ${filePath}.`;
}

/**
 * Create an editor executor using Node.js fs module
 */
export function createEditorExecutor(
	options: EditorExecutorOptions = {},
): EditorExecutor {
	const {
		encoding = "utf-8",
		restrictToCwd = true,
		maxDiffLines = 200,
	} = options;

	return async (
		input: EditFileInput,
		cwd: string,
		_context: AgentToolContext,
	): Promise<string> => {
		const filePath = resolveFilePath(cwd, input.path, restrictToCwd);

		if (input.insert_line != null) {
			return insertInFile(
				filePath,
				input.insert_line, // One-based index
				input.new_text,
				encoding,
			);
		}

		if (!(await fileExists(filePath))) {
			return createFile(filePath, input.new_text, encoding);
		}
		if (input.old_text == null) {
			// Models that fill optional params with null hit this repeatedly and
			// tend to re-send the identical call; spell out the recovery so the
			// next call differs.
			throw new Error(
				`${filePath} already exists, but \`old_text\` was ${
					input.old_text === null ? "null" : "omitted"
				}. To edit an existing file, set \`old_text\` to the exact text in the file that \`new_text\` should replace (read the file first if needed). To insert instead, provide \`insert_line\`. Do not re-send this call unchanged.`,
			);
		}

		return replaceInFile(
			filePath,
			input.old_text,
			input.new_text,
			encoding,
			maxDiffLines,
			input.replace_all === true,
		);
	};
}
