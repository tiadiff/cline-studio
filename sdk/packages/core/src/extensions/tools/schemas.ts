/**
 * Zod Schemas for Default Tool Inputs
 *
 * These schemas define the input structure for each default tool
 * and are used for both validation and JSON Schema generation.
 */

import { z } from "zod";

export const INPUT_ARG_CHAR_LIMIT = 6000;

/**
 * Schema for read tool input
 */
const AbsolutePath = z
	.string()
	.describe("Absolute or workspace-relative file path");

export const ReadFileLineRangeSchema = z
	.object({
		// Models sometimes emit line numbers as strings; coerce so a `"3"` does not
		// reject the whole tool call. The advertised JSON Schema is unaffected.
		start_line: z.coerce
			.number()
			.int()
			.positive()
			.nullable()
			.optional()
			.describe("Optional 1-based start line"),
		end_line: z.coerce
			.number()
			.int()
			.positive()
			.nullable()
			.optional()
			.describe("Optional 1-based inclusive end line"),
	})
	.describe("Optional 1-based line range");

export const ReadFileRequestSchema = z
	.object({
		path: AbsolutePath,
		start_line: ReadFileLineRangeSchema.shape.start_line,
		end_line: ReadFileLineRangeSchema.shape.end_line,
	})
	.describe("File entry with path and optional 1-based start_line/end_line");

/**
 * Schema for read_files tool input
 */
export const ReadFilesInputSchema = z.object({
	files: z
		.array(ReadFileRequestSchema)
		.describe(
			"Files to read; put optional start_line/end_line on the same object as path",
		),
});

const ReadFileRangeAliasFields = {
	start_line: ReadFileLineRangeSchema.shape.start_line,
	end_line: ReadFileLineRangeSchema.shape.end_line,
};

/**
 * Tolerant per-entry schema for read requests. Some models emit the path
 * under `file_path`/`filePath` instead of `path`; normalize those aliases to
 * the canonical shape so downstream code only ever sees `path`.
 */
const LooseReadFileRequestSchema = z.union([
	ReadFileRequestSchema,
	z
		.object({ file_path: AbsolutePath, ...ReadFileRangeAliasFields })
		.transform(({ file_path, ...rest }) => ({ path: file_path, ...rest })),
	z
		.object({ filePath: AbsolutePath, ...ReadFileRangeAliasFields })
		.transform(({ filePath, ...rest }) => ({ path: filePath, ...rest })),
]);

/**
 * Union schema for read_files tool input, allowing either a single string, an array of strings, or the full object schema
 */
export const ReadFilesInputUnionSchema = z.union([
	ReadFilesInputSchema,
	LooseReadFileRequestSchema,
	z.array(LooseReadFileRequestSchema),
	z.array(z.string()),
	z.string(),
	z.object({
		files: z.array(z.union([AbsolutePath, LooseReadFileRequestSchema])),
	}),
	z.object({ files: LooseReadFileRequestSchema }),
	z.object({ files: AbsolutePath }),
	z.object({ file_paths: z.array(AbsolutePath) }),
	z.object({ file_paths: z.string() }),
	z.object({
		paths: z.array(z.union([AbsolutePath, LooseReadFileRequestSchema])),
	}),
	z.object({ paths: LooseReadFileRequestSchema }),
	z.object({ paths: z.string() }),
]);

/**
 * Schema for search_codebase tool input
 */
export const SearchCodebaseInputSchema = z.object({
	queries: z.array(z.string()).describe("Regex queries to search"),
	path: z
		.string()
		.nullable()
		.optional()
		.describe("Optional subdirectory or file path (relative or absolute)"),
	glob: z
		.string()
		.nullable()
		.optional()
		.describe("Optional file glob filter (e.g. '*.ts', '*.cs', '!*.test.ts')"),
});

/**
 * Union schema for search_codebase tool input, allowing either a single string, an array of strings, or the full object schema
 */
export const SearchCodebaseUnionInputSchema = z.union([
	SearchCodebaseInputSchema,
	z.array(z.string()),
	z.string(),
	z.object({
		queries: z.string(),
		path: SearchCodebaseInputSchema.shape.path,
		glob: SearchCodebaseInputSchema.shape.glob,
	}),
]);

const CommandInputSchema = z
	.string()
	.describe(`Non-interactive command (max ${INPUT_ARG_CHAR_LIMIT * 2} chars)`);

export const StructuredCommandInputSchema = z.object({
	command: z.string().min(1).describe("Executable path or name"),
	args: z.array(z.string()).optional().describe("Argv list"),
});

export const StructuredCommandEntrySchema = z.union([
	CommandInputSchema,
	StructuredCommandInputSchema,
]);

const CommandCwdSchema = z
	.preprocess(
		(value) => (value === null ? undefined : value),
		z.string().optional(),
	)
	.describe("Optional working directory (relative to workspace or absolute)");

export const RunCommandsInputSchema = z.object({
	commands: z
		.array(CommandInputSchema)
		// Advertised to the model as minItems: 1. The lenient union below still
		// accepts an empty list so the normalizer can reject it with one clear
		// message instead of a union error.
		.min(1)
		.describe("Shell commands to run"),
	cwd: CommandCwdSchema,
});

const StructuredCommandsInputSchema = z.object({
	commands: z.array(StructuredCommandEntrySchema),
	cwd: CommandCwdSchema,
});

/**
 * Union schema for run_commands tool input. More flexible.
 */
export const RunCommandsInputUnionSchema = z.union([
	RunCommandsInputSchema,
	StructuredCommandsInputSchema,
	z.object({ commands: StructuredCommandEntrySchema, cwd: CommandCwdSchema }),
	z.array(StructuredCommandInputSchema),
	StructuredCommandInputSchema,
	z.object({ command: CommandInputSchema, cwd: CommandCwdSchema }),
	z.object({ cmd: CommandInputSchema, cwd: CommandCwdSchema }),
	z.array(z.string()),
	z.string(),
]);

/**
 * Schema for a single web fetch request
 */
export const WebFetchRequestSchema = z.object({
	url: z.string().describe("Direct URL to fetch"),
	prompt: z
		.string()
		.optional()
		.describe(
			"Optional note (raw text + resolved links are always returned; never re-fetch the same URL with a different prompt)",
		),
});

/**
 * Schema for fetch_web_content tool input
 */
export const FetchWebContentInputSchema = z.object({
	requests: z.array(WebFetchRequestSchema).describe("Fetch requests"),
});

/**
 * Schema for editor tool input
 */
export const EditFileInputSchema = z
	.object({
		path: z.string().min(1).describe("Target file path"),
		// Advertise old_text as a plain string: when the schema allows null, some
		// models send null instead of the real text for replacement edits. Other
		// models send null for optionals they aren't using, so null is still
		// accepted at runtime and treated as omitted.
		old_text: z
			.preprocess(
				(value) => (value === null ? undefined : value),
				z.string().optional(),
			)
			.describe(
				`Exact text to replace (unique unless replace_all=true; omit to create or use insert_line; <=${INPUT_ARG_CHAR_LIMIT} chars)`,
			),
		new_text: z
			.string()
			.describe(
				`Replacement, inserted, or new-file content (<=${INPUT_ARG_CHAR_LIMIT} chars)`,
			),
		// See start_line above: coerced so a stringified line number still applies.
		insert_line: z.coerce
			.number()
			.int()
			.nullable()
			.optional()
			.describe(
				"Optional 1-based line to insert new_text before (line_count+1 appends at EOF)",
			),
		replace_all: z
			.preprocess(
				(value) => (value === null ? undefined : value),
				z.boolean().optional(),
			)
			.describe("Replace all occurrences of old_text (default false)"),
	})
	.describe(
		"Edit, create, or insert in a text file; split large edits into small calls",
	);

/**
 * Schema for apply_patch tool input
 */
export const ApplyPatchInputSchema = z
	.object({
		input: z
			.string()
			.min(1)
			.describe("Freeform patch payload (*** Begin Patch ... *** End Patch)"),
	})
	.describe("Apply canonical freeform patches to files in small chunks");
export const ApplyPatchInputUnionSchema = z.union([
	ApplyPatchInputSchema,
	z.string(),
]);

/**
 * Schema for skills tool input
 */
export const SkillsInputSchema = z.object({
	skill: z.string().min(1).describe("Skill name"),
	args: z.string().nullable().optional().describe("Optional skill arguments"),
});

/**
 * Schema for ask_followup_question tool input
 */
export const AskQuestionInputSchema = z.object({
	question: z.string().min(1).describe("Single question for the user"),
	options: z
		.array(z.string().min(1))
		.min(2)
		.max(5)
		.describe("2-5 selectable answer options"),
});

export const SubmitInputSchema = z.object({
	summary: z
		.string()
		.min(10)
		.describe(
			"Summarization of the investigation, steps taken, and resolution status to submit at the end of the session. Before submitting, re-read the task requirements together with any provided tests or assertions, and confirm from your own tool output — not from assumption — that your solution produces the expected results at the expected file locations.",
		),
	verified: z
		.boolean()
		.describe(
			`Have you verified that the issue is resolved to the best of your knowledge, including updating and creating all the requested files and items? 'True' if you have completed the investigation and gathered concrete evidence that every requirement is met.\n'False' if you have done all you can but cannot resolve the issue or if you are stuck and cannot proceed further.\nIMPORTANT: verify by EXECUTION, not by assumption. Before setting 'true' you must have observed evidence in this session that your solution works:\n- If the task provides or references specific tests, run those exact test(s) and include the passing output in your reasoning. If they still fail, revise and re-run.\n- If no tests are provided, construct your own check: actually run the program, script, or command you produced; confirm every required output file exists at the exact path requested; and confirm its contents match the required format, data types, and values. Read the output back as evidence.\nPhrases like "assume it works", "should be correct", or "probably fine" are NOT verification. Do NOT set 'true' unless your tool output shows the requirements are met; if you cannot obtain such evidence, set 'false'.`,
		),
});

// =============================================================================
// Type Definitions (derived from Zod schemas)
// =============================================================================

/**
 * Input for a single file read request
 */
export type ReadFileRequest = z.infer<typeof ReadFileRequestSchema>;

/**
 * Input for the read_files tool
 */
export type ReadFilesInput = z.infer<typeof ReadFilesInputSchema>;

/**
 * Input for the search_codebase tool
 */
export type SearchCodebaseInput = z.infer<typeof SearchCodebaseInputSchema>;

/**
 * Input for the run_commands tool
 */
export type RunCommandsInput = z.infer<typeof RunCommandsInputSchema>;
export type StructuredCommandInput = z.infer<
	typeof StructuredCommandInputSchema
>;

/**
 * Web fetch request parameters
 */
export type WebFetchRequest = z.infer<typeof WebFetchRequestSchema>;

/**
 * Input for the fetch_web_content tool
 */
export type FetchWebContentInput = z.infer<typeof FetchWebContentInputSchema>;

/**
 * Input for the editor tool
 */
export type EditFileInput = z.infer<typeof EditFileInputSchema>;

/**
 * Input for the apply_patch tool
 */
export type ApplyPatchInput = z.infer<typeof ApplyPatchInputSchema>;

/**
 * Input for the skills tool
 */
export type SkillsInput = z.infer<typeof SkillsInputSchema>;

/**
 * Input for the ask_followup_question tool
 */
export type AskQuestionInput = z.infer<typeof AskQuestionInputSchema>;

/**
 * Input for the submit and exit tool
 */
export type SubmitInput = z.infer<typeof SubmitInputSchema>;
