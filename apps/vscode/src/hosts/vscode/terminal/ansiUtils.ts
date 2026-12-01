function ansiRegex({ onlyFirst = false } = {}) {
	// Valid string terminator sequences are BEL, ESC\, and 0x9c
	const ST = "(?:\\u0007|\\u001B\\u005C|\\u009C)"
	const pattern = [
		// Full OSC sequences (e.g. window titles with Windows paths/spaces/backslashes:
		// `\x1b]0;C:\Program Files\PowerShell\7\pwsh.exe\x1b\\`, hyperlinks, etc.).
		`(?:\\u001B\\]|\\u009D)[^\\u0007\\u001B\\u009C]*${ST}`,
		// Standard CSI / escape sequences
		`[\\u001B\\u009B][[\\]()#;?]*(?:(?:(?:(?:;[-a-zA-Z\\d\\/#&.:=?%@~_]+)*|[a-zA-Z\\d]+(?:;[-a-zA-Z\\d\\/#&.:=?%@~_]*)*)?${ST})|(?:(?:\\d{1,4}(?:;\\d{0,4})*)?[\\dA-PR-TZcf-nq-uy=><~]))`,
		// Orphaned ST terminator left behind by a truncated OSC sequence
		"\\u001B\\u005C",
	].join("|")

	return new RegExp(pattern, onlyFirst ? undefined : "g")
}

export function stripAnsi(string: string): string {
	return string.replace(ansiRegex(), "")
}
