import * as fs from "fs/promises"
import * as vscode from "vscode"

export interface NormalizedSymbolNode {
	name: string
	kind: number
	startLine: number // 1-based
	endLine: number // 1-based
	children?: NormalizedSymbolNode[]
}

export interface NormalizedLocation {
	fsPath: string
	line: number // 1-based
	character: number // 1-based
}

function isDocumentSymbol(value: unknown): value is vscode.DocumentSymbol {
	return typeof value === "object" && value !== null && "range" in value && "selectionRange" in value && "name" in value
}

function normalizeDocumentSymbol(sym: vscode.DocumentSymbol): NormalizedSymbolNode {
	return {
		name: sym.name,
		kind: sym.kind,
		startLine: sym.range.start.line + 1,
		endLine: sym.range.end.line + 1,
		children: Array.isArray(sym.children) ? sym.children.map(normalizeDocumentSymbol) : undefined,
	}
}

function normalizeSymbolInformation(sym: vscode.SymbolInformation): NormalizedSymbolNode {
	return {
		name: sym.containerName ? `${sym.containerName}.${sym.name}` : sym.name,
		kind: sym.kind,
		startLine: sym.location.range.start.line + 1,
		endLine: sym.location.range.end.line + 1,
	}
}

function normalizeVscodeLocations(raw: unknown): NormalizedLocation[] {
	if (!raw) {
		return []
	}
	const list = Array.isArray(raw) ? raw : [raw]
	const out: NormalizedLocation[] = []
	for (const item of list) {
		if (!item || typeof item !== "object") {
			continue
		}
		const record = item as Record<string, unknown>
		// LocationLink shape ({ targetUri, targetSelectionRange, targetRange })
		if (record.targetUri && typeof record.targetUri === "object" && "fsPath" in (record.targetUri as object)) {
			const uri = record.targetUri as vscode.Uri
			const range = (record.targetSelectionRange ?? record.targetRange) as vscode.Range | undefined
			if (range) {
				out.push({
					fsPath: uri.fsPath,
					line: range.start.line + 1,
					character: range.start.character + 1,
				})
			}
			continue
		}
		// Location shape ({ uri, range })
		if (record.uri && typeof record.uri === "object" && "fsPath" in (record.uri as object) && record.range) {
			const uri = record.uri as vscode.Uri
			const range = record.range as vscode.Range
			out.push({
				fsPath: uri.fsPath,
				line: range.start.line + 1,
				character: range.start.character + 1,
			})
		}
	}
	return out
}

export async function readVscodeDocumentLines(filePath: string): Promise<string[]> {
	try {
		const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(filePath))
		return doc.getText().split(/\r\n|\n/)
	} catch {
		const text = await fs.readFile(filePath, "utf-8")
		return text.split(/\r\n|\n/)
	}
}

export async function getVscodeDocumentSymbols(filePath: string): Promise<NormalizedSymbolNode[]> {
	const uri = vscode.Uri.file(filePath)
	// Ensure document is loaded so language servers index it before responding.
	await vscode.workspace.openTextDocument(uri)
	const raw = await vscode.commands.executeCommand<Array<vscode.DocumentSymbol | vscode.SymbolInformation> | undefined>(
		"vscode.executeDocumentSymbolProvider",
		uri,
	)
	if (!Array.isArray(raw) || raw.length === 0) {
		return []
	}
	return raw.map((entry) => (isDocumentSymbol(entry) ? normalizeDocumentSymbol(entry) : normalizeSymbolInformation(entry)))
}

export async function getVscodeDefinitions(
	filePath: string,
	lineZeroBased: number,
	charZeroBased: number,
): Promise<NormalizedLocation[]> {
	const uri = vscode.Uri.file(filePath)
	await vscode.workspace.openTextDocument(uri)
	const pos = new vscode.Position(lineZeroBased, charZeroBased)
	const raw = await vscode.commands.executeCommand("vscode.executeDefinitionProvider", uri, pos)
	return normalizeVscodeLocations(raw)
}

export async function getVscodeReferences(
	filePath: string,
	lineZeroBased: number,
	charZeroBased: number,
): Promise<NormalizedLocation[]> {
	const uri = vscode.Uri.file(filePath)
	await vscode.workspace.openTextDocument(uri)
	const pos = new vscode.Position(lineZeroBased, charZeroBased)
	const raw = await vscode.commands.executeCommand("vscode.executeReferenceProvider", uri, pos)
	return normalizeVscodeLocations(raw)
}

export function getVscodeActiveEditorLine(expectedFilePath: string): number | undefined {
	try {
		const editor = vscode.window?.activeTextEditor
		if (!editor?.document?.uri?.fsPath) {
			return undefined
		}
		if (editor.document.uri.fsPath.toLowerCase() !== expectedFilePath.toLowerCase()) {
			return undefined
		}
		const line = editor.selection?.active?.line
		return typeof line === "number" && Number.isInteger(line) && line >= 0 ? line + 1 : undefined
	} catch {
		return undefined
	}
}
