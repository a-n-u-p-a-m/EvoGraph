import type { CitationRefDTO, GraphNodeDTO } from "@/lib/api";

export type InlineToken =
  | { kind: "text"; value: string }
  | { kind: "bold"; value: string }
  | { kind: "code"; value: string }
  | { kind: "citation"; index: number };

export function tokenizeInlineMarkdown(text: string): InlineToken[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g);
  const tokens: InlineToken[] = [];
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      tokens.push({ kind: "bold", value: part.slice(2, -2) });
    } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      tokens.push({ kind: "code", value: part.slice(1, -1) });
    } else {
      const m = /^\[(\d+)\]$/.exec(part);
      if (m) {
        tokens.push({ kind: "citation", index: Number(m[1]) });
      } else {
        tokens.push({ kind: "text", value: part });
      }
    }
  }
  return tokens;
}

export interface ParsedMarkdownTable {
  headers: string[];
  rows: string[][];
}

export function parseMarkdownTable(lines: string[]): ParsedMarkdownTable | null {
  if (lines.length < 2) return null;
  const parseRow = (row: string) =>
    row
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());
  const headers = parseRow(lines[0]);
  const rows = lines.slice(2).map(parseRow);
  return { headers, rows };
}

export function buildMarkdownExport(params: {
  query: string;
  strategy: string;
  groundingScore: number;
  answer: string;
}): string {
  return (
    `# EvoGraph Research Synthesis\n\n` +
    `**Query:** ${params.query}\n` +
    `**Strategy:** ${params.strategy}\n` +
    `**Grounding Score:** ${(params.groundingScore * 100).toFixed(1)}%\n\n` +
    `${params.answer}\n`
  );
}

export function buildBibtexExport(
  citations: CitationRefDTO[],
  nodes: GraphNodeDTO[] = [],
): string {
  const seen = new Set<string>();
  const entries: string[] = [];
  for (const c of citations) {
    const key = (c.source_paper || c.entity_id).replace(/[^a-zA-Z0-9_]/g, "_");
    if (seen.has(key)) continue;
    seen.add(key);
    const node = nodes.find((n) => n.id === c.entity_id);
    entries.push(
      `@article{${key},\n` +
        `  title = {${node?.name ?? c.entity_id}},\n` +
        `  year = {${node?.year ?? 2024}},\n` +
        `  note = {EvoGraph grounded entity: ${c.entity_id}}\n` +
        `}`,
    );
  }
  return entries.join("\n\n") + (entries.length > 0 ? "\n" : "");
}
