import { describe, expect, it } from "vitest";
import {
  buildBibtexExport,
  buildMarkdownExport,
  parseMarkdownTable,
  tokenizeInlineMarkdown,
} from "@/lib/markdown";

describe("EvoGraph Markdown & Citation Utilities", () => {
  it("tokenizes bold text, inline code, and numbered citation chips", () => {
    const tokens = tokenizeInlineMarkdown(
      "**Causal GNNs** (`+12.4%`) refute GNN Explainer [1] and adapt Do-Calculus [2].",
    );
    expect(tokens).toEqual([
      { kind: "bold", value: "Causal GNNs" },
      { kind: "text", value: " (" },
      { kind: "code", value: "+12.4%" },
      { kind: "text", value: ") refute GNN Explainer " },
      { kind: "citation", index: 1 },
      { kind: "text", value: " and adapt Do-Calculus " },
      { kind: "citation", index: 2 },
      { kind: "text", value: "." },
    ]);
  });

  it("parses empirical Markdown comparison tables cleanly", () => {
    const parsed = parseMarkdownTable([
      "| Method / Concept | Benchmark | Metric | Finding |",
      "|---|---|---|---|",
      "| **CAL** [1] | MNIST-75sp | OOD Gain (`+12.4%`) | Removes shortcut subgraphs. |",
      "| **GIN** [2] | COLLAB | Accuracy (`+8.6%`) | Matches 1-WL power. |",
    ]);
    expect(parsed).not.toBeNull();
    expect(parsed?.headers).toEqual(["Method / Concept", "Benchmark", "Metric", "Finding"]);
    expect(parsed?.rows).toHaveLength(2);
    expect(parsed?.rows[0][0]).toBe("**CAL** [1]");
    expect(parseMarkdownTable(["not a table"])).toBeNull();
  });

  it("formats Markdown and deduplicated BibTeX citation exports", () => {
    const md = buildMarkdownExport({
      query: "How does Activation Patching bridge to Causal Abstraction?",
      strategy: "bridge_aware",
      groundingScore: 0.964,
      answer: "### Direct Synthesis\nFluent grounded answer [1].",
    });
    expect(md).toContain("**Grounding Score:** 96.4%");
    expect(md).toContain("### Direct Synthesis");

    const bib = buildBibtexExport(
      [
        { entity_id: "activation_patching", source_paper: "mi_04_activation_patching_2022" },
        { entity_id: "activation_patching", source_paper: "mi_04_activation_patching_2022" },
        { entity_id: "causal_abstraction", source_paper: "cai_05_causal_abstraction_2021" },
      ],
      [
        {
          id: "activation_patching",
          name: "Activation Patching",
          entity_type: "method",
          domain: "mechanistic_interpretability",
          description: "",
          year: 2022,
          is_articulation: false,
          component_id: 0,
          source_papers: ["mi_04_activation_patching_2022"],
        },
      ],
    );
    expect(bib.match(/@article\{/g)?.length).toBe(2);
    expect(bib).toContain("title = {Activation Patching}");
    expect(bib).toContain("year = {2022}");
  });
});
