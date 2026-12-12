"use client";

import { ChangeEvent, DragEvent, useEffect, useState } from "react";
import { Check, FileUp, Play, RefreshCw, RotateCcw, Upload, X } from "lucide-react";
import {
  fetchPendingHITL,
  PendingHITLThreadDTO,
  processQueuedIngestionNow,
  reviewHITL,
  rollbackLastMutation,
  submitIngestion,
  uploadPdfIngestion,
} from "@/lib/api";

const PIPELINE_STAGES = [
  "1. Parse PDF",
  "2. Extract Triplets",
  "3. Entity Resolution",
  "4. Conflict Check",
  "5. HITL Gate",
  "6. Commit & Tarjan",
] as const;

export default function IngestionHITL({
  onGraphUpdated,
}: {
  onGraphUpdated?: () => void;
}) {
  const [paperId, setPaperId] = useState("paper_custom_2026");
  const [title, setTitle] = useState("Causal Sparse Feature Circuits in Graph Transformers");
  const [domainHint, setDomainHint] = useState("cross_domain");
  const [year, setYear] = useState(2026);
  const [rawText, setRawText] = useState(
    "# Abstract\nWe unify Sparse Autoencoders with Causal GNNs via Do-Calculus interchange interventions.",
  );

  const [dragActive, setDragActive] = useState(false);
  const [uploadingPdf, setUploadingPdf] = useState(false);
  const [processingQueue, setProcessingQueue] = useState(false);
  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [submitStatus, setSubmitStatus] = useState<string | null>(null);
  const [threads, setThreads] = useState<PendingHITLThreadDTO[]>([]);
  const [rollbackMsg, setRollbackMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshQueue = async () => {
    try {
      const resp = await fetchPendingHITL();
      setThreads(resp.threads);
      if (resp.threads.length > 0) {
        setActiveStageIdx(4); // Paused at HITL Gate
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    void refreshQueue();
  }, []);

  const handleSubmit = async () => {
    setError(null);
    setSubmitStatus(null);
    setActiveStageIdx(1);
    try {
      const res = await submitIngestion({
        paper_id: paperId,
        title,
        domain_hint: domainHint,
        year,
        raw_text: rawText,
      });
      setActiveStageIdx(2);
      setSubmitStatus(
        `Queued job ${res.job_id} on Redis Streams (msg_id=${res.stream_message_id})`,
      );
      await refreshQueue();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handlePdfFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only .pdf research papers are supported for direct upload.");
      return;
    }
    setUploadingPdf(true);
    setError(null);
    setSubmitStatus(null);
    setActiveStageIdx(0);
    try {
      const res = await uploadPdfIngestion(file, domainHint, year);
      setActiveStageIdx(2);
      setSubmitStatus(
        `Parsed PDF "${file.name}" (${res.page_count} pages, ${res.extracted_chars.toLocaleString()} chars) → queued job ${res.job_id}`,
      );
      await refreshQueue();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploadingPdf(false);
    }
  };

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) void handlePdfFile(file);
  };

  const onDropPdf = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void handlePdfFile(file);
  };

  const handleProcessNow = async () => {
    setProcessingQueue(true);
    setError(null);
    try {
      const res = await processQueuedIngestionNow();
      setActiveStageIdx(5);
      setSubmitStatus(
        res.processed_jobs > 0
          ? `Processed ${res.processed_jobs} queued job(s): committed [${res.committed_nodes.join(", ")}] & extracted ${res.extracted_claims} quantitative claim(s).`
          : "No pending jobs in the ingestion queue.",
      );
      await refreshQueue();
      onGraphUpdated?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setProcessingQueue(false);
    }
  };

  const handleDecision = async (threadId: string, itemId: string, approved: boolean) => {
    setError(null);
    try {
      await reviewHITL(threadId, [{ item_id: itemId, approved }]);
      setActiveStageIdx(5);
      await refreshQueue();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleRollback = async () => {
    setError(null);
    setRollbackMsg(null);
    try {
      const res = await rollbackLastMutation();
      setRollbackMsg(`Rolled back ${res.undone_commands.length} command(s) via CommandManager.`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* 6-Stage Cold Path 1 Pipeline Stepper */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div className="card-title">
          <span>Cold Path 1 — Cyclic LangGraph Ingestion Pipeline</span>
          <button
            className="btn"
            style={{ fontSize: "0.76rem", padding: "6px 12px" }}
            disabled={processingQueue}
            onClick={() => void handleProcessNow()}
          >
            <Play size={13} /> {processingQueue ? "Processing..." : "Process Queued Jobs Now"}
          </button>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(6, minmax(110px, 1fr))",
            gap: 8,
          }}
        >
          {PIPELINE_STAGES.map((stage, idx) => {
            const isCurrent = idx === activeStageIdx;
            const isDone = idx < activeStageIdx;
            return (
              <div
                key={stage}
                style={{
                  padding: "8px 10px",
                  borderRadius: 8,
                  fontSize: "0.76rem",
                  fontWeight: 600,
                  textAlign: "center",
                  background: isCurrent
                    ? "rgba(56, 189, 248, 0.18)"
                    : isDone
                      ? "rgba(52, 211, 153, 0.14)"
                      : "var(--panel-elevated)",
                  border: isCurrent
                    ? "1px solid #38bdf8"
                    : isDone
                      ? "1px solid #34d399"
                      : "1px solid var(--border)",
                  color: isCurrent ? "#38bdf8" : isDone ? "#34d399" : "var(--muted)",
                }}
              >
                {stage}
              </div>
            );
          })}
        </div>
      </div>

      <div className="split-2">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="card-title">Enqueue Research Paper (PDF or Markdown)</div>

          {/* Drag-and-Drop PDF Upload Zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={onDropPdf}
            style={{
              border: dragActive ? "2px dashed #38bdf8" : "2px dashed var(--border)",
              background: dragActive ? "rgba(56, 189, 248, 0.08)" : "var(--panel-elevated)",
              borderRadius: 10,
              padding: 16,
              textAlign: "center",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 8,
            }}
          >
            <FileUp size={24} style={{ color: "#38bdf8" }} />
            <div style={{ fontSize: "0.84rem", fontWeight: 600 }}>
              {uploadingPdf
                ? "Parsing PDF via PyMuPDF..."
                : "Drag & drop an arXiv .pdf paper here"}
            </div>
            <label
              className="btn btn-secondary"
              style={{ cursor: "pointer", fontSize: "0.78rem", padding: "6px 12px" }}
            >
              Browse .pdf File
              <input
                type="file"
                accept=".pdf,application/pdf"
                onChange={onFileInputChange}
                style={{ display: "none" }}
              />
            </label>
          </div>

          <div className="split-2">
            <div>
              <label className="stat-label">Domain Hint</label>
              <select
                className="select"
                value={domainHint}
                onChange={(e) => setDomainHint(e.target.value)}
              >
                <option value="mechanistic_interpretability">Mechanistic Interpretability</option>
                <option value="graph_ml">GraphML</option>
                <option value="causal_ai">Causal AI</option>
                <option value="cross_domain">Cross-Domain</option>
              </select>
            </div>
            <div>
              <label className="stat-label">Year</label>
              <input
                className="input"
                type="number"
                value={year}
                onChange={(e) => setYear(Number(e.target.value))}
              />
            </div>
          </div>

          <label className="stat-label">Or Submit Raw Markdown Paper Text</label>
          <input
            className="input"
            value={paperId}
            onChange={(e) => setPaperId(e.target.value)}
            placeholder="Paper ID"
          />
          <input
            className="input"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Paper Title"
          />
          <textarea
            className="textarea"
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
          />

          <button className="btn" onClick={() => void handleSubmit()}>
            <Upload size={14} /> Submit Markdown to Redis Streams
          </button>

          {submitStatus && (
            <div className="badge badge-gml" style={{ padding: "8px 12px", borderRadius: 8 }}>
              {submitStatus}
            </div>
          )}
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="card-title">
            <span>Human-in-the-Loop (HITL) Review Queue ({threads.length})</span>
            <div style={{ display: "flex", gap: 8 }}>
              <button className="btn btn-secondary" onClick={() => void refreshQueue()}>
                <RefreshCw size={13} /> Refresh
              </button>
              <button className="btn btn-danger" onClick={() => void handleRollback()}>
                <RotateCcw size={13} /> Undo Last Commit
              </button>
            </div>
          </div>

          {error && <div style={{ color: "#fda4af", fontSize: "0.84rem" }}>{error}</div>}
          {rollbackMsg && <div style={{ color: "#34d399", fontSize: "0.84rem" }}>{rollbackMsg}</div>}

          {threads.length === 0 ? (
            <p style={{ color: "var(--muted)", fontSize: "0.86rem", lineHeight: 1.5 }}>
              No ingestion threads are currently paused in <code>awaiting_hitl</code>. When the
              LangGraph worker flags a borderline entity merge or claim conflict via Qwen3-30B-A3B,
              the PostgreSQL-checkpointed thread will appear here for approval or rejection.
            </p>
          ) : (
            threads.map((thread) => (
              <div
                key={thread.thread_id}
                style={{
                  background: "var(--panel-elevated)",
                  border: "1px solid var(--border)",
                  borderRadius: 10,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <div style={{ fontWeight: 600 }}>{thread.title}</div>
                <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                  Thread: <code>{thread.thread_id}</code> · Paper: <code>{thread.paper_id}</code>
                </div>
                {thread.pending_items.map((item) => (
                  <div
                    key={item.item_id}
                    style={{
                      borderTop: "1px solid var(--border)",
                      paddingTop: 8,
                      display: "flex",
                      flexDirection: "column",
                      gap: 6,
                    }}
                  >
                    <span className="badge badge-bridge">{item.kind}</span>
                    <p style={{ fontSize: "0.82rem" }}>{item.summary}</p>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        className="btn"
                        onClick={() => void handleDecision(thread.thread_id, item.item_id, true)}
                      >
                        <Check size={13} /> Approve
                      </button>
                      <button
                        className="btn btn-danger"
                        onClick={() => void handleDecision(thread.thread_id, item.item_id, false)}
                      >
                        <X size={13} /> Reject
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
