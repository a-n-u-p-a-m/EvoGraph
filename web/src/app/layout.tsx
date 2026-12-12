import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EvoGraph — Multi-Domain Research-Evolution GraphRAG",
  description:
    "Interactive WebGL Graph Explorer, Split-Pane Bridge-Aware Q&A, Live HITL Ingestion, and Telemetry Dashboard.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
