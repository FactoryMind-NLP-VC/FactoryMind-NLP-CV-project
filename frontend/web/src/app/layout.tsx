import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FactoryMind v2 — Multimodal Quality Investigation Platform",
  description:
    "Unified Computer Vision, Time-Series SPC, Bilingual NLP, Hybrid RAG & Tool-Using Investigation Agent",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b14] text-slate-100 antialiased selection:bg-sky-500/30 selection:text-sky-100">
        {children}
      </body>
    </html>
  );
}
