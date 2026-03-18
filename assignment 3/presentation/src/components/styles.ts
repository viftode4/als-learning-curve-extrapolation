import React from "react";

export const colors = {
  bg: "#0a0a0f",
  bgCard: "#12121a",
  bgCardHover: "#1a1a2e",
  primary: "#818cf8",
  primaryBright: "#a5b4fc",
  accent: "#34d399",
  accentWarm: "#fbbf24",
  danger: "#f87171",
  text: "#e2e8f0",
  textMuted: "#94a3b8",
  textDim: "#64748b",
  border: "#1e293b",
  gradient1: "#6366f1",
  gradient2: "#8b5cf6",
  gradient3: "#a855f7",
};

export const fonts = {
  heading: "'Inter', 'SF Pro Display', -apple-system, sans-serif",
  body: "'Inter', 'SF Pro Text', -apple-system, sans-serif",
  mono: "'JetBrains Mono', 'SF Mono', 'Fira Code', monospace",
};

export const slideBase: React.CSSProperties = {
  width: "100%",
  height: "100%",
  display: "flex",
  flexDirection: "column",
  justifyContent: "center",
  alignItems: "center",
  padding: "80px 120px",
  fontFamily: fonts.body,
  color: colors.text,
  position: "relative",
  overflow: "hidden",
};

export const heading: React.CSSProperties = {
  fontFamily: fonts.heading,
  fontSize: 72,
  fontWeight: 800,
  lineHeight: 1.1,
  letterSpacing: "-0.02em",
  margin: 0,
};

export const subheading: React.CSSProperties = {
  fontFamily: fonts.heading,
  fontSize: 36,
  fontWeight: 600,
  lineHeight: 1.3,
  color: colors.textMuted,
  margin: 0,
};

export const label: React.CSSProperties = {
  fontFamily: fonts.mono,
  fontSize: 18,
  fontWeight: 500,
  textTransform: "uppercase" as const,
  letterSpacing: "0.15em",
  color: colors.primary,
};

export const card: React.CSSProperties = {
  background: colors.bgCard,
  borderRadius: 20,
  border: `1px solid ${colors.border}`,
  padding: "32px 40px",
};
