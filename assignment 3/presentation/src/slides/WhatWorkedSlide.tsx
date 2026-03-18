import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const WhatWorkedSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  const worked = [
    { label: "Delta prediction", detail: "Predict relative change, not absolute", delay: 30 },
    { label: "Huber loss (δ=0.02)", detail: "Robust to heavy-tailed errors", delay: 50 },
    { label: "Mu-weighting", detail: "Upweight hard samples 2-3x", delay: 70 },
    { label: "10-seed ensemble", detail: "Reduce variance on unseen data", delay: 90 },
    { label: "Global σ=0.011", detail: "Provably optimal calibration", delay: 110 },
  ];

  const failed = [
    { label: "Transformers", detail: "CNN better on short sequences", delay: 140 },
    { label: "Per-learner sigma", detail: "Overfits with 12 types", delay: 155 },
    { label: "Foundation models", detail: "Chronos, LC-PFN add no value", delay: 170 },
    { label: "NLL training", detail: "Sigma inflation, worse predictions", delay: 185 },
    { label: "Diverse ensembles", detail: "Homogeneous beats diverse", delay: 200 },
  ];

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 40% 60%, #0a1a20 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "column",
        padding: "50px 100px",
      }}
    >
      <div
        style={{
          opacity: titleSpring,
          fontFamily: fonts.mono,
          fontSize: 18,
          color: colors.primary,
          textTransform: "uppercase",
          letterSpacing: "0.15em",
          marginBottom: 12,
        }}
      >
        Lessons
      </div>
      <h2
        style={{
          opacity: titleSpring,
          transform: `translateY(${interpolate(titleSpring, [0, 1], [30, 0])}px)`,
          fontFamily: fonts.heading,
          fontSize: 52,
          fontWeight: 800,
          margin: "0 0 40px 0",
        }}
      >
        What <span style={{ color: colors.accent }}>Worked</span> vs What{" "}
        <span style={{ color: colors.danger }}>Didn't</span>
      </h2>

      <div style={{ display: "flex", gap: 40, flex: 1 }}>
        {/* What worked */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 16 }}>
          <div
            style={{
              fontFamily: fonts.heading,
              fontSize: 20,
              fontWeight: 700,
              color: colors.accent,
              marginBottom: 8,
              display: "flex",
              alignItems: "center",
              gap: 10,
            }}
          >
            <div
              style={{
                width: 32,
                height: 32,
                borderRadius: 8,
                background: "rgba(52, 211, 153, 0.15)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: 18,
              }}
            >
              ✓
            </div>
            Techniques that improved score
          </div>
          {worked.map((item, i) => {
            const s = spring({ frame: frame - item.delay, fps, config: { damping: 18, stiffness: 55, mass: 0.7 } });
            return (
              <div
                key={i}
                style={{
                  opacity: s,
                  transform: `translateX(${interpolate(s, [0, 1], [-40, 0])}px)`,
                  background: "rgba(52, 211, 153, 0.04)",
                  border: "1px solid rgba(52, 211, 153, 0.12)",
                  borderRadius: 14,
                  padding: "18px 24px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <div style={{ fontFamily: fonts.heading, fontSize: 20, fontWeight: 700, color: colors.text }}>
                  {item.label}
                </div>
                <div style={{ fontFamily: fonts.body, fontSize: 16, color: colors.textMuted, textAlign: "right" }}>
                  {item.detail}
                </div>
              </div>
            );
          })}
        </div>

        {/* Divider */}
        <div style={{ width: 1, background: colors.border }} />

        {/* What didn't */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 16 }}>
          <div
            style={{
              fontFamily: fonts.heading,
              fontSize: 20,
              fontWeight: 700,
              color: colors.danger,
              marginBottom: 8,
              display: "flex",
              alignItems: "center",
              gap: 10,
            }}
          >
            <div
              style={{
                width: 32,
                height: 32,
                borderRadius: 8,
                background: "rgba(248, 113, 113, 0.15)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: 18,
              }}
            >
              ✗
            </div>
            Approaches that failed
          </div>
          {failed.map((item, i) => {
            const s = spring({ frame: frame - item.delay, fps, config: { damping: 18, stiffness: 55, mass: 0.7 } });
            return (
              <div
                key={i}
                style={{
                  opacity: s,
                  transform: `translateX(${interpolate(s, [0, 1], [40, 0])}px)`,
                  background: "rgba(248, 113, 113, 0.04)",
                  border: "1px solid rgba(248, 113, 113, 0.12)",
                  borderRadius: 14,
                  padding: "18px 24px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <div style={{ fontFamily: fonts.heading, fontSize: 20, fontWeight: 700, color: colors.text }}>
                  {item.label}
                </div>
                <div style={{ fontFamily: fonts.body, fontSize: 16, color: colors.textMuted, textAlign: "right" }}>
                  {item.detail}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </AbsoluteFill>
  );
};
