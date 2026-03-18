import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const KeyInsightsSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  const insights = [
    {
      title: "Calibration is NOT the bottleneck",
      desc: "Tested 5+ distribution families. Global σ=0.011 is provably optimal. Point prediction quality is what matters.",
      icon: "🎯",
      delay: 40,
    },
    {
      title: "Local val ≠ Kaggle generalization",
      desc: "EXP-037 had worse local NLL (3.884) but best Kaggle (3.793). Ensembles reduce variance on unseen data.",
      icon: "🔀",
      delay: 80,
    },
    {
      title: "Mu-weighting: -0.097 NLL per model",
      desc: "Weighting hard samples (high error rate) by 2-3x. Single biggest improvement. Orthogonal to ensemble effects.",
      icon: "⚖️",
      delay: 120,
    },
    {
      title: "Techniques can catastrophically interfere",
      desc: "Mu-weight (-0.097) + multi-anchor (-0.077) combined = +0.689 worse! Always validate combinations.",
      icon: "💥",
      delay: 160,
    },
  ];

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 60% 40%, #151030 0%, ${colors.bg} 70%)`,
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
        Discoveries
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
        Key <span style={{ color: colors.accentWarm }}>Insights</span>
      </h2>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
        {insights.map((insight, i) => {
          const s = spring({ frame: frame - insight.delay, fps, config: { damping: 15, stiffness: 45, mass: 0.8 } });
          const isWarning = i === 3;
          return (
            <div
              key={i}
              style={{
                opacity: s,
                transform: `translateY(${interpolate(s, [0, 1], [40, 0])}px)`,
                background: isWarning ? "rgba(248, 113, 113, 0.05)" : colors.bgCard,
                border: `1px solid ${isWarning ? "rgba(248, 113, 113, 0.2)" : colors.border}`,
                borderRadius: 20,
                padding: "32px 36px",
                display: "flex",
                flexDirection: "column",
                gap: 12,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                <div style={{ fontSize: 36 }}>{insight.icon}</div>
                <div
                  style={{
                    fontFamily: fonts.heading,
                    fontSize: 22,
                    fontWeight: 700,
                    color: isWarning ? colors.danger : colors.text,
                    lineHeight: 1.3,
                  }}
                >
                  {insight.title}
                </div>
              </div>
              <div
                style={{
                  fontFamily: fonts.body,
                  fontSize: 18,
                  color: colors.textMuted,
                  lineHeight: 1.6,
                  paddingLeft: 52,
                }}
              >
                {insight.desc}
              </div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
