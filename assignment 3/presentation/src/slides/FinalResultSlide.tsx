import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const FinalResultSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  // Architecture diagram elements
  const archDelay = 40;
  const archItems = [
    { label: "Learning\nCurve", icon: "📈", x: 80, delay: archDelay },
    { label: "Last 50\nAnchors", icon: "✂️", x: 280, delay: archDelay + 15 },
    { label: "ResNet\nCNN", icon: "🧠", x: 500, delay: archDelay + 30 },
    { label: "Delta\nPrediction", icon: "Δ", x: 720, delay: archDelay + 45 },
    { label: "Truncated\nGaussian", icon: "🔔", x: 940, delay: archDelay + 60 },
    { label: "1000-bin\nPMF", icon: "📊", x: 1160, delay: archDelay + 75 },
  ];

  // Model specs
  const specDelay = 180;
  const specs = [
    { label: "Architecture", value: "1D ResNet, 4 blocks, 64ch" },
    { label: "Loss", value: "Huber (δ=0.02) + mu-weighting" },
    { label: "Ensemble", value: "10 seeds, averaged" },
    { label: "Calibration", value: "Global σ = 0.011" },
    { label: "Training", value: "~3 min/model on T4 GPU" },
  ];

  // Final score animation
  const scoreDelay = 300;
  const scoreSpring = spring({ frame: frame - scoreDelay, fps, config: { damping: 10, stiffness: 30, mass: 1.2 } });
  const glowPulse = frame > scoreDelay + 30 ? Math.sin((frame - scoreDelay - 30) * 0.04) * 0.4 + 0.6 : 0;

  // Takeaway
  const takeawaySpring = spring({ frame: frame - 400, fps, config: { damping: 20, stiffness: 50, mass: 0.7 } });

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 50% 50%, #101030 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "column",
        padding: "40px 80px",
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
        Final Solution
      </div>
      <h2
        style={{
          opacity: titleSpring,
          transform: `translateY(${interpolate(titleSpring, [0, 1], [30, 0])}px)`,
          fontFamily: fonts.heading,
          fontSize: 48,
          fontWeight: 800,
          margin: "0 0 30px 0",
        }}
      >
        10-Seed Mu-Weighted <span style={{ color: colors.accent }}>ResNet CNN</span>
      </h2>

      {/* Architecture pipeline */}
      <div
        style={{
          position: "relative",
          height: 140,
          marginBottom: 20,
        }}
      >
        {/* Connecting lines */}
        {archItems.map((item, i) => {
          if (i === 0) return null;
          const prev = archItems[i - 1];
          const lineSpring = spring({ frame: frame - item.delay, fps, config: { damping: 20, stiffness: 60, mass: 0.6 } });
          return (
            <div
              key={`line-${i}`}
              style={{
                position: "absolute",
                left: prev.x + 70,
                top: 32,
                width: item.x - prev.x - 80,
                height: 2,
                background: colors.primary,
                opacity: lineSpring * 0.4,
                transformOrigin: "left",
                transform: `scaleX(${lineSpring})`,
              }}
            />
          );
        })}

        {/* Architecture nodes */}
        {archItems.map((item, i) => {
          const s = spring({ frame: frame - item.delay, fps, config: { damping: 15, stiffness: 50, mass: 0.8 } });
          return (
            <div
              key={i}
              style={{
                position: "absolute",
                left: item.x,
                top: 0,
                opacity: s,
                transform: `translateY(${interpolate(s, [0, 1], [30, 0])}px) scale(${interpolate(s, [0, 1], [0.8, 1])})`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                width: 120,
              }}
            >
              <div
                style={{
                  width: 64,
                  height: 64,
                  borderRadius: 16,
                  background: i === 2 ? `${colors.primary}20` : colors.bgCard,
                  border: `1.5px solid ${i === 2 ? colors.primary : colors.border}`,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: item.icon === "Δ" ? 28 : 28,
                  fontFamily: item.icon === "Δ" ? fonts.mono : undefined,
                  fontWeight: item.icon === "Δ" ? 700 : undefined,
                  color: item.icon === "Δ" ? colors.accent : undefined,
                  marginBottom: 10,
                }}
              >
                {item.icon}
              </div>
              <div
                style={{
                  fontFamily: fonts.body,
                  fontSize: 14,
                  fontWeight: 600,
                  color: colors.textMuted,
                  textAlign: "center",
                  whiteSpace: "pre-line",
                  lineHeight: 1.3,
                }}
              >
                {item.label}
              </div>
            </div>
          );
        })}
      </div>

      {/* Bottom section: specs + score */}
      <div style={{ display: "flex", gap: 40, flex: 1, alignItems: "center" }}>
        {/* Specs */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 10 }}>
          {specs.map((spec, i) => {
            const s = spring({
              frame: frame - (specDelay + i * 15),
              fps,
              config: { damping: 20, stiffness: 60, mass: 0.6 },
            });
            return (
              <div
                key={i}
                style={{
                  opacity: s,
                  transform: `translateX(${interpolate(s, [0, 1], [-30, 0])}px)`,
                  display: "flex",
                  alignItems: "center",
                  gap: 16,
                  padding: "12px 20px",
                  background: colors.bgCard,
                  border: `1px solid ${colors.border}`,
                  borderRadius: 12,
                }}
              >
                <div style={{ fontFamily: fonts.mono, fontSize: 15, color: colors.textDim, width: 140 }}>
                  {spec.label}
                </div>
                <div style={{ fontFamily: fonts.heading, fontSize: 17, fontWeight: 600, color: colors.text }}>
                  {spec.value}
                </div>
              </div>
            );
          })}
        </div>

        {/* Big score card */}
        <div
          style={{
            opacity: scoreSpring,
            transform: `scale(${interpolate(scoreSpring, [0, 1], [0.5, 1])})`,
            background: "rgba(52, 211, 153, 0.06)",
            border: "2px solid rgba(52, 211, 153, 0.3)",
            borderRadius: 28,
            padding: "40px 60px",
            textAlign: "center",
            boxShadow: `0 0 ${40 * glowPulse}px ${15 * glowPulse}px rgba(52, 211, 153, ${0.25 * glowPulse})`,
          }}
        >
          <div style={{ fontFamily: fonts.mono, fontSize: 16, color: colors.textDim, marginBottom: 10 }}>
            KAGGLE SCORE
          </div>
          <div
            style={{
              fontFamily: fonts.mono,
              fontSize: 72,
              fontWeight: 800,
              background: `linear-gradient(135deg, ${colors.accent}, #6ee7b7)`,
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            3.742
          </div>
          <div
            style={{
              fontFamily: fonts.heading,
              fontSize: 28,
              fontWeight: 700,
              marginTop: 8,
              background: `linear-gradient(135deg, ${colors.accentWarm}, #f97316)`,
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            Best Submission
          </div>
          <div style={{ fontFamily: fonts.mono, fontSize: 14, color: colors.textDim, marginTop: 12 }}>
            -0.095 vs baseline (3.837)
          </div>
        </div>
      </div>

      {/* Takeaway */}
      <div
        style={{
          opacity: takeawaySpring,
          transform: `translateY(${interpolate(takeawaySpring, [0, 1], [20, 0])}px)`,
          textAlign: "center",
          padding: "20px 0",
          fontFamily: fonts.body,
          fontSize: 22,
          color: colors.textMuted,
        }}
      >
        AI-assisted workflow enabled <span style={{ color: colors.primaryBright, fontWeight: 600 }}>rapid iteration</span>
        {" "}— bottleneck shifted from coding to{" "}
        <span style={{ color: colors.accentWarm, fontWeight: 600 }}>strategic decision-making</span>
      </div>
    </AbsoluteFill>
  );
};
