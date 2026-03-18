import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const AIWorkflowSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  // Flow diagram animation
  const steps = [
    { label: "Human\nDecides Strategy", icon: "🧠", color: colors.accentWarm, delay: 40 },
    { label: "AI Writes\nExperiment Code", icon: "🤖", color: colors.primary, delay: 70 },
    { label: "GPU Trains\nthe Model", icon: "⚡", color: colors.accent, delay: 100 },
    { label: "AI Analyzes\nResults", icon: "📊", color: colors.primary, delay: 130 },
    { label: "Human Reviews\n& Steers", icon: "🎯", color: colors.accentWarm, delay: 160 },
  ];

  // Arrows between steps
  const arrowDelays = [55, 85, 115, 145];

  // Loop arrow
  const loopProgress = spring({ frame: frame - 190, fps, config: { damping: 15, stiffness: 40, mass: 1 } });

  // Stats that appear
  const statsDelay = 220;
  const stat1 = spring({ frame: frame - statsDelay, fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });
  const stat2 = spring({ frame: frame - (statsDelay + 20), fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });
  const stat3 = spring({ frame: frame - (statsDelay + 40), fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 50% 80%, #0f1a2e 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "column",
        padding: "50px 100px",
      }}
    >
      {/* Title */}
      <div style={{ marginBottom: 20 }}>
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
          The Method
        </div>
        <h2
          style={{
            opacity: titleSpring,
            transform: `translateY(${interpolate(titleSpring, [0, 1], [30, 0])}px)`,
            fontFamily: fonts.heading,
            fontSize: 52,
            fontWeight: 800,
            margin: 0,
          }}
        >
          Human-AI <span style={{ color: colors.primary }}>Collaboration Loop</span>
        </h2>
      </div>

      {/* Flow diagram */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          gap: 0,
          marginTop: 40,
          marginBottom: 40,
        }}
      >
        {steps.map((step, i) => {
          const s = spring({ frame: frame - step.delay, fps, config: { damping: 15, stiffness: 50, mass: 0.8 } });
          return (
            <React.Fragment key={i}>
              <div
                style={{
                  opacity: s,
                  transform: `translateY(${interpolate(s, [0, 1], [40, 0])}px) scale(${interpolate(s, [0, 1], [0.7, 1])})`,
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  width: 180,
                }}
              >
                <div
                  style={{
                    width: 90,
                    height: 90,
                    borderRadius: "50%",
                    background: `${step.color}15`,
                    border: `2px solid ${step.color}40`,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 40,
                    marginBottom: 16,
                  }}
                >
                  {step.icon}
                </div>
                <div
                  style={{
                    fontFamily: fonts.heading,
                    fontSize: 17,
                    fontWeight: 600,
                    textAlign: "center",
                    lineHeight: 1.4,
                    whiteSpace: "pre-line",
                    color: colors.text,
                  }}
                >
                  {step.label}
                </div>
              </div>
              {i < steps.length - 1 && (
                <div
                  style={{
                    opacity: spring({ frame: frame - arrowDelays[i], fps, config: { damping: 20, stiffness: 60, mass: 0.6 } }),
                    fontFamily: fonts.mono,
                    fontSize: 28,
                    color: colors.textDim,
                    margin: "0 -10px",
                    marginBottom: 30,
                  }}
                >
                  →
                </div>
              )}
            </React.Fragment>
          );
        })}
      </div>

      {/* Loop arrow */}
      <div
        style={{
          opacity: loopProgress,
          display: "flex",
          justifyContent: "center",
          marginTop: -15,
          marginBottom: 20,
        }}
      >
        <svg width={700} height={50} viewBox="0 0 700 50">
          <path
            d="M 620 5 C 660 5, 680 25, 680 45 L 20 45 C -10 45, -10 5, 20 5 L 80 5"
            fill="none"
            stroke={colors.primary}
            strokeWidth={2}
            strokeDasharray="8,6"
            opacity={0.5}
          />
          <polygon points="80,0 95,5 80,10" fill={colors.primary} opacity={0.6} />
          <text x={350} y={40} textAnchor="middle" fill={colors.textDim} fontSize={14} fontFamily={fonts.mono}>
            iterate 58+ times
          </text>
        </svg>
      </div>

      {/* Stats bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "center",
          gap: 40,
          marginTop: 20,
        }}
      >
        {[
          { spring: stat1, value: "~10x", label: "Faster iteration", desc: "vs manual coding" },
          { spring: stat2, value: "58+", label: "Experiments", desc: "in 30 hours" },
          { spring: stat3, value: "0", label: "HPC needed", desc: "laptop + Kaggle T4" },
        ].map((stat, i) => (
          <div
            key={i}
            style={{
              opacity: stat.spring,
              transform: `translateY(${interpolate(stat.spring, [0, 1], [30, 0])}px)`,
              background: colors.bgCard,
              border: `1px solid ${colors.border}`,
              borderRadius: 16,
              padding: "24px 36px",
              textAlign: "center",
              minWidth: 220,
            }}
          >
            <div
              style={{
                fontFamily: fonts.mono,
                fontSize: 42,
                fontWeight: 800,
                color: colors.accent,
                marginBottom: 6,
              }}
            >
              {stat.value}
            </div>
            <div style={{ fontFamily: fonts.heading, fontSize: 18, fontWeight: 600, color: colors.text, marginBottom: 4 }}>
              {stat.label}
            </div>
            <div style={{ fontFamily: fonts.body, fontSize: 15, color: colors.textDim }}>
              {stat.desc}
            </div>
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};
