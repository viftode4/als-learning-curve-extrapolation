import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const ExperimentJourneySlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  const phases = [
    {
      label: "Session 1",
      time: "8h",
      experiments: "5",
      score: "4.41 → 3.84",
      color: "#6366f1",
      desc: "Parametric → CNN",
      delay: 40,
    },
    {
      label: "Session 2",
      time: "26h",
      experiments: "40+",
      score: "3.84 → 3.79",
      color: "#8b5cf6",
      desc: "Deep exploration",
      delay: 80,
    },
    {
      label: "Session 3",
      time: "6h",
      experiments: "8",
      score: "3.79 → 3.79",
      color: "#a855f7",
      desc: "Mu-weighting found",
      delay: 120,
    },
    {
      label: "Session 4",
      time: "4h",
      experiments: "5",
      score: "3.79 → 3.74",
      color: "#34d399",
      desc: "Final optimization",
      delay: 160,
    },
  ];

  // Timeline bar progress
  const barProgress = interpolate(frame - 40, [0, 200], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const barEased = 1 - Math.pow(1 - barProgress, 2);

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 50% 20%, #151030 0%, ${colors.bg} 70%)`,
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
        The Journey
      </div>
      <h2
        style={{
          opacity: titleSpring,
          transform: `translateY(${interpolate(titleSpring, [0, 1], [30, 0])}px)`,
          fontFamily: fonts.heading,
          fontSize: 52,
          fontWeight: 800,
          margin: "0 0 50px 0",
        }}
      >
        4 Sessions, <span style={{ color: colors.accent }}>58 Experiments</span>
      </h2>

      {/* Timeline bar */}
      <div style={{ position: "relative", height: 8, background: colors.border, borderRadius: 4, marginBottom: 60, marginTop: 10 }}>
        <div
          style={{
            height: "100%",
            borderRadius: 4,
            width: `${barEased * 100}%`,
            background: `linear-gradient(90deg, ${colors.gradient1}, ${colors.gradient2}, ${colors.accent})`,
          }}
        />
        {/* Dots on timeline */}
        {phases.map((phase, i) => {
          const pos = (i + 0.5) / phases.length;
          const visible = barEased >= pos;
          return (
            <div
              key={i}
              style={{
                position: "absolute",
                left: `${pos * 100}%`,
                top: -8,
                width: 24,
                height: 24,
                borderRadius: "50%",
                background: visible ? phase.color : colors.border,
                border: `3px solid ${colors.bg}`,
                transform: "translateX(-50%)",
                transition: "background 0.3s",
              }}
            />
          );
        })}
      </div>

      {/* Phase cards */}
      <div style={{ display: "flex", gap: 24 }}>
        {phases.map((phase, i) => {
          const s = spring({ frame: frame - phase.delay, fps, config: { damping: 15, stiffness: 45, mass: 0.8 } });
          return (
            <div
              key={i}
              style={{
                flex: 1,
                opacity: s,
                transform: `translateY(${interpolate(s, [0, 1], [50, 0])}px)`,
                background: colors.bgCard,
                border: `1px solid ${colors.border}`,
                borderTop: `3px solid ${phase.color}`,
                borderRadius: 16,
                padding: "28px 24px",
              }}
            >
              <div style={{ fontFamily: fonts.mono, fontSize: 14, color: phase.color, marginBottom: 8 }}>
                {phase.label}
              </div>
              <div style={{ fontFamily: fonts.heading, fontSize: 22, fontWeight: 700, marginBottom: 12, color: colors.text }}>
                {phase.desc}
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: fonts.body, fontSize: 15, color: colors.textDim }}>Time</span>
                  <span style={{ fontFamily: fonts.mono, fontSize: 17, fontWeight: 600, color: colors.text }}>{phase.time}</span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: fonts.body, fontSize: 15, color: colors.textDim }}>Experiments</span>
                  <span style={{ fontFamily: fonts.mono, fontSize: 17, fontWeight: 600, color: colors.text }}>{phase.experiments}</span>
                </div>
                <div style={{ height: 1, background: colors.border }} />
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: fonts.body, fontSize: 15, color: colors.textDim }}>NLL</span>
                  <span
                    style={{
                      fontFamily: fonts.mono,
                      fontSize: 17,
                      fontWeight: 700,
                      color: i === phases.length - 1 ? colors.accent : colors.primaryBright,
                    }}
                  >
                    {phase.score}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Bottom insight */}
      <div
        style={{
          opacity: spring({ frame: frame - 220, fps, config: { damping: 20, stiffness: 50, mass: 0.7 } }),
          marginTop: 40,
          textAlign: "center",
          fontFamily: fonts.body,
          fontSize: 22,
          color: colors.textMuted,
        }}
      >
        Most experiments made things <span style={{ color: colors.danger, fontWeight: 600 }}>worse</span>.
        Each failure produced a <span style={{ color: colors.accent, fontWeight: 600 }}>documented insight</span>.
      </div>
    </AbsoluteFill>
  );
};
