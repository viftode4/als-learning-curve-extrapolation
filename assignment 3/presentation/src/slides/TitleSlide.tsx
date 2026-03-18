import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const TitleSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Background gradient orbs
  const orb1X = interpolate(frame, [0, 750], [-200, 200], { extrapolateRight: "clamp" });
  const orb2X = interpolate(frame, [0, 750], [200, -100], { extrapolateRight: "clamp" });

  // Title animation
  const titleSpring = spring({ frame: frame - 15, fps, config: { damping: 15, stiffness: 40, mass: 1.2 } });
  const subtitleSpring = spring({ frame: frame - 35, fps, config: { damping: 20, stiffness: 50, mass: 0.8 } });
  const metaSpring = spring({ frame: frame - 55, fps, config: { damping: 25, stiffness: 60, mass: 0.6 } });
  const scoreSpring = spring({ frame: frame - 75, fps, config: { damping: 12, stiffness: 35, mass: 1.0 } });

  // Score counter
  const scoreProgress = interpolate(frame - 90, [0, 60], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const eased = 1 - Math.pow(1 - scoreProgress, 3);
  const scoreValue = (4.409 - (4.409 - 3.742) * eased).toFixed(3);

  // Pulse glow on score
  const glowPulse = frame > 120 ? Math.sin((frame - 120) * 0.04) * 0.3 + 0.7 : 0;

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 30% 50%, #1a1040 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        alignItems: "center",
        padding: "80px 120px",
      }}
    >
      {/* Animated background orbs */}
      <div
        style={{
          position: "absolute",
          width: 600,
          height: 600,
          borderRadius: "50%",
          background: "radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%)",
          left: `calc(20% + ${orb1X}px)`,
          top: "10%",
          filter: "blur(40px)",
        }}
      />
      <div
        style={{
          position: "absolute",
          width: 500,
          height: 500,
          borderRadius: "50%",
          background: "radial-gradient(circle, rgba(168,85,247,0.12) 0%, transparent 70%)",
          right: `calc(10% + ${orb2X}px)`,
          bottom: "5%",
          filter: "blur(50px)",
        }}
      />

      {/* Course label */}
      <div
        style={{
          opacity: metaSpring,
          transform: `translateY(${interpolate(metaSpring, [0, 1], [20, 0])}px)`,
          fontFamily: fonts.mono,
          fontSize: 20,
          fontWeight: 500,
          textTransform: "uppercase",
          letterSpacing: "0.2em",
          color: colors.primary,
          marginBottom: 30,
        }}
      >
        DSAIT4025 — Alternative Learning Strategies
      </div>

      {/* Main title */}
      <h1
        style={{
          opacity: titleSpring,
          transform: `translateY(${interpolate(titleSpring, [0, 1], [80, 0])}px) scale(${interpolate(titleSpring, [0, 1], [0.9, 1])})`,
          fontFamily: fonts.heading,
          fontSize: 82,
          fontWeight: 800,
          lineHeight: 1.1,
          letterSpacing: "-0.03em",
          textAlign: "center",
          margin: 0,
          background: `linear-gradient(135deg, ${colors.text} 0%, ${colors.primaryBright} 50%, ${colors.accent} 100%)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}
      >
        Learning Curve Extrapolation
      </h1>

      {/* Subtitle */}
      <p
        style={{
          opacity: subtitleSpring,
          transform: `translateY(${interpolate(subtitleSpring, [0, 1], [40, 0])}px)`,
          fontFamily: fonts.body,
          fontSize: 32,
          fontWeight: 400,
          color: colors.textMuted,
          textAlign: "center",
          marginTop: 24,
          marginBottom: 50,
        }}
      >
        AI-Assisted ML Research — 58 Experiments in 30 Hours
      </p>

      {/* Animated score card */}
      <div
        style={{
          opacity: scoreSpring,
          transform: `translateY(${interpolate(scoreSpring, [0, 1], [60, 0])}px) scale(${interpolate(scoreSpring, [0, 1], [0.8, 1])})`,
          background: "rgba(99, 102, 241, 0.08)",
          border: "1px solid rgba(99, 102, 241, 0.25)",
          borderRadius: 24,
          padding: "28px 60px",
          display: "flex",
          alignItems: "center",
          gap: 40,
          boxShadow: `0 0 ${30 * glowPulse}px ${10 * glowPulse}px rgba(99, 102, 241, ${0.3 * glowPulse})`,
        }}
      >
        <div style={{ textAlign: "center" }}>
          <div style={{ fontFamily: fonts.mono, fontSize: 16, color: colors.textDim, marginBottom: 8 }}>
            KAGGLE NLL
          </div>
          <div
            style={{
              fontFamily: fonts.mono,
              fontSize: 56,
              fontWeight: 800,
              color: colors.accent,
            }}
          >
            {scoreValue}
          </div>
        </div>
        <div style={{ width: 1, height: 70, background: colors.border }} />
        <div style={{ textAlign: "center" }}>
          <div style={{ fontFamily: fonts.mono, fontSize: 16, color: colors.textDim, marginBottom: 8 }}>
            EXPERIMENTS
          </div>
          <div
            style={{
              fontFamily: fonts.heading,
              fontSize: 56,
              fontWeight: 800,
              background: `linear-gradient(135deg, ${colors.accentWarm}, #f97316)`,
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            58+
          </div>
        </div>
      </div>

      {/* Author */}
      <div
        style={{
          opacity: metaSpring,
          transform: `translateY(${interpolate(metaSpring, [0, 1], [20, 0])}px)`,
          fontFamily: fonts.body,
          fontSize: 24,
          color: colors.textDim,
          marginTop: 50,
        }}
      >
        Vlad Iftode — Group 3 — TU Delft
      </div>
    </AbsoluteFill>
  );
};
