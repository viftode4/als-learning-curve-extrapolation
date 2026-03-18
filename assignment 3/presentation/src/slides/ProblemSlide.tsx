import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const ProblemSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  // Animated learning curve
  const curveProgress = interpolate(frame - 40, [0, 90], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const eased = 1 - Math.pow(1 - curveProgress, 2);

  // Simulated learning curve data
  const curvePoints: Array<{ x: number; y: number }> = [];
  for (let i = 0; i <= 50; i++) {
    const t = i / 50;
    const y = 0.7 * Math.exp(-3 * t) + 0.08 + 0.02 * Math.sin(t * 15) * Math.exp(-2 * t);
    curvePoints.push({ x: t, y });
  }

  // How many points to show
  const visiblePoints = Math.floor(35 * eased);
  const predictedStart = 35;
  const predictedProgress = interpolate(frame - 160, [0, 60], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const predEased = 1 - Math.pow(1 - predictedProgress, 2);

  // Info cards
  const card1 = spring({ frame: frame - 60, fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });
  const card2 = spring({ frame: frame - 80, fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });
  const card3 = spring({ frame: frame - 100, fps, config: { damping: 20, stiffness: 60, mass: 0.7 } });

  const chartW = 800;
  const chartH = 400;
  const padL = 60;
  const padR = 20;
  const padT = 20;
  const padB = 50;

  const scaleX = (v: number) => padL + v * (chartW - padL - padR);
  const scaleY = (v: number) => padT + (1 - v) * (chartH - padT - padB);

  const observedPath = curvePoints
    .slice(0, visiblePoints)
    .map((p, i) => `${i === 0 ? "M" : "L"} ${scaleX(p.x)} ${scaleY(p.y)}`)
    .join(" ");

  const predictedVisible = Math.floor((curvePoints.length - predictedStart) * predEased);
  const predictedPath = curvePoints
    .slice(predictedStart, predictedStart + predictedVisible)
    .map((p, i) => `${i === 0 ? "M" : "L"} ${scaleX(p.x)} ${scaleY(p.y)}`)
    .join(" ");

  // Question mark pulse
  const qPulse = frame > 130 ? Math.sin((frame - 130) * 0.06) * 0.15 + 0.85 : 0;

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 70% 30%, #0f1a2e 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "row",
        padding: "60px 100px",
        gap: 60,
      }}
    >
      {/* Left: Chart */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center" }}>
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
          The Challenge
        </div>
        <h2
          style={{
            opacity: titleSpring,
            transform: `translateY(${interpolate(titleSpring, [0, 1], [30, 0])}px)`,
            fontFamily: fonts.heading,
            fontSize: 52,
            fontWeight: 800,
            lineHeight: 1.15,
            margin: "0 0 30px 0",
            color: colors.text,
          }}
        >
          Predict the Future
          <br />
          <span style={{ color: colors.primary }}>of Learning Curves</span>
        </h2>

        {/* Chart */}
        <svg width={chartW} height={chartH} style={{ overflow: "visible" }}>
          {/* Grid lines */}
          {[0.2, 0.4, 0.6, 0.8].map((v) => (
            <line key={v} x1={padL} y1={scaleY(v)} x2={chartW - padR} y2={scaleY(v)} stroke={colors.border} strokeWidth={1} />
          ))}
          {/* Axes */}
          <line x1={padL} y1={chartH - padB} x2={chartW - padR} y2={chartH - padB} stroke={colors.textDim} strokeWidth={1.5} />
          <line x1={padL} y1={padT} x2={padL} y2={chartH - padB} stroke={colors.textDim} strokeWidth={1.5} />
          <text x={chartW / 2} y={chartH - 5} textAnchor="middle" fill={colors.textDim} fontSize={16} fontFamily={fonts.mono}>
            Training samples (anchor points)
          </text>
          <text x={15} y={chartH / 2} textAnchor="middle" fill={colors.textDim} fontSize={16} fontFamily={fonts.mono} transform={`rotate(-90, 15, ${chartH / 2})`}>
            Error rate
          </text>

          {/* Observed curve */}
          {observedPath && (
            <path d={observedPath} fill="none" stroke={colors.accent} strokeWidth={3} strokeLinecap="round" />
          )}

          {/* Gap indicator */}
          {visiblePoints >= 35 && (
            <>
              <line
                x1={scaleX(curvePoints[34].x)}
                y1={padT}
                x2={scaleX(curvePoints[34].x)}
                y2={chartH - padB}
                stroke={colors.accentWarm}
                strokeWidth={2}
                strokeDasharray="8,6"
                opacity={qPulse}
              />
              <text
                x={scaleX(curvePoints[34].x) + 15}
                y={padT + 30}
                fill={colors.accentWarm}
                fontSize={22}
                fontFamily={fonts.heading}
                fontWeight={700}
                opacity={qPulse}
              >
                Predict 16 ahead →
              </text>
            </>
          )}

          {/* Predicted curve (dashed) */}
          {predictedPath && (
            <path d={predictedPath} fill="none" stroke={colors.primary} strokeWidth={3} strokeDasharray="8,5" strokeLinecap="round" />
          )}

          {/* Uncertainty band */}
          {predEased > 0.5 && (
            <path
              d={curvePoints
                .slice(predictedStart, predictedStart + predictedVisible)
                .map((p, i) => `${i === 0 ? "M" : "L"} ${scaleX(p.x)} ${scaleY(p.y + 0.04)}`)
                .join(" ")
                + curvePoints
                  .slice(predictedStart, predictedStart + predictedVisible)
                  .reverse()
                  .map((p) => `L ${scaleX(p.x)} ${scaleY(p.y - 0.04)}`)
                  .join(" ")
                + " Z"}
              fill={colors.primary}
              opacity={0.12 * (predEased - 0.5) * 2}
            />
          )}
        </svg>
      </div>

      {/* Right: Info cards */}
      <div style={{ width: 480, display: "flex", flexDirection: "column", justifyContent: "center", gap: 24 }}>
        {[
          { spring: card1, icon: "📊", title: "40,200 curves", desc: "12 learner types × 11 datasets from LCDB-11" },
          { spring: card2, icon: "🎯", title: "1,000-bin PMF", desc: "Output full probability distribution, not point estimate" },
          { spring: card3, icon: "📐", title: "Median NLL", desc: "Scored by median negative log-likelihood" },
        ].map((item, i) => (
          <div
            key={i}
            style={{
              opacity: item.spring,
              transform: `translateX(${interpolate(item.spring, [0, 1], [80, 0])}px)`,
              background: colors.bgCard,
              border: `1px solid ${colors.border}`,
              borderRadius: 16,
              padding: "24px 28px",
              display: "flex",
              alignItems: "flex-start",
              gap: 20,
            }}
          >
            <div style={{ fontSize: 36 }}>{item.icon}</div>
            <div>
              <div style={{ fontFamily: fonts.heading, fontSize: 24, fontWeight: 700, marginBottom: 6 }}>
                {item.title}
              </div>
              <div style={{ fontFamily: fonts.body, fontSize: 18, color: colors.textMuted, lineHeight: 1.5 }}>
                {item.desc}
              </div>
            </div>
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};
