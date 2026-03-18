import React from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, spring, useVideoConfig } from "remotion";
import { colors, fonts } from "../components/styles";

export const ScoreProgressionSlide: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 10, fps, config: { damping: 18, stiffness: 50, mass: 0.8 } });

  const milestones = [
    { exp: "002", method: "Power-law", score: 4.409, delay: 30 },
    { exp: "004", method: "+ Linear ensemble", score: 4.206, delay: 55 },
    { exp: "011", method: "ResNet CNN", score: 3.895, delay: 80 },
    { exp: "016", method: "+ Delta prediction", score: 3.837, delay: 105 },
    { exp: "037", method: "+ 10-seed ensemble", score: 3.793, delay: 130 },
    { exp: "054", method: "+ Mu-weighting", score: 3.786, delay: 155 },
    { exp: "055", method: "+ Huber δ=0.02", score: 3.742, delay: 180 },
  ];

  const chartW = 1100;
  const chartH = 500;
  const padL = 80;
  const padR = 80;
  const padT = 40;
  const padB = 70;

  const minScore = 3.5;
  const maxScore = 4.6;

  const scaleX = (i: number) => padL + (i / (milestones.length - 1)) * (chartW - padL - padR);
  const scaleY = (score: number) =>
    padT + ((score - minScore) / (maxScore - minScore)) * (chartH - padT - padB);

  // Reverse Y so lower score = lower on screen... actually lower NLL is better so it should go UP
  const scaleYInv = (score: number) =>
    chartH - padB - ((maxScore - score) / (maxScore - minScore)) * (chartH - padT - padB);

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(ellipse at 30% 70%, #0a1525 0%, ${colors.bg} 70%)`,
        display: "flex",
        flexDirection: "column",
        padding: "50px 100px",
        alignItems: "center",
      }}
    >
      <div style={{ alignSelf: "flex-start", marginBottom: 30 }}>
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
          Progress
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
          Score <span style={{ color: colors.accent }}>Progression</span>
        </h2>
      </div>

      <svg width={chartW} height={chartH} style={{ overflow: "visible" }}>
        {/* Horizontal grid lines */}
        {[3.6, 3.8, 4.0, 4.2, 4.4].map((score) => (
          <React.Fragment key={score}>
            <line
              x1={padL}
              y1={scaleYInv(score)}
              x2={chartW - padR}
              y2={scaleYInv(score)}
              stroke={colors.border}
              strokeWidth={1}
            />
            <text
              x={padL - 15}
              y={scaleYInv(score) + 5}
              textAnchor="end"
              fill={colors.textDim}
              fontSize={16}
              fontFamily={fonts.mono}
            >
              {score.toFixed(1)}
            </text>
          </React.Fragment>
        ))}

        {/* Y axis label */}
        <text
          x={15}
          y={chartH / 2}
          textAnchor="middle"
          fill={colors.textDim}
          fontSize={16}
          fontFamily={fonts.mono}
          transform={`rotate(-90, 15, ${chartH / 2})`}
        >
          Kaggle NLL (lower = better)
        </text>

        {/* Connecting lines between milestones */}
        {milestones.map((m, i) => {
          if (i === 0) return null;
          const prev = milestones[i - 1];
          const lineProgress = spring({
            frame: frame - m.delay,
            fps,
            config: { damping: 20, stiffness: 50, mass: 0.7 },
          });
          const x1 = scaleX(i - 1);
          const y1 = scaleYInv(prev.score);
          const x2 = scaleX(i);
          const y2 = scaleYInv(m.score);
          const cx = interpolate(lineProgress, [0, 1], [x1, x2]);
          const cy = interpolate(lineProgress, [0, 1], [y1, y2]);
          return (
            <line
              key={`line-${i}`}
              x1={x1}
              y1={y1}
              x2={cx}
              y2={cy}
              stroke={i === milestones.length - 1 ? colors.accent : colors.primary}
              strokeWidth={3}
              strokeLinecap="round"
            />
          );
        })}

        {/* Milestone dots and labels */}
        {milestones.map((m, i) => {
          const s = spring({
            frame: frame - m.delay,
            fps,
            config: { damping: 12, stiffness: 45, mass: 0.8 },
          });
          const x = scaleX(i);
          const y = scaleYInv(m.score);
          const isLast = i === milestones.length - 1;
          const dotColor = isLast ? colors.accent : colors.primary;

          return (
            <g key={i} opacity={s}>
              {/* Glow ring for last */}
              {isLast && (
                <circle
                  cx={x}
                  cy={y}
                  r={18}
                  fill="none"
                  stroke={colors.accent}
                  strokeWidth={2}
                  opacity={0.3 + Math.sin(frame * 0.05) * 0.2}
                />
              )}
              {/* Dot */}
              <circle
                cx={x}
                cy={y}
                r={isLast ? 10 : 7}
                fill={dotColor}
                stroke={colors.bg}
                strokeWidth={3}
              />
              {/* Score label */}
              <text
                x={x}
                y={y - 22}
                textAnchor="middle"
                fill={isLast ? colors.accent : colors.text}
                fontSize={isLast ? 22 : 18}
                fontWeight={isLast ? 800 : 600}
                fontFamily={fonts.mono}
              >
                {m.score.toFixed(3)}
              </text>
              {/* Method label */}
              <text
                x={x}
                y={chartH - padB + 25}
                textAnchor="middle"
                fill={colors.textMuted}
                fontSize={13}
                fontFamily={fonts.body}
              >
                {m.method}
              </text>
              <text
                x={x}
                y={chartH - padB + 45}
                textAnchor="middle"
                fill={colors.textDim}
                fontSize={12}
                fontFamily={fonts.mono}
              >
                EXP-{m.exp}
              </text>
            </g>
          );
        })}
      </svg>
    </AbsoluteFill>
  );
};
