import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

export const useSlideIn = (delay: number = 0, direction: "up" | "left" | "right" = "up") => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const progress = spring({
    frame: frame - delay,
    fps,
    config: { damping: 20, stiffness: 80, mass: 0.8 },
  });

  const axis = direction === "up" ? "Y" : "X";
  const sign = direction === "right" ? -1 : 1;
  const distance = direction === "up" ? 60 : 100;

  return {
    opacity: progress,
    transform: `translate${axis}(${interpolate(progress, [0, 1], [sign * distance, 0])}px)`,
  };
};

export const useFadeIn = (delay: number = 0) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const opacity = spring({
    frame: frame - delay,
    fps,
    config: { damping: 30, stiffness: 60, mass: 0.6 },
  });

  return { opacity };
};

export const useCounter = (target: number, delay: number = 0, duration: number = 60) => {
  const frame = useCurrentFrame();

  const progress = interpolate(frame - delay, [0, duration], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // Easing
  const eased = 1 - Math.pow(1 - progress, 3);
  return target * eased;
};

export const useGlow = (delay: number = 0) => {
  const frame = useCurrentFrame();
  const pulse = Math.sin((frame - delay) * 0.05) * 0.3 + 0.7;

  return {
    boxShadow: `0 0 ${30 * pulse}px ${10 * pulse}px rgba(99, 102, 241, ${0.4 * pulse})`,
  };
};

export const useTypewriter = (text: string, delay: number = 0, speed: number = 2) => {
  const frame = useCurrentFrame();
  const chars = Math.floor(Math.max(0, (frame - delay) / speed));
  return text.slice(0, Math.min(chars, text.length));
};
