import React from "react";
import { AbsoluteFill, Sequence } from "remotion";
import { TitleSlide } from "./slides/TitleSlide";
import { ProblemSlide } from "./slides/ProblemSlide";
import { AIWorkflowSlide } from "./slides/AIWorkflowSlide";
import { ExperimentJourneySlide } from "./slides/ExperimentJourneySlide";
import { ScoreProgressionSlide } from "./slides/ScoreProgressionSlide";
import { KeyInsightsSlide } from "./slides/KeyInsightsSlide";
import { WhatWorkedSlide } from "./slides/WhatWorkedSlide";
import { FinalResultSlide } from "./slides/FinalResultSlide";

const SLIDE_DURATION = 30 * 60; // 60 seconds per slide at 30fps (but varies)

export const Presentation: React.FC = () => {
  return (
    <AbsoluteFill style={{ backgroundColor: "#0a0a0f" }}>
      <Sequence from={0} durationInFrames={30 * 25}>
        <TitleSlide />
      </Sequence>

      <Sequence from={30 * 25} durationInFrames={30 * 35}>
        <ProblemSlide />
      </Sequence>

      <Sequence from={30 * 60} durationInFrames={30 * 35}>
        <AIWorkflowSlide />
      </Sequence>

      <Sequence from={30 * 95} durationInFrames={30 * 30}>
        <ExperimentJourneySlide />
      </Sequence>

      <Sequence from={30 * 125} durationInFrames={30 * 30}>
        <ScoreProgressionSlide />
      </Sequence>

      <Sequence from={30 * 155} durationInFrames={30 * 25}>
        <KeyInsightsSlide />
      </Sequence>

      <Sequence from={30 * 180} durationInFrames={30 * 25}>
        <WhatWorkedSlide />
      </Sequence>

      <Sequence from={30 * 205} durationInFrames={30 * 35}>
        <FinalResultSlide />
      </Sequence>
    </AbsoluteFill>
  );
};
