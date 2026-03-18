import React from "react";
import { Composition } from "remotion";
import { Presentation } from "./Presentation";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="Presentation"
        component={Presentation}
        durationInFrames={30 * 60 * 4}
        fps={30}
        width={1920}
        height={1080}
      />
    </>
  );
};
