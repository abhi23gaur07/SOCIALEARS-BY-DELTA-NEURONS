import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker
} from "@mediapipe/tasks-vision";
import { FeatureExtractor204, type BlendshapeCategory, type Landmark3D } from "./featureExtractor204";

export interface VisionFrameOutput {
  features: Float32Array;
  wristEnergy: number;
  handsAboveRest: boolean;
  hasHands: boolean;
  hasFace: boolean;
  nmmSummary: string;
}

export class OfflineVisionPipeline {
  private poseLandmarker: PoseLandmarker | null = null;
  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private extractor = new FeatureExtractor204();
  private lastVideoTime = -1;
  private frameIndex = 0;

  // Cached face results for Eco Mode (run FaceLandmarker every 2nd frame to save mobile CPU)
  private cachedFaceLandmarks: Landmark3D[] | null = null;
  private cachedBlendshapes: BlendshapeCategory[] | null = null;
  private cachedFaceMatrix: Float32Array | number[] | null = null;

  public activeDelegate: "GPU" | "CPU" = "GPU";

  private async createWithFallback<T>(fn: (delegate: "GPU" | "CPU") => Promise<T>): Promise<T> {
    try {
      const res = await fn("GPU");
      this.activeDelegate = "GPU";
      return res;
    } catch {
      this.activeDelegate = "CPU";
      return await fn("CPU");
    }
  }

  async init(): Promise<void> {
    if (this.poseLandmarker && this.handLandmarker && this.faceLandmarker) return;
    const vision = await FilesetResolver.forVisionTasks("./mediapipe/wasm");

    this.poseLandmarker = await this.createWithFallback((delegate) =>
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "./mediapipe/pose_landmarker_lite.task",
          delegate
        },
        runningMode: "VIDEO",
        numPoses: 1
      })
    );

    this.handLandmarker = await this.createWithFallback((delegate) =>
      HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "./mediapipe/hand_landmarker.task",
          delegate
        },
        runningMode: "VIDEO",
        numHands: 2
      })
    );

    this.faceLandmarker = await this.createWithFallback((delegate) =>
      FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "./mediapipe/face_landmarker.task",
          delegate
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true
      })
    );
  }

  processFrame(
    video: HTMLVideoElement,
    overlayCanvas: HTMLCanvasElement,
    nowMs: number,
    lowPowerMode = true
  ): VisionFrameOutput | null {
    if (
      !this.poseLandmarker ||
      !this.handLandmarker ||
      !this.faceLandmarker ||
      video.readyState < 2 ||
      video.currentTime === this.lastVideoTime
    ) {
      return null;
    }
    this.lastVideoTime = video.currentTime;
    this.frameIndex++;

    const poseRes = this.poseLandmarker.detectForVideo(video, nowMs);
    const handRes = this.handLandmarker.detectForVideo(video, nowMs);

    // In low-power mode (mid-range phones), run FaceLandmarker every 2nd frame since
    // facial expressions (eyebrows/head shake) change much slower than finger shapes.
    if (!lowPowerMode || this.frameIndex % 2 === 1 || !this.cachedFaceLandmarks) {
      const faceRes = this.faceLandmarker.detectForVideo(video, nowMs);
      this.cachedFaceLandmarks = faceRes.faceLandmarks?.[0] ?? null;
      this.cachedBlendshapes = faceRes.faceBlendshapes?.[0]?.categories ?? null;
      this.cachedFaceMatrix = faceRes.facialTransformationMatrixes?.[0]?.data ?? null;
    }

    const pose: Landmark3D[] | null = poseRes.landmarks?.[0] ?? null;
    let leftHand: Landmark3D[] | null = null;
    let rightHand: Landmark3D[] | null = null;
    if (handRes.landmarks && handRes.handednesses) {
      for (let i = 0; i < handRes.landmarks.length; i++) {
        const label = handRes.handednesses[i]?.[0]?.categoryName ?? "";
        if (label === "Left") leftHand = handRes.landmarks[i];
        else rightHand = handRes.landmarks[i];
      }
    }

    this.drawOverlay(overlayCanvas, video, pose, leftHand, rightHand, this.cachedFaceLandmarks);

    const { features, wristEnergy, handsAboveRest } = this.extractor.extract({
      pose,
      leftHand,
      rightHand,
      faceLandmarks: this.cachedFaceLandmarks,
      faceBlendshapes: this.cachedBlendshapes,
      faceMatrix: this.cachedFaceMatrix
    });

    let nmmSummary = "Neutral";
    if (this.cachedBlendshapes) {
      const browUp = this.cachedBlendshapes.find((b) => b.categoryName === "browInnerUp")?.score ?? 0;
      const browDown = this.cachedBlendshapes.find((b) => b.categoryName === "browDownLeft")?.score ?? 0;
      const yaw = features[176] ?? 0;
      if (browUp > 0.35) nmmSummary = "Brow Raised (Yes/No Q)";
      else if (browDown > 0.35) nmmSummary = "Brow Furrowed (WH-Q)";
      else if (Math.abs(yaw) > 0.14) nmmSummary = "Head Turn/Shake (Negation)";
    }

    return {
      features,
      wristEnergy,
      handsAboveRest,
      hasHands: Boolean(leftHand || rightHand),
      hasFace: Boolean(this.cachedFaceLandmarks),
      nmmSummary
    };
  }

  private drawOverlay(
    canvas: HTMLCanvasElement,
    video: HTMLVideoElement,
    pose: Landmark3D[] | null,
    leftHand: Landmark3D[] | null,
    rightHand: Landmark3D[] | null,
    face: Landmark3D[] | null
  ): void {
    const w = video.videoWidth || 320;
    const h = video.videoHeight || 240;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    const drawPoints = (pts: Landmark3D[] | null, color: string, radius: number) => {
      if (!pts) return;
      ctx.fillStyle = color;
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    if (pose && pose.length >= 17) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
      ctx.lineWidth = 2;
      const pairs = [
        [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]
      ];
      for (const [a, b] of pairs) {
        ctx.beginPath();
        ctx.moveTo(pose[a].x * w, pose[a].y * h);
        ctx.lineTo(pose[b].x * w, pose[b].y * h);
        ctx.stroke();
      }
    }

    drawPoints(leftHand, "#22c55e", 3);
    drawPoints(rightHand, "#38bdf8", 3);
    if (face && face.length > 160) {
      drawPoints([face[10], face[152], face[105], face[334], face[13], face[14]], "#f59e0b", 2.5);
    }
  }

  reset(): void {
    this.extractor.reset();
    this.frameIndex = 0;
    this.cachedFaceLandmarks = null;
    this.cachedBlendshapes = null;
    this.cachedFaceMatrix = null;
  }
}
