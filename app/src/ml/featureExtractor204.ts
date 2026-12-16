export interface Landmark3D {
  x: number;
  y: number;
  z: number;
}

export interface BlendshapeCategory {
  categoryName: string;
  score: number;
}

const POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24];
const NMM_BLENDSHAPES = [
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "browDownLeft",
  "browDownRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "jawOpen",
  "mouthPucker",
  "mouthFrownLeft",
  "mouthFrownRight",
  "cheekPuff"
];
const HAND_TIP_INDICES = [4, 8, 12, 16, 20];

function dist2D(a: Landmark3D, b: Landmark3D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function matrixToEuler(m: Float32Array | number[]): [number, number, number] {
  // 4x4 row-major facial transformation matrix
  const m00 = m[0], m10 = m[4], m20 = m[8], m21 = m[9], m22 = m[10], m11 = m[5], m12 = m[6];
  const sy = Math.hypot(m00, m10);
  let pitch = 0, yaw = 0, roll = 0;
  if (sy >= 1e-6) {
    pitch = Math.atan2(m21, m22);
    yaw = Math.atan2(-m20, sy);
    roll = Math.atan2(m10, m00);
  } else {
    pitch = Math.atan2(-m12, m11);
    yaw = Math.atan2(-m20, sy);
  }
  return [pitch / Math.PI, yaw / Math.PI, roll / Math.PI];
}

export class FeatureExtractor204 {
  private prevVelPts: Float32Array | null = null;

  reset(): void {
    this.prevVelPts = null;
  }

  extract(params: {
    pose: Landmark3D[] | null;
    leftHand: Landmark3D[] | null;
    rightHand: Landmark3D[] | null;
    faceLandmarks: Landmark3D[] | null;
    faceBlendshapes: BlendshapeCategory[] | null;
    faceMatrix: Float32Array | number[] | null;
  }): { features: Float32Array; wristEnergy: number; handsAboveRest: boolean } {
    const feat = new Float32Array(204);
    const { pose, leftHand, rightHand, faceLandmarks, faceBlendshapes, faceMatrix } = params;

    let midSh: Landmark3D = { x: 0.5, y: 0.5, z: 0 };
    let shWidth = 0.25;

    // 1. Upper-Body Pose (27 dims)
    if (pose && pose.length >= 25) {
      const lSh = pose[11];
      const rSh = pose[12];
      midSh = {
        x: 0.5 * (lSh.x + rSh.x),
        y: 0.5 * (lSh.y + rSh.y),
        z: 0.5 * (lSh.z + rSh.z)
      };
      shWidth = Math.max(dist2D(lSh, rSh), 1e-4);
      for (let i = 0; i < POSE_INDICES.length; i++) {
        const p = pose[POSE_INDICES[i]];
        feat[i * 3] = (p.x - midSh.x) / shWidth;
        feat[i * 3 + 1] = (p.y - midSh.y) / shWidth;
        feat[i * 3 + 2] = (p.z - midSh.z) / shWidth;
      }
    }

    // 2. Hand Shapes (126 dims)
    const hands = [leftHand, rightHand];
    for (let h = 0; h < 2; h++) {
      const hand = hands[h];
      const offset = 27 + h * 63;
      if (hand && hand.length === 21) {
        const wrist = hand[0];
        const midMcp = hand[9];
        const palmLen = Math.max(dist2D(midMcp, wrist), 1e-4);
        for (let i = 0; i < 21; i++) {
          feat[offset + i * 3] = (hand[i].x - wrist.x) / palmLen;
          feat[offset + i * 3 + 1] = (hand[i].y - wrist.y) / palmLen;
          feat[offset + i * 3 + 2] = (hand[i].z - wrist.z) / palmLen;
        }
      }
    }

    // 3. Spatial Contact Distances (10 dims)
    if (pose && pose.length >= 17) {
      const nose = pose[0];
      const lWr = leftHand && leftHand.length === 21 ? leftHand[0] : pose[15];
      const rWr = rightHand && rightHand.length === 21 ? rightHand[0] : pose[16];
      const chest = midSh;
      const forehead =
        faceLandmarks && faceLandmarks.length >= 153
          ? faceLandmarks[10]
          : { x: nose.x, y: nose.y - 0.06 * (shWidth / 0.25), z: nose.z };
      const chin =
        faceLandmarks && faceLandmarks.length >= 153
          ? faceLandmarks[152]
          : { x: nose.x, y: nose.y + 0.06 * (shWidth / 0.25), z: nose.z };

      const dists = [
        dist2D(lWr, nose) / shWidth,
        dist2D(lWr, chin) / shWidth,
        dist2D(lWr, forehead) / shWidth,
        dist2D(lWr, chest) / shWidth,
        dist2D(lWr, rWr) / shWidth,
        dist2D(rWr, nose) / shWidth,
        dist2D(rWr, chin) / shWidth,
        dist2D(rWr, forehead) / shWidth,
        dist2D(rWr, chest) / shWidth,
        dist2D(rWr, lWr) / shWidth
      ];
      for (let i = 0; i < 10; i++) {
        feat[153 + i] = Math.min(Math.max(dists[i], 0), 5);
      }
    }

    // 4. Facial Grammar / NMMs (15 dims)
    if (faceBlendshapes && faceBlendshapes.length > 0) {
      const map = new Map<string, number>();
      for (const b of faceBlendshapes) map.set(b.categoryName, b.score);
      for (let i = 0; i < NMM_BLENDSHAPES.length; i++) {
        feat[163 + i] = map.get(NMM_BLENDSHAPES[i]) ?? 0;
      }
    }
    if (faceMatrix && faceMatrix.length >= 12) {
      const [pitch, yaw, roll] = matrixToEuler(faceMatrix);
      feat[175] = pitch;
      feat[176] = yaw;
      feat[177] = roll;
    }

    // 5. Motion Velocity (26 dims)
    const velPts = new Float32Array(26);
    if (pose && pose.length >= 17) {
      const anchors = [pose[13], pose[14], pose[15], pose[16]];
      for (let i = 0; i < 4; i++) {
        velPts[i * 2] = (anchors[i].x - midSh.x) / shWidth;
        velPts[i * 2 + 1] = (anchors[i].y - midSh.y) / shWidth;
      }
    }
    if (leftHand && leftHand.length === 21) {
      for (let i = 0; i < HAND_TIP_INDICES.length; i++) {
        const pt = leftHand[HAND_TIP_INDICES[i]];
        velPts[(4 + i) * 2] = (pt.x - midSh.x) / shWidth;
        velPts[(4 + i) * 2 + 1] = (pt.y - midSh.y) / shWidth;
      }
    }
    if (rightHand && rightHand.length === 21) {
      const rTips = [4, 8, 12, 20];
      for (let i = 0; i < rTips.length; i++) {
        const pt = rightHand[rTips[i]];
        velPts[(9 + i) * 2] = (pt.x - midSh.x) / shWidth;
        velPts[(9 + i) * 2 + 1] = (pt.y - midSh.y) / shWidth;
      }
    }

    let wristEnergy = 0;
    if (this.prevVelPts) {
      for (let i = 0; i < 26; i++) {
        const d = Math.max(-2, Math.min(2, velPts[i] - this.prevVelPts[i]));
        feat[178 + i] = d;
      }
      // L2 velocity of L_wrist (4,5) + R_wrist (6,7)
      wristEnergy =
        Math.hypot(feat[178 + 4], feat[178 + 5]) +
        Math.hypot(feat[178 + 6], feat[178 + 7]);
    }
    this.prevVelPts = velPts;

    // Hands active if at least one hand is detected OR wrist is above hip/lower chest
    let handsAboveRest = Boolean(leftHand?.length || rightHand?.length);
    if (!handsAboveRest && pose && pose.length >= 25) {
      const lowerChestY = midSh.y + 0.85 * shWidth;
      if (pose[15].y < lowerChestY || pose[16].y < lowerChestY) {
        handsAboveRest = true;
      }
    }

    return { features: feat, wristEnergy, handsAboveRest };
  }
}
