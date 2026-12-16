import * as ort from "onnxruntime-web/wasm";

export interface CustomSignPrototype {
  gloss: string;
  sentence: string;
  modality: string;
  centroid: number[]; // 204-dim mean vector
  centroid_mirrored?: number[];
  phases?: number[][]; // 3-phase trajectory [start, mid, end]
  phases_mirrored?: number[][];
  requires_motion?: boolean;
}

export interface IslBundle {
  version: string;
  glosses: string[];
  modalities: string[];
  grammar_templates: Array<{ glosses: string[]; modality: string; sentence: string }>;
  quick_counter_phrases: Array<{ category: string; text: string; glosses: string[] }>;
  builtin_prototypes?: CustomSignPrototype[];
  onnx_size_mb?: number;
  metrics?: Record<string, unknown>;
}

export interface RecognitionResult {
  glosses: string[];
  modality: string;
  modalityConfidence: number;
  glossConfidence: number;
  inferenceMs: number;
  source: "onnx-model" | "custom-prototype" | "real-prototype";
}

function argmax(arr: Float32Array, offset: number, len: number): number {
  let bestIdx = 0;
  let bestVal = arr[offset];
  for (let i = 1; i < len; i++) {
    if (arr[offset + i] > bestVal) {
      bestVal = arr[offset + i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

function softmax(arr: Float32Array): number[] {
  const maxVal = Math.max(...arr);
  const exps = Array.from(arr, (v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function cosineSliceRange(a: Float32Array | number[], b: number[], start: number, end: number): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = start; i < end; i++) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na < 1e-6 || nb < 1e-6) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function normSliceRange(a: Float32Array | number[], start: number, end: number): number {
  let s = 0;
  for (let i = start; i < end; i++) {
    const v = a[i] ?? 0;
    s += v * v;
  }
  return Math.sqrt(s);
}

function rbfSliceRanges(a: Float32Array | number[], b: number[], indices: number[], scale = 0.4): number {
  let d2 = 0;
  for (const idx of indices) {
    const d = (a[idx] ?? 0) - (b[idx] ?? 0);
    d2 += d * d;
  }
  return Math.exp(-(d2 / Math.max(1, indices.length)) / scale);
}

const NUMBER_FINGER_SPECS: Record<string, { fingers: [number, number, number, number]; thumbOpen: boolean }> = {
  ONE: { fingers: [1, 0, 0, 0], thumbOpen: false },
  TWO: { fingers: [1, 1, 0, 0], thumbOpen: false },
  THREE: { fingers: [1, 1, 1, 0], thumbOpen: false },
  FOUR: { fingers: [1, 1, 1, 1], thumbOpen: false },
  FIVE: { fingers: [1, 1, 1, 1], thumbOpen: true },
  SIX: { fingers: [0, 0, 0, 1], thumbOpen: false },
  SEVEN: { fingers: [1, 0, 0, 0], thumbOpen: true },
  EIGHT: { fingers: [1, 1, 0, 0], thumbOpen: true },
  NINE: { fingers: [0, 0, 0, 0], thumbOpen: true }
};

function isThumbExtendedWide(vec: Float32Array | number[], offset: number): boolean {
  const tx = vec[offset + 4 * 3] ?? 0;
  const ty = vec[offset + 4 * 3 + 1] ?? 0;
  const ix = vec[offset + 5 * 3] ?? 0;
  const iy = vec[offset + 5 * 3 + 1] ?? 0;
  const px = vec[offset + 17 * 3] ?? 0;
  const py = vec[offset + 17 * 3 + 1] ?? 0;
  const palmWidth = Math.max(1e-4, Math.hypot(ix - px, iy - py));
  const thumbSpan = Math.hypot(tx - px, ty - py);
  return thumbSpan / palmWidth >= 1.05;
}

function extractFingerExtensionMask(vec: Float32Array | number[], offset: number): [number, number, number, number] {
  const pairs: Array<[number, number]> = [
    [8, 6],   // index tip / pip
    [12, 10], // middle tip / pip
    [16, 14], // ring tip / pip
    [20, 18]  // pinky tip / pip
  ];
  const mask: [number, number, number, number] = [0, 0, 0, 0];
  for (let i = 0; i < pairs.length; i++) {
    const [tip, pip] = pairs[i];
    const tx = vec[offset + tip * 3] ?? 0;
    const ty = vec[offset + tip * 3 + 1] ?? 0;
    const px = vec[offset + pip * 3] ?? 0;
    const py = vec[offset + pip * 3 + 1] ?? 0;
    const tipDist = Math.hypot(tx, ty);
    const pipDist = Math.max(1e-4, Math.hypot(px, py));
    if (tipDist / pipDist >= 1.12) {
      mask[i] = 1;
    }
  }
  return mask;
}

function mirrorHandX(src: Float32Array | number[], start: number): number[] {
  const out = new Array<number>(63);
  for (let i = 0; i < 21; i++) {
    out[i * 3] = -(src[start + i * 3] ?? 0);
    out[i * 3 + 1] = src[start + i * 3 + 1] ?? 0;
    out[i * 3 + 2] = src[start + i * 3 + 2] ?? 0;
  }
  return out;
}

function cosineRaw63(a: number[], b: number[], bStart: number): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < 63; i++) {
    const va = a[i] ?? 0;
    const vb = b[bStart + i] ?? 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na < 1e-6 || nb < 1e-6) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function scoreStaticHandshapePrototype(
  meanVec: Float32Array,
  proto: CustomSignPrototype,
  hasPose: boolean
): number {
  const spec = NUMBER_FINGER_SPECS[proto.gloss];
  const lActive = normSliceRange(meanVec, 27, 90) > 0.3 && (!hasPose || meanVec[16] < 0.95);
  const rActive = normSliceRange(meanVec, 90, 153) > 0.3 && (!hasPose || meanVec[19] < 0.95);
  const nearForehead = hasPose && (meanVec[155] < 0.78 || meanVec[160] < 0.78);

  const candidates: number[] = [];
  const evalSide = (handOffset: number) => {
    const directL = proto.centroid_mirrored ? cosineSliceRange(meanVec, proto.centroid_mirrored, 27, 90) : 0;
    const directR = cosineSliceRange(meanVec, proto.centroid, 90, 153);
    let handCos = handOffset === 27 ? directL : directR;

    // Also tolerate swapped camera handedness label (e.g. selfie mirror palm orientation)
    const handSlice = Array.from(meanVec.subarray(handOffset, handOffset + 63));
    const flippedSlice = mirrorHandX(meanVec, handOffset);
    handCos = Math.max(
      handCos,
      cosineRaw63(handSlice, proto.centroid, 90),
      proto.centroid_mirrored ? cosineRaw63(handSlice, proto.centroid_mirrored, 27) : 0,
      cosineRaw63(flippedSlice, proto.centroid, 90),
      proto.centroid_mirrored ? cosineRaw63(flippedSlice, proto.centroid_mirrored, 27) : 0
    );

    if (spec) {
      if (proto.gloss === "NINE" && nearForehead) return handCos * 0.6;
      const obsMask = extractFingerExtensionMask(meanVec, handOffset);
      const thumbOpen = isThumbExtendedWide(meanVec, handOffset);
      const upCount = obsMask[0] + obsMask[1] + obsMask[2] + obsMask[3];
      if (upCount === 0 && !thumbOpen) return handCos * 0.65;
      const exact = spec.fingers.every((v, idx) => obsMask[idx] === v) && spec.thumbOpen === thumbOpen;
      const bitScore = exact ? 1.0 : 0.0;
      return 0.78 * handCos + 0.22 * bitScore;
    }
    const posBonus = hasPose
      ? rbfSliceRanges(meanVec, handOffset === 27 && proto.centroid_mirrored ? proto.centroid_mirrored : proto.centroid, [15, 16, 18, 19], 0.45)
      : 0.75;
    return 0.72 * handCos + 0.28 * posBonus;
  };

  if (rActive) candidates.push(evalSide(90));
  if (lActive) candidates.push(evalSide(27));
  if (candidates.length === 0) return -1;
  return Math.max(...candidates);
}

function computePhaseSimilarity(frames: Float32Array[], phases: number[][]): number {
  if (!phases.length || frames.length < 3) return -1;
  const third = Math.max(1, Math.floor(frames.length / 3));
  let total = 0;
  for (let p = 0; p < Math.min(3, phases.length); p++) {
    const start = p * third;
    const end = p === 2 ? frames.length : Math.min(frames.length, (p + 1) * third);
    const meanPhase = new Float32Array(204);
    const count = Math.max(1, end - start);
    for (let f = start; f < end; f++) {
      for (let d = 0; d < 204; d++) meanPhase[d] += frames[f][d] / count;
    }
    const pr = phases[p];
    const pLhActive = normSliceRange(pr, 27, 90) > 0.25 && (pr[16] ?? 2) < 1.95;
    const pRhActive = normSliceRange(pr, 90, 153) > 0.25 && (pr[19] ?? 2) < 1.95;
    const pLRaised = (pr[16] ?? 2) < 0.85;
    const pRRaised = (pr[19] ?? 2) < 0.85;
    const mLRaised = meanPhase[16] < 0.85 && normSliceRange(meanPhase, 27, 90) > 0.25;
    const mRRaised = meanPhase[19] < 0.85 && normSliceRange(meanPhase, 90, 153) > 0.25;

    let handSum = 0;
    let posSum = 0;
    let activeCount = 0;

    if (pRhActive && (pRRaised || !pLRaised)) {
      const mRhOk = normSliceRange(meanPhase, 90, 153) > 0.25;
      handSum += mRhOk ? cosineSliceRange(meanPhase, pr, 90, 153) : 0;
      posSum += rbfSliceRanges(meanPhase, pr, [18, 19, 158, 159, 160, 161], 0.35);
      activeCount++;
    }
    if (pLhActive && (pLRaised || !pRRaised)) {
      const mLhOk = normSliceRange(meanPhase, 27, 90) > 0.25;
      handSum += mLhOk ? cosineSliceRange(meanPhase, pr, 27, 90) : 0;
      posSum += rbfSliceRanges(meanPhase, pr, [15, 16, 153, 154, 155, 156], 0.35);
      activeCount++;
    }

    if (activeCount === 0) {
      handSum = cosineSliceRange(meanPhase, pr, 27, 153);
      posSum = rbfSliceRanges(meanPhase, pr, [15, 16, 18, 19], 0.35);
      activeCount = 1;
    }

    const faceSim = rbfSliceRanges(meanPhase, pr, [163, 164, 165, 166, 167, 168, 175, 176], 0.35);
    let score = 0.48 * (handSum / activeCount) + 0.42 * (posSum / activeCount) + 0.1 * faceSim;
    // Penalize 1-hand vs 2-hand raised parity mismatch (e.g. SIGN vs WAIT/PLEASE)
    const pBoth = pLRaised && pRRaised;
    const mBoth = mLRaised && mRRaised;
    if (pBoth !== mBoth) {
      score *= 0.72;
    }
    total += score;
  }
  return total / Math.min(3, phases.length);
}

export class IslRecognizer {
  private session: ort.InferenceSession | null = null;
  public bundle: IslBundle | null = null;
  private ringBuffer: Float32Array[] = [];
  private readonly maxBufferFrames = 90;
  private activeSigning = false;
  private settleStartMs: number | null = null;
  private pauseStartMs: number | null = null;
  private lastPartialMs = 0;
  private customPrototypes: CustomSignPrototype[] = [];

  async init(modelUrl = "./models/isl_dual_head.onnx?v=29", bundleUrl = "./models/isl_bundle.json?v=29"): Promise<void> {
    // Use full origin-resolved path so Vite's /assets/*.js never resolves ./ort/ to /assets/ort/
    ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const bundleRes = await fetch(bundleUrl);
    if (!bundleRes.ok) throw new Error(`Failed to load ${bundleUrl}`);
    this.bundle = await bundleRes.json();

    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"]
    });
  }

  setCustomPrototypes(protos: CustomSignPrototype[]): void {
    this.customPrototypes = protos;
  }

  clearBuffer(): void {
    this.ringBuffer = [];
    this.activeSigning = false;
    this.settleStartMs = null;
    this.pauseStartMs = null;
  }

  getBufferLength(): number {
    return this.ringBuffer.length;
  }

  /**
   * Push one 204-dim frame into the rolling buffer and apply Motion-Energy Endpointing:
   * - Starts recording active sequence when hands are raised or wrist energy spikes.
   * - Emits partial glosses every 400 ms while signing.
   * - Triggers final sentence inference 250 ms after hands settle / drop.
   */
  async pushFrame(
    features: Float32Array,
    wristEnergy: number,
    handsAboveRest: boolean,
    nowMs: number
  ): Promise<{ event: "idle" | "partial" | "final"; result?: RecognitionResult }> {
    const motionThreshold = 0.042;
    const isMoving = wristEnergy > motionThreshold;

    if (isMoving || handsAboveRest) {
      this.activeSigning = true;
      this.settleStartMs = null;
      this.ringBuffer.push(features);

      // Continuous utterance boundary: brief hold/pause while hands are still up (450 ms)
      if (!isMoving && this.ringBuffer.length >= 10) {
        if (this.pauseStartMs === null) this.pauseStartMs = nowMs;
        if (nowMs - this.pauseStartMs >= 450) {
          const seq = this.ringBuffer.slice();
          this.clearBuffer();
          const finalRes = await this.runInference(seq);
          return { event: "final", result: finalRes };
        }
      } else {
        this.pauseStartMs = null;
      }

      // Max continuous segment length reached -> emit sentence and keep rolling seamlessly
      if (this.ringBuffer.length >= this.maxBufferFrames) {
        const seq = this.ringBuffer.slice();
        this.clearBuffer();
        const finalRes = await this.runInference(seq);
        return { event: "final", result: finalRes };
      }

      // Live streaming partial preview every 350 ms once 10 frames accumulated
      if (this.ringBuffer.length >= 10 && nowMs - this.lastPartialMs >= 350) {
        this.lastPartialMs = nowMs;
        const partial = await this.runInference(this.ringBuffer);
        return { event: "partial", result: partial };
      }
      return { event: "idle" };
    }

    this.pauseStartMs = null;
    if (this.activeSigning) {
      if (this.settleStartMs === null) {
        this.settleStartMs = nowMs;
      }
      // 250 ms hand-drop settle window -> instant final inference
      if (nowMs - this.settleStartMs >= 250) {
        const seq = this.ringBuffer.slice();
        this.clearBuffer();
        if (seq.length >= 10) {
          const finalRes = await this.runInference(seq);
          return { event: "final", result: finalRes };
        }
      }
    }

    return { event: "idle" };
  }

  async runManualSequence(frames: Float32Array[]): Promise<RecognitionResult> {
    return this.runInference(frames);
  }

  private matchPrototypes(
    frames: Float32Array[],
    list: Array<CustomSignPrototype & { _kind: "custom-prototype" | "real-prototype" }>,
    meanVec: Float32Array,
    fingerMotionEnergy: number,
    hasPose: boolean
  ): { best: (CustomSignPrototype & { _kind: "custom-prototype" | "real-prototype" }) | null; bestSim: number; secondSim: number } {
    let bestSim = -1;
    let secondSim = -1;
    let best: (CustomSignPrototype & { _kind: "custom-prototype" | "real-prototype" }) | null = null;
    for (const p of list) {
      if (p.requires_motion && fingerMotionEnergy < 0.04) continue;
      let sim = -1;
      if (p.phases) {
        const s1 = computePhaseSimilarity(frames, p.phases);
        const s2 = p.phases_mirrored ? computePhaseSimilarity(frames, p.phases_mirrored) : -1;
        sim = Math.max(s1, s2);
      } else {
        sim = scoreStaticHandshapePrototype(meanVec, p, hasPose);
      }
      if (sim > bestSim) {
        secondSim = bestSim;
        bestSim = sim;
        best = p;
      } else if (sim > secondSim) {
        secondSim = sim;
      }
    }
    return { best, bestSim, secondSim };
  }

  private async runInference(frames: Float32Array[]): Promise<RecognitionResult> {
    if (!this.bundle) {
      throw new Error("IslRecognizer not initialized");
    }
    const t0 = performance.now();
    const T = frames.length;

    // Count frames with actual hand landmarks detected + finger motion energy
    const meanVec = new Float32Array(204);
    let fingerMotionEnergy = 0;
    let handFrames = 0;
    for (const f of frames) {
      if (normSliceRange(f, 27, 153) > 0.2) handFrames++;
      let e = 0;
      for (let d = 0; d < 204; d++) {
        meanVec[d] += f[d] / T;
        if (d >= 178) e += f[d] * f[d];
      }
      fingerMotionEnergy += Math.sqrt(e) / T;
    }

    const hasPose = normSliceRange(meanVec, 0, 27) > 0.05;
    // Allow static raised-hand & close-up hand signs (1, 2, 3, 4, INDIAN) without requiring wrist shake
    const hasRaisedHand = !hasPose || meanVec[16] < 0.85 || meanVec[19] < 0.85;
    const minMotion = hasRaisedHand ? 0 : 0.02;
    if (handFrames < 6 || fingerMotionEnergy < minMotion) {
      return {
        glosses: [],
        modality: "STATEMENT",
        modalityConfidence: 0.9,
        glossConfidence: 0,
        inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
        source: "onnx-model"
      };
    }

    // 1. User-recorded custom counter signs (IndexedDB)
    if (this.customPrototypes.length > 0) {
      const customList = this.customPrototypes.map((p) => ({ ...p, _kind: "custom-prototype" as const }));
      const cm = this.matchPrototypes(frames, customList, meanVec, fingerMotionEnergy, hasPose);
      if (cm.best && cm.bestSim >= 0.85) {
        return {
          glosses: [cm.best.gloss],
          modality: cm.best.modality,
          modalityConfidence: cm.bestSim,
          glossConfidence: cm.bestSim,
          inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
          source: "custom-prototype"
        };
      }
    }

    if (!this.session) {
      throw new Error("ONNX session not loaded");
    }

    // 2. Primary recognizer: GPU-trained Dual-Head MS-TCN + Bi-GRU ONNX model
    const flat = new Float32Array(T * 204);
    for (let t = 0; t < T; t++) {
      flat.set(frames[t], t * 204);
    }

    const inputTensor = new ort.Tensor("float32", flat, [1, T, 204]);
    const outputs = await this.session.run({ features: inputTensor });

    const glossLogits = outputs.gloss_logits.data as Float32Array;
    const modLogits = outputs.modality_logits.data as Float32Array;
    const numGlosses = this.bundle.glosses.length;

    const decodedIds: number[] = [];
    let prev = -1;
    let confSum = 0;
    let confCount = 0;
    for (let t = 0; t < T; t++) {
      const tok = argmax(glossLogits, t * numGlosses, numGlosses);
      if (tok !== 0 && tok !== prev) {
        decodedIds.push(tok);
        const frameSlice = glossLogits.subarray(t * numGlosses, (t + 1) * numGlosses);
        const probs = softmax(frameSlice);
        confSum += probs[tok] ?? 0;
        confCount++;
      }
      prev = tok;
    }

    const modProbs = softmax(modLogits);
    let modIdx = 0;
    for (let i = 1; i < modProbs.length; i++) {
      if (modProbs[i] > modProbs[modIdx]) modIdx = i;
    }

    const glossConfidence = confCount > 0 ? confSum / confCount : 0;
    const onnxGlosses = decodedIds.map((id) => this.bundle!.glosses[id] ?? "HELP");

    // 3. Fallback safety net: static number handshapes (1..9) or low-confidence ONNX
    const shouldCheckProto =
      onnxGlosses.length === 0 ||
      glossConfidence < 0.72 ||
      fingerMotionEnergy < 0.035 ||
      onnxGlosses.some((g) => Boolean(NUMBER_FINGER_SPECS[g]));
    if (shouldCheckProto && (this.bundle.builtin_prototypes?.length ?? 0) > 0) {
      const builtinList = (this.bundle.builtin_prototypes ?? []).map((p) => ({ ...p, _kind: "real-prototype" as const }));
      const bm = this.matchPrototypes(frames, builtinList, meanVec, fingerMotionEnergy, hasPose);
      const isNum = Boolean(bm.best && NUMBER_FINGER_SPECS[bm.best.gloss]);
      const minSim = isNum ? 0.83 : 0.88;
      const minMargin = isNum ? 0.025 : 0.04;
      const strongStaticNum = isNum && fingerMotionEnergy < 0.035 && bm.bestSim >= 0.9;
      const allowOverride = strongStaticNum || (isNum && (onnxGlosses.length === 0 || glossConfidence < 0.72 || onnxGlosses.some((g) => Boolean(NUMBER_FINGER_SPECS[g])))) || onnxGlosses.length === 0 || glossConfidence < 0.58;
      if (allowOverride && bm.best && bm.bestSim >= minSim && (bm.bestSim - bm.secondSim >= minMargin || bm.secondSim < 0)) {
        return {
          glosses: [bm.best.gloss],
          modality: bm.best.modality,
          modalityConfidence: bm.bestSim,
          glossConfidence: bm.bestSim,
          inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
          source: "real-prototype"
        };
      }
    }

    return {
      glosses: onnxGlosses,
      modality: this.bundle.modalities[modIdx] ?? "STATEMENT",
      modalityConfidence: modProbs[modIdx] ?? 0.5,
      glossConfidence,
      inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
      source: "onnx-model"
    };
  }
}
