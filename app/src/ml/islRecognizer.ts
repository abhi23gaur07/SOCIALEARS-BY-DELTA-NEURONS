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

function cosineSimilaritySlice(a: Float32Array | number[], b: number[], limit = 163): number {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length, limit);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8);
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
    // Weight handshape + spatial contact (dims 27..163) heavily alongside upper-body pose (0..27)
    const handSim = cosineSimilaritySlice(meanPhase.subarray(27, 163), phases[p].slice(27, 163), 136);
    const poseSim = cosineSimilaritySlice(meanPhase, phases[p], 27);
    total += 0.72 * handSim + 0.28 * poseSim;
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

  async init(modelUrl = "./models/isl_dual_head.onnx", bundleUrl = "./models/isl_bundle.json"): Promise<void> {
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
      if (!isMoving && this.ringBuffer.length >= 16) {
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

      // Live streaming partial preview every 350 ms while signing
      if (this.ringBuffer.length >= 12 && nowMs - this.lastPartialMs >= 350) {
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
        if (seq.length >= 8) {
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

  private async runInference(frames: Float32Array[]): Promise<RecognitionResult> {
    if (!this.bundle) {
      throw new Error("IslRecognizer not initialized");
    }
    const t0 = performance.now();
    const T = frames.length;

    // Match against user-recorded custom signs + built-in real MediaPipe sign prototypes
    const customList = this.customPrototypes.map((p) => ({ ...p, _kind: "custom-prototype" as const }));
    const builtinList = (this.bundle.builtin_prototypes ?? []).map((p) => ({ ...p, _kind: "real-prototype" as const }));
    const allProtos = [...customList, ...builtinList];
    if (allProtos.length > 0) {
      // Compute mean feature vector & finger-movement energy across dims 178..204
      const meanVec = new Float32Array(204);
      let fingerMotionEnergy = 0;
      for (const f of frames) {
        let e = 0;
        for (let d = 0; d < 204; d++) {
          meanVec[d] += f[d] / T;
          if (d >= 178) e += f[d] * f[d];
        }
        fingerMotionEnergy += Math.sqrt(e) / T;
      }
      let bestSim = -1;
      let bestProto: (CustomSignPrototype & { _kind: "custom-prototype" | "real-prototype" }) | null = null;
      for (const p of allProtos) {
        // Dynamic signs like PAIN require active hand/finger movement
        if (p.requires_motion && fingerMotionEnergy < 0.05) continue;

        const s1 = p.phases
          ? computePhaseSimilarity(frames, p.phases)
          : cosineSimilaritySlice(meanVec, p.centroid, 163);
        const s2 = p.phases_mirrored
          ? computePhaseSimilarity(frames, p.phases_mirrored)
          : p.centroid_mirrored
          ? cosineSimilaritySlice(meanVec, p.centroid_mirrored, 163)
          : -1;
        const sim = Math.max(s1, s2);
        if (sim > bestSim) {
          bestSim = sim;
          bestProto = p;
        }
      }
      if (bestProto && bestSim >= 0.80) {
        return {
          glosses: [bestProto.gloss],
          modality: bestProto.modality,
          modalityConfidence: bestSim,
          glossConfidence: bestSim,
          inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
          source: bestProto._kind
        };
      }
    }

    if (!this.session) {
      throw new Error("ONNX session not loaded");
    }

    const flat = new Float32Array(T * 204);
    for (let t = 0; t < T; t++) {
      flat.set(frames[t], t * 204);
    }

    const inputTensor = new ort.Tensor("float32", flat, [1, T, 204]);
    const outputs = await this.session.run({ features: inputTensor });

    const glossLogits = outputs.gloss_logits.data as Float32Array;
    const modLogits = outputs.modality_logits.data as Float32Array;
    const numGlosses = this.bundle.glosses.length;

    // Greedy CTC decoding + mean token softmax confidence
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

    return {
      glosses: decodedIds.map((id) => this.bundle!.glosses[id] ?? "HELP"),
      modality: this.bundle.modalities[modIdx] ?? "STATEMENT",
      modalityConfidence: modProbs[modIdx] ?? 0.5,
      glossConfidence,
      inferenceMs: Math.round((performance.now() - t0) * 10) / 10,
      source: "onnx-model"
    };
  }
}
