import "./style.css";
import { IslAvatar } from "./avatar/IslAvatar";
import { IslRecognizer } from "./ml/islRecognizer";
import { OfflineVisionPipeline } from "./ml/visionPipeline";
import { glossesToSentence, textToIslGloss } from "./nlp/islGrammar";
import { SpeechEngine } from "./speech/speechEngine";
import { LocalOfflineStore, type ConversationEntry } from "./storage/localStore";

const recognizer = new IslRecognizer();
const vision = new OfflineVisionPipeline();
const speech = new SpeechEngine();
const store = new LocalOfflineStore();

let avatar: IslAvatar | null = null;
let cameraStream: MediaStream | null = null;
let cameraActive = false;
let currentWorkplace: "All" | "Bank" | "Railway" | "Hospital" = "Bank";
let counterFlip = false;
let syncWhenOnline = false;
let mobileEcoMode = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || window.innerWidth < 768;
let lastVisionRunMs = 0;
let customRecordingFrames: Float32Array[] = [];
let isRecordingCustom = false;
let manualSignFrames: Float32Array[] = [];
let isRecordingManualSign = false;

// Telemetry counters
let fps = 0;
let frameCounter = 0;
let lastFpsTs = performance.now();
let lastIslLatency = 0;
let lastAvatarLatency = 0;

function renderShell() {
  const root = document.getElementById("app")!;
  root.innerHTML = `
    <header class="telemetry-bar">
      <div class="brand">
        <span>SocialEars <small style="font-weight:500;color:var(--muted);">by Delta Neurons</small></span>
        <span id="netBadge" class="badge offline">OFFLINE READY</span>
      </div>
      <div class="metrics-strip">
        <span>FPS: <strong id="telFps">0</strong></span>
        <span>ISL→Speech: <strong id="telIslMs">-- ms</strong></span>
        <span>Speech→Avatar: <strong id="telAvaMs">-- ms</strong></span>
        <span>Model: <strong id="telModel">Loading...</strong></span>
      </div>
    </header>

    <div class="controls-row">
      <div class="tab-group">
        <button class="btn active" data-wp="Bank">Bank Counter</button>
        <button class="btn" data-wp="Railway">Railway Desk</button>
        <button class="btn" data-wp="Hospital">Hospital / Pharmacy</button>
        <button class="btn" data-wp="All">All Signs</button>
      </div>
      <div class="tab-group">
        <button id="btnEcoMode" class="btn ${mobileEcoMode ? "active" : ""}">Phone Eco Mode (${mobileEcoMode ? "18fps/320p" : "30fps/480p"})</button>
        <button id="btnCounterFlip" class="btn">Counter Split-Screen (180°)</button>
        <button id="btnOfflineCheck" class="btn">Verify Offline Cache</button>
        <label class="badge" style="cursor:pointer;">
          <input id="chkSync" type="checkbox" /> Sync when online
        </label>
      </div>
    </div>

    <main class="main-grid">
      <!-- PANEL 1: DEAF SIGNER -> TEXT + SPEECH -->
      <section id="signerCard" class="card">
        <div class="card-header">
          <div class="card-title">Deaf Signer → Text & Speech (ISL Camera)</div>
          <div class="tab-group">
            <button id="btnCamToggle" class="btn primary">Allow Camera & Start</button>
            <button id="btnRecordTranslate" class="btn success">Record 2.5s & Translate</button>
            <button id="btnDemoSign" class="btn">Simulate Sign</button>
          </div>
        </div>

        <div class="media-box">
          <video id="camVideo" class="mirror" autoplay playsinline muted></video>
          <canvas id="camOverlay" class="mirror"></canvas>
          <div id="visionHud" class="hud-pill">Camera idle — 204-dim MediaPipe + Dual-Head ONNX ready</div>
        </div>

        <div class="output-box">
          <div id="signerGlosses" class="gloss-tags">
            <span class="gloss-chip">READY</span>
            <span class="modality-chip">STATEMENT</span>
          </div>
          <div id="signerSentence" class="sentence-text">Start camera & sign in ISL (hands drop = instant translate)</div>
        </div>

        <div class="input-row">
          <input id="customSignName" class="text-input" placeholder="Teach custom sign gloss (e.g. PASSBOOK)" />
          <button id="btnTrainCustom" class="btn success">Record Custom Sign (2s)</button>
        </div>
      </section>

      <!-- PANEL 2: HEARING STAFF SPEECH / TEXT -> 3D ISL AVATAR -->
      <section class="card">
        <div class="card-header">
          <div class="card-title">Staff Speech / Text → 3D ISL Avatar</div>
          <div class="tab-group">
            <button id="btnMic" class="btn primary">Live Agent Mic (Auto Avatar)</button>
            <button id="btnRepeatAvatar" class="btn">Replay Avatar</button>
          </div>
        </div>

        <div class="media-box">
          <div id="avatarMount" style="width:100%;height:100%;"></div>
          <div id="avatarHud" class="hud-pill">3D Avatar idle — SLERP + NMM Eyebrows ready</div>
        </div>

        <div class="output-box">
          <div id="avatarGlosses" class="gloss-tags">
            <span class="gloss-chip">ISL SOV GRAMMAR</span>
          </div>
          <div id="avatarCaption" class="sentence-text">Tap a counter phrase or type/speak a reply</div>
        </div>

        <div class="input-row">
          <input id="staffInput" class="text-input" placeholder="Type staff reply (e.g. Show your Aadhaar card or ₹500)" />
          <button id="btnSendStaff" class="btn success">Sign via Avatar</button>
        </div>

        <div id="quickPhrases" class="quick-grid"></div>
      </section>
    </main>

    <section class="bottom-panel">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Offline Conversation Log (IndexedDB)</div>
          <div class="tab-group">
            <button id="btnExportLogs" class="btn">Export JSON</button>
            <button id="btnSyncNow" class="btn">Sync Check</button>
            <button id="btnClearLogs" class="btn danger">Clear</button>
          </div>
        </div>
        <div id="logList" class="log-list"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div class="card-title">Trained AI/ML Model, Phone Profile & Supported Signs</div>
        </div>
        <table class="stats-table" id="modelStatsTable">
          <tbody>
            <tr><th>Architecture</th><td>Dual-Head MS-TCN + Bi-GRU (204-dim)</td></tr>
            <tr><th>Loading...</th><td>Reading isl_bundle.json</td></tr>
          </tbody>
        </table>
        <div id="supportedSignsPanel"></div>
      </div>
    </section>
  `;
}

function updateNetworkBadge() {
  const el = document.getElementById("netBadge")!;
  if (navigator.onLine) {
    el.className = "badge online";
    el.textContent = "ONLINE (Offline-Capable)";
  } else {
    el.className = "badge offline";
    el.textContent = "OFFLINE MODE (100% Local)";
  }
}

function renderQuickPhrases() {
  const container = document.getElementById("quickPhrases")!;
  const phrases = recognizer.bundle?.quick_counter_phrases ?? [];
  const filtered = currentWorkplace === "All" ? phrases : phrases.filter((p) => p.category === currentWorkplace);
  container.innerHTML = filtered
    .map((p) => `<button class="quick-btn" data-phrase="${p.text.replace(/"/g, "&quot;")}">${p.text}</button>`)
    .join("");

  container.querySelectorAll<HTMLButtonElement>(".quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const text = btn.dataset.phrase ?? "";
      handleStaffReply(text);
    });
  });
}

function renderModelStats() {
  const table = document.getElementById("modelStatsTable")!;
  const b = recognizer.bundle;
  if (!b) return;
  const m = (b.metrics ?? {}) as Record<string, any>;
  const telModel = document.getElementById("telModel")!;
  telModel.textContent = `ONNX (${b.onnx_size_mb ?? "?"} MB)`;

  const wer = typeof m.wer === "number" ? `${(m.wer * 100).toFixed(1)}%` : "--";
  const sentAcc = typeof m.sentence_acc === "number" ? `${(m.sentence_acc * 100).toFixed(1)}%` : "--";
  const modAcc = typeof m.modality_acc === "number" ? `${(m.modality_acc * 100).toFixed(1)}%` : "--";
  const realSigns = (b.builtin_prototypes ?? []).map((p) => p.gloss);
  const targetPhone = mobileEcoMode
    ? "Android Mid-Range Active (Eco 18fps / 320p, <1s target)"
    : "Mid-Range Android Ready (Snapdragon 680 / 6-Series Eco Mode)";

  table.innerHTML = `
    <tbody>
      <tr><th>Architecture</th><td>Dual-Head MS-TCN + Bi-GRU + CTC (204-dim)</td></tr>
      <tr><th>Supported Vocabulary</th><td>${b.glosses.length - 1} ISL glosses (${realSigns.length} real-video) | ${b.grammar_templates.length} sentences</td></tr>
      <tr><th>Phone Profile & Budget</th><td>${targetPhone}</td></tr>
      <tr><th>Unseen-Signer Split</th><td>${(m.unseen_test_signers ?? []).join(", ") || "N/A"}</td></tr>
      <tr><th>Unseen WER / Sent Acc</th><td>${wer} WER | ${sentAcc} Sentence Acc</td></tr>
      <tr><th>Facial Modality Acc</th><td>${modAcc} (Statement / Yes-No / WH / Neg)</td></tr>
      <tr><th>Training Hardware</th><td>${m.device ?? "Local"} (${b.onnx_size_mb ?? "?"} MB ONNX)</td></tr>
    </tbody>
  `;

  const panel = document.getElementById("supportedSignsPanel")!;
  const allGlosses = b.glosses.filter((g) => g !== "<BLANK>");
  const realSet = new Set(realSigns);

  panel.innerHTML = `
    <input id="signFilterInput" class="text-input" style="width:100%;margin-top:8px;padding:6px 10px;font-size:12px;" placeholder="Filter ${allGlosses.length} signs or ${b.grammar_templates.length} sentences (e.g. FEVER, COUGH, AADHAAR)..." />
    <details class="proof-details" open>
      <summary>Supported Signs (${allGlosses.length}) — Green = Real Uploaded-Video Landmarks (${realSigns.length})</summary>
      <div id="supportedGlossChips" class="chip-list"></div>
    </details>
    <details class="proof-details">
      <summary>Supported Sentences (${b.grammar_templates.length}) — Click any sentence to sign via 3D Avatar</summary>
      <div id="supportedSentenceList" class="sentence-list"></div>
    </details>
  `;

  const renderFiltered = (query: string) => {
    const q = query.trim().toUpperCase();
    const glossChips = document.getElementById("supportedGlossChips")!;
    const filteredGlosses = q ? allGlosses.filter((g) => g.includes(q)) : allGlosses;
    glossChips.innerHTML = filteredGlosses
      .map((g) => `<button class="sign-pill ${realSet.has(g) ? "real-video" : ""}" data-gloss="${g}" title="${realSet.has(g) ? "Real-video trained ISL sign" : "Supported ISL gloss"}">${g}</button>`)
      .join("");
    glossChips.querySelectorAll<HTMLButtonElement>(".sign-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.dataset.gloss ?? "";
        if (!g) return;
        avatar?.playGlossSequence([g], "STATEMENT");
        document.getElementById("avatarGlosses")!.innerHTML = `<span class="gloss-chip">${g}</span><span class="modality-chip">SIGN PREVIEW</span>`;
        document.getElementById("avatarCaption")!.textContent = `Previewing ISL sign: ${g}`;
      });
    });

    const sentList = document.getElementById("supportedSentenceList")!;
    const filteredTpls = q
      ? b.grammar_templates.filter((t) => t.sentence.toUpperCase().includes(q) || t.glosses.some((g) => g.includes(q)))
      : b.grammar_templates;
    sentList.innerHTML = filteredTpls
      .map((t) => `<button class="sentence-row" data-sentence="${t.sentence.replace(/"/g, "&quot;")}">[${t.modality}] ${t.sentence} <span style="color:#7dd3fc;">(${t.glosses.join(" + ")})</span></button>`)
      .join("");
    sentList.querySelectorAll<HTMLButtonElement>(".sentence-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = btn.dataset.sentence ?? "";
        if (s) handleStaffReply(s);
      });
    });
  };

  renderFiltered("");
  document.getElementById("signFilterInput")!.addEventListener("input", (e) => {
    renderFiltered((e.target as HTMLInputElement).value);
  });
}

async function refreshLogs() {
  const list = document.getElementById("logList")!;
  const items = await store.listConversations();
  if (!items.length) {
    list.innerHTML = `<div style="color:var(--muted);font-size:13px;">No conversations logged yet. Everything saves locally in IndexedDB.</div>`;
    return;
  }
  list.innerHTML = items
    .slice(0, 25)
    .map(
      (it) => `
      <div class="log-item ${it.speaker === "STAFF" ? "staff" : ""}">
        <div style="display:flex;justify-content:space-between;color:var(--muted);font-size:11px;">
          <span>${it.speaker} • ${it.workplace} • [${it.modality}]</span>
          <span>${it.latencyMs} ms • ${it.synced ? "Synced" : "Local"}</span>
        </div>
        <div style="font-weight:600;margin-top:2px;">${it.text}</div>
        <div style="font-size:11px;color:#7dd3fc;">Glosses: ${it.glosses.join(" → ")}</div>
      </div>`
    )
    .join("");
}

let lastStaffTranslation: { glosses: string[]; modality: string; sentence: string } | null = null;
let streamedGlossCount = 0;

function streamStaffToAvatarLive(rawText: string) {
  const t0 = performance.now();
  const translated = textToIslGloss(rawText, recognizer.bundle);
  if (!translated.glosses.length) return;
  lastStaffTranslation = translated;

  // Stream only newly spoken/typed glosses onto the 3D Avatar at the same time as speech
  if (translated.glosses.length > streamedGlossCount) {
    const delta = translated.glosses.slice(streamedGlossCount);
    streamedGlossCount = translated.glosses.length;
    avatar?.appendStreamingGlosses(delta, translated.modality);
  } else if (translated.glosses.length < streamedGlossCount) {
    streamedGlossCount = translated.glosses.length;
    avatar?.playGlossSequence(translated.glosses, translated.modality);
  }

  lastAvatarLatency = Math.round((performance.now() - t0) * 10) / 10;
  document.getElementById("telAvaMs")!.textContent = `${lastAvatarLatency} ms`;

  const glossEl = document.getElementById("avatarGlosses")!;
  glossEl.innerHTML =
    `<span class="modality-chip" style="background:rgba(16,185,129,0.18);border-color:#10b981;color:#6ee7b7;">LIVE STREAM</span>` +
    translated.glosses.map((g) => `<span class="gloss-chip">${g}</span>`).join("") +
    `<span class="modality-chip">FACIAL: ${translated.modality}</span>`;
  document.getElementById("avatarCaption")!.textContent = translated.sentence;
}

async function handleStaffReply(rawText: string, alreadyStreamed = false) {
  const t0 = performance.now();
  const translated = textToIslGloss(rawText, recognizer.bundle);
  if (!translated.glosses.length) return;
  lastStaffTranslation = translated;

  if (alreadyStreamed && translated.glosses.length > streamedGlossCount) {
    avatar?.appendStreamingGlosses(translated.glosses.slice(streamedGlossCount), translated.modality);
  } else if (!alreadyStreamed) {
    avatar?.playGlossSequence(translated.glosses, translated.modality);
  }
  streamedGlossCount = 0;

  lastAvatarLatency = Math.round((performance.now() - t0) * 10) / 10;
  document.getElementById("telAvaMs")!.textContent = `${lastAvatarLatency} ms`;

  const glossEl = document.getElementById("avatarGlosses")!;
  glossEl.innerHTML =
    translated.glosses.map((g) => `<span class="gloss-chip">${g}</span>`).join("") +
    `<span class="modality-chip">FACIAL: ${translated.modality}</span>`;
  document.getElementById("avatarCaption")!.textContent = translated.sentence;

  await store.saveConversation({
    id: `${Date.now()}_staff`,
    timestamp: new Date().toISOString(),
    speaker: "STAFF",
    workplace: currentWorkplace,
    glosses: translated.glosses,
    modality: translated.modality,
    text: translated.sentence,
    latencyMs: lastAvatarLatency,
    synced: false
  });
  await refreshLogs();
  if (syncWhenOnline && navigator.onLine) {
    await store.tryOptionalOnlineSync(null);
  }
}

async function handleSignerOutput(
  glosses: string[],
  modality: string,
  inferenceMs: number,
  isFinal: boolean,
  confidence = 1.0,
  source = "onnx-model"
) {
  const tGram0 = performance.now();
  const lowConfidence = source === "onnx-model" && confidence < 0.55;
  const sentence = lowConfidence ? "" : glossesToSentence(glosses, modality, recognizer.bundle);
  const gramMs = performance.now() - tGram0;

  const glossEl = document.getElementById("signerGlosses")!;
  const confPct = `${Math.round(confidence * 100)}%`;
  const srcLabel =
    source === "real-prototype"
      ? "REAL ISL"
      : source === "custom-prototype"
      ? "CUSTOM"
      : "ONNX";

  glossEl.innerHTML =
    (!isFinal
      ? `<span class="modality-chip" style="background:rgba(56,189,248,0.2);border-color:#38bdf8;color:#7dd3fc;">LIVE SIGNING</span>`
      : "") +
    (glosses.length ? glosses : ["DETECTING"]).map((g) => `<span class="gloss-chip">${g}</span>`).join("") +
    `<span class="modality-chip">${modality}</span>` +
    `<span class="gloss-chip" style="border-color:#10b981;color:#6ee7b7;">${srcLabel} ${confPct}</span>`;

  const sentEl = document.getElementById("signerSentence")!;
  sentEl.textContent =
    sentence ||
    (lowConfidence
      ? "Keep signing clearly (try INDIAN, PAIN, or Record Custom Sign)"
      : isFinal
      ? "No clear sign detected — try again"
      : "Signing continuously...");

  if (isFinal && sentence) {
    const ttsMs = speech.speakOffline(sentence);
    lastIslLatency = Math.round((inferenceMs + gramMs + ttsMs) * 10) / 10;
    document.getElementById("telIslMs")!.textContent = `${lastIslLatency} ms`;

    await store.saveConversation({
      id: `${Date.now()}_signer`,
      timestamp: new Date().toISOString(),
      speaker: "SIGNER",
      workplace: currentWorkplace,
      glosses,
      modality,
      text: sentence,
      latencyMs: lastIslLatency,
      synced: false
    });
    await refreshLogs();
  }
}

async function cameraLoop() {
  if (!cameraActive) return;
  requestAnimationFrame(cameraLoop);

  const now = performance.now();
  const minFrameMs = mobileEcoMode ? 55 : 33; // 18 FPS Eco for mid-range phones vs 30 FPS
  if (now - lastVisionRunMs < minFrameMs) return;
  lastVisionRunMs = now;

  const video = document.getElementById("camVideo") as HTMLVideoElement;
  const canvas = document.getElementById("camOverlay") as HTMLCanvasElement;
  const hud = document.getElementById("visionHud")!;

  frameCounter++;
  if (now - lastFpsTs >= 1000) {
    fps = frameCounter;
    frameCounter = 0;
    lastFpsTs = now;
    document.getElementById("telFps")!.textContent = String(fps);
  }

  const out = vision.processFrame(video, canvas, now, mobileEcoMode);
  if (out) {
    if (isRecordingCustom) {
      customRecordingFrames.push(out.features);
    }
    if (isRecordingManualSign) {
      manualSignFrames.push(out.features);
    }
    const status = await recognizer.pushFrame(out.features, out.wristEnergy, out.handsAboveRest, now);
    hud.textContent = isRecordingManualSign
      ? `RECORDING SIGN... (${manualSignFrames.length} frames)`
      : `${vision.activeDelegate} | Hands: ${out.hasHands ? "YES" : "NO"} | NMM: ${out.nmmSummary} | Buf: ${recognizer.getBufferLength()}f`;

    if (status.event === "partial" && status.result) {
      await handleSignerOutput(
        status.result.glosses,
        status.result.modality,
        status.result.inferenceMs,
        false,
        status.result.glossConfidence,
        status.result.source
      );
    } else if (status.event === "final" && status.result) {
      await handleSignerOutput(
        status.result.glosses,
        status.result.modality,
        status.result.inferenceMs,
        true,
        status.result.glossConfidence,
        status.result.source
      );
    }
  }
}

async function toggleCamera() {
  const btn = document.getElementById("btnCamToggle")!;
  const video = document.getElementById("camVideo") as HTMLVideoElement;
  const hud = document.getElementById("visionHud")!;

  if (cameraActive) {
    cameraActive = false;
    cameraStream?.getTracks().forEach((t) => t.stop());
    cameraStream = null;
    video.srcObject = null;
    btn.textContent = "Allow Camera & Start";
    btn.classList.remove("danger");
    btn.classList.add("primary");
    hud.textContent = "Camera stopped";
    return;
  }

  try {
    hud.textContent = "Loading local MediaPipe WASM & camera...";
    await vision.init();
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: mobileEcoMode
        ? { width: { ideal: 320 }, height: { ideal: 240 }, frameRate: { ideal: 20, max: 24 }, facingMode: "user" }
        : { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    video.srcObject = cameraStream;
    await video.play();
    vision.reset();
    recognizer.clearBuffer();
    cameraActive = true;
    btn.textContent = "Stop Camera";
    btn.classList.remove("primary");
    btn.classList.add("danger");
    requestAnimationFrame(cameraLoop);
  } catch (err) {
    hud.textContent = `Camera/Vision init failed: ${(err as Error).message}`;
  }
}

async function bootstrap() {
  renderShell();
  updateNetworkBadge();
  window.addEventListener("online", updateNetworkBadge);
  window.addEventListener("offline", updateNetworkBadge);

  speech.initTTS();
  avatar = new IslAvatar(document.getElementById("avatarMount")!, (gloss) => {
    document.getElementById("avatarHud")!.textContent = gloss
      ? `Signing: ${gloss}`
      : "3D Avatar idle — SLERP + NMM Eyebrows ready";
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch((e) => console.warn("SW registration skipped:", e));
  }

  try {
    await Promise.all([recognizer.init(), avatar.loadMotionBank()]);
    const customSigns = await store.listCustomSigns();
    recognizer.setCustomPrototypes(customSigns);
    renderQuickPhrases();
    renderModelStats();
  } catch (err) {
    if (recognizer.bundle) {
      renderQuickPhrases();
      renderModelStats();
    }
    document.getElementById("telModel")!.textContent = `Model Error: ${(err as Error).message}`;
  }

  await refreshLogs();

  // Bind UI controls
  document.querySelectorAll<HTMLButtonElement>("[data-wp]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-wp]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentWorkplace = (btn.dataset.wp as any) ?? "Bank";
      renderQuickPhrases();
    });
  });

  document.getElementById("btnCamToggle")!.addEventListener("click", toggleCamera);

  // Auto-request camera permission if already granted (or prompt cleanly on first load)
  if (navigator.permissions?.query) {
    navigator.permissions
      .query({ name: "camera" as PermissionName })
      .then((perm) => {
        if (perm.state === "granted") {
          toggleCamera();
        }
      })
      .catch(() => {});
  }

  document.getElementById("btnRecordTranslate")!.addEventListener("click", async () => {
    if (!cameraActive) {
      await toggleCamera();
      if (!cameraActive) return;
    }
    if (isRecordingManualSign) return;
    manualSignFrames = [];
    isRecordingManualSign = true;
    const btn = document.getElementById("btnRecordTranslate")!;
    btn.textContent = "Recording (2.5s)...";
    setTimeout(async () => {
      isRecordingManualSign = false;
      btn.textContent = "Record 2.5s & Translate";
      if (manualSignFrames.length < 6) {
        document.getElementById("signerSentence")!.textContent = "Keep your hands visible to the camera and try again.";
        return;
      }
      const res = await recognizer.runManualSequence(manualSignFrames);
      await handleSignerOutput(res.glosses, res.modality, res.inferenceMs, true, res.glossConfidence, res.source);
    }, 2500);
  });

  document.getElementById("btnDemoSign")!.addEventListener("click", async () => {
    const tpls = recognizer.bundle?.grammar_templates ?? [];
    if (!tpls.length) return;
    const sample = tpls[Math.floor(Math.random() * tpls.length)];
    await handleSignerOutput(sample.glosses, sample.modality, 18.4, true);
  });

  document.getElementById("btnEcoMode")!.addEventListener("click", (e) => {
    mobileEcoMode = !mobileEcoMode;
    const btn = e.currentTarget as HTMLButtonElement;
    btn.classList.toggle("active", mobileEcoMode);
    btn.textContent = `Phone Eco Mode (${mobileEcoMode ? "18fps/320p" : "30fps/480p"})`;
  });

  document.getElementById("btnCounterFlip")!.addEventListener("click", (e) => {
    counterFlip = !counterFlip;
    document.getElementById("signerCard")!.classList.toggle("flipped", counterFlip);
    (e.currentTarget as HTMLButtonElement).classList.toggle("active", counterFlip);
  });

  document.getElementById("btnSendStaff")!.addEventListener("click", () => {
    const inp = document.getElementById("staffInput") as HTMLInputElement;
    if (inp.value.trim()) {
      handleStaffReply(inp.value);
      inp.value = "";
    }
  });

  document.getElementById("staffInput")!.addEventListener("input", (e) => {
    const val = (e.target as HTMLInputElement).value;
    if (val.trim()) {
      streamStaffToAvatarLive(val);
    } else {
      streamedGlossCount = 0;
    }
  });

  document.getElementById("staffInput")!.addEventListener("keydown", (e) => {
    if (e.key === "Enter") document.getElementById("btnSendStaff")!.click();
  });

  document.getElementById("btnRepeatAvatar")!.addEventListener("click", () => {
    if (lastStaffTranslation) {
      avatar?.playGlossSequence(lastStaffTranslation.glosses, lastStaffTranslation.modality);
    }
  });

  document.getElementById("btnMic")!.addEventListener("click", () => {
    const inp = document.getElementById("staffInput") as HTMLInputElement;
    const micBtn = document.getElementById("btnMic")!;
    streamedGlossCount = 0;
    speech.startContinuousRecognition({
      onInterim: (t) => {
        inp.value = t;
        streamStaffToAvatarLive(t);
      },
      onFinal: (t) => {
        inp.value = t;
        handleStaffReply(t, true);
      },
      onError: (msg) => {
        document.getElementById("avatarCaption")!.textContent = msg;
      },
      onStateChange: (listening) => {
        micBtn.textContent = listening ? "Listening Live (Stop Mic)" : "Live Agent Mic (Auto Avatar)";
        micBtn.classList.toggle("danger", listening);
        micBtn.classList.toggle("primary", !listening);
      }
    });
  });

  document.getElementById("btnTrainCustom")!.addEventListener("click", async () => {
    const nameInp = document.getElementById("customSignName") as HTMLInputElement;
    const gloss = nameInp.value.trim().toUpperCase().replace(/\s+/g, "_");
    if (!gloss) {
      alert("Enter a sign gloss name first (e.g. PASSBOOK)");
      return;
    }
    if (!cameraActive) {
      alert("Start the ISL Camera first to record a custom sign!");
      return;
    }
    customRecordingFrames = [];
    isRecordingCustom = true;
    document.getElementById("visionHud")!.textContent = `Recording custom sign ${gloss} for 2 seconds...`;
    setTimeout(async () => {
      isRecordingCustom = false;
      if (customRecordingFrames.length < 5) {
        alert("Not enough frames captured — keep hands visible to camera.");
        return;
      }
      const centroid = new Array(204).fill(0);
      for (const f of customRecordingFrames) {
        for (let i = 0; i < 204; i++) centroid[i] += f[i] / customRecordingFrames.length;
      }
      await store.saveCustomSign({
        gloss,
        sentence: `${gloss.replace(/_/g, " ").toLowerCase()}.`,
        modality: "STATEMENT",
        centroid
      });
      const updated = await store.listCustomSigns();
      recognizer.setCustomPrototypes(updated);
      document.getElementById("visionHud")!.textContent = `Saved custom sign "${gloss}" offline to IndexedDB!`;
      nameInp.value = "";
    }, 2000);
  });

  document.getElementById("btnOfflineCheck")!.addEventListener("click", async () => {
    const cacheNames = await caches.keys();
    const hasSw = Boolean(navigator.serviceWorker?.controller);
    const hasOnnx = Boolean(recognizer.bundle);
    alert(
      `Offline Readiness Check:\n` +
        `• Service Worker Active: ${hasSw ? "YES" : "Registering (reload once)"}\n` +
        `• Offline Caches: ${cacheNames.join(", ") || "Pending install"}\n` +
        `• Local ONNX Model Loaded: ${hasOnnx ? "YES" : "NO"}\n` +
        `• IndexedDB Storage: Ready`
    );
  });

  document.getElementById("chkSync")!.addEventListener("change", (e) => {
    syncWhenOnline = (e.target as HTMLInputElement).checked;
  });

  document.getElementById("btnSyncNow")!.addEventListener("click", async () => {
    const res = await store.tryOptionalOnlineSync(null);
    alert(res.status);
  });

  document.getElementById("btnExportLogs")!.addEventListener("click", async () => {
    const logs = await store.listConversations();
    const blob = new Blob([JSON.stringify(logs, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `socialears_isl_logs_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.getElementById("btnClearLogs")!.addEventListener("click", async () => {
    await store.clearConversations();
    await refreshLogs();
  });
}

bootstrap();
