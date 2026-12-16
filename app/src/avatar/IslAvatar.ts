import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

interface MotionTrack {
  type: "mocap" | "procedural";
  durationMs: number;
  rTarget?: [number, number, number];
  lTarget?: [number, number, number];
  frames?: Array<{
    rWrist: [number, number, number];
    lWrist: [number, number, number];
  }>;
  wave?: boolean;
  circle?: boolean;
  palmsUp?: boolean;
  nod?: boolean;
  shake?: boolean;
}

type MorphTargetRef = {
  dict: Record<string, number>;
  influences: number[];
};

export class IslAvatar {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;

  // Fallback primitive rig while .glb loads (or if offline file missing)
  private fallbackRoot = new THREE.Group();
  private headGroup = new THREE.Group();
  private lBrow!: THREE.Mesh;
  private rBrow!: THREE.Mesh;
  private lUpperArm!: THREE.Group;
  private lForeArm!: THREE.Group;
  private rUpperArm!: THREE.Group;
  private rForeArm!: THREE.Group;
  private lHand!: THREE.Group;
  private rHand!: THREE.Group;

  // Pre-rigged realistic female GLB avatar state
  private glbRoot: THREE.Object3D | null = null;
  private bones: Record<string, THREE.Object3D> = {};
  private restQuats = new Map<string, THREE.Quaternion>();
  private smoothQuats = new Map<string, THREE.Quaternion>();
  private morphRefs: MorphTargetRef[] = [];
  private rLen1 = 0.27;
  private rLen2 = 0.26;
  private lLen1 = 0.27;
  private lLen2 = 0.26;

  private motionBank: Record<string, MotionTrack> = {};
  private queue: Array<{ gloss: string; modality: string }> = [];
  private activeGloss: string | null = null;
  private activeModality = "STATEMENT";
  private clipStartMs = 0;
  private clipDurationMs = 700;

  // Current interpolated target vectors in world space (GLB scale: hips ~1.04m, head ~1.56m)
  private curR = new THREE.Vector3(-0.22, 1.05, 0.14);
  private curL = new THREE.Vector3(0.22, 1.05, 0.14);
  private prevR = new THREE.Vector3(-0.22, 1.05, 0.14);
  private prevL = new THREE.Vector3(0.22, 1.05, 0.14);
  private restR = new THREE.Vector3(-0.22, 1.05, 0.14);
  private restL = new THREE.Vector3(0.22, 1.05, 0.14);

  private onGlossChange?: (gloss: string | null) => void;
  private animFrameId = 0;
  private lastRenderMs = 0;

  // Reusable math scratch objects (zero GC churn per frame)
  private readonly tmpV1 = new THREE.Vector3();
  private readonly tmpV2 = new THREE.Vector3();
  private readonly tmpV3 = new THREE.Vector3();
  private readonly tmpQ1 = new THREE.Quaternion();
  private readonly tmpQ2 = new THREE.Quaternion();
  private readonly tmpQ3 = new THREE.Quaternion();

  constructor(private container: HTMLElement, onGlossChange?: (gloss: string | null) => void) {
    this.onGlossChange = onGlossChange;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0b1324");

    const w = container.clientWidth || 420;
    const h = container.clientHeight || 320;
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 20);
    this.camera.position.set(0, 1.42, 1.24);
    this.camera.lookAt(0, 1.37, 0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setSize(w, h);
    container.innerHTML = "";
    container.appendChild(this.renderer.domElement);

    // 3-point studio lighting for crisp handshape contrast & facial NMM visibility
    const hemi = new THREE.HemisphereLight(0xe0f2fe, 0x1e293b, 1.15);
    const key = new THREE.DirectionalLight(0xfff5eb, 1.75);
    key.position.set(1.1, 2.2, 2.4);
    const rim = new THREE.DirectionalLight(0x38bdf8, 0.75);
    rim.position.set(-1.4, 2.0, -1.2);
    this.scene.add(hemi, key, rim);

    this.buildFallbackHumanoid();
    void this.loadGirlGlb("./models/isl_girl_avatar.glb");
    this.resizeObserver();
    this.loop(performance.now());
  }

  async loadMotionBank(url = "./models/isl_avatar_motions.json"): Promise<void> {
    const res = await fetch(url);
    if (res.ok) {
      this.motionBank = await res.json();
    }
  }

  private async loadGirlGlb(url: string): Promise<void> {
    const loader = new GLTFLoader();
    try {
      const gltf = await loader.loadAsync(url);
      const model = gltf.scene;
      this.bones = {};
      this.restQuats.clear();
      this.smoothQuats.clear();
      this.morphRefs = [];

      model.traverse((obj) => {
        if (obj.name) {
          this.bones[obj.name] = obj;
          this.restQuats.set(obj.name, obj.quaternion.clone());
          this.smoothQuats.set(obj.name, obj.quaternion.clone());
        }
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          mesh.frustumCulled = false;
          if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) {
            this.morphRefs.push({
              dict: mesh.morphTargetDictionary,
              influences: mesh.morphTargetInfluences
            });
          }
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const mat of mats) {
            if (!mat) continue;
            const std = mat as THREE.MeshStandardMaterial;
            // Solid dark teal interpreter top for high contrast against signing fingers
            if (std.name === "Wolf3D_Outfit_Top") {
              std.color.set("#1f6e78");
              std.roughness = 0.78;
            }
          }
        }
      });

      this.scene.add(model);
      model.updateMatrixWorld(true);

      const rArm = this.bones["RightArm"];
      const rFore = this.bones["RightForeArm"];
      const rHand = this.bones["RightHand"];
      const lArm = this.bones["LeftArm"];
      const lFore = this.bones["LeftForeArm"];
      const lHand = this.bones["LeftHand"];

      if (rArm && rFore && rHand && lArm && lFore && lHand) {
        const pRA = rArm.getWorldPosition(new THREE.Vector3());
        const pRF = rFore.getWorldPosition(new THREE.Vector3());
        const pRH = rHand.getWorldPosition(new THREE.Vector3());
        const pLA = lArm.getWorldPosition(new THREE.Vector3());
        const pLF = lFore.getWorldPosition(new THREE.Vector3());
        const pLH = lHand.getWorldPosition(new THREE.Vector3());
        this.rLen1 = pRA.distanceTo(pRF) || 0.27;
        this.rLen2 = pRF.distanceTo(pRH) || 0.26;
        this.lLen1 = pLA.distanceTo(pLF) || 0.27;
        this.lLen2 = pLF.distanceTo(pLH) || 0.26;

        this.glbRoot = model;
        this.scene.remove(this.fallbackRoot);
        const hud = document.getElementById("avatarHud");
        if (hud) hud.textContent = "AI Female ISL Avatar ready — 52 ARKit NMM + Finger SLERP";
      } else {
        this.scene.remove(model);
      }
    } catch {
      // Keep fallback procedural humanoid if GLB cannot be loaded
    }
  }

  private buildFallbackHumanoid(): void {
    const root = this.fallbackRoot;
    // Offset fallback to match GLB world center (y ~1.37)
    root.position.set(0, 1.15, 0);
    const skin = new THREE.MeshStandardMaterial({ color: 0xe6b89c, roughness: 0.55 });
    const shirt = new THREE.MeshStandardMaterial({ color: 0x0f766e, roughness: 0.65 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8 });
    const browMat = new THREE.MeshStandardMaterial({ color: 0x1e1b18, roughness: 0.7 });

    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.13, 0.50, 20), shirt);
    torso.position.set(0, 0.05, 0);
    root.add(torso);

    const shoulders = new THREE.Mesh(new THREE.CapsuleGeometry(0.055, 0.30, 8, 16), shirt);
    shoulders.rotation.z = Math.PI / 2;
    shoulders.position.set(0, 0.28, 0);
    root.add(shoulders);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.058, 0.11, 16), skin);
    neck.position.set(0, 0.36, 0);
    root.add(neck);

    this.headGroup.position.set(0, 0.50, 0);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.125, 24, 24), skin);
    head.scale.set(0.90, 1.06, 0.94);
    this.headGroup.add(head);

    const eyeGeo = new THREE.SphereGeometry(0.015, 12, 12);
    const lEye = new THREE.Mesh(eyeGeo, dark);
    lEye.position.set(-0.04, 0.02, 0.11);
    const rEye = new THREE.Mesh(eyeGeo, dark);
    rEye.position.set(0.04, 0.02, 0.11);
    this.headGroup.add(lEye, rEye);

    const browGeo = new THREE.BoxGeometry(0.038, 0.01, 0.012);
    this.lBrow = new THREE.Mesh(browGeo, browMat);
    this.lBrow.position.set(-0.04, 0.048, 0.114);
    this.rBrow = new THREE.Mesh(browGeo, browMat);
    this.rBrow.position.set(0.04, 0.048, 0.114);
    this.headGroup.add(this.lBrow, this.rBrow);

    const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.009, 0.01), browMat);
    mouth.position.set(0, -0.045, 0.112);
    this.headGroup.add(mouth);

    root.add(this.headGroup);

    const makeArm = (side: -1 | 1) => {
      const upperGroup = new THREE.Group();
      upperGroup.position.set(side * 0.19, 0.28, 0);

      const upperMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.036, 0.20, 8, 12), shirt);
      upperMesh.position.set(0, -0.13, 0);
      upperGroup.add(upperMesh);

      const foreGroup = new THREE.Group();
      foreGroup.position.set(0, -0.26, 0);
      const foreMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.03, 0.18, 8, 12), skin);
      foreMesh.position.set(0, -0.12, 0);
      foreGroup.add(foreMesh);

      const handGroup = new THREE.Group();
      handGroup.position.set(0, -0.24, 0);
      const palm = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.08, 0.022), skin);
      palm.position.set(0, -0.04, 0);
      handGroup.add(palm);

      for (let f = 0; f < 4; f++) {
        const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.008, 0.04, 4, 8), skin);
        finger.position.set(-0.024 + f * 0.016, -0.098, 0);
        handGroup.add(finger);
      }

      foreGroup.add(handGroup);
      upperGroup.add(foreGroup);
      root.add(upperGroup);
      return { upperGroup, foreGroup, handGroup };
    };

    const right = makeArm(-1);
    const left = makeArm(1);
    this.rUpperArm = right.upperGroup;
    this.rForeArm = right.foreGroup;
    this.rHand = right.handGroup;
    this.lUpperArm = left.upperGroup;
    this.lForeArm = left.foreGroup;
    this.lHand = left.handGroup;

    this.scene.add(root);
  }

  playGlossSequence(glosses: string[], modality: string): void {
    this.queue = [];
    for (const g of glosses) {
      if (g.startsWith("FS:")) {
        const word = g.slice(3);
        for (const ch of word.slice(0, 6)) {
          this.queue.push({ gloss: `LETTER_${ch}`, modality });
        }
      } else {
        this.queue.push({ gloss: g, modality });
      }
    }
    this.activeGloss = null;
    this.advanceQueue(performance.now());
  }

  appendStreamingGlosses(glosses: string[], modality: string): void {
    for (const g of glosses) {
      if (g.startsWith("FS:")) {
        const word = g.slice(3);
        for (const ch of word.slice(0, 6)) {
          this.queue.push({ gloss: `LETTER_${ch}`, modality });
        }
      } else {
        this.queue.push({ gloss: g, modality });
      }
    }
    if (!this.activeGloss) {
      this.advanceQueue(performance.now());
    }
  }

  private advanceQueue(nowMs: number): void {
    if (this.queue.length === 0) {
      this.activeGloss = null;
      this.activeModality = "STATEMENT";
      this.onGlossChange?.(null);
      return;
    }
    const next = this.queue.shift()!;
    this.activeGloss = next.gloss;
    this.activeModality = next.modality;
    this.prevR.copy(this.curR);
    this.prevL.copy(this.curL);
    this.clipStartMs = nowMs;
    const track = this.motionBank[next.gloss];
    this.clipDurationMs = track?.durationMs ?? 650;
    this.onGlossChange?.(this.activeGloss);
  }

  private solveGlbArmIK(
    prefix: "Right" | "Left",
    side: -1 | 1,
    targetWrist: THREE.Vector3,
    L1: number,
    L2: number,
    wavePhase: number,
    gloss: string | null
  ): void {
    const arm = this.bones[`${prefix}Arm`];
    const fore = this.bones[`${prefix}ForeArm`];
    const hand = this.bones[`${prefix}Hand`];
    if (!arm || !fore || !hand || !arm.parent) return;

    // Reset to bind rest pose before measuring current local-bone world directions
    arm.quaternion.copy(this.restQuats.get(`${prefix}Arm`)!);
    fore.quaternion.copy(this.restQuats.get(`${prefix}ForeArm`)!);
    hand.quaternion.copy(this.restQuats.get(`${prefix}Hand`)!);
    arm.parent.updateMatrixWorld(true);

    const S = arm.getWorldPosition(this.tmpV1);
    const pF = fore.getWorldPosition(this.tmpV2);
    const pH = hand.getWorldPosition(this.tmpV3);

    const toT = targetWrist.clone().sub(S);
    const maxReach = Math.max(0.18, L1 + L2 - 0.02);
    const d = THREE.MathUtils.clamp(toT.length(), 0.14, maxReach);
    const u = toT.normalize();
    const clampedTarget = S.clone().addScaledVector(u, d);

    // Pole vector keeps elbows naturally outward and down
    const pole = new THREE.Vector3(side * 0.65, -0.78, -0.18).normalize();
    pole.addScaledVector(u, -pole.dot(u));
    if (pole.lengthSq() < 1e-4) {
      pole.set(side, -1, 0);
    }
    pole.normalize();

    const a = (L1 * L1 - L2 * L2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, L1 * L1 - a * a));
    const E = S.clone().addScaledVector(u, a).addScaledVector(pole, h);

    // Aim UpperArm -> Elbow E
    const curArmDir = pF.clone().sub(S).normalize();
    const desArmDir = E.clone().sub(S).normalize();
    const armWorldQ = arm.getWorldQuaternion(this.tmpQ1);
    const delta1 = this.tmpQ2.setFromUnitVectors(curArmDir, desArmDir);
    const targetArmWorldQ = delta1.multiply(armWorldQ);
    const parentInvQ = arm.parent.getWorldQuaternion(this.tmpQ3).invert();
    const solvedArmQ = parentInvQ.multiply(targetArmWorldQ);

    const smoothArm = this.smoothQuats.get(`${prefix}Arm`)!;
    smoothArm.slerp(solvedArmQ, 0.38);
    arm.quaternion.copy(smoothArm);
    arm.updateMatrixWorld(true);

    // Aim ForeArm -> clampedTarget wrist
    const S2 = fore.getWorldPosition(this.tmpV1);
    const pH2 = hand.getWorldPosition(this.tmpV2);
    const curForeDir = pH2.clone().sub(S2).normalize();
    const desForeDir = clampedTarget.clone().sub(S2).normalize();
    const foreWorldQ = fore.getWorldQuaternion(this.tmpQ1);
    const delta2 = this.tmpQ2.setFromUnitVectors(curForeDir, desForeDir);
    const targetForeWorldQ = delta2.multiply(foreWorldQ);
    const armWorldInv = arm.getWorldQuaternion(this.tmpQ3).invert();
    const solvedForeQ = armWorldInv.multiply(targetForeWorldQ);

    const smoothFore = this.smoothQuats.get(`${prefix}ForeArm`)!;
    smoothFore.slerp(solvedForeQ, 0.38);
    fore.quaternion.copy(smoothFore);
    fore.updateMatrixWorld(true);

    // Gentle wrist articulation + wave
    const wristEuler = new THREE.Euler(gloss ? 0.14 : -0.05, 0, wavePhase);
    const solvedHandQ = this.restQuats.get(`${prefix}Hand`)!.clone().multiply(new THREE.Quaternion().setFromEuler(wristEuler));
    const smoothHand = this.smoothQuats.get(`${prefix}Hand`)!;
    smoothHand.slerp(solvedHandQ, 0.35);
    hand.quaternion.copy(smoothHand);

    // Finger handshape articulation (fist for COUGH/PAIN, thumb-up/cheek for FEVER, tilak for INDIAN, relaxed open otherwise)
    const isRightActive = prefix === "Right" && gloss !== null;
    let fingerCurl = gloss ? 0.14 : 0.28;
    let indexCurl = fingerCurl;
    let thumbCurl = 0.12;
    if (isRightActive && gloss === "COUGH") {
      fingerCurl = 1.05;
      indexCurl = 0.35;
      thumbCurl = 0.55;
    } else if (isRightActive && (gloss === "PAIN" || gloss === "NO" || gloss === "STOP")) {
      fingerCurl = 0.95;
      indexCurl = 0.95;
      thumbCurl = 0.5;
    } else if (isRightActive && gloss === "FEVER") {
      fingerCurl = 0.92;
      indexCurl = 0.92;
      thumbCurl = 0.08;
    } else if (isRightActive && (gloss === "INDIAN" || gloss === "INDIA")) {
      fingerCurl = 0.85;
      indexCurl = 0.18;
      thumbCurl = 0.25;
    }

    const groups: Array<[string, number]> = [
      ["Index", indexCurl],
      ["Middle", fingerCurl],
      ["Ring", fingerCurl],
      ["Pinky", fingerCurl],
      ["Thumb", thumbCurl]
    ];
    for (const [fName, curl] of groups) {
      for (const seg of ["1", "2", "3"]) {
        const bName = `${prefix}Hand${fName}${seg}`;
        const bone = this.bones[bName];
        const rest = this.restQuats.get(bName);
        const smooth = this.smoothQuats.get(bName);
        if (!bone || !rest || !smooth) continue;
        const axisRot = fName === "Thumb" ? new THREE.Euler(curl * 0.5, 0, side * curl * 0.35) : new THREE.Euler(curl * 0.85, 0, 0);
        const targetQ = rest.clone().multiply(new THREE.Quaternion().setFromEuler(axisRot));
        smooth.slerp(targetQ, 0.32);
        bone.quaternion.copy(smooth);
      }
    }
  }

  private setBlendshape(name: string, target: number, alpha = 0.22): void {
    for (const ref of this.morphRefs) {
      const idx = ref.dict[name];
      if (idx !== undefined) {
        ref.influences[idx] = THREE.MathUtils.lerp(ref.influences[idx], target, alpha);
      }
    }
  }

  private aimFallbackArm(
    upper: THREE.Group,
    fore: THREE.Group,
    hand: THREE.Group,
    shoulderWorld: THREE.Vector3,
    targetWrist: THREE.Vector3,
    side: -1 | 1,
    wavePhase: number
  ): void {
    const rel = targetWrist.clone().sub(shoulderWorld);
    const dir = rel.normalize();
    const elbowDrop = new THREE.Vector3(side * 0.16, -0.25, -0.02).normalize();
    const upperDir = dir.clone().lerp(elbowDrop, 0.45).normalize();

    const down = new THREE.Vector3(0, -1, 0);
    upper.quaternion.setFromUnitVectors(down, upperDir);

    const elbowPos = shoulderWorld.clone().add(upperDir.clone().multiplyScalar(0.26));
    const foreDirWorld = targetWrist.clone().sub(elbowPos).normalize();
    const invUpper = upper.quaternion.clone().invert();
    const foreDirLocal = foreDirWorld.applyQuaternion(invUpper).normalize();
    fore.quaternion.setFromUnitVectors(down, foreDirLocal);

    hand.rotation.set(0.22, 0, wavePhase);
  }

  private mapProceduralTarget(p: [number, number, number]): THREE.Vector3 {
    // Flip X so anatomical RightArm (-X) matches procedural +x right-hand authoring
    return new THREE.Vector3(
      THREE.MathUtils.clamp(-p[0] * 0.88, -0.36, 0.36),
      THREE.MathUtils.clamp(p[1] * 0.62 + 1.24, 1.03, 1.62),
      THREE.MathUtils.clamp(p[2] * 0.85, 0.10, 0.35)
    );
  }

  private loop = (nowMs: number): void => {
    this.animFrameId = requestAnimationFrame(this.loop);
    // Cap avatar render rate (~30fps active, ~15fps idle) to keep mid-range mobile GPUs cool
    const minInterval = this.activeGloss ? 32 : 66;
    if (nowMs - this.lastRenderMs < minInterval) return;
    this.lastRenderMs = nowMs;

    let targetR = this.restR.clone();
    let targetL = this.restL.clone();
    let wavePhase = 0;

    if (this.activeGloss) {
      const elapsed = nowMs - this.clipStartMs;
      if (elapsed >= this.clipDurationMs) {
        this.advanceQueue(nowMs);
      } else {
        const track = this.motionBank[this.activeGloss];
        const tNorm = elapsed / this.clipDurationMs;
        // 150ms smooth SLERP crossfade blend factor
        const blend = Math.min(1, elapsed / 150);

        if (track?.type === "mocap" && track.frames && track.frames.length > 0) {
          const fi = Math.min(track.frames.length - 1, Math.floor(tNorm * track.frames.length));
          const fr = track.frames[fi];
          // Map MediaPipe unmirrored human coordinates directly onto GLB facing +Z (RightArm = -X, LeftArm = +X)
          targetR.set(
            THREE.MathUtils.clamp(fr.rWrist[0] * 0.30, -0.35, 0.18),
            THREE.MathUtils.clamp(fr.rWrist[1] * 0.18 + 1.42, 1.03, 1.62),
            THREE.MathUtils.clamp(Math.abs(fr.rWrist[2]) * 0.08 + 0.16, 0.15, 0.34)
          );
          targetL.set(
            THREE.MathUtils.clamp(fr.lWrist[0] * 0.30, -0.18, 0.35),
            THREE.MathUtils.clamp(fr.lWrist[1] * 0.18 + 1.42, 1.03, 1.62),
            THREE.MathUtils.clamp(Math.abs(fr.lWrist[2]) * 0.08 + 0.16, 0.15, 0.34)
          );
        } else if (track?.rTarget && track?.lTarget) {
          targetR.copy(this.mapProceduralTarget(track.rTarget));
          targetL.copy(this.mapProceduralTarget(track.lTarget));
        } else {
          const code = this.activeGloss.charCodeAt(this.activeGloss.length - 1) || 65;
          targetR.set(-0.14 - (code % 5) * 0.03, 1.38 + (code % 4) * 0.03, 0.28);
          targetL.copy(this.restL);
        }

        if (track?.wave) {
          wavePhase = Math.sin(tNorm * Math.PI * 4) * 0.42;
        }
        if (track?.circle) {
          targetR.x += Math.cos(tNorm * Math.PI * 2) * 0.04;
          targetR.y += Math.sin(tNorm * Math.PI * 2) * 0.04;
        }

        targetR = this.prevR.clone().lerp(targetR, blend);
        targetL = this.prevL.clone().lerp(targetL, blend);
      }
    } else {
      // Gentle idle breathing
      targetR.y += Math.sin(nowMs * 0.002) * 0.01;
      targetL.y += Math.sin(nowMs * 0.002) * 0.01;
    }

    this.curR.lerp(targetR, 0.30);
    this.curL.lerp(targetL, 0.30);

    if (this.glbRoot) {
      this.solveGlbArmIK("Right", -1, this.curR, this.rLen1, this.rLen2, wavePhase, this.activeGloss);
      this.solveGlbArmIK("Left", 1, this.curL, this.lLen1, this.lLen2, 0, this.activeGloss);

      // Head + ARKit 52 Blendshape Facial Grammar (NMMs)
      const head = this.bones["Head"];
      const headRest = this.restQuats.get("Head");
      const headSmooth = this.smoothQuats.get("Head");
      const blinkCycle = (nowMs % 3800) / 3800;
      const blinkVal = blinkCycle > 0.96 ? 1.0 : 0.0;
      this.setBlendshape("eyeBlinkLeft", blinkVal, 0.55);
      this.setBlendshape("eyeBlinkRight", blinkVal, 0.55);

      let headEuler = new THREE.Euler(0, 0, 0);
      if (this.activeGloss && this.activeModality === "YES_NO_Q") {
        this.setBlendshape("browInnerUp", 0.85);
        this.setBlendshape("browOuterUpLeft", 0.78);
        this.setBlendshape("browOuterUpRight", 0.78);
        this.setBlendshape("browDownLeft", 0);
        this.setBlendshape("browDownRight", 0);
        this.setBlendshape("eyeWideLeft", 0.35);
        this.setBlendshape("eyeWideRight", 0.35);
        this.setBlendshape("mouthSmile", 0.12);
        headEuler = new THREE.Euler(0.08, 0, 0);
      } else if (this.activeGloss && this.activeModality === "WH_Q") {
        this.setBlendshape("browInnerUp", 0);
        this.setBlendshape("browOuterUpLeft", 0);
        this.setBlendshape("browOuterUpRight", 0);
        this.setBlendshape("browDownLeft", 0.82);
        this.setBlendshape("browDownRight", 0.82);
        this.setBlendshape("eyeSquintLeft", 0.42);
        this.setBlendshape("eyeSquintRight", 0.42);
        this.setBlendshape("mouthSmile", 0.0);
        headEuler = new THREE.Euler(0.05, 0, 0.08);
      } else if (this.activeGloss && this.activeModality === "NEGATION") {
        this.setBlendshape("browDownLeft", 0.45);
        this.setBlendshape("browDownRight", 0.45);
        this.setBlendshape("browInnerUp", 0);
        this.setBlendshape("mouthFrownLeft", 0.42);
        this.setBlendshape("mouthFrownRight", 0.42);
        this.setBlendshape("mouthSmile", 0.0);
        headEuler = new THREE.Euler(0, Math.sin(nowMs * 0.015) * 0.22, 0);
      } else {
        this.setBlendshape("browInnerUp", 0.06);
        this.setBlendshape("browOuterUpLeft", 0.04);
        this.setBlendshape("browOuterUpRight", 0.04);
        this.setBlendshape("browDownLeft", 0);
        this.setBlendshape("browDownRight", 0);
        this.setBlendshape("eyeWideLeft", 0);
        this.setBlendshape("eyeWideRight", 0);
        this.setBlendshape("eyeSquintLeft", 0);
        this.setBlendshape("eyeSquintRight", 0);
        this.setBlendshape("mouthFrownLeft", 0);
        this.setBlendshape("mouthFrownRight", 0);
        this.setBlendshape("mouthSmile", 0.22);
      }

      if (head && headRest && headSmooth) {
        const targetHeadQ = headRest.clone().multiply(new THREE.Quaternion().setFromEuler(headEuler));
        headSmooth.slerp(targetHeadQ, 0.25);
        head.quaternion.copy(headSmooth);
      }
    } else {
      this.aimFallbackArm(this.rUpperArm, this.rForeArm, this.rHand, new THREE.Vector3(-0.19, 1.43, 0), this.curR, -1, wavePhase);
      this.aimFallbackArm(this.lUpperArm, this.lForeArm, this.lHand, new THREE.Vector3(0.19, 1.43, 0), this.curL, 1, 0);

      if (this.activeGloss && this.activeModality === "YES_NO_Q") {
        this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.066, 0.2);
        this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.066, 0.2);
        this.lBrow.rotation.z = 0.08;
        this.rBrow.rotation.z = -0.08;
        this.headGroup.rotation.set(0.08, 0, 0);
      } else if (this.activeGloss && this.activeModality === "WH_Q") {
        this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.038, 0.2);
        this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.038, 0.2);
        this.lBrow.rotation.z = -0.22;
        this.rBrow.rotation.z = 0.22;
        this.headGroup.rotation.set(0.05, 0, 0.08);
      } else if (this.activeGloss && this.activeModality === "NEGATION") {
        this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.044, 0.2);
        this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.044, 0.2);
        this.lBrow.rotation.z = 0;
        this.rBrow.rotation.z = 0;
        this.headGroup.rotation.set(0, Math.sin(nowMs * 0.015) * 0.25, 0);
      } else {
        this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.048, 0.15);
        this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.048, 0.15);
        this.lBrow.rotation.z = 0;
        this.rBrow.rotation.z = 0;
        this.headGroup.rotation.set(0, 0, 0);
      }
    }

    this.renderer.render(this.scene, this.camera);
  };

  private resizeObserver(): void {
    const ro = new ResizeObserver(() => {
      const w = this.container.clientWidth;
      const h = this.container.clientHeight;
      if (w > 0 && h > 0) {
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
      }
    });
    ro.observe(this.container);
  }

  dispose(): void {
    cancelAnimationFrame(this.animFrameId);
    this.renderer.dispose();
  }
}
