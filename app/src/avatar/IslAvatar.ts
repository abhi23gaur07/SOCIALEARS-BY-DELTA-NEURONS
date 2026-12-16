import * as THREE from "three";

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

export class IslAvatar {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private headGroup = new THREE.Group();
  private lBrow!: THREE.Mesh;
  private rBrow!: THREE.Mesh;
  private lUpperArm!: THREE.Group;
  private lForeArm!: THREE.Group;
  private rUpperArm!: THREE.Group;
  private rForeArm!: THREE.Group;
  private lHand!: THREE.Group;
  private rHand!: THREE.Group;

  private motionBank: Record<string, MotionTrack> = {};
  private queue: Array<{ gloss: string; modality: string }> = [];
  private activeGloss: string | null = null;
  private activeModality = "STATEMENT";
  private clipStartMs = 0;
  private clipDurationMs = 700;

  // Current interpolated target vectors for 150ms SLERP crossfading
  private curR = new THREE.Vector3(0.22, -0.25, 0.08);
  private curL = new THREE.Vector3(-0.22, -0.25, 0.08);
  private prevR = new THREE.Vector3(0.22, -0.25, 0.08);
  private prevL = new THREE.Vector3(-0.22, -0.25, 0.08);
  private restR = new THREE.Vector3(0.22, -0.25, 0.08);
  private restL = new THREE.Vector3(-0.22, -0.25, 0.08);

  private onGlossChange?: (gloss: string | null) => void;
  private animFrameId = 0;
  private lastRenderMs = 0;

  constructor(private container: HTMLElement, onGlossChange?: (gloss: string | null) => void) {
    this.onGlossChange = onGlossChange;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0b1324");

    const w = container.clientWidth || 420;
    const h = container.clientHeight || 320;
    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 20);
    this.camera.position.set(0, 0.28, 2.55);
    this.camera.lookAt(0, 0.24, 0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    this.renderer.setSize(w, h);
    container.innerHTML = "";
    container.appendChild(this.renderer.domElement);

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.3);
    const dir = new THREE.DirectionalLight(0xffffff, 1.1);
    dir.position.set(1.5, 2.5, 2.5);
    this.scene.add(hemi, dir);

    this.buildHumanoid();
    this.resizeObserver();
    this.loop(performance.now());
  }

  async loadMotionBank(url = "./models/isl_avatar_motions.json"): Promise<void> {
    const res = await fetch(url);
    if (res.ok) {
      this.motionBank = await res.json();
    }
  }

  private buildHumanoid(): void {
    const root = new THREE.Group();
    const skin = new THREE.MeshStandardMaterial({ color: 0xe6b89c, roughness: 0.55 });
    const shirt = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.65 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8 });
    const browMat = new THREE.MeshStandardMaterial({ color: 0x1e1b18, roughness: 0.7 });

    // Torso
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.15, 0.56, 20), shirt);
    torso.position.set(0, 0.08, 0);
    root.add(torso);

    // Shoulders bar
    const shoulders = new THREE.Mesh(new THREE.CapsuleGeometry(0.06, 0.34, 8, 16), shirt);
    shoulders.rotation.z = Math.PI / 2;
    shoulders.position.set(0, 0.33, 0);
    root.add(shoulders);

    // Neck + Head
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.12, 16), skin);
    neck.position.set(0, 0.42, 0);
    root.add(neck);

    this.headGroup.position.set(0, 0.57, 0);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.135, 24, 24), skin);
    head.scale.set(0.92, 1.08, 0.96);
    this.headGroup.add(head);

    // Eyes
    const eyeGeo = new THREE.SphereGeometry(0.017, 12, 12);
    const lEye = new THREE.Mesh(eyeGeo, dark);
    lEye.position.set(-0.045, 0.02, 0.118);
    const rEye = new THREE.Mesh(eyeGeo, dark);
    rEye.position.set(0.045, 0.02, 0.118);
    this.headGroup.add(lEye, rEye);

    // Expressive Eyebrows (NMM Grammar)
    const browGeo = new THREE.BoxGeometry(0.042, 0.011, 0.014);
    this.lBrow = new THREE.Mesh(browGeo, browMat);
    this.lBrow.position.set(-0.045, 0.052, 0.122);
    this.rBrow = new THREE.Mesh(browGeo, browMat);
    this.rBrow.position.set(0.045, 0.052, 0.122);
    this.headGroup.add(this.lBrow, this.rBrow);

    // Mouth
    const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.048, 0.01, 0.012), browMat);
    mouth.position.set(0, -0.05, 0.12);
    this.headGroup.add(mouth);

    root.add(this.headGroup);

    // Arms helper
    const makeArm = (side: -1 | 1) => {
      const upperGroup = new THREE.Group();
      upperGroup.position.set(side * 0.22, 0.33, 0);

      const upperMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.042, 0.22, 8, 12), shirt);
      upperMesh.position.set(0, -0.14, 0);
      upperGroup.add(upperMesh);

      const foreGroup = new THREE.Group();
      foreGroup.position.set(0, -0.28, 0);
      const foreMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.035, 0.20, 8, 12), skin);
      foreMesh.position.set(0, -0.13, 0);
      foreGroup.add(foreMesh);

      const handGroup = new THREE.Group();
      handGroup.position.set(0, -0.26, 0);
      const palm = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.085, 0.024), skin);
      palm.position.set(0, -0.04, 0);
      handGroup.add(palm);

      for (let f = 0; f < 4; f++) {
        const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.009, 0.045, 4, 8), skin);
        finger.position.set(-0.026 + f * 0.017, -0.105, 0);
        handGroup.add(finger);
      }
      const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.01, 0.035, 4, 8), skin);
      thumb.position.set(side * -0.045, -0.05, 0.012);
      thumb.rotation.z = side * 0.6;
      handGroup.add(thumb);

      foreGroup.add(handGroup);
      upperGroup.add(foreGroup);
      root.add(upperGroup);
      return { upperGroup, foreGroup, handGroup };
    };

    const left = makeArm(-1);
    const right = makeArm(1);
    this.lUpperArm = left.upperGroup;
    this.lForeArm = left.foreGroup;
    this.lHand = left.handGroup;
    this.rUpperArm = right.upperGroup;
    this.rForeArm = right.foreGroup;
    this.rHand = right.handGroup;

    this.scene.add(root);
  }

  playGlossSequence(glosses: string[], modality: string): void {
    this.queue = [];
    for (const g of glosses) {
      if (g.startsWith("FS:")) {
        // Expand fingerspelling into rapid letter beats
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

  private aimArm(
    upper: THREE.Group,
    fore: THREE.Group,
    hand: THREE.Group,
    shoulderPos: THREE.Vector3,
    targetWrist: THREE.Vector3,
    side: -1 | 1,
    wavePhase: number
  ): void {
    const rel = targetWrist.clone().sub(shoulderPos);
    const dist = Math.min(Math.max(rel.length(), 0.16), 0.52);
    const dir = rel.normalize();

    // Two-bone analytical IK approximation in front of chest
    const elbowDrop = new THREE.Vector3(side * 0.10, -0.22, 0.04).normalize();
    const upperDir = dir.clone().lerp(elbowDrop, 0.45).normalize();

    const down = new THREE.Vector3(0, -1, 0);
    upper.quaternion.setFromUnitVectors(down, upperDir);

    const elbowPos = shoulderPos.clone().add(upperDir.clone().multiplyScalar(0.28));
    const foreDirWorld = targetWrist.clone().sub(elbowPos).normalize();
    const invUpper = upper.quaternion.clone().invert();
    const foreDirLocal = foreDirWorld.applyQuaternion(invUpper).normalize();
    fore.quaternion.setFromUnitVectors(down, foreDirLocal);

    hand.rotation.set(0.25, 0, wavePhase);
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
          // Map MediaPipe unmirrored signer coordinates to Avatar facing +Z (viewer right = +X)
          targetR.set(
            THREE.MathUtils.clamp(-fr.rWrist[0] * 0.42, -0.35, 0.35),
            THREE.MathUtils.clamp(fr.rWrist[1] * 0.42 + 0.24, -0.25, 0.64),
            THREE.MathUtils.clamp(Math.abs(fr.rWrist[2]) * 0.35 + 0.24, 0.18, 0.44)
          );
          targetL.set(
            THREE.MathUtils.clamp(-fr.lWrist[0] * 0.42, -0.35, 0.35),
            THREE.MathUtils.clamp(fr.lWrist[1] * 0.42 + 0.24, -0.25, 0.64),
            THREE.MathUtils.clamp(Math.abs(fr.lWrist[2]) * 0.35 + 0.24, 0.18, 0.44)
          );
        } else if (track?.rTarget && track?.lTarget) {
          targetR.set(...track.rTarget);
          targetL.set(...track.lTarget);
        } else {
          // Deterministic fallback for fingerspelled letters / unseen tokens
          const code = this.activeGloss.charCodeAt(this.activeGloss.length - 1) || 65;
          targetR.set(0.14 + (code % 5) * 0.03, 0.22 + (code % 4) * 0.04, 0.30);
          targetL.copy(this.restL);
        }

        if (track?.wave) {
          wavePhase = Math.sin(tNorm * Math.PI * 4) * 0.45;
        }
        if (track?.circle) {
          targetR.x += Math.cos(tNorm * Math.PI * 2) * 0.05;
          targetR.y += Math.sin(tNorm * Math.PI * 2) * 0.05;
        }

        targetR = this.prevR.clone().lerp(targetR, blend);
        targetL = this.prevL.clone().lerp(targetL, blend);
      }
    } else {
      // Gentle idle breathing
      targetR.y += Math.sin(nowMs * 0.002) * 0.01;
      targetL.y += Math.sin(nowMs * 0.002) * 0.01;
    }

    this.curR.lerp(targetR, 0.28);
    this.curL.lerp(targetL, 0.28);

    this.aimArm(this.rUpperArm, this.rForeArm, this.rHand, new THREE.Vector3(0.22, 0.33, 0), this.curR, 1, wavePhase);
    this.aimArm(this.lUpperArm, this.lForeArm, this.lHand, new THREE.Vector3(-0.22, 0.33, 0), this.curL, -1, 0);

    // Facial Grammar (NMMs)
    if (this.activeGloss && this.activeModality === "YES_NO_Q") {
      this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.072, 0.2);
      this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.072, 0.2);
      this.lBrow.rotation.z = 0.08;
      this.rBrow.rotation.z = -0.08;
      this.headGroup.rotation.set(0.08, 0, 0);
    } else if (this.activeGloss && this.activeModality === "WH_Q") {
      this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.042, 0.2);
      this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.042, 0.2);
      this.lBrow.rotation.z = -0.22;
      this.rBrow.rotation.z = 0.22;
      this.headGroup.rotation.set(0.05, 0, 0.08);
    } else if (this.activeGloss && this.activeModality === "NEGATION") {
      this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.048, 0.2);
      this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.048, 0.2);
      this.lBrow.rotation.z = 0;
      this.rBrow.rotation.z = 0;
      this.headGroup.rotation.set(0, Math.sin(nowMs * 0.015) * 0.25, 0);
    } else {
      this.lBrow.position.y = THREE.MathUtils.lerp(this.lBrow.position.y, 0.052, 0.15);
      this.rBrow.position.y = THREE.MathUtils.lerp(this.rBrow.position.y, 0.052, 0.15);
      this.lBrow.rotation.z = 0;
      this.rBrow.rotation.z = 0;
      this.headGroup.rotation.set(0, 0, 0);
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
