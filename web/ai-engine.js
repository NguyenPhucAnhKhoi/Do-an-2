/**
 * SIGNTYPE — Browser-Native AI Engine (MediaPipe HandLandmarker + ONNX Runtime Web)
 *
 * Exact 1:1 port of the Python inference pipeline (features.py + 3_realtime_infer.py):
 *   - MediaPipe HandLandmarker (VIDEO mode, ../hand_landmarker.task)
 *   - 107-dim occlusion-robust feature vector (63 3D coords + 14 angles + 30 2D ratios/topology)
 *   - Velocity-adaptive EMA LandmarkSmoother + motion stability gate
 *   - ONNX Runtime Web (../sign_classifier.onnx + ../labels.json)
 *   - Sliding window (7 frames, >= 4 votes) + soft probability averaging
 *   - Strict open-set OOD multi-prototype distance gate (../ood_prototypes.json)
 *   - Real-time square target-lock aim box around the tracked hand aligned with object-fit: cover
 */

export const SHAPE_DIM = 111;
export const ORIENT_DIM = 5;
export const FEATURE_DIM = SHAPE_DIM + ORIENT_DIM; // 116
export const UNKNOWN_LABEL = "UNKNOWN";

export const CONFIDENCE_THRESHOLD = 0.72;
export const CLASS_CONFIDENCE_THRESHOLDS = { X: 0.62, V: 0.66 };
export const MIN_PROB_MARGIN = 0.16;
export const MAX_UNKNOWN_PROB = 0.32;
export const OOD_MAX_RATIO = 1.65;
export const OOD_FINGER_MAX_RATIO = 2.25;

export const WINDOW_SIZE = 5;
export const MIN_VOTES = 3;

const MIN_DETECTION_CONF = 0.55;
const MIN_PRESENCE_CONF = 0.50;
const MIN_TRACKING_CONF = 0.45;
const MOTION_VELOCITY_GATE = 0.06;
const MIN_HAND_BBOX_RATIO = 0.08;

const MP_VISION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";
const ORT_WEB_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist";

const JOINT_TRIPLETS = [
  [0, 1, 2], [1, 2, 3], [2, 3, 4],
  [0, 5, 6], [5, 6, 7], [6, 7, 8],
  [0, 9, 10], [9, 10, 11], [10, 11, 12],
  [0, 13, 14], [13, 14, 15], [14, 15, 16],
  [0, 17, 18], [17, 18, 19],
];

const FINGERTIPS = [4, 8, 12, 16, 20];
const FINGER_MCPS = [2, 5, 9, 13, 17];
const FINGER_PIPS = [3, 6, 10, 14, 18];
const PALM_IDXS = [0, 5, 9, 13, 17];
const KNUCKLE_IDXS = [5, 9, 13, 17];
const TIP_PAIR_A = [4, 4, 4, 4, 8, 8, 8, 12, 12, 16];
const TIP_PAIR_B = [8, 12, 16, 20, 12, 16, 20, 16, 20, 20];

// 360-degree SO(3)-invariant per-finger Palm-Canonical feature slices inside Part A (0..110)
const FINGER_FEATURE_INDICES = [
  [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 63, 64, 65, 77, 82, 87, 88, 89, 90, 97, 98, 99, 100, 101, 106, 107, 108, 109, 110],
  [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 66, 67, 68, 78, 83, 87, 91, 92, 93, 97, 102, 106, 107, 110],
  [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 69, 70, 71, 79, 84, 88, 91, 94, 95, 98, 103, 108],
  [39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 72, 73, 74, 80, 85, 89, 92, 94, 96, 99, 104, 109],
  [51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 75, 76, 81, 86, 90, 93, 95, 96, 100, 105],
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Exact 1:1 JS port of ml/features.py::extract_features_from_coords(coords).
 * Produces 112-dim float32 vector: 107 SO(3)-invariant Palm-Canonical shape + 5 orientation cues.
 * @param {Array<[number, number, number]>} coords - 21 isotropic 3D hand landmarks
 * @returns {Float32Array} 112-dim float32 feature vector
 */
export function extractFeaturesFromCoords(coords) {
  if (!coords || coords.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${coords ? coords.length : 0}`);
  }

  const out = new Float32Array(FEATURE_DIM);
  const w0 = coords[0][0];
  const w1 = coords[0][1];
  const w2 = coords[0][2];

  // Relative 3D coordinates normalized by max wrist distance
  const rel = new Array(21);
  let maxDist = 0;
  for (let i = 0; i < 21; i += 1) {
    const dx = coords[i][0] - w0;
    const dy = coords[i][1] - w1;
    const dz = coords[i][2] - w2;
    rel[i] = [dx, dy, dz];
    const d3 = Math.hypot(dx, dy, dz);
    if (d3 > maxDist) maxDist = d3;
  }
  if (maxDist < 1e-6) maxDist = 1.0;

  const u = new Array(21);
  for (let i = 0; i < 21; i += 1) {
    u[i] = [rel[i][0] / maxDist, rel[i][1] / maxDist, rel[i][2] / maxDist];
  }

  // Orthonormal Palm-Canonical basis (e_x, e_y, e_z) — exact 360-deg SO(3) invariance
  let eyX = u[9][0];
  let eyY = u[9][1];
  let eyZ = u[9][2];
  const eyN = Math.hypot(eyX, eyY, eyZ);
  if (eyN < 1e-6) {
    eyX = 0; eyY = -1; eyZ = 0;
  } else {
    eyX /= eyN; eyY /= eyN; eyZ /= eyN;
  }

  let rxX = u[5][0] - u[17][0];
  let rxY = u[5][1] - u[17][1];
  let rxZ = u[5][2] - u[17][2];
  const dotXY = rxX * eyX + rxY * eyY + rxZ * eyZ;
  rxX -= dotXY * eyX;
  rxY -= dotXY * eyY;
  rxZ -= dotXY * eyZ;
  let rxN = Math.hypot(rxX, rxY, rxZ);
  let exX, exY, exZ;
  if (rxN < 1e-6) {
    let fbX = 1, fbY = 0, fbZ = 0;
    if (Math.abs(fbX * eyX + fbY * eyY + fbZ * eyZ) > 0.9) {
      fbX = 0; fbY = 0; fbZ = 1;
    }
    const dFb = fbX * eyX + fbY * eyY + fbZ * eyZ;
    rxX = fbX - dFb * eyX;
    rxY = fbY - dFb * eyY;
    rxZ = fbZ - dFb * eyZ;
    rxN = Math.max(Math.hypot(rxX, rxY, rxZ), 1e-6);
  }
  exX = rxX / rxN;
  exY = rxY / rxN;
  exZ = rxZ / rxN;

  let ezX = exY * eyZ - exZ * eyY;
  let ezY = exZ * eyX - exX * eyZ;
  let ezZ = exX * eyY - exY * eyX;
  const ezN = Math.hypot(ezX, ezY, ezZ);
  if (ezN < 1e-6) {
    ezX = 0; ezY = 0; ezZ = 1;
  } else {
    ezX /= ezN; ezY /= ezN; ezZ /= ezN;
  }

  // 1. 63 Palm-Canonical 3D coordinates (dims 0..62)
  let offset = 0;
  for (let i = 0; i < 21; i += 1) {
    const ux = u[i][0], uy = u[i][1], uz = u[i][2];
    out[offset++] = ux * exX + uy * exY + uz * exZ;
    out[offset++] = ux * eyX + uy * eyY + uz * eyZ;
    out[offset++] = ux * ezX + uy * ezY + uz * ezZ;
  }

  // 2. 14 normalized 3D joint flexion angles in [0, 1] (dims 63..76)
  for (let i = 0; i < JOINT_TRIPLETS.length; i += 1) {
    const [a, b, c] = JOINT_TRIPLETS[i];
    const v1x = u[a][0] - u[b][0];
    const v1y = u[a][1] - u[b][1];
    const v1z = u[a][2] - u[b][2];
    const v2x = u[c][0] - u[b][0];
    const v2y = u[c][1] - u[b][1];
    const v2z = u[c][2] - u[b][2];
    const denom = Math.hypot(v1x, v1y, v1z) * Math.hypot(v2x, v2y, v2z);
    if (denom < 1e-8) {
      out[offset++] = 0.0;
    } else {
      const cosTheta = clamp((v1x * v2x + v1y * v2y + v1z * v2z) / denom, -1.0, 1.0);
      out[offset++] = Math.acos(cosTheta) / Math.PI;
    }
  }

  // 3. 5x 3D extension ratios (dims 77..81)
  for (let i = 0; i < 5; i += 1) {
    const tip = u[FINGERTIPS[i]];
    const mcp = u[FINGER_MCPS[i]];
    const tipW = Math.hypot(tip[0], tip[1], tip[2]);
    const mcpW = Math.max(Math.hypot(mcp[0], mcp[1], mcp[2]), 0.15);
    out[offset++] = clamp(tipW / mcpW, 0.0, 3.0);
  }

  // 4. 5x 3D hook ratios (dims 82..86)
  for (let i = 0; i < 5; i += 1) {
    const tip = u[FINGERTIPS[i]];
    const pip = u[FINGER_PIPS[i]];
    const mcp = u[FINGER_MCPS[i]];
    const tipPip = Math.hypot(tip[0] - pip[0], tip[1] - pip[1], tip[2] - pip[2]);
    const pipMcp = Math.max(Math.hypot(pip[0] - mcp[0], pip[1] - mcp[1], pip[2] - mcp[2]), 0.08);
    out[offset++] = clamp(tipPip / pipMcp, 0.0, 3.0);
  }

  // 5. 10x 3D pairwise fingertip distances (dims 87..96)
  for (let i = 0; i < 10; i += 1) {
    const a = u[TIP_PAIR_A[i]];
    const b = u[TIP_PAIR_B[i]];
    out[offset++] = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  // 6. 4x 3D thumb-tip-to-knuckle distances d(4,5), d(4,9), d(4,13), d(4,17) (dims 97..100)
  const t4 = u[4];
  for (let i = 0; i < KNUCKLE_IDXS.length; i += 1) {
    const k = u[KNUCKLE_IDXS[i]];
    out[offset++] = Math.hypot(t4[0] - k[0], t4[1] - k[1], t4[2] - k[2]);
  }

  // 7. 5x 3D fingertip-to-palm-center distances (dims 101..105)
  let palmX = 0, palmY = 0, palmZ = 0;
  for (let i = 0; i < PALM_IDXS.length; i += 1) {
    const p = u[PALM_IDXS[i]];
    palmX += p[0]; palmY += p[1]; palmZ += p[2];
  }
  palmX /= PALM_IDXS.length;
  palmY /= PALM_IDXS.length;
  palmZ /= PALM_IDXS.length;
  for (let i = 0; i < 5; i += 1) {
    const tip = u[FINGERTIPS[i]];
    out[offset++] = Math.hypot(tip[0] - palmX, tip[1] - palmY, tip[2] - palmZ);
  }

  // 8. 1x 3D thumb-tip-to-index-PIP distance d(4,6) (dim 106)
  out[offset++] = Math.hypot(t4[0] - u[6][0], t4[1] - u[6][1], t4[2] - u[6][2]);

  // 8b. 4x 360-deg & L/R-invariant thumb-protrusion features (dims 107..110: separates O vs S)
  const t3 = u[3];
  const u8 = u[8], u12 = u[12], u16 = u[16];
  out[offset++] =
    Math.hypot(t3[0] - u8[0], t3[1] - u8[1], t3[2] - u8[2]) -
    Math.hypot(t4[0] - u8[0], t4[1] - u8[1], t4[2] - u8[2]);
  out[offset++] =
    Math.hypot(t3[0] - u12[0], t3[1] - u12[1], t3[2] - u12[2]) -
    Math.hypot(t4[0] - u12[0], t4[1] - u12[1], t4[2] - u12[2]);
  out[offset++] =
    Math.hypot(t3[0] - u16[0], t3[1] - u16[1], t3[2] - u16[2]) -
    Math.hypot(t4[0] - u16[0], t4[1] - u16[1], t4[2] - u16[2]);
  const v34x = t4[0] - t3[0], v34y = t4[1] - t3[1], v34z = t4[2] - t3[2];
  const v38x = u8[0] - t3[0], v38y = u8[1] - t3[1], v38z = u8[2] - t3[2];
  const vDenom = Math.hypot(v34x, v34y, v34z) * Math.hypot(v38x, v38y, v38z);
  out[offset++] =
    vDenom > 1e-8 ? clamp((v34x * v38x + v34y * v38y + v34z * v38z) / vDenom, -1.0, 1.0) : 0.0;

  // 9. 5x camera-space orientation cues (dims 111..115)
  out[offset++] = eyY;
  out[offset++] = Math.abs(eyX);
  out[offset++] = eyZ;
  out[offset++] = exY;
  out[offset++] = Math.abs(ezZ);

  return out;
}

class LandmarkSmoother {
  constructor(minAlpha = 0.45, maxAlpha = 0.94, velScale = 16.0) {
    this.minAlpha = minAlpha;
    this.maxAlpha = maxAlpha;
    this.velScale = velScale;
    this.prev = null;
  }

  reset() {
    this.prev = null;
  }

  update(coords) {
    if (!this.prev) {
      this.prev = coords.map((p) => [p[0], p[1], p[2]]);
      return { smoothed: this.prev.map((p) => [p[0], p[1], p[2]]), velocity: 0 };
    }

    let velSum = 0;
    for (let i = 0; i < 21; i += 1) {
      velSum += Math.hypot(coords[i][0] - this.prev[i][0], coords[i][1] - this.prev[i][1]);
    }
    const velocity = velSum / 21;
    const alpha = clamp(this.minAlpha + velocity * this.velScale, this.minAlpha, this.maxAlpha);
    const inv = 1.0 - alpha;

    const smoothed = new Array(21);
    for (let i = 0; i < 21; i += 1) {
      smoothed[i] = [
        alpha * coords[i][0] + inv * this.prev[i][0],
        alpha * coords[i][1] + inv * this.prev[i][1],
        alpha * coords[i][2] + inv * this.prev[i][2],
      ];
    }
    this.prev = smoothed;
    return { smoothed, velocity };
  }
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i += 1) {
    exps[i] /= sum;
  }
  return exps;
}

function computeOodRatio(oodData, predIdx, feat) {
  if (!oodData || !oodData.prototypes || !oodData.radii) return 0;
  const clsProtos = oodData.prototypes[predIdx];
  if (!clsProtos || !clsProtos.length) return 0;

  const shapeDim = Math.min(oodData.shape_dim || SHAPE_DIM, clsProtos[0].length, feat.length);
  let minDist = Infinity;
  let bestProto = clsProtos[0];
  for (let k = 0; k < clsProtos.length; k += 1) {
    const proto = clsProtos[k];
    let sq = 0;
    for (let j = 0; j < shapeDim; j += 1) {
      const diff = proto[j] - feat[j];
      sq += diff * diff;
    }
    const dist = Math.sqrt(sq);
    if (dist < minDist) {
      minDist = dist;
      bestProto = proto;
    }
  }
  const radius = Math.max(oodData.radii[predIdx] || 1e-4, 1e-4);
  let effectiveRatio = minDist / radius;

  // 360-degree-invariant per-finger Palm-Canonical anomaly check (catches 1 wrong finger at ANY angle)
  const clsFingerRadii = oodData.finger_radii?.[predIdx];
  if (Array.isArray(clsFingerRadii) && clsFingerRadii.length === FINGER_FEATURE_INDICES.length) {
    const fingerScale = OOD_MAX_RATIO / OOD_FINGER_MAX_RATIO;
    for (let f = 0; f < FINGER_FEATURE_INDICES.length; f += 1) {
      const idxs = FINGER_FEATURE_INDICES[f];
      let fSq = 0;
      for (let m = 0; m < idxs.length; m += 1) {
        const j = idxs[m];
        if (j >= shapeDim) continue;
        const diff = bestProto[j] - feat[j];
        fSq += diff * diff;
      }
      const fRadius = Math.max(clsFingerRadii[f] || 1e-4, 1e-4);
      const scaledFingerRatio = (Math.sqrt(fSq) / fRadius) * fingerScale;
      if (scaledFingerRatio > effectiveRatio) {
        effectiveRatio = scaledFingerRatio;
      }
    }
  }

  return effectiveRatio;
}

export class VslAiEngine {
  constructor(options = {}) {
    this.modelTaskUrl = options.modelTaskUrl || "../models/hand_landmarker.task";
    this.onnxUrl = options.onnxUrl || "../models/sign_classifier.onnx";
    this.labelsUrl = options.labelsUrl || "../models/labels.json";
    this.oodUrl = options.oodUrl || "../models/ood_prototypes.json";

    this.ready = false;
    this.loadingPromise = null;
    this.running = false;
    this.classifyBusy = false;
    this.rafId = null;
    this.vfcId = null;
    this.delegate = "unknown";

    this.ort = null;
    this.landmarker = null;
    this.session = null;
    this.inputName = "input";
    this.labels = [];
    this.oodData = null;

    this.smoother = new LandmarkSmoother();
    this.predWindow = [];
    this.probWindow = [];
    this.sessionEpoch = 0;

    this.lastVideoTime = -1;
    this.lastPresentedFrames = -1;
    this.lastTimestampMs = 0;
    this.fpsEma = 30;
    this.prevFrameMs = 0;

    // Decoupled visual overlay state (drawn synchronously before async ONNX)
    this.latestDrawCoords = null;
    this.lastBoxColor = "#5aa9ff";
    this.lastBoxCaption = "";
    this.lastFrameState = "catching";
    this.lastConf = 0;
    this._lockPulseUntil = 0;
    this._wasStable = false;
    this._smoothBox = null;
    this._visualPrev = null;

    // Reusable buffers to avoid per-frame GC stalls
    this._rawCoords = Array.from({ length: 21 }, () => [0, 0, 0]);
    this._drawCoords = Array.from({ length: 21 }, () => [0, 0, 0]);
    this._isoCoords = Array.from({ length: 21 }, () => [0, 0, 0]);

    // Cached DOM layout & CSS color (zero getBoundingClientRect / getComputedStyle per frame)
    this._accentColor = "#22e58b";
    this._accentEndColor = "#0ea5e9";
    this._layoutDirty = true;
    this._layout = { cw: 0, ch: 0, dpr: 1, vw: 0, vh: 0, offX: 0, offY: 0, drawW: 0, drawH: 0 };
    this._cachedCaption = "";
    this._cachedCaptionFont = "";
    this._cachedCaptionW = 0;
    this._resizeObserver = null;
    this._themeObserver = null;
    this._onWindowResize = () => {
      this._layoutDirty = true;
    };
  }

  async init(onStatus = () => {}) {
    if (this.ready) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      onStatus("Đang tải bộ nhận diện...");
      const [ortMod, labelsRes, oodRes] = await Promise.all([
        import(`${ORT_WEB_CDN}/ort.min.mjs`),
        fetch(this.labelsUrl, { cache: "no-store" }),
        fetch(this.oodUrl, { cache: "no-store" }).catch(() => null),
      ]);

      if (!labelsRes.ok) {
        throw new Error(`Không tải được ${this.labelsUrl} (HTTP ${labelsRes.status})`);
      }
      this.labels = await labelsRes.json();

      if (oodRes && oodRes.ok) {
        const oodJson = await oodRes.json();
        if (
          Array.isArray(oodJson.labels) &&
          oodJson.labels.length === this.labels.length &&
          oodJson.labels.every((l, idx) => l === this.labels[idx])
        ) {
          this.oodData = oodJson;
        }
      }

      const ort = ortMod.default || ortMod;
      ort.env.wasm.wasmPaths = `${ORT_WEB_CDN}/`;
      ort.env.wasm.numThreads = 1;
      this.ort = ort;

      onStatus("Đang nạp mô hình AI...");
      const onnxResp = await fetch(this.onnxUrl, { cache: "no-store" });
      if (!onnxResp.ok) {
        throw new Error(`Không tải được ${this.onnxUrl} (HTTP ${onnxResp.status})`);
      }
      const onnxBytes = await onnxResp.arrayBuffer();
      this.session = await ort.InferenceSession.create(onnxBytes, {
        executionProviders: ["wasm"],
      });
      this.inputName = this.session.inputNames[0] || "input";

      onStatus("Đang khởi tạo theo dõi bàn tay...");
      const mpVision = await import(`${MP_VISION_CDN}/vision_bundle.mjs`);
      const fileset = await mpVision.FilesetResolver.forVisionTasks(`${MP_VISION_CDN}/wasm`);

      const createLandmarker = async (delegate) =>
        mpVision.HandLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: this.modelTaskUrl,
            delegate,
          },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: MIN_DETECTION_CONF,
          minHandPresenceConfidence: MIN_PRESENCE_CONF,
          minTrackingConfidence: MIN_TRACKING_CONF,
        });

      try {
        this.landmarker = await createLandmarker("GPU");
        this.delegate = "GPU";
      } catch (_) {
        this.landmarker = await createLandmarker("CPU");
        this.delegate = "CPU";
      }
      console.info(`[VslAiEngine] Ready (MediaPipe delegate: ${this.delegate})`);

      this.ready = true;
      onStatus("AI đã sẵn sàng");
    })();

    try {
      await this.loadingPromise;
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  invalidateLayout() {
    this._layoutDirty = true;
  }

  resetWindows() {
    this.sessionEpoch += 1;
    this.smoother.reset();
    this._visualPrev = null;
    this._smoothBox = null;
    this._wasStable = false;
    this._lockPulseUntil = 0;
    this.predWindow.length = 0;
    this.probWindow.length = 0;
    this.lastBoxCaption = "";
    this.lastBoxColor = "#5aa9ff";
    this.lastFrameState = "catching";
    this.lastConf = 0;
  }

  _refreshThemeColor() {
    this._accentColor = this._getCssColor("--accent", "#22e58b");
    this._accentEndColor = this._getCssColor("--accent-end", this._accentColor);
  }

  _attachObservers() {
    this._detachObservers();
    this._refreshThemeColor();

    if (typeof ResizeObserver !== "undefined") {
      this._resizeObserver = new ResizeObserver(() => {
        this._layoutDirty = true;
      });
      if (this.canvasEl) this._resizeObserver.observe(this.canvasEl);
      if (this.videoEl) this._resizeObserver.observe(this.videoEl);
    }
    window.addEventListener("resize", this._onWindowResize, { passive: true });

    if (typeof MutationObserver !== "undefined" && document?.documentElement) {
      this._themeObserver = new MutationObserver(() => {
        this._refreshThemeColor();
      });
      this._themeObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["data-accent", "data-theme", "style"],
      });
    }
  }

  _detachObservers() {
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (this._themeObserver) {
      this._themeObserver.disconnect();
      this._themeObserver = null;
    }
    window.removeEventListener("resize", this._onWindowResize);
  }

  start(videoEl, canvasEl, callbacks = {}) {
    if (!this.ready) {
      throw new Error("VslAiEngine chưa được khởi tạo. Gọi init() trước.");
    }
    this.stop();
    this.running = true;
    this.videoEl = videoEl;
    this.canvasEl = canvasEl;
    this.ctx = canvasEl ? canvasEl.getContext("2d", { alpha: true }) : null;
    this.callbacks = callbacks;
    this.lastVideoTime = -1;
    this.lastPresentedFrames = -1;
    this.prevFrameMs = performance.now();
    this._layoutDirty = true;
    this.latestDrawCoords = null;
    this.resetWindows();
    this._attachObservers();

    // Prefer requestVideoFrameCallback for exact video-frame-to-canvas compositor sync
    if (videoEl && typeof videoEl.requestVideoFrameCallback === "function") {
      const onVideoFrame = (now, metadata) => {
        if (!this.running) return;
        this.vfcId = videoEl.requestVideoFrameCallback(onVideoFrame);
        this._tick(now, metadata);
      };
      this.vfcId = videoEl.requestVideoFrameCallback(onVideoFrame);
    } else {
      const loop = (now) => {
        if (!this.running) return;
        this.rafId = requestAnimationFrame(loop);
        this._tick(now, null);
      };
      this.rafId = requestAnimationFrame(loop);
    }
  }

  stop() {
    this.running = false;
    if (this.vfcId !== null && this.videoEl && typeof this.videoEl.cancelVideoFrameCallback === "function") {
      try {
        this.videoEl.cancelVideoFrameCallback(this.vfcId);
      } catch (_) {}
      this.vfcId = null;
    }
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this._detachObservers();
    this.latestDrawCoords = null;
    this.resetWindows();
    if (this.ctx && this.canvasEl) {
      this.ctx.clearRect(0, 0, this.canvasEl.width, this.canvasEl.height);
    }
  }

  _updateVisualCoords(rawCoords) {
    const out = this._drawCoords;
    if (!this._visualPrev) {
      this._visualPrev = Array.from({ length: 21 }, (_, i) => [
        rawCoords[i][0],
        rawCoords[i][1],
        rawCoords[i][2],
      ]);
      for (let i = 0; i < 21; i += 1) {
        out[i][0] = rawCoords[i][0];
        out[i][1] = rawCoords[i][1];
        out[i][2] = rawCoords[i][2];
      }
      return out;
    }

    // Zero-lag visual filter: alpha = 1.0 on any real movement (>= 0.004), gentle micro-jitter damping only when still
    let moveSum = 0;
    for (let i = 0; i < 21; i += 1) {
      moveSum += Math.hypot(
        rawCoords[i][0] - this._visualPrev[i][0],
        rawCoords[i][1] - this._visualPrev[i][1]
      );
    }
    const meanMove = moveSum / 21;
    let alpha = 1.0;
    if (meanMove <= 0.0015) {
      alpha = 0.65;
    } else if (meanMove < 0.004) {
      alpha = 0.65 + ((meanMove - 0.0015) / 0.0025) * 0.35;
    }

    if (alpha >= 0.999) {
      for (let i = 0; i < 21; i += 1) {
        const rx = rawCoords[i][0];
        const ry = rawCoords[i][1];
        const rz = rawCoords[i][2];
        out[i][0] = rx;
        out[i][1] = ry;
        out[i][2] = rz;
        this._visualPrev[i][0] = rx;
        this._visualPrev[i][1] = ry;
        this._visualPrev[i][2] = rz;
      }
    } else {
      const inv = 1.0 - alpha;
      for (let i = 0; i < 21; i += 1) {
        const sx = alpha * rawCoords[i][0] + inv * this._visualPrev[i][0];
        const sy = alpha * rawCoords[i][1] + inv * this._visualPrev[i][1];
        const sz = alpha * rawCoords[i][2] + inv * this._visualPrev[i][2];
        out[i][0] = sx;
        out[i][1] = sy;
        out[i][2] = sz;
        this._visualPrev[i][0] = sx;
        this._visualPrev[i][1] = sy;
        this._visualPrev[i][2] = sz;
      }
    }
    return out;
  }

  _tick(now, metadata) {
    const video = this.videoEl;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return;

    if (metadata && typeof metadata.presentedFrames === "number") {
      if (metadata.presentedFrames === this.lastPresentedFrames) return;
      this.lastPresentedFrames = metadata.presentedFrames;
    } else {
      if (video.currentTime === this.lastVideoTime) return;
      this.lastVideoTime = video.currentTime;
    }

    const nowMs = typeof now === "number" && now > 0 ? now : performance.now();
    const dtSec = Math.max((nowMs - this.prevFrameMs) / 1000, 1e-4);
    this.prevFrameMs = nowMs;
    this.fpsEma = 0.9 * this.fpsEma + 0.1 * (1 / dtSec);

    let ts = Math.round(nowMs);
    if (ts <= this.lastTimestampMs) ts = this.lastTimestampMs + 1;
    this.lastTimestampMs = ts;

    try {
      this._processFrameSync(video, ts, dtSec);
    } catch (err) {
      console.error("[VslAiEngine] frame error:", err);
    }
  }

  _processFrameSync(video, timestampMs, dtSec) {
    const result = this.landmarker.detectForVideo(video, timestampMs);
    const hasHand = result && result.landmarks && result.landmarks.length > 0;

    if (!hasHand) {
      this.latestDrawCoords = null;
      this.resetWindows();
      this._clearOverlay();
      this.callbacks.onFrameState?.({
        state: "no_hand",
        label: "—",
        confidence: 0,
        oodRatio: 0,
        top2: [],
        fps: this.fpsEma,
      });
      return;
    }

    const rawLm = result.landmarks[0];
    // Flip X to match cv2.flip(frame, 1) used in 3_realtime_infer.py & mirrored <video>
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    const rawCoords = this._rawCoords;
    for (let i = 0; i < 21; i += 1) {
      const mx = 1.0 - rawLm[i].x;
      const my = rawLm[i].y;
      const mz = rawLm[i].z;
      rawCoords[i][0] = mx;
      rawCoords[i][1] = my;
      rawCoords[i][2] = mz;
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
      if (my < minY) minY = my;
      if (my > maxY) maxY = my;
    }

    const span = Math.max(maxX - minX, maxY - minY);
    if (span < MIN_HAND_BBOX_RATIO) {
      this.latestDrawCoords = null;
      this.resetWindows();
      this._clearOverlay();
      this.callbacks.onFrameState?.({
        state: "too_small",
        label: "—",
        confidence: 0,
        oodRatio: 0,
        top2: [],
        fps: this.fpsEma,
      });
      return;
    }

    // 1. Update zero-lag visual coordinates and draw SYNCHRONOUSLY in the exact same paint frame!
    const drawCoords = this._updateVisualCoords(rawCoords);
    this.latestDrawCoords = drawCoords;

    // 2. Update classifier smoother & normalize motion velocity to 30fps baseline
    const { smoothed, velocity } = this.smoother.update(rawCoords);
    const normVelocity = velocity * (0.03333 / clamp(dtSec, 0.01, 0.1));
    if (normVelocity > MOTION_VELOCITY_GATE) {
      this.lastBoxColor = "#f5a524";
      this.lastBoxCaption = "Đang ổn định tay...";
      this.lastFrameState = "moving";
      this.lastConf = 0;
      this._wasStable = false;
      this._drawOverlay(drawCoords, this.lastBoxColor, this.lastBoxCaption);
      this.callbacks.onFrameState?.({
        state: "moving",
        label: "…",
        confidence: 0,
        oodRatio: 0,
        top2: [],
        fps: this.fpsEma,
      });
      return;
    }

    // Paint skeleton immediately before launching async ONNX classifier (0ms async overlay delay!)
    this._drawOverlay(drawCoords, this.lastBoxColor, this.lastBoxCaption);

    if (this.classifyBusy) return;

    // 3. Extract 116-dim feature vector synchronously (<0.03ms) and run ONNX non-blocking
    const aspect = (video.videoHeight || 480) / Math.max(video.videoWidth || 640, 1);
    const isoCoords = this._isoCoords;
    for (let i = 0; i < 21; i += 1) {
      isoCoords[i][0] = smoothed[i][0];
      isoCoords[i][1] = smoothed[i][1] * aspect;
      isoCoords[i][2] = smoothed[i][2];
    }
    const feat = extractFeaturesFromCoords(isoCoords);
    const epoch = this.sessionEpoch;
    this.classifyBusy = true;

    this._classifyAsync(feat, epoch)
      .catch((err) => {
        console.error("[VslAiEngine] classify error:", err);
      })
      .finally(() => {
        this.classifyBusy = false;
      });
  }

  async _classifyAsync(feat, epoch) {
    const tensor = new this.ort.Tensor("float32", feat, [1, FEATURE_DIM]);
    const outputs = await this.session.run({ [this.inputName]: tensor });
    if (!this.running || epoch !== this.sessionEpoch) return;

    const outName = this.session.outputNames[0];
    const logits = outputs[outName].data;
    const probs = softmax(logits);

    this.probWindow.push(probs);
    if (this.probWindow.length > WINDOW_SIZE) this.probWindow.shift();

    // Soft-averaged probabilities over recent stable frames
    const numClasses = this.labels.length;
    const avgProbs = new Float32Array(numClasses);
    const winLen = this.probWindow.length;
    for (let w = 0; w < winLen; w += 1) {
      const p = this.probWindow[w];
      for (let c = 0; c < numClasses; c += 1) {
        avgProbs[c] += p[c];
      }
    }
    for (let c = 0; c < numClasses; c += 1) {
      avgProbs[c] /= winLen;
    }

    // Find Top-1 and Top-2
    let predIdx = 0;
    let secondIdx = 0;
    let bestProb = -1;
    let secondProb = -1;
    let unknownIdx = -1;
    for (let c = 0; c < numClasses; c += 1) {
      if (this.labels[c] === UNKNOWN_LABEL) unknownIdx = c;
      const v = avgProbs[c];
      if (v > bestProb) {
        secondProb = bestProb;
        secondIdx = predIdx;
        bestProb = v;
        predIdx = c;
      } else if (v > secondProb) {
        secondProb = v;
        secondIdx = c;
      }
    }

    const predLabel = this.labels[predIdx];
    const conf = bestProb;
    const unknownProb = unknownIdx >= 0 ? avgProbs[unknownIdx] : 0;
    const margin = secondIdx !== predIdx ? conf - secondProb : conf;
    const top2 = [
      { label: predLabel, prob: conf },
      ...(secondIdx !== predIdx ? [{ label: this.labels[secondIdx], prob: secondProb }] : []),
    ];
    const rankedIdx = Array.from({ length: numClasses }, (_, idx) => idx)
      .sort((a, b) => avgProbs[b] - avgProbs[a])
      .slice(0, 3);
    const top3 = rankedIdx.map((idx) => ({
      label: this.labels[idx],
      prob: avgProbs[idx],
    }));

    let oodRatio = 0;
    let isOod = false;
    if (this.oodData && predLabel !== UNKNOWN_LABEL) {
      oodRatio = computeOodRatio(this.oodData, predIdx, feat);
      isOod = oodRatio > OOD_MAX_RATIO;
    }

    const threshold = CLASS_CONFIDENCE_THRESHOLDS[predLabel] ?? CONFIDENCE_THRESHOLD;
    let frameState = "catching";
    let boxCaption = "Đang bắt ký hiệu...";
    let boxColor = "#5aa9ff";

    if (predLabel === UNKNOWN_LABEL || unknownProb >= MAX_UNKNOWN_PROB) {
      this.predWindow.push(null);
      frameState = "unknown";
      boxCaption = "Chưa rõ dáng tay";
      boxColor = "#ff6b4a";
    } else if (isOod) {
      this.predWindow.push(null);
      frameState = "ood";
      boxCaption = "Chưa rõ dáng tay";
      boxColor = "#ff6b4a";
    } else if (conf < threshold || margin < MIN_PROB_MARGIN) {
      this.predWindow.push(null);
      frameState = "catching";
      boxCaption = `${predLabel} (${Math.round(conf * 100)}%)`;
      boxColor = "#f5a524";
    } else {
      this.predWindow.push(predLabel);
    }

    if (this.predWindow.length > WINDOW_SIZE) this.predWindow.shift();

    // Majority voting over sliding window
    const counts = new Map();
    let topLabel = null;
    let topCount = 0;
    for (let i = 0; i < this.predWindow.length; i += 1) {
      const p = this.predWindow[i];
      if (!p) continue;
      const n = (counts.get(p) || 0) + 1;
      counts.set(p, n);
      if (n > topCount) {
        topCount = n;
        topLabel = p;
      }
    }

    const prevCaption = this.lastBoxCaption;
    const prevColor = this.lastBoxColor;

    if (topLabel && topCount >= MIN_VOTES) {
      frameState = "stable";
      boxColor = this._accentColor;
      boxCaption = `${topLabel} · ${Math.round(conf * 100)}%`;
      if (!this._wasStable) {
        this._lockPulseUntil = performance.now() + 340;
      }
      this._wasStable = true;
      this.lastFrameState = frameState;
      this.lastConf = conf;
      this.lastBoxColor = boxColor;
      this.lastBoxCaption = boxCaption;
      if ((boxCaption !== prevCaption || boxColor !== prevColor) && this.latestDrawCoords) {
        this._drawOverlay(this.latestDrawCoords, boxColor, boxCaption);
      }
      this.callbacks.onFrameState?.({
        state: frameState,
        label: topLabel,
        confidence: conf,
        oodRatio,
        top2,
        top3,
        fps: this.fpsEma,
      });
      this.callbacks.onStablePrediction?.(topLabel, conf, oodRatio);
    } else {
      this._wasStable = false;
      this.lastFrameState = frameState;
      this.lastConf = conf;
      this.lastBoxColor = boxColor;
      this.lastBoxCaption = boxCaption;
      if ((boxCaption !== prevCaption || boxColor !== prevColor) && this.latestDrawCoords) {
        this._drawOverlay(this.latestDrawCoords, boxColor, boxCaption);
      }
      this.callbacks.onFrameState?.({
        state: frameState,
        label: predLabel === UNKNOWN_LABEL ? "?" : predLabel,
        confidence: conf,
        oodRatio,
        top2,
        top3,
        fps: this.fpsEma,
      });
    }
  }

  _getCssColor(varName, fallback) {
    try {
      const val = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
      return val || fallback;
    } catch (_) {
      return fallback;
    }
  }

  _clearOverlay() {
    if (!this.ctx || !this.canvasEl) return;
    this.ctx.clearRect(0, 0, this.canvasEl.width, this.canvasEl.height);
  }

  _ensureLayout(canvas, video) {
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const lay = this._layout;
    if (!this._layoutDirty && lay.cw > 1 && lay.ch > 1 && lay.vw === vw && lay.vh === vh) {
      return lay;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const vRect = video.getBoundingClientRect();
    const cRect = canvas.getBoundingClientRect();
    const cCssW = cRect.width || canvas.clientWidth || 1;
    const cCssH = cRect.height || canvas.clientHeight || 1;
    const cw = Math.max(1, Math.round(cCssW * dpr));
    const ch = Math.max(1, Math.round(cCssH * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const vBoxW = (vRect.width || cCssW) * dpr;
    const vBoxH = (vRect.height || cCssH) * dpr;
    const vLeft = (vRect.left - cRect.left) * dpr;
    const vTop = (vRect.top - cRect.top) * dpr;
    const scale = Math.max(vBoxW / vw, vBoxH / vh);
    const drawW = vw * scale;
    const drawH = vh * scale;
    const offX = vLeft + (vBoxW - drawW) * 0.5;
    const offY = vTop + (vBoxH - drawH) * 0.5;

    lay.cw = cw;
    lay.ch = ch;
    lay.dpr = dpr;
    lay.vw = vw;
    lay.vh = vh;
    lay.offX = offX;
    lay.offY = offY;
    lay.drawW = drawW;
    lay.drawH = drawH;
    this._layoutDirty = false;
    return lay;
  }

  _traceRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(x, y, w, h, r);
    } else {
      const rad = Math.min(r, w * 0.5, h * 0.5);
      ctx.moveTo(x + rad, y);
      ctx.arcTo(x + w, y, x + w, y + h, rad);
      ctx.arcTo(x + w, y + h, x, y + h, rad);
      ctx.arcTo(x, y + h, x, y, rad);
      ctx.arcTo(x, y, x + w, y, rad);
      ctx.closePath();
    }
  }

  _drawOverlay(coords, boxColor, caption) {
    const canvas = this.canvasEl;
    const video = this.videoEl;
    const ctx = this.ctx;
    if (!canvas || !video || !ctx) return;

    const { cw, ch, dpr, offX, offY, drawW, drawH } = this._ensureLayout(canvas, video);
    ctx.clearRect(0, 0, cw, ch);

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < 21; i += 1) {
      const px = offX + coords[i][0] * drawW;
      const py = offY + coords[i][1] * drawH;
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }

    // Anatomy-calibrated tight padding proportional to real palm thickness (hugs hand closely)
    const p0x = offX + coords[0][0] * drawW;
    const p0y = offY + coords[0][1] * drawH;
    const p5x = offX + coords[5][0] * drawW;
    const p5y = offY + coords[5][1] * drawH;
    const p9x = offX + coords[9][0] * drawW;
    const p9y = offY + coords[9][1] * drawH;
    const p17x = offX + coords[17][0] * drawW;
    const p17y = offY + coords[17][1] * drawH;
    const palmPx = Math.max(
      Math.hypot(p5x - p17x, p5y - p17y),
      Math.hypot(p0x - p9x, p0y - p9y) * 0.72
    );

    const isStable = this.lastFrameState === "stable";
    const isError = this.lastFrameState === "ood" || this.lastFrameState === "unknown";
    const isScanning = this.lastFrameState === "catching" || this.lastFrameState === "moving";
    const lockTighten = isStable ? -2.2 * dpr : 0;

    const padX = clamp(palmPx * 0.25, 8 * dpr, 16 * dpr) + lockTighten;
    const padTop = clamp(palmPx * 0.22, 8 * dpr, 15 * dpr) + lockTighten;
    const padBot = clamp(palmPx * 0.16, 7 * dpr, 13 * dpr) + lockTighten;

    const rawW = maxX - minX + padX * 2;
    const rawH = maxY - minY + padTop + padBot;
    const margin = 6 * dpr;
    const maxW = Math.max(48 * dpr, cw - margin * 2);
    const maxH = Math.max(48 * dpr, ch - margin * 2);

    // Follow true hand contour aspect ratio (with gentle floor so 1-finger poses stay balanced)
    const boxW = clamp(Math.max(rawW, rawH * 0.54, 52 * dpr), 52 * dpr, maxW);
    const boxH = clamp(Math.max(rawH, rawW * 0.54, 52 * dpr), 52 * dpr, maxH);
    const cx = (minX + maxX) * 0.5;
    const cy = (minY - padTop + maxY + padBot) * 0.5;

    const tx1 = clamp(cx - boxW * 0.5, margin, cw - boxW - margin);
    const ty1 = clamp(cy - boxH * 0.5, margin, ch - boxH - margin);
    const tx2 = tx1 + boxW;
    const ty2 = ty1 + boxH;

    // Velocity-adaptive box filter: snappy follow on motion, silky zero-jitter lock when steady
    if (!this._smoothBox) {
      this._smoothBox = [tx1, ty1, tx2, ty2];
    } else {
      const sb = this._smoothBox;
      const move =
        (Math.abs(tx1 - sb[0]) +
          Math.abs(ty1 - sb[1]) +
          Math.abs(tx2 - sb[2]) +
          Math.abs(ty2 - sb[3])) *
        0.25;
      const alpha = clamp(0.26 + (move / (18 * dpr)) * 0.58, 0.26, 0.86);
      const inv = 1 - alpha;
      sb[0] = alpha * tx1 + inv * sb[0];
      sb[1] = alpha * ty1 + inv * sb[1];
      sb[2] = alpha * tx2 + inv * sb[2];
      sb[3] = alpha * ty2 + inv * sb[3];
    }

    const [x1, y1, x2, y2] = this._smoothBox;
    const bw = Math.max(20 * dpr, x2 - x1);
    const bh = Math.max(20 * dpr, y2 - y1);
    const minSide = Math.min(bw, bh);

    const primaryCol = isStable
      ? this._accentColor
      : boxColor || (isError ? "#ff5a5f" : "#38bdf8");
    const secondaryCol = isStable
      ? this._accentEndColor || this._accentColor
      : isError
      ? "#fb7185"
      : this.lastFrameState === "moving"
      ? "#fbbf24"
      : this._accentColor;

    const strokeGrad = ctx.createLinearGradient(x1, y1, x2, y2);
    strokeGrad.addColorStop(0, primaryCol);
    strokeGrad.addColorStop(1, secondaryCol);

    const radius = clamp(minSide * 0.12, 9 * dpr, 15 * dpr);
    const cLen = clamp(minSide * 0.2, 13 * dpr, 24 * dpr);
    const now = performance.now();

    ctx.save();

    // 1. Magnetic Lock-On Expanding Echo Pulse
    if (this._lockPulseUntil > now) {
      const t = 1 - (this._lockPulseUntil - now) / 340;
      const expand = t * 11 * dpr;
      this._traceRoundedRect(
        ctx,
        x1 - expand,
        y1 - expand,
        bw + expand * 2,
        bh + expand * 2,
        radius + expand * 0.5
      );
      ctx.strokeStyle = strokeGrad;
      ctx.globalAlpha = (1 - t) * 0.55;
      ctx.lineWidth = 2 * dpr;
      ctx.stroke();
    }

    // 2. Ultra-subtle frosted inner wash + hairline perimeter guide
    this._traceRoundedRect(ctx, x1, y1, bw, bh, radius);
    ctx.fillStyle = strokeGrad;
    ctx.globalAlpha = isStable ? 0.07 : 0.035;
    ctx.fill();

    ctx.strokeStyle = strokeGrad;
    ctx.globalAlpha = isStable ? 0.34 : 0.2;
    ctx.lineWidth = 1.0 * dpr;
    ctx.stroke();

    // 3. Animated Optical Scan Sweep Beam while catching/stabilizing
    if (isScanning) {
      ctx.save();
      this._traceRoundedRect(ctx, x1, y1, bw, bh, radius);
      ctx.clip();
      const phase = (Math.sin(now * 0.0046) + 1) * 0.5;
      const scanY = y1 + phase * bh;
      const bandH = Math.max(22 * dpr, bh * 0.24);
      const scanGrad = ctx.createLinearGradient(0, scanY - bandH, 0, scanY + bandH * 0.35);
      scanGrad.addColorStop(0, "rgba(255,255,255,0)");
      scanGrad.addColorStop(0.72, primaryCol);
      scanGrad.addColorStop(1, "rgba(255,255,255,0)");
      ctx.globalAlpha = 0.16;
      ctx.fillStyle = scanGrad;
      ctx.fillRect(x1, scanY - bandH, bw, bandH * 1.35);

      ctx.globalAlpha = 0.65;
      ctx.fillStyle = strokeGrad;
      ctx.fillRect(x1 + radius * 0.5, scanY - 0.7 * dpr, bw - radius, 1.4 * dpr);
      ctx.restore();
    }

    // 4. Sculpted Luminous Precision Corner Brackets
    ctx.save();
    ctx.globalAlpha = 0.98;
    ctx.strokeStyle = strokeGrad;
    ctx.lineWidth = (isStable ? 3.0 : 2.6) * dpr;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.shadowColor = primaryCol;
    ctx.shadowBlur = (isStable ? 11 : 7) * dpr;
    ctx.beginPath();
    // Top-left
    ctx.moveTo(x1, y1 + cLen);
    ctx.arcTo(x1, y1, x1 + cLen, y1, radius);
    ctx.lineTo(x1 + cLen, y1);
    // Top-right
    ctx.moveTo(x2 - cLen, y1);
    ctx.arcTo(x2, y1, x2, y1 + cLen, radius);
    ctx.lineTo(x2, y1 + cLen);
    // Bottom-right
    ctx.moveTo(x2, y2 - cLen);
    ctx.arcTo(x2, y2, x2 - cLen, y2, radius);
    ctx.lineTo(x2 - cLen, y2);
    // Bottom-left
    ctx.moveTo(x1 + cLen, y2);
    ctx.arcTo(x1, y2, x1, y2 - cLen, radius);
    ctx.lineTo(x1, y2 - cLen);
    ctx.stroke();

    // Subtle cinema autofocus mid-edge lock ticks when stable
    if (isStable && minSide > 84 * dpr) {
      const tick = 5 * dpr;
      const mx = x1 + bw * 0.5;
      const my = y1 + bh * 0.5;
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 0.72;
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.moveTo(mx - tick, y1);
      ctx.lineTo(mx + tick, y1);
      ctx.moveTo(mx - tick, y2);
      ctx.lineTo(mx + tick, y2);
      ctx.moveTo(x1, my - tick);
      ctx.lineTo(x1, my + tick);
      ctx.moveTo(x2, my - tick);
      ctx.lineTo(x2, my + tick);
      ctx.stroke();
    }
    ctx.restore();

    ctx.globalAlpha = 1;

    // 5. Frosted Glass Micro-HUD Status Pill anchored cleanly to the frame
    if (caption) {
      const font = `700 ${Math.round(11.5 * dpr)}px "JetBrains Mono", "Be Vietnam Pro", sans-serif`;
      ctx.font = font;
      if (caption !== this._cachedCaption || font !== this._cachedCaptionFont) {
        this._cachedCaption = caption;
        this._cachedCaptionFont = font;
        this._cachedCaptionW = ctx.measureText(caption).width;
      }
      const dotR = 3.2 * dpr;
      const padL = 10 * dpr;
      const padR = 11 * dpr;
      const dotGap = 7 * dpr;
      const pillW = padL + dotR * 2 + dotGap + this._cachedCaptionW + padR;
      const pillH = 24 * dpr;
      const aboveY = y1 - pillH - 7 * dpr;
      const tuckInside = aboveY < 46 * dpr;
      const idealX = x1 + (bw - pillW) * 0.5;
      const pillX = clamp(idealX, margin, cw - pillW - margin);
      const pillY = tuckInside ? y1 + 8 * dpr : aboveY;
      const pillRad = pillH * 0.5;

      // Frosted dark pill surface
      this._traceRoundedRect(ctx, pillX, pillY, pillW, pillH, pillRad);
      ctx.fillStyle = "rgba(10, 12, 18, 0.80)";
      ctx.fill();

      // Colored hairline border
      ctx.strokeStyle = strokeGrad;
      ctx.globalAlpha = isStable ? 0.78 : 0.48;
      ctx.lineWidth = 1.15 * dpr;
      ctx.stroke();
      ctx.globalAlpha = 1;

      // Inline confidence micro-progress underline clipped to pill
      const confFrac = clamp(this.lastConf || 0, 0, 1);
      if (confFrac > 0.04 && !isError && this.lastFrameState !== "moving") {
        ctx.save();
        this._traceRoundedRect(ctx, pillX, pillY, pillW, pillH, pillRad);
        ctx.clip();
        ctx.fillStyle = strokeGrad;
        ctx.globalAlpha = isStable ? 0.92 : 0.72;
        ctx.fillRect(pillX, pillY + pillH - 2.2 * dpr, pillW * confFrac, 2.2 * dpr);
        ctx.restore();
      }

      // Live glowing status dot
      const dotCx = pillX + padL + dotR;
      const dotCy = pillY + pillH * 0.5;
      const dotAlpha = isScanning ? 0.55 + 0.45 * Math.sin(now * 0.01) : 1;
      ctx.save();
      ctx.beginPath();
      ctx.arc(dotCx, dotCy, dotR, 0, Math.PI * 2);
      ctx.fillStyle = primaryCol;
      ctx.globalAlpha = dotAlpha;
      ctx.shadowColor = primaryCol;
      ctx.shadowBlur = 6 * dpr;
      ctx.fill();
      ctx.restore();

      // Crisp pill text
      ctx.fillStyle = isStable ? "#f8fafc" : primaryCol;
      ctx.textBaseline = "middle";
      ctx.fillText(caption, dotCx + dotR + dotGap, dotCy + 0.5 * dpr);
    }

    ctx.restore();
  }
}
