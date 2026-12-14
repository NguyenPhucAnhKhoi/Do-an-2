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
 *   - Real-time hand skeleton & bounding box overlay aligned with object-fit: cover
 */

export const SHAPE_DIM = 107;
export const ORIENT_DIM = 5;
export const FEATURE_DIM = SHAPE_DIM + ORIENT_DIM; // 112
export const UNKNOWN_LABEL = "UNKNOWN";

export const CONFIDENCE_THRESHOLD = 0.72;
export const CLASS_CONFIDENCE_THRESHOLDS = { X: 0.62, V: 0.66 };
export const MIN_PROB_MARGIN = 0.16;
export const MAX_UNKNOWN_PROB = 0.32;
export const OOD_MAX_RATIO = 1.65;
export const OOD_FINGER_MAX_RATIO = 2.25;

export const WINDOW_SIZE = 5;
export const MIN_VOTES = 3;

const MIN_DETECTION_CONF = 0.6;
const MIN_PRESENCE_CONF = 0.6;
const MIN_TRACKING_CONF = 0.6;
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

// 360-degree SO(3)-invariant per-finger Palm-Canonical feature slices inside Part A (0..106)
const FINGER_FEATURE_INDICES = [
  [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 63, 64, 65, 77, 82, 87, 88, 89, 90, 97, 98, 99, 100, 101, 106],
  [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 66, 67, 68, 78, 83, 87, 91, 92, 93, 97, 102, 106],
  [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 69, 70, 71, 79, 84, 88, 91, 94, 95, 98, 103],
  [39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 72, 73, 74, 80, 85, 89, 92, 94, 96, 99, 104],
  [51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 75, 76, 81, 86, 90, 93, 95, 96, 100, 105],
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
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

  // 9. 5x camera-space orientation cues (dims 107..111)
  out[offset++] = eyY;
  out[offset++] = Math.abs(eyX);
  out[offset++] = eyZ;
  out[offset++] = exY;
  out[offset++] = Math.abs(ezZ);

  return out;
}

class LandmarkSmoother {
  constructor(minAlpha = 0.35, maxAlpha = 0.88, velScale = 12.0) {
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
    this.inferBusy = false;
    this.rafId = null;

    this.ort = null;
    this.landmarker = null;
    this.session = null;
    this.inputName = "input";
    this.labels = [];
    this.oodData = null;

    this.smoother = new LandmarkSmoother();
    this.predWindow = [];
    this.probWindow = [];
    this.lastVideoTime = -1;
    this.lastTimestampMs = 0;
    this.fpsEma = 30;
    this.prevFrameMs = 0;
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
      } catch (_) {
        this.landmarker = await createLandmarker("CPU");
      }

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

  resetWindows() {
    this.smoother.reset();
    this.predWindow.length = 0;
    this.probWindow.length = 0;
  }

  start(videoEl, canvasEl, callbacks = {}) {
    if (!this.ready) {
      throw new Error("VslAiEngine chưa được khởi tạo. Gọi init() trước.");
    }
    this.stop();
    this.running = true;
    this.videoEl = videoEl;
    this.canvasEl = canvasEl;
    this.ctx = canvasEl ? canvasEl.getContext("2d") : null;
    this.callbacks = callbacks;
    this.lastVideoTime = -1;
    this.prevFrameMs = performance.now();
    this.resetWindows();

    const loop = () => {
      if (!this.running) return;
      this.rafId = requestAnimationFrame(loop);
      this._tick();
    };
    this.rafId = requestAnimationFrame(loop);
  }

  stop() {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resetWindows();
    if (this.ctx && this.canvasEl) {
      this.ctx.clearRect(0, 0, this.canvasEl.width, this.canvasEl.height);
    }
  }

  _tick() {
    const video = this.videoEl;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return;
    if (video.currentTime === this.lastVideoTime || this.inferBusy) return;

    this.lastVideoTime = video.currentTime;
    this.inferBusy = true;

    const nowMs = performance.now();
    const dtSec = Math.max((nowMs - this.prevFrameMs) / 1000, 1e-4);
    this.prevFrameMs = nowMs;
    this.fpsEma = 0.9 * this.fpsEma + 0.1 * (1 / dtSec);

    let ts = Math.round(nowMs);
    if (ts <= this.lastTimestampMs) ts = this.lastTimestampMs + 1;
    this.lastTimestampMs = ts;

    this._processFrame(video, ts)
      .catch((err) => {
        console.error("[VslAiEngine] frame error:", err);
      })
      .finally(() => {
        this.inferBusy = false;
      });
  }

  async _processFrame(video, timestampMs) {
    const result = this.landmarker.detectForVideo(video, timestampMs);
    const hasHand = result && result.landmarks && result.landmarks.length > 0;

    if (!hasHand) {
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
    const rawCoords = new Array(21);
    for (let i = 0; i < 21; i += 1) {
      const mx = 1.0 - rawLm[i].x;
      const my = rawLm[i].y;
      const mz = rawLm[i].z;
      rawCoords[i] = [mx, my, mz];
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
      if (my < minY) minY = my;
      if (my > maxY) maxY = my;
    }

    const span = Math.max(maxX - minX, maxY - minY);
    if (span < MIN_HAND_BBOX_RATIO) {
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

    const { smoothed, velocity } = this.smoother.update(rawCoords);
    if (velocity > MOTION_VELOCITY_GATE) {
      this._drawOverlay(smoothed, "#f5a524", "Đang ổn định tay...");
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

    // Convert MediaPipe image-normalized (x/W, y/H, z/W) into isotropic physical coordinates
    const aspect = (video.videoHeight || 480) / Math.max(video.videoWidth || 640, 1);
    const isoCoords = smoothed.map((p) => [p[0], p[1] * aspect, p[2]]);
    const feat = extractFeaturesFromCoords(isoCoords);
    const tensor = new this.ort.Tensor("float32", feat, [1, FEATURE_DIM]);
    const outputs = await this.session.run({ [this.inputName]: tensor });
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

    if (topLabel && topCount >= MIN_VOTES) {
      frameState = "stable";
      boxColor = this._getCssColor("--accent", "#22e58b");
      boxCaption = `${topLabel} (${Math.round(conf * 100)}%)`;
      this._drawOverlay(smoothed, boxColor, boxCaption);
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
      this._drawOverlay(smoothed, boxColor, boxCaption);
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

  _drawOverlay(coords, boxColor, caption) {
    const canvas = this.canvasEl;
    const video = this.videoEl;
    const ctx = this.ctx;
    if (!canvas || !video || !ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const ch = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    ctx.clearRect(0, 0, cw, ch);

    // Match exact rendered video box & CSS object-fit: cover mapping
    const vRect = video.getBoundingClientRect();
    const cRect = canvas.getBoundingClientRect();
    const vBoxW = (vRect.width || canvas.clientWidth) * dpr;
    const vBoxH = (vRect.height || canvas.clientHeight) * dpr;
    const vLeft = (vRect.left - cRect.left) * dpr;
    const vTop = (vRect.top - cRect.top) * dpr;

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.max(vBoxW / vw, vBoxH / vh);
    const drawW = vw * scale;
    const drawH = vh * scale;
    const offX = vLeft + (vBoxW - drawW) * 0.5;
    const offY = vTop + (vBoxH - drawH) * 0.5;

    const pts = new Array(21);
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < 21; i += 1) {
      const px = offX + coords[i][0] * drawW;
      const py = offY + coords[i][1] * drawH;
      pts[i] = [px, py];
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }

    const pad = 14 * dpr;
    const x1 = clamp(minX - pad, 4, cw - 4);
    const y1 = clamp(minY - pad, 4, ch - 4);

    ctx.save();

    // Label pill above hand (bounding box hidden on web camera)
    if (caption) {
      ctx.font = `700 ${Math.round(12 * dpr)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(caption).width;
      const pillW = tw + 14 * dpr;
      const pillH = 22 * dpr;
      const pillX = clamp(x1, 4, cw - pillW - 4);
      const pillY = Math.max(4, y1 - pillH - 6 * dpr);

      ctx.fillStyle = "rgba(12, 13, 16, 0.78)";
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(pillX, pillY, pillW, pillH, 6 * dpr);
      } else {
        ctx.rect(pillX, pillY, pillW, pillH);
      }
      ctx.fill();

      ctx.fillStyle = boxColor;
      ctx.textBaseline = "middle";
      ctx.fillText(caption, pillX + 7 * dpr, pillY + pillH * 0.5);
    }

    // Skeleton connections (synced with website primary accent)
    ctx.strokeStyle = this._getCssColor("--accent", "#22e58b");
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 2 * dpr;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < HAND_CONNECTIONS.length; i += 1) {
      const [s, e] = HAND_CONNECTIONS[i];
      ctx.moveTo(pts[s][0], pts[s][1]);
      ctx.lineTo(pts[e][0], pts[e][1]);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Landmark dots
    for (let i = 0; i < 21; i += 1) {
      ctx.beginPath();
      ctx.fillStyle = i === 0 ? "#ff6b4a" : "#f5f3ee";
      ctx.arc(pts[i][0], pts[i][1], (i === 0 ? 4.2 : 3.2) * dpr, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}
