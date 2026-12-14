/**
 * SIGNTYPE — 3-Phase Kinetic Sign-Typing Engine
 * Strict Sign-Only Flow (no physical A-Y keyboard typing substitute):
 *   Phase 1: Hướng dẫn từng chữ + Khung Webcam thực hành trực tiếp kế bên
 *   Phase 2: Luyện tập (practiceTokens có ảnh gợi ý & sơ đồ 5 ngón)
 *   Phase 3: Kiểm tra (examTokens khác bài luyện, có đồng hồ đếm ngược, 3 mức Dễ / Trung bình / Khó)
 *
 * Integration hook for real MediaPipe + ONNX backend:
 *   window.onSignPrediction(label, confidence, oodRatio)
 */

import {
  CURRICULUM,
  FINGER_NAMES,
  FINGER_STATE_LABELS,
  LETTER_INFO,
  VSL_LETTERS,
  textToVslTokens,
} from "./curriculum.js";
import { OOD_MAX_RATIO, VslAiEngine } from "./ai-engine.js";

const STORAGE_KEY = "signtype_vsl_v2";
const RING_CIRCUMFERENCE = 2 * Math.PI * 18;
const CUR_RING_CIRC = 2 * Math.PI * 36;

const EXAM_DIFFICULTIES = {
  easy: {
    id: "easy",
    label: "Dễ",
    rankOrder: 1,
    secPerChar: 4.5,
    bufferSec: 5,
    minTimeSec: 30,
    tokenRatio: 0.6,
    minTokens: 3,
    passAcc: 70,
    maxSkips: 3,
    hidePhoto: false,
    hideFingers: false,
    ruleSummary: "Đề gọn · ~5s/chữ · Có gợi ý · Đạt ≥ 70% · Tối đa 3 bỏ qua",
    hintDesc: "Có ảnh mẫu & gợi ý 5 ngón",
  },
  medium: {
    id: "medium",
    label: "Trung bình",
    rankOrder: 2,
    secPerChar: 3.0,
    bufferSec: 5,
    minTimeSec: 30,
    tokenRatio: 1.0,
    minTokens: 1,
    passAcc: 80,
    maxSkips: 2,
    hidePhoto: true,
    hideFingers: false,
    ruleSummary: "Đủ đề · ~3.2s/chữ · Ẩn ảnh (giữ 5 ngón) · Đạt ≥ 80% · Tối đa 2 bỏ qua",
    hintDesc: "Ẩn ảnh mẫu, giữ gợi ý 5 ngón",
  },
  hard: {
    id: "hard",
    label: "Khó",
    rankOrder: 3,
    secPerChar: 2.1,
    bufferSec: 4,
    minTimeSec: 25,
    tokenRatio: 1.0,
    minTokens: 1,
    passAcc: 90,
    maxSkips: 0,
    hidePhoto: true,
    hideFingers: true,
    ruleSummary: "Tốc độ cao · ~2.3s/chữ · Ẩn toàn bộ gợi ý · Đạt ≥ 90% · Không bỏ qua",
    hintDesc: "Ẩn toàn bộ gợi ý",
  },
};

function getExamDiff(diffId = state?.examDifficulty) {
  return EXAM_DIFFICULTIES[diffId] || EXAM_DIFFICULTIES.easy;
}

function getExamConfig(lesson, diffId = state?.examDifficulty) {
  const diff = getExamDiff(diffId);
  const baseTokens = lesson.examTokens || lesson.practiceTokens || [];
  let tokens = baseTokens;
  if (diff.tokenRatio < 1 && baseTokens.length > diff.minTokens) {
    const count = Math.max(diff.minTokens, Math.ceil(baseTokens.length * diff.tokenRatio));
    tokens = baseTokens.slice(0, count);
  }
  const charCount = Math.max(1, tokens.join("").length);
  const rawTime = charCount * diff.secPerChar + diff.bufferSec;
  const rounded = Math.round(rawTime / 5) * 5;
  const timeSec = Math.max(diff.minTimeSec, rounded);
  const secPerChar = timeSec / charCount;
  return { diff, tokens, timeSec, secPerChar };
}

const STAGE_COLORS = {
  1: "var(--accent)",
  2: "#5AA9FF",
  3: "#F5A524",
  4: "#E879F9",
};

const STAGE_SHORT_TITLES = {
  1: "Khởi động bàn tay",
  2: "Hình ngón & Hai ngón",
  3: "Chạm ngón & Xoay tay",
  4: "Chinh phục 22 chữ",
};

const ALL_LESSONS = CURRICULUM.flatMap((stage) =>
  stage.lessons.map((lesson) => ({
    ...lesson,
    stageCode: stage.code,
    stageTitle: stage.title,
  }))
);

function flattenTokens(tokens) {
  return tokens.flatMap((word, wIdx) => [...word].map((letter) => ({ letter, wIdx })));
}

function uniqueLessonLetters(lesson) {
  const seen = new Set();
  const out = [];
  for (const l of lesson.newLetters || []) {
    if (!seen.has(l)) {
      seen.add(l);
      out.push(l);
    }
  }
  if (out.length === 0) {
    for (const ch of (lesson.practiceTokens || []).join("")) {
      if (!seen.has(ch)) {
        seen.add(ch);
        out.push(ch);
      }
    }
  }
  return out;
}

function formatSeconds(sec) {
  const s = Math.max(0, Math.ceil(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

// ==================== State ====================
const state = {
  lesson: ALL_LESSONS[0],
  phase: "guide", // 'guide' | 'practice' | 'exam'
  guideLetters: [],
  guideIdx: 0,
  guideVerified: new Set(), // Letters verified via real webcam sign in Phase 1
  practicedThisLesson: false,
  activeTokens: [],
  items: [],
  statuses: [],
  cursor: 0,
  startTime: null,
  lastHitTime: null,
  spmSamples: [],
  sessionMisses: {},
  hits: 0,
  misses: 0,
  skips: 0,
  combo: 0,
  maxCombo: 0,
  blindMode: false,
  soundOn: true,
  camStream: null,
  aiStarting: false,
  aiCooldownUntil: 0,
  aiMissCooldownUntil: 0,
  aiLastMissLabel: null,
  aiHudLockUntil: 0,
  modalAction: "exam",
  examDifficulty: "easy",
  examStarted: false,
  examTotalSec: 45,
  activeView: "practice",
  reviewingLesson: false,
  spellerPracticing: false,
  spellerPhrase: "",
  curriculumSnapshot: null,
  isApplyingRoute: false,
  examDeadlineMs: null,
  examTimerId: null,
  saved: loadSaved(),
};

function loadSaved() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        theme: parsed.theme || "dark",
        accent: parsed.accent || "emerald",
        completed: parsed.completed || {},
        letters: parsed.letters || {},
        lastLessonId: parsed.lastLessonId || null,
        lastPhase: parsed.lastPhase || null,
        lastGuideIdx: Number.isInteger(parsed.lastGuideIdx) ? parsed.lastGuideIdx : 0,
        examDifficulty: EXAM_DIFFICULTIES[parsed.examDifficulty] ? parsed.examDifficulty : "easy",
        graduateName: typeof parsed.graduateName === "string" ? parsed.graduateName : "",
        certLocked: Boolean(parsed.certLocked && parsed.graduateName),
        certIssuedAt: typeof parsed.certIssuedAt === "string" ? parsed.certIssuedAt : "",
        certStyle: parsed.certStyle === "ivory" ? "ivory" : "dark",
      };
    }
  } catch (_) {}
  return {
    theme: "dark",
    accent: "emerald",
    completed: {},
    letters: {},
    lastLessonId: null,
    lastPhase: null,
    lastGuideIdx: 0,
    examDifficulty: "easy",
    graduateName: "",
    certLocked: false,
    certIssuedAt: "",
    certStyle: "dark",
  };
}

function persist() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.saved));
  } catch (_) {}
}

// ==================== Web Audio ====================
let audioCtx = null;

function beep(freq, dur = 0.07, type = "sine", vol = 0.05) {
  if (!state.soundOn) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
    gain.gain.setValueAtTime(vol, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + dur);
  } catch (_) {}
}

const sfxHit = (combo) => beep(480 + Math.min(combo, 12) * 26, 0.07, "triangle", 0.055);
const sfxMiss = () => beep(175, 0.11, "sawtooth", 0.04);
const sfxDone = () =>
  [523, 659, 784, 1046].forEach((f, i) => setTimeout(() => beep(f, 0.13, "triangle", 0.06), i * 70));
const sfxGraduation = () => {
  const notes = [523, 659, 784, 988, 1046, 1318, 1568];
  notes.forEach((f, i) => setTimeout(() => beep(f, 0.22, "triangle", 0.06), i * 85));
  setTimeout(() => {
    [523, 784, 1046, 1568].forEach((f) => beep(f, 0.45, "sine", 0.038));
  }, notes.length * 85 + 30);
};

let fwNoiseBuffer = null;
function getAudioCtx() {
  if (!state.soundOn) return null;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return audioCtx;
  } catch (_) {
    return null;
  }
}

function getNoiseBuffer(ctx) {
  if (fwNoiseBuffer && fwNoiseBuffer.sampleRate === ctx.sampleRate) return fwNoiseBuffer;
  const len = Math.floor(ctx.sampleRate * 0.6);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i += 1) data[i] = Math.random() * 2 - 1;
  fwNoiseBuffer = buf;
  return buf;
}

function sfxFireworkLaunch() {
  const ctx = getAudioCtx();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.Q.value = 3.2;
    bp.frequency.setValueAtTime(520, now);
    bp.frequency.exponentialRampToValueAtTime(1900, now + 0.32);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.024, now + 0.06);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
    src.connect(bp);
    bp.connect(gain);
    gain.connect(ctx.destination);
    src.start(now);
    src.stop(now + 0.36);
  } catch (_) {}
}

function sfxFireworkBoom(intensity = 1) {
  const ctx = getAudioCtx();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    // Deep outdoor bass thump
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(118 * (0.9 + Math.random() * 0.2), now);
    osc.frequency.exponentialRampToValueAtTime(32, now + 0.28);
    oscGain.gain.setValueAtTime(0.095 * intensity, now);
    oscGain.gain.exponentialRampToValueAtTime(0.001, now + 0.3);
    osc.connect(oscGain);
    oscGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.32);

    // Warm air-burst noise shell
    const src = ctx.createBufferSource();
    src.buffer = getNoiseBuffer(ctx);
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(920, now);
    lp.frequency.exponentialRampToValueAtTime(120, now + 0.42);
    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.08 * intensity, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.45);
    src.connect(lp);
    lp.connect(nGain);
    nGain.connect(ctx.destination);
    src.start(now);
    src.stop(now + 0.46);
  } catch (_) {}
}

function sfxFireworkCrackle() {
  const ctx = getAudioCtx();
  if (!ctx) return;
  const pops = 6;
  for (let i = 0; i < pops; i += 1) {
    const delayMs = 90 + Math.random() * 340;
    setTimeout(() => {
      const c = getAudioCtx();
      if (!c) return;
      try {
        const now = c.currentTime;
        const src = c.createBufferSource();
        src.buffer = getNoiseBuffer(c);
        const bp = c.createBiquadFilter();
        bp.type = "bandpass";
        bp.Q.value = 2.4;
        bp.frequency.setValueAtTime(2400 + Math.random() * 2400, now);
        const g = c.createGain();
        g.gain.setValueAtTime(0.028, now);
        g.gain.exponentialRampToValueAtTime(0.001, now + 0.045);
        src.connect(bp);
        bp.connect(g);
        g.connect(c.destination);
        src.start(now);
        src.stop(now + 0.05);
      } catch (_) {}
    }, delayMs);
  }
}

// ==================== DOM ====================
const $ = (id) => document.getElementById(id);

const el = {
  bgAura: $("bgAura"),
  fxLayer: $("fxLayer"),
  fireworksCanvas: $("fireworksCanvas"),
  accentPicker: $("accentPicker"),
  accentTriggerBtn: $("accentTriggerBtn"),
  accentPopover: $("accentPopover"),
  navSegment: $("navSegment"),
  navIndicator: $("navIndicator"),
  navBtns: document.querySelectorAll(".seg-btn"),
  views: document.querySelectorAll(".view"),
  toggleBlindBtn: $("toggleBlindBtn"),
  blindBtnText: $("blindBtnText"),
  toggleSoundBtn: $("toggleSoundBtn"),
  toggleThemeBtn: $("toggleThemeBtn"),
  headerProgressBadge: $("headerProgressBadge"),

  lessonDropdown: $("lessonDropdown"),
  lessonTrigger: $("lessonTrigger"),
  lessonMenu: $("lessonMenu"),
  stageTag: $("stageTag"),
  lessonTitle: $("lessonTitle"),
  phaseStepper: $("phaseStepper"),
  phaseIndicator: $("phaseIndicator"),
  phaseBtnGuide: $("phaseBtnGuide"),
  phaseBtnPractice: $("phaseBtnPractice"),
  phaseBtnExam: $("phaseBtnExam"),
  practiceContextRightHost: $("practiceContextRightHost"),
  contextRight: $("contextRight"),
  statSpm: $("statSpm"),
  statAcc: $("statAcc"),
  statCombo: $("statCombo"),
  statProg: $("statProg"),

  guideStage: $("guideStage"),
  guideCamSlot: $("guideCamSlot"),
  guideImg: $("guideImg"),
  guideLetterChip: $("guideLetterChip"),
  guideStepKicker: $("guideStepKicker"),
  guideHeading: $("guideHeading"),
  guideWristBadge: $("guideWristBadge"),
  guideStepsList: $("guideStepsList"),
  guideTryPill: $("guideTryPill"),
  guideFingerPills: $("guideFingerPills"),
  guideDots: $("guideDots"),
  guidePrevBtn: $("guidePrevBtn"),
  guideNextBtn: $("guideNextBtn"),
  guideNextLabel: $("guideNextLabel"),

  practiceDrillHost: $("practiceDrillHost"),
  drillShell: $("drillShell"),
  examLobby: $("examLobby"),
  examLobbyKicker: $("examLobbyKicker"),
  examLobbyTitle: $("examLobbyTitle"),
  lobbyDiffGrid: $("lobbyDiffGrid"),
  backToPracticeBtn: $("backToPracticeBtn"),
  startExamBtn: $("startExamBtn"),
  startExamBtnLabel: $("startExamBtnLabel"),
  drillCamSlot: $("drillCamSlot"),
  camDock: $("camDock"),
  ribbonStage: $("ribbonStage"),
  examBanner: $("examBanner"),
  examDiffSwitcher: $("examDiffSwitcher"),
  examRuleText: $("examRuleText"),
  examTimerPill: $("examTimerPill"),
  examTimerText: $("examTimerText"),
  examTimerFill: $("examTimerFill"),
  ribbonViewport: $("ribbonViewport"),
  wordRibbon: $("wordRibbon"),
  glidingCaret: $("glidingCaret"),
  lessonProgressFill: $("lessonProgressFill"),
  livePromptText: $("livePromptText"),

  poseImg: $("poseImg"),
  blindVeil: $("blindVeil"),
  bigTargetLetter: $("bigTargetLetter"),
  poseWristTag: $("poseWristTag"),
  poseCue: $("poseCue"),
  fingerPills: $("fingerPills"),

  webcamVideo: $("webcamVideo"),
  webcamOverlay: $("webcamOverlay"),
  camIdle: $("camIdle"),
  toggleCamBtn: $("toggleCamBtn"),
  camLiveDot: $("camLiveDot"),
  camBtnLabel: $("camBtnLabel"),
  lockRingFg: $("lockRingFg"),
  hudLetter: $("hudLetter"),
  hudStatus: $("hudStatus"),
  hudPct: $("hudPct"),
  hudOod: $("hudOod"),

  vslKeyRow: $("vslKeyRow"),
  stagesList: $("stagesList"),
  stageNavBar: $("stageNavBar"),
  curDoneCount: $("curDoneCount"),
  curRingFg: $("curRingFg"),
  curPctLabel: $("curPctLabel"),
  curMasteredLetters: $("curMasteredLetters"),
  curContinueBtn: $("curContinueBtn"),
  curContinueLabel: $("curContinueLabel"),
  curNextFan: $("curNextFan"),

  spellerComposer: $("spellerComposer"),
  spellerBox: $("spellerBox"),
  spellerForm: $("spellerForm"),
  spellerInput: $("spellerInput"),
  spellerCount: $("spellerCount"),
  spellerClearBtn: $("spellerClearBtn"),
  spellerRandomBtn: $("spellerRandomBtn"),
  spellerToolbar: $("spellerToolbar"),
  spellerPlayBtn: $("spellerPlayBtn"),
  spPlayIcon: $("spPlayIcon"),
  spPlayLabel: $("spPlayLabel"),
  spellerSpeedGroup: $("spellerSpeedGroup"),
  spellerCueBar: $("spellerCueBar"),
  spCueLetter: $("spCueLetter"),
  spCueWrist: $("spCueWrist"),
  spCueDesc: $("spCueDesc"),
  spellerCards: $("spellerCards"),
  spellerPracticeWrap: $("spellerPracticeWrap"),
  spellerBackBtn: $("spellerBackBtn"),
  spellerPracticeTitle: $("spellerPracticeTitle"),
  spellerContextRightHost: $("spellerContextRightHost"),
  spellerDrillHost: $("spellerDrillHost"),

  liveTranscriptCard: $("liveTranscriptCard"),
  liveCharCount: $("liveCharCount"),
  liveAutoAppendBtn: $("liveAutoAppendBtn"),
  liveAutoAppendLabel: $("liveAutoAppendLabel"),
  liveOutputShell: $("liveOutputShell"),
  liveOutputBox: $("liveOutputBox"),
  liveTranscript: $("liveTranscript"),
  liveHoldFill: $("liveHoldFill"),
  liveSpaceBtn: $("liveSpaceBtn"),
  liveBackBtn: $("liveBackBtn"),
  liveClearBtn: $("liveClearBtn"),
  liveCopyBtn: $("liveCopyBtn"),
  liveCopyLabel: $("liveCopyLabel"),
  liveLetterBox: $("liveLetterBox"),
  liveConfRing: $("liveConfRing"),
  liveBigLetter: $("liveBigLetter"),
  liveBigConf: $("liveBigConf"),
  liveRefThumb: $("liveRefThumb"),
  liveRefImg: $("liveRefImg"),
  liveRefEmpty: $("liveRefEmpty"),
  liveRefBadge: $("liveRefBadge"),
  liveStatusPill: $("liveStatusPill"),
  liveTop3List: $("liveTop3List"),
  liveCamSlot: $("liveCamSlot"),

  resultModal: $("resultModal"),
  resLessonTag: $("resLessonTag"),
  resHeadline: $("resHeadline"),
  resRank: $("resRank"),
  resSpm: $("resSpm"),
  resAcc: $("resAcc"),
  resHitMiss: $("resHitMiss"),
  resCombo: $("resCombo"),
  resDuration: $("resDuration"),
  resInsight: $("resInsight"),
  spmChart: $("spmChart"),
  modalDiffBox: $("modalDiffBox"),
  modalDiffSummary: $("modalDiffSummary"),
  modalDiffGrid: $("modalDiffGrid"),
  resReplayBtn: $("resReplayBtn"),
  resDrillWeakBtn: $("resDrillWeakBtn"),
  resPrimaryBtn: $("resPrimaryBtn"),

  studyGradStage: $("studyGradStage"),
  studyGradToSpellerBtn: $("studyGradToSpellerBtn"),
  studyGradCelebrateBtn: $("studyGradCelebrateBtn"),
  studyGradReviewBtn: $("studyGradReviewBtn"),
  certStudio: $("certStudio"),
  certLockedState: $("certLockedState"),
  certLockedDesc: $("certLockedDesc"),
  certLockedGoBtn: $("certLockedGoBtn"),
  certLockedRoadmapBtn: $("certLockedRoadmapBtn"),
  certKpiAcc: $("certKpiAcc"),
  certKpiRank: $("certKpiRank"),
  certLockHint: $("certLockHint"),
  certSealedStage: $("certSealedStage"),
  certPreviewWrap: $("certPreviewWrap"),
  gradNameForm: $("gradNameForm"),
  gradNameInput: $("gradNameInput"),
  gradApplyNameBtn: $("gradApplyNameBtn"),
  certStyleSwitch: $("certStyleSwitch"),
  certCanvas: $("certCanvas"),
  gradDownloadBtn: $("gradDownloadBtn"),
  gradSpellerBtn: $("gradSpellerBtn"),
  gradFireworksBtn: $("gradFireworksBtn"),
  gradRoadmapBtn: $("gradRoadmapBtn"),
};

const aiEngine = new VslAiEngine();

// ==================== Theme & Live Brand Accent ====================
function syncDynamicFavicon() {
  const link = document.getElementById("dynamicFavicon") || document.querySelector('link[rel="icon"]');
  if (!link) return;
  const root = document.documentElement;
  const cs = getComputedStyle(root);
  const isLight = root.getAttribute("data-theme") === "light";
  const accent = cs.getPropertyValue("--accent").trim() || "#10e880";
  const ink = cs.getPropertyValue("--accent-ink").trim() || (isLight ? "#ffffff" : "#080b12");
  const gradExpr = cs.getPropertyValue(isLight ? "--brand-grad-light" : "--brand-grad-dark").trim();
  const hexStops = gradExpr ? gradExpr.match(/#[0-9a-f]{6}/gi) : null;
  const stops = hexStops && hexStops.length >= 2 ? hexStops : [accent, accent];
  const stopTags = stops
    .map((c, idx) => {
      const pct = stops.length === 1 ? 0 : Math.round((idx / (stops.length - 1)) * 100);
      return `<stop offset="${pct}%" stop-color="${c}"/>`;
    })
    .join("");
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none">` +
    `<defs><linearGradient id="bg" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">${stopTags}</linearGradient></defs>` +
    `<rect width="32" height="32" rx="9" fill="url(#bg)"/>` +
    `<path d="M11.6 15.6V8.8a1.55 1.55 0 0 1 3.1 0v5.5h.4V7.4a1.55 1.55 0 0 1 3.1 0v6.9h.4V9.3a1.55 1.55 0 0 1 3.1 0v7.2h.4v-3.2a1.45 1.45 0 0 1 2.9 0v5.9c0 4-3.1 7.1-7.2 7.1h-2c-2.9 0-5.3-1.6-6.6-4.2l-2.1-4.1a1.55 1.55 0 0 1 2.65-1.6l1.85 2.2Z" fill="${ink}"/>` +
    `</svg>`;
  link.type = "image/svg+xml";
  link.href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
  if (state.activeView === "certificate" && isCourseCompleted()) {
    renderCertificateCanvas();
  }
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  state.saved.theme = theme;
  persist();
  syncDynamicFavicon();
}

const VALID_ACCENTS = new Set([
  "emerald",
  "cyan",
  "cobalt",
  "violet",
  "navy",
  "crimson",
  "magenta",
  "orange",
  "yellow",
  "sakura",
  "cyber",
  "aurora",
  "royal",
  "oceanic",
  "holo",
  "solaris",
  "tropical",
  "ruby",
  "signsense",
  "nebula",
]);

function applyAccent(accent, { burstEl = null } = {}) {
  const normalized = accent === "titanium" ? "signsense" : accent;
  const safe = VALID_ACCENTS.has(normalized) ? normalized : "emerald";
  document.documentElement.setAttribute("data-accent", safe);
  state.saved.accent = safe;
  persist();
  syncDynamicFavicon();
  el.accentPopover?.querySelectorAll(".accent-opt").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.accent === safe);
  });
  if (burstEl) spawnHitBurst(burstEl, { count: 10 });
}

// ==================== Kinetic FX Engine (Sparks, Floaters, Confetti, Counters) ====================
function triggerElAnim(node, cls) {
  if (!node) return;
  node.classList.remove(cls);
  void node.offsetWidth;
  node.classList.add(cls);
}

function spawnHitBurst(anchorEl, { count = 9, floatText = "", color = null } = {}) {
  if (!el.fxLayer || !anchorEl) return;
  const rect = anchorEl.getBoundingClientRect();
  if (rect.width === 0 && rect.height === 0) return;
  const cx = rect.left + rect.width * 0.5;
  const cy = rect.top + rect.height * 0.5;

  for (let i = 0; i < count; i += 1) {
    const spark = document.createElement("span");
    spark.className = "fx-spark";
    const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.45;
    const dist = 26 + Math.random() * 34;
    spark.style.left = `${cx}px`;
    spark.style.top = `${cy}px`;
    spark.style.setProperty("--dx", `${(Math.cos(angle) * dist).toFixed(1)}px`);
    spark.style.setProperty("--dy", `${(Math.sin(angle) * dist).toFixed(1)}px`);
    spark.style.setProperty("--sz", `${(4 + Math.random() * 3.5).toFixed(1)}px`);
    if (color) spark.style.setProperty("--col", color);
    el.fxLayer.appendChild(spark);
    setTimeout(() => spark.remove(), 600);
  }

  if (floatText) {
    const floater = document.createElement("span");
    floater.className = "fx-float";
    floater.textContent = floatText;
    floater.style.left = `${cx}px`;
    floater.style.top = `${Math.max(24, rect.top - 4)}px`;
    if (color) floater.style.setProperty("--col", color);
    el.fxLayer.appendChild(floater);
    setTimeout(() => floater.remove(), 760);
  }
}

function spawnConfetti(count = 28) {
  if (!el.fxLayer) return;
  const colors = ["var(--accent)", "var(--warm)", "var(--blue)", "#e879f9", "#f5f3ee"];
  const cx = window.innerWidth * 0.5;
  const cy = window.innerHeight * 0.34;
  for (let i = 0; i < count; i += 1) {
    const piece = document.createElement("span");
    piece.className = "fx-confetti";
    const spreadX = (Math.random() - 0.5) * Math.min(540, window.innerWidth * 0.72);
    const fallY = 180 + Math.random() * 240;
    const rot = (Math.random() > 0.5 ? 1 : -1) * (320 + Math.random() * 380);
    piece.style.left = `${cx + (Math.random() - 0.5) * 140}px`;
    piece.style.top = `${cy + (Math.random() - 0.5) * 40}px`;
    piece.style.setProperty("--dx", `${spreadX.toFixed(0)}px`);
    piece.style.setProperty("--dy", `${fallY.toFixed(0)}px`);
    piece.style.setProperty("--rot", `${rot.toFixed(0)}deg`);
    piece.style.setProperty("--dur", `${(1.1 + Math.random() * 0.65).toFixed(2)}s`);
    piece.style.setProperty("--col", colors[i % colors.length]);
    el.fxLayer.appendChild(piece);
    setTimeout(() => piece.remove(), 1850);
  }
}

function isCourseCompleted() {
  return ALL_LESSONS.every((l) => Boolean(state.saved.completed[l.id]));
}

// ==================== Cinema-Grade 3D Volumetric Pyrotechnics Engine ====================
const fwEngine = {
  rafId: null,
  lastTs: 0,
  w: 0,
  h: 0,
  dpr: 1,
  rockets: [],
  particles: [],
  rings: [],
  flashes: [],
  streaks: [],
  spriteCache: new Map(),
  activeWaveCount: 0,
};

function fwHexToRgb(hex) {
  const clean = (hex || "").trim().replace("#", "");
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16),
      parseInt(clean[1] + clean[1], 16),
      parseInt(clean[2] + clean[2], 16),
    ];
  }
  if (clean.length === 6) {
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  }
  return [255, 214, 74];
}

function fwRgba(rgb, a) {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
}

function fwLerpRgb(a, b, t) {
  const c = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * c),
    Math.round(a[1] + (b[1] - a[1]) * c),
    Math.round(a[2] + (b[2] - a[2]) * c),
  ];
}

// Offscreen 64x64 volumetric radial glow orb sprites — GPU-accelerated drawImage bloom at 60-144fps
function fwGetGlowSprite(rgb, isLight) {
  const key = `${isLight ? "L" : "D"}:${rgb[0]},${rgb[1]},${rgb[2]}`;
  const cached = fwEngine.spriteCache.get(key);
  if (cached) return cached;

  const size = 64;
  const half = size / 2;
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d");
  const g = octx.createRadialGradient(half, half, 0, half, half, half);
  if (isLight) {
    g.addColorStop(0, "rgba(255,255,255,0.95)");
    g.addColorStop(0.22, fwRgba(rgb, 0.96));
    g.addColorStop(0.55, fwRgba(rgb, 0.34));
    g.addColorStop(1, fwRgba(rgb, 0));
  } else {
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.18, fwRgba(rgb, 0.92));
    g.addColorStop(0.46, fwRgba(rgb, 0.36));
    g.addColorStop(0.78, fwRgba(rgb, 0.08));
    g.addColorStop(1, fwRgba(rgb, 0));
  }
  octx.fillStyle = g;
  octx.fillRect(0, 0, size, size);

  if (fwEngine.spriteCache.size > 48) {
    const firstKey = fwEngine.spriteCache.keys().next().value;
    fwEngine.spriteCache.delete(firstKey);
  }
  fwEngine.spriteCache.set(key, off);
  return off;
}

function getFireworkPalette() {
  const root = document.documentElement;
  const isLight = root.getAttribute("data-theme") === "light";
  const cs = getComputedStyle(root);
  const gradExpr = cs.getPropertyValue(isLight ? "--brand-grad-light" : "--brand-grad-dark").trim();
  const accent = cs.getPropertyValue("--accent").trim();
  const accentEnd = cs.getPropertyValue("--accent-end").trim();
  const themeHexes = [];
  if (gradExpr) {
    const found = gradExpr.match(/#[0-9a-f]{6}/gi);
    if (found) themeHexes.push(...found);
  }
  if (/^#[0-9a-f]{6}$/i.test(accent)) themeHexes.push(accent);
  if (/^#[0-9a-f]{6}$/i.test(accentEnd)) themeHexes.push(accentEnd);

  const festivalHexes = isLight
    ? ["#1d4ed8", "#e11d48", "#d97706", "#059669", "#7c3aed", "#0284c7", "#db2777", "#ea580c"]
    : ["#ffd84d", "#38e8ff", "#ff4fa3", "#2ef9a9", "#b878ff", "#ff6b6b", "#7df9ff", "#ffb84d"];

  const merged = [...new Set([...themeHexes, ...festivalHexes])];
  return {
    isLight,
    rgbs: merged.map(fwHexToRgb),
    gold: isLight
      ? ["#f59e0b", "#d97706", "#b45309", "#ca8a04"].map(fwHexToRgb)
      : ["#fff8d6", "#ffe066", "#ffbe3b", "#ff9224"].map(fwHexToRgb),
    rose: isLight
      ? ["#e11d48", "#db2777", "#f43f5e"].map(fwHexToRgb)
      : ["#ff6ec7", "#ff4d7d", "#ff9de2"].map(fwHexToRgb),
  };
}

function resizeFireworksCanvas() {
  const canvas = el.fireworksCanvas;
  if (!canvas) return;
  fwEngine.dpr = Math.min(window.devicePixelRatio || 1, 2);
  fwEngine.w = window.innerWidth;
  fwEngine.h = window.innerHeight;
  canvas.width = Math.round(fwEngine.w * fwEngine.dpr);
  canvas.height = Math.round(fwEngine.h * fwEngine.dpr);
}

window.addEventListener("resize", () => {
  if (fwEngine.rafId) resizeFireworksCanvas();
});

function fwDrawDiamondFlare(ctx, x, y, r, colorStr) {
  ctx.save();
  ctx.strokeStyle = colorStr;
  ctx.lineWidth = 1.3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x - r, y);
  ctx.lineTo(x + r, y);
  ctx.moveTo(x, y - r);
  ctx.lineTo(x, y + r);
  const d = r * 0.45;
  ctx.moveTo(x - d, y - d);
  ctx.lineTo(x + d, y + d);
  ctx.moveTo(x + d, y - d);
  ctx.lineTo(x - d, y + d);
  ctx.stroke();
  ctx.restore();
}

function fwSpawnParticle(p) {
  if (fwEngine.particles.length > 2100) {
    fwEngine.particles.splice(0, fwEngine.particles.length - 1700);
  }
  fwEngine.particles.push(p);
}

// Random uniform point on 3D unit sphere for volumetric shell bursts
function fwUnitSphere3D() {
  const u = Math.random() * 2 - 1;
  const theta = Math.random() * Math.PI * 2;
  const s = Math.sqrt(Math.max(0, 1 - u * u));
  return { x: s * Math.cos(theta), y: s * Math.sin(theta), z: u };
}

function fwExplodeShell(rocket) {
  const { x, y, type, scale, primaryRgb, secondaryRgb, tertiaryRgb, isLight } = rocket;
  const pal = getFireworkPalette();
  sfxFireworkBoom(Math.min(1.3, 0.8 * scale));

  // 1. Volumetric Atmospheric Sky Glow
  fwEngine.flashes.push({
    x,
    y,
    r: 22 * scale,
    maxR: (isLight ? 210 : 340) * scale,
    rgb: primaryRgb,
    alpha: isLight ? 0.28 : 0.48,
    decay: 0.044,
  });

  // 2. Cinema Anamorphic Horizontal Lens Streak
  if (scale >= 1.0) {
    fwEngine.streaks.push({
      x,
      y,
      len: 170 * scale,
      maxLen: 360 * scale,
      rgb: primaryRgb,
      alpha: isLight ? 0.48 : 0.72,
      decay: 0.058,
    });
  }

  // 3. Expanding Luminous Shockwave Ring
  fwEngine.rings.push({
    x,
    y,
    r: 10 * scale,
    maxR: 155 * scale,
    rgb: primaryRgb,
    alpha: isLight ? 0.7 : 0.86,
    lineW: 2.8 * scale,
  });

  // --- PATTERN 1: GOLDEN BROCADE KAMURO WATERFALL (sheds falling stardust) ---
  if (type === "kamuro") {
    const count = Math.round(115 * scale);
    for (let i = 0; i < count; i += 1) {
      const sp = fwUnitSphere3D();
      const depth = 0.72 + 0.56 * ((sp.z + 1) * 0.5);
      const spd = (2.8 + Math.pow(Math.random(), 0.45) * 6.4) * scale * depth;
      const rgb = pal.gold[i % pal.gold.length];
      fwSpawnParticle({
        x,
        y,
        vx: sp.x * spd,
        vy: sp.y * spd - 0.65,
        drag: 0.962,
        gravity: 0.088,
        rgb,
        rgbEnd: pal.gold[pal.gold.length - 1],
        size: (2.1 + Math.random() * 1.1) * depth,
        glowScale: 5.4 * depth,
        life: 1,
        decay: 0.0068 + Math.random() * 0.0036,
        trail: [],
        trailMax: 17,
        glitter: true,
        strobe: Math.random() < 0.5,
        shedDust: i % 2 === 0,
        splitMode: null,
      });
    }
    sfxFireworkCrackle();
    return;
  }

  // --- PATTERN 2: 3D TILTED SATURN (Glowing Sphere Planet + Tilted Elliptical Ring) ---
  if (type === "saturn") {
    const tiltX = (Math.random() > 0.5 ? 1 : -1) * (0.38 + Math.random() * 0.25);
    const rotZ = (Math.random() - 0.5) * 0.75;
    const cosZ = Math.cos(rotZ);
    const sinZ = Math.sin(rotZ);

    // Tilted 3D Ring (72 crisp luminous ring beads)
    const ringN = Math.round(72 * scale);
    for (let i = 0; i < ringN; i += 1) {
      const a = (Math.PI * 2 * i) / ringN;
      const rx = Math.cos(a) * 1.18;
      const ry = Math.sin(a) * Math.sin(tiltX) * 1.18;
      const rz = Math.sin(a) * Math.cos(tiltX);
      const vx0 = rx * cosZ - ry * sinZ;
      const vy0 = rx * sinZ + ry * cosZ;
      const depth = 0.75 + 0.5 * ((rz + 1) * 0.5);
      const spd = 6.2 * scale;
      fwSpawnParticle({
        x,
        y,
        vx: vx0 * spd,
        vy: vy0 * spd,
        drag: 0.964,
        gravity: 0.044,
        rgb: secondaryRgb,
        rgbEnd: tertiaryRgb,
        size: 2.4 * depth,
        glowScale: 5.5 * depth,
        life: 1,
        decay: 0.0115 + Math.random() * 0.003,
        trail: [],
        trailMax: 11,
        glitter: i % 3 === 0,
        strobe: true,
        shedDust: false,
        splitMode: null,
      });
    }

    // Glowing Inner Planet Sphere (48 sparks)
    const coreN = Math.round(48 * scale);
    for (let i = 0; i < coreN; i += 1) {
      const sp = fwUnitSphere3D();
      const depth = 0.75 + 0.5 * ((sp.z + 1) * 0.5);
      const spd = (2.6 + Math.random() * 1.4) * scale;
      fwSpawnParticle({
        x,
        y,
        vx: sp.x * spd,
        vy: sp.y * spd,
        drag: 0.96,
        gravity: 0.046,
        rgb: primaryRgb,
        rgbEnd: pal.gold[0],
        size: 2.3 * depth,
        glowScale: 5.8 * depth,
        life: 1,
        decay: 0.0125 + Math.random() * 0.004,
        trail: [],
        trailMax: 8,
        glitter: i % 4 === 0,
        strobe: false,
        shedDust: false,
        splitMode: null,
      });
    }
    return;
  }

  // --- PATTERN 3: CROSSETTE (22 Heavy Comets Splitting Mid-Air into 4 Perpendicular Stars!) ---
  if (type === "crossette") {
    const count = Math.round(22 * scale);
    for (let i = 0; i < count; i += 1) {
      const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.14;
      const spd = (4.8 + Math.random() * 2.2) * scale;
      fwSpawnParticle({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        drag: 0.968,
        gravity: 0.052,
        rgb: i % 2 === 0 ? primaryRgb : secondaryRgb,
        rgbEnd: pal.gold[0],
        size: 3.1,
        glowScale: 6.4,
        life: 1,
        decay: 0.022 + Math.random() * 0.004,
        trail: [],
        trailMax: 12,
        glitter: true,
        strobe: false,
        shedDust: true,
        splitMode: "cross4",
        splitRgb: i % 2 === 0 ? secondaryRgb : tertiaryRgb,
      });
    }
    return;
  }

  // --- PATTERN 4: TROPICAL PALM TREE (Thick Arching Blazing Fronds + Gold Core) ---
  if (type === "palm") {
    const fronds = Math.round(16 * scale);
    for (let i = 0; i < fronds; i += 1) {
      const ang = (Math.PI * 2 * i) / fronds + (Math.random() - 0.5) * 0.16;
      const spd = (5.4 + Math.random() * 2.4) * scale;
      fwSpawnParticle({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 0.8,
        drag: 0.964,
        gravity: 0.095,
        rgb: pal.gold[0],
        rgbEnd: primaryRgb,
        size: 3.4,
        glowScale: 7.2,
        life: 1,
        decay: 0.0105 + Math.random() * 0.003,
        trail: [],
        trailMax: 18,
        glitter: true,
        strobe: false,
        shedDust: true,
        splitMode: "crackle",
        splitRgb: pal.gold[1],
      });
    }
    // Luminous central pistil core
    for (let i = 0; i < 34; i += 1) {
      const sp = fwUnitSphere3D();
      const spd = (1.6 + Math.random() * 2.4) * scale;
      fwSpawnParticle({
        x,
        y,
        vx: sp.x * spd,
        vy: sp.y * spd,
        drag: 0.952,
        gravity: 0.05,
        rgb: secondaryRgb,
        rgbEnd: tertiaryRgb,
        size: 2.0,
        glowScale: 5.0,
        life: 1,
        decay: 0.018 + Math.random() * 0.007,
        trail: [],
        trailMax: 7,
        glitter: true,
        strobe: true,
        shedDust: false,
        splitMode: null,
      });
    }
    return;
  }

  // --- PATTERN 5: LUMINOUS HEART BURST ---
  if (type === "heart") {
    const count = 78;
    const heartScale = 0.42 * scale;
    for (let i = 0; i < count; i += 1) {
      const t = (Math.PI * 2 * i) / count;
      const hx = 16 * Math.pow(Math.sin(t), 3);
      const hy = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
      const rgb = pal.rose[i % pal.rose.length];
      fwSpawnParticle({
        x,
        y,
        vx: hx * heartScale * (0.95 + Math.random() * 0.1),
        vy: hy * heartScale * (0.95 + Math.random() * 0.1),
        drag: 0.96,
        gravity: 0.036,
        rgb,
        rgbEnd: pal.gold[0],
        size: 2.6,
        glowScale: 6.2,
        life: 1,
        decay: 0.0115 + Math.random() * 0.003,
        trail: [],
        trailMax: 10,
        glitter: i % 3 === 0,
        strobe: true,
        shedDust: false,
        splitMode: null,
      });
    }
    return;
  }

  // --- PATTERN 6: ROYAL DOUBLE-PISTIL (Dual Concentric 3D Spheres + Strobe Halo) ---
  if (type === "pistil") {
    const outerN = Math.round(88 * scale);
    for (let i = 0; i < outerN; i += 1) {
      const sp = fwUnitSphere3D();
      const depth = 0.72 + 0.56 * ((sp.z + 1) * 0.5);
      const spd = (6.4 + Math.random() * 1.1) * scale * depth;
      fwSpawnParticle({
        x,
        y,
        vx: sp.x * spd,
        vy: sp.y * spd,
        drag: 0.964,
        gravity: 0.055,
        rgb: primaryRgb,
        rgbEnd: tertiaryRgb,
        size: 2.3 * depth,
        glowScale: 5.6 * depth,
        life: 1,
        decay: 0.011 + Math.random() * 0.004,
        trail: [],
        trailMax: 12,
        glitter: i % 4 === 0,
        strobe: false,
        shedDust: false,
        splitMode: i % 9 === 0 ? "crackle" : null,
        splitRgb: pal.gold[0],
      });
    }
    const innerN = Math.round(52 * scale);
    for (let i = 0; i < innerN; i += 1) {
      const sp = fwUnitSphere3D();
      const depth = 0.74 + 0.52 * ((sp.z + 1) * 0.5);
      const spd = (3.1 + Math.random() * 0.9) * scale * depth;
      fwSpawnParticle({
        x,
        y,
        vx: sp.x * spd,
        vy: sp.y * spd,
        drag: 0.958,
        gravity: 0.05,
        rgb: secondaryRgb,
        rgbEnd: pal.gold[0],
        size: 2.2 * depth,
        glowScale: 5.8 * depth,
        life: 1,
        decay: 0.013 + Math.random() * 0.004,
        trail: [],
        trailMax: 9,
        glitter: true,
        strobe: true,
        shedDust: false,
        splitMode: null,
      });
    }
    return;
  }

  // --- PATTERN 7: 3D COLOR-CHANGING HANABI CHRYSANTHEMUM ---
  const count = Math.round(112 * scale);
  for (let i = 0; i < count; i += 1) {
    const sp = fwUnitSphere3D();
    const depth = 0.7 + 0.6 * ((sp.z + 1) * 0.5);
    const spd = (2.2 + Math.pow(Math.random(), 0.38) * 6.4) * scale * depth;
    const alt = Math.random() < 0.35;
    fwSpawnParticle({
      x,
      y,
      vx: sp.x * spd,
      vy: sp.y * spd,
      drag: 0.966,
      gravity: 0.056,
      rgb: alt ? secondaryRgb : primaryRgb,
      rgbEnd: alt ? tertiaryRgb : secondaryRgb,
      size: (2.1 + Math.random() * 1.1) * depth,
      glowScale: 5.5 * depth,
      life: 1,
      decay: 0.0108 + Math.random() * 0.0045,
      trail: [],
      trailMax: 13,
      glitter: Math.random() < 0.32,
      strobe: Math.random() < 0.35,
      shedDust: Math.random() < 0.14,
      splitMode: null,
    });
  }
}

function fwLaunchRocket({ sxFrac, txFrac, tyFrac, type = "chrysanthemum3d", scale = 1, colorIdx = 0 } = {}) {
  const pal = getFireworkPalette();
  const w = fwEngine.w || window.innerWidth;
  const h = fwEngine.h || window.innerHeight;
  const sx = w * (sxFrac ?? (0.16 + Math.random() * 0.68));
  const sy = h + 16;
  const tx = w * (txFrac ?? (0.14 + Math.random() * 0.72));
  const ty = h * (tyFrac ?? (0.15 + Math.random() * 0.28));
  const flightFrames = 26 + Math.random() * 10;
  const g = 0.098;
  const vx = (tx - sx) / flightFrames;
  const vy = (ty - sy - 0.5 * g * flightFrames * flightFrames) / flightFrames;
  const len = pal.rgbs.length;
  const primaryRgb = pal.rgbs[colorIdx % len];
  const secondaryRgb = pal.rgbs[(colorIdx + 2) % len];
  const tertiaryRgb = pal.rgbs[(colorIdx + 4) % len];

  fwEngine.rockets.push({
    x: sx,
    y: sy,
    vx,
    vy,
    g,
    age: 0,
    maxAge: flightFrames,
    trail: [],
    type,
    scale,
    primaryRgb,
    secondaryRgb,
    tertiaryRgb,
    isLight: pal.isLight,
  });
  sfxFireworkLaunch();
}

function fwTick(now) {
  const canvas = el.fireworksCanvas;
  if (!canvas) {
    fwEngine.rafId = null;
    return;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    fwEngine.rafId = null;
    return;
  }

  const dt = fwEngine.lastTs ? Math.min(2.0, (now - fwEngine.lastTs) / 16.667) : 1;
  fwEngine.lastTs = now;
  const isLight = document.documentElement.getAttribute("data-theme") === "light";

  ctx.setTransform(fwEngine.dpr, 0, 0, fwEngine.dpr, 0, 0);
  ctx.clearRect(0, 0, fwEngine.w, fwEngine.h);
  ctx.globalCompositeOperation = isLight ? "source-over" : "lighter";

  // 1. Volumetric Atmospheric Sky Flashes
  for (let i = fwEngine.flashes.length - 1; i >= 0; i -= 1) {
    const f = fwEngine.flashes[i];
    f.r += (f.maxR - f.r) * 0.2 * dt;
    f.alpha -= f.decay * dt;
    if (f.alpha <= 0.008) {
      fwEngine.flashes.splice(i, 1);
      continue;
    }
    const g = ctx.createRadialGradient(f.x, f.y, 0, f.x, f.y, f.r);
    g.addColorStop(0, isLight ? fwRgba(f.rgb, f.alpha) : `rgba(255,255,255,${(f.alpha * 0.72).toFixed(3)})`);
    g.addColorStop(0.26, fwRgba(f.rgb, f.alpha * 0.62));
    g.addColorStop(0.62, fwRgba(f.rgb, f.alpha * 0.16));
    g.addColorStop(1, fwRgba(f.rgb, 0));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
    ctx.fill();
  }

  // 2. Cinema Anamorphic Horizontal Lens Flares
  for (let i = fwEngine.streaks.length - 1; i >= 0; i -= 1) {
    const st = fwEngine.streaks[i];
    st.len += (st.maxLen - st.len) * 0.22 * dt;
    st.alpha -= st.decay * dt;
    if (st.alpha <= 0.015) {
      fwEngine.streaks.splice(i, 1);
      continue;
    }
    const g = ctx.createLinearGradient(st.x - st.len, st.y, st.x + st.len, st.y);
    g.addColorStop(0, fwRgba(st.rgb, 0));
    g.addColorStop(0.38, fwRgba(st.rgb, st.alpha * 0.45));
    g.addColorStop(0.5, isLight ? fwRgba(st.rgb, st.alpha) : `rgba(255,255,255,${st.alpha.toFixed(3)})`);
    g.addColorStop(0.62, fwRgba(st.rgb, st.alpha * 0.45));
    g.addColorStop(1, fwRgba(st.rgb, 0));
    ctx.fillStyle = g;
    ctx.fillRect(st.x - st.len, st.y - 1.6, st.len * 2, 3.2);
  }

  // 3. Expanding Shockwave Rings
  for (let i = fwEngine.rings.length - 1; i >= 0; i -= 1) {
    const rg = fwEngine.rings[i];
    rg.r += (rg.maxR - rg.r) * 0.13 * dt;
    rg.alpha *= Math.pow(0.9, dt);
    if (rg.alpha <= 0.02) {
      fwEngine.rings.splice(i, 1);
      continue;
    }
    ctx.beginPath();
    ctx.arc(rg.x, rg.y, rg.r, 0, Math.PI * 2);
    ctx.strokeStyle = fwRgba(rg.rgb, rg.alpha);
    ctx.lineWidth = Math.max(0.8, rg.lineW * rg.alpha);
    ctx.stroke();
  }

  // 4. Ascending Blazing Rockets with Golden Spark Tails
  const emberRgb = isLight ? [217, 119, 6] : [255, 220, 128];
  for (let i = fwEngine.rockets.length - 1; i >= 0; i -= 1) {
    const r = fwEngine.rockets[i];
    r.trail.push({ x: r.x, y: r.y });
    if (r.trail.length > 14) r.trail.shift();

    r.x += r.vx * dt;
    r.y += r.vy * dt;
    r.vy += r.g * dt;
    r.age += dt;

    // Continuously shed sparkling golden exhaust trail
    for (let s = 0; s < 2; s += 1) {
      if (Math.random() < 0.78) {
        fwSpawnParticle({
          x: r.x + (Math.random() - 0.5) * 2.4,
          y: r.y + (Math.random() - 0.5) * 2.4,
          vx: -r.vx * 0.14 + (Math.random() - 0.5) * 1.3,
          vy: -r.vy * 0.1 + Math.random() * 1.0,
          drag: 0.92,
          gravity: 0.065,
          rgb: emberRgb,
          rgbEnd: r.primaryRgb,
          size: 1.45,
          glowScale: 3.6,
          life: 0.78,
          decay: 0.048 + Math.random() * 0.028,
          trail: [],
          trailMax: 3,
          glitter: false,
          strobe: false,
          shedDust: false,
          splitMode: null,
        });
      }
    }

    // Tapered glowing comet ribbon
    const rn = r.trail.length;
    if (rn >= 2) {
      const mid = Math.floor(rn * 0.45);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(r.trail[0].x, r.trail[0].y);
      for (let t = 1; t <= mid; t += 1) ctx.lineTo(r.trail[t].x, r.trail[t].y);
      ctx.strokeStyle = fwRgba(emberRgb, isLight ? 0.42 : 0.48);
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(r.trail[mid].x, r.trail[mid].y);
      for (let t = mid + 1; t < rn; t += 1) ctx.lineTo(r.trail[t].x, r.trail[t].y);
      ctx.lineTo(r.x, r.y);
      ctx.strokeStyle = isLight ? fwRgba(r.primaryRgb, 0.92) : "rgba(255,250,235,0.95)";
      ctx.lineWidth = 3.0;
      ctx.stroke();
    }

    // Volumetric glow orb at rocket tip
    const rSprite = fwGetGlowSprite(r.primaryRgb, isLight);
    const rr = 14;
    ctx.drawImage(rSprite, r.x - rr, r.y - rr, rr * 2, rr * 2);

    if (r.age >= r.maxAge) {
      fwEngine.rockets.splice(i, 1);
      fwExplodeShell(r);
    }
  }

  // 5. Explosion Sparks, Color-Morphing Hanabi Trails, Crossette Splits & Kamuro Stardust
  const dustGold = isLight ? [217, 119, 6] : [255, 236, 165];
  for (let i = fwEngine.particles.length - 1; i >= 0; i -= 1) {
    const p = fwEngine.particles[i];
    p.trail.push({ x: p.x, y: p.y });
    if (p.trail.length > p.trailMax) p.trail.shift();

    const dragPow = Math.pow(p.drag, dt);
    p.vx *= dragPow;
    p.vy = p.vy * dragPow + p.gravity * dt;
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.life -= p.decay * dt;

    // Shed shimmering trailing stardust from Golden Kamuro / Palm fronds
    if (p.shedDust && p.life > 0.2 && Math.random() < 0.24) {
      fwSpawnParticle({
        x: p.x + (Math.random() - 0.5) * 2,
        y: p.y + (Math.random() - 0.5) * 2,
        vx: (Math.random() - 0.5) * 0.55,
        vy: Math.random() * 0.45,
        drag: 0.94,
        gravity: 0.032,
        rgb: dustGold,
        rgbEnd: dustGold,
        size: 1.15,
        glowScale: 3.0,
        life: 0.65,
        decay: 0.036 + Math.random() * 0.02,
        trail: [],
        trailMax: 0,
        glitter: Math.random() < 0.35,
        strobe: true,
        shedDust: false,
        splitMode: null,
      });
    }

    // Mid-air Crossette 4-Way Geometric Split or Crackle Sub-Detonation
    if (p.splitMode && p.life <= 0.22) {
      const mode = p.splitMode;
      p.splitMode = null;
      if (mode === "cross4") {
        sfxFireworkCrackle();
        const baseAng = Math.atan2(p.vy, p.vx) + Math.PI / 4;
        for (let c = 0; c < 4; c += 1) {
          const ang = baseAng + (c * Math.PI) / 2;
          const spd = 3.2 + Math.random() * 0.8;
          fwSpawnParticle({
            x: p.x,
            y: p.y,
            vx: Math.cos(ang) * spd,
            vy: Math.sin(ang) * spd,
            drag: 0.954,
            gravity: 0.055,
            rgb: p.splitRgb || dustGold,
            rgbEnd: dustGold,
            size: 2.1,
            glowScale: 5.2,
            life: 0.92,
            decay: 0.022 + Math.random() * 0.008,
            trail: [],
            trailMax: 9,
            glitter: true,
            strobe: true,
            shedDust: false,
            splitMode: null,
          });
        }
      } else if (mode === "crackle") {
        for (let c = 0; c < 6; c += 1) {
          const ang = Math.random() * Math.PI * 2;
          const spd = 1.5 + Math.random() * 2.6;
          fwSpawnParticle({
            x: p.x,
            y: p.y,
            vx: Math.cos(ang) * spd,
            vy: Math.sin(ang) * spd,
            drag: 0.92,
            gravity: 0.05,
            rgb: p.splitRgb || dustGold,
            rgbEnd: dustGold,
            size: 1.6,
            glowScale: 4.2,
            life: 0.88,
            decay: 0.044 + Math.random() * 0.022,
            trail: [],
            trailMax: 4,
            glitter: true,
            strobe: true,
            shedDust: false,
            splitMode: null,
          });
        }
      }
    }

    if (p.life <= 0) {
      fwEngine.particles.splice(i, 1);
      continue;
    }

    // Smooth Hanabi color shift along lifetime
    const curRgb = p.rgbEnd ? fwLerpRgb(p.rgb, p.rgbEnd, 1 - p.life) : p.rgb;
    let alpha = Math.min(1, p.life * 1.32);
    if (p.strobe && p.life < 0.6) {
      alpha *= Math.sin(now * 0.052 + i * 2.9) > -0.18 ? 1 : 0.14;
    }

    // 3-Tier Tapered Silk Comet Ribbon
    const n = p.trail.length;
    if (n >= 2) {
      const q1 = Math.floor(n * 0.35);
      const q2 = Math.floor(n * 0.72);
      ctx.lineCap = "round";

      ctx.beginPath();
      ctx.moveTo(p.trail[0].x, p.trail[0].y);
      for (let t = 1; t <= q1; t += 1) ctx.lineTo(p.trail[t].x, p.trail[t].y);
      ctx.strokeStyle = fwRgba(curRgb, alpha * (isLight ? 0.24 : 0.26));
      ctx.lineWidth = Math.max(0.7, p.size * 0.42);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p.trail[q1].x, p.trail[q1].y);
      for (let t = q1 + 1; t <= q2; t += 1) ctx.lineTo(p.trail[t].x, p.trail[t].y);
      ctx.strokeStyle = fwRgba(curRgb, alpha * (isLight ? 0.58 : 0.64));
      ctx.lineWidth = Math.max(1.0, p.size * 0.76);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(p.trail[q2].x, p.trail[q2].y);
      for (let t = q2 + 1; t < n; t += 1) ctx.lineTo(p.trail[t].x, p.trail[t].y);
      ctx.lineTo(p.x, p.y);
      ctx.strokeStyle =
        p.life > 0.65 && !isLight
          ? `rgba(255,255,255,${(alpha * 0.92).toFixed(3)})`
          : fwRgba(curRgb, alpha * 0.96);
      ctx.lineWidth = p.size;
      ctx.stroke();
    }

    // GPU-Cached Volumetric Neon Plasma Bloom Orb
    const sprite = fwGetGlowSprite(p.life > 0.55 ? p.rgb : p.rgbEnd || p.rgb, isLight);
    const orbR = p.size * (p.glowScale || 4.8) * (0.55 + 0.45 * Math.min(1, p.life * 1.4));
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha * (isLight ? 0.85 : 0.95)));
    ctx.drawImage(sprite, p.x - orbR, p.y - orbR, orbR * 2, orbR * 2);
    ctx.globalAlpha = 1;

    // 8-Point Sparkling Diamond Star Flare on Glitter Peaks
    if (p.glitter && p.life > 0.14 && Math.sin(now * 0.036 + i * 2.1) > 0.78) {
      const flareCol = isLight
        ? fwRgba(curRgb, alpha * 0.95)
        : `rgba(255,254,242,${(alpha * 0.96).toFixed(3)})`;
      fwDrawDiamondFlare(ctx, p.x, p.y, p.size * 3.8, flareCol);
    }
  }

  const stillAlive =
    fwEngine.rockets.length > 0 ||
    fwEngine.particles.length > 0 ||
    fwEngine.rings.length > 0 ||
    fwEngine.flashes.length > 0 ||
    fwEngine.streaks.length > 0 ||
    fwEngine.activeWaveCount > 0;

  if (stillAlive) {
    fwEngine.rafId = requestAnimationFrame(fwTick);
  } else {
    ctx.clearRect(0, 0, fwEngine.w, fwEngine.h);
    fwEngine.rafId = null;
    fwEngine.lastTs = 0;
  }
}

function startFireworksLoop() {
  if (!el.fireworksCanvas) return;
  if (!fwEngine.rafId) {
    resizeFireworksCanvas();
    fwEngine.lastTs = 0;
    fwEngine.rafId = requestAnimationFrame(fwTick);
  }
}

function spawnGrandCelebration() {
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return;
  if (!el.fireworksCanvas) return;
  startFireworksLoop();

  const isBonusSalvo = fwEngine.activeWaveCount > 0 || fwEngine.rockets.length > 2;
  const seed = Math.floor(Math.random() * 12);

  const schedule = isBonusSalvo
    ? [
        { delay: 0, sxFrac: 0.22, txFrac: 0.28, tyFrac: 0.24, type: "saturn", scale: 1.08, colorIdx: seed },
        { delay: 140, sxFrac: 0.78, txFrac: 0.72, tyFrac: 0.24, type: "crossette", scale: 1.08, colorIdx: seed + 1 },
        { delay: 300, sxFrac: 0.5, txFrac: 0.5, tyFrac: 0.2, type: "pistil", scale: 1.18, colorIdx: seed + 2 },
        { delay: 480, sxFrac: 0.36, txFrac: 0.36, tyFrac: 0.28, type: "heart", scale: 1.05, colorIdx: seed + 3 },
        { delay: 620, sxFrac: 0.64, txFrac: 0.54, tyFrac: 0.21, type: "kamuro", scale: 1.28, colorIdx: seed + 4 },
      ]
    : [
        // Act 1: Dramatic Crossed Opening — 3D Hanabi Chrysanthemum + Tilted Saturn + Royal Pistil
        { delay: 0, sxFrac: 0.5, txFrac: 0.5, tyFrac: 0.22, type: "chrysanthemum3d", scale: 1.22, colorIdx: 0 },
        { delay: 260, sxFrac: 0.34, txFrac: 0.2, tyFrac: 0.28, type: "saturn", scale: 1.08, colorIdx: 1 },
        { delay: 420, sxFrac: 0.66, txFrac: 0.8, tyFrac: 0.26, type: "pistil", scale: 1.12, colorIdx: 2 },
        // Act 2: Mid-Air Crossette Split + Tropical Palm + Luminous Heart
        { delay: 920, sxFrac: 0.22, txFrac: 0.34, tyFrac: 0.22, type: "crossette", scale: 1.12, colorIdx: 3 },
        { delay: 1120, sxFrac: 0.78, txFrac: 0.66, tyFrac: 0.23, type: "palm", scale: 1.14, colorIdx: 4 },
        { delay: 1380, sxFrac: 0.5, txFrac: 0.5, tyFrac: 0.25, type: "heart", scale: 1.08, colorIdx: 5 },
        // Act 3: 6-Rocket Sweeping Grand Finale Fan Crescendo
        { delay: 1860, sxFrac: 0.14, txFrac: 0.13, tyFrac: 0.32, type: "pistil", scale: 1.0, colorIdx: 6 },
        { delay: 1980, sxFrac: 0.3, txFrac: 0.28, tyFrac: 0.24, type: "saturn", scale: 1.05, colorIdx: 0 },
        { delay: 2100, sxFrac: 0.44, txFrac: 0.43, tyFrac: 0.19, type: "crossette", scale: 1.1, colorIdx: 2 },
        { delay: 2220, sxFrac: 0.56, txFrac: 0.58, tyFrac: 0.19, type: "chrysanthemum3d", scale: 1.15, colorIdx: 7 },
        { delay: 2340, sxFrac: 0.7, txFrac: 0.73, tyFrac: 0.24, type: "palm", scale: 1.06, colorIdx: 1 },
        { delay: 2460, sxFrac: 0.86, txFrac: 0.87, tyFrac: 0.32, type: "pistil", scale: 1.0, colorIdx: 3 },
        // Crowning Colossal Golden Kamuro Stardust Waterfall
        { delay: 2820, sxFrac: 0.32, txFrac: 0.28, tyFrac: 0.24, type: "kamuro", scale: 1.08, colorIdx: 4 },
        { delay: 2880, sxFrac: 0.68, txFrac: 0.72, tyFrac: 0.24, type: "kamuro", scale: 1.08, colorIdx: 4 },
        { delay: 3040, sxFrac: 0.5, txFrac: 0.5, tyFrac: 0.18, type: "kamuro", scale: 1.38, colorIdx: 0 },
      ];

  fwEngine.activeWaveCount += schedule.length;
  schedule.forEach((item) => {
    setTimeout(() => {
      fwEngine.activeWaveCount = Math.max(0, fwEngine.activeWaveCount - 1);
      startFireworksLoop();
      fwLaunchRocket(item);
    }, item.delay);
  });
}

function vietnameseNameToVsl(rawName) {
  if (!rawName) return "";
  const stripped = rawName
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[đĐ]/g, "D")
    .toUpperCase();
  const validSet = new Set(VSL_LETTERS);
  return [...stripped]
    .filter((ch) => ch === " " || validSet.has(ch))
    .join("")
    .replace(/\s+/g, " ")
    .trim();
}

function getCertificateColors(styleMode) {
  const cs = getComputedStyle(document.documentElement);
  const isIvory = styleMode === "ivory";
  const accent =
    cs.getPropertyValue(isIvory ? "--brand-light" : "--brand-dark").trim() ||
    cs.getPropertyValue("--accent").trim() ||
    "#10e880";
  const accentEnd =
    cs.getPropertyValue(isIvory ? "--brand-light-end" : "--brand-dark-end").trim() ||
    cs.getPropertyValue("--accent-end").trim() ||
    "#0ea5e9";
  const gradExpr = cs
    .getPropertyValue(isIvory ? "--brand-grad-light" : "--brand-grad-dark")
    .trim();
  const hexStops = gradExpr ? gradExpr.match(/#[0-9a-f]{6}/gi) : null;
  const stops = hexStops && hexStops.length >= 2 ? hexStops : [accent, accentEnd];
  const inkOnGrad =
    cs.getPropertyValue(isIvory ? "--brand-light-ink" : "--brand-dark-ink").trim() ||
    (isIvory ? "#ffffff" : "#080b12");
  return { accent, accentEnd, stops, inkOnGrad };
}

function makeLinearGrad(ctx, x0, y0, x1, y1, stops) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  stops.forEach((c, idx) => {
    g.addColorStop(stops.length === 1 ? 0 : idx / (stops.length - 1), c);
  });
  return g;
}

function makeCertCode(name, dateStr) {
  const seed = `${(name || "SIGNTYPE").trim().toUpperCase()}|${dateStr}|VSL22`;
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return `ST-VSL22-${(hash >>> 0).toString(36).toUpperCase().padStart(6, "0").slice(0, 6)}`;
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function renderCertificateCanvas() {
  const canvas = el.certCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const W = canvas.width;
  const H = canvas.height;
  const rawName = state.saved.certLocked ? (state.saved.graduateName || "").trim() : "";
  if (!rawName) {
    ctx.clearRect(0, 0, W, H);
    return;
  }

  const styleMode = state.saved.certStyle === "ivory" ? "ivory" : "dark";
  const isIvory = styleMode === "ivory";
  const { accent, accentEnd, stops, inkOnGrad } = getCertificateColors(styleMode);

  const displayName = rawName;
  const isPlaceholder = false;

  const completedEntries = ALL_LESSONS.map((l) => state.saved.completed[l.id]).filter(Boolean);
  const doneCount = Math.max(completedEntries.length, 0);
  const avgAcc = doneCount
    ? Math.round(completedEntries.reduce((s, x) => s + (x.bestAcc || 95), 0) / doneCount)
    : 100;
  const rankWeight = { S: 3, A: 2, B: 1 };
  const topRank = completedEntries.reduce((best, cur) => {
    return (rankWeight[cur.rank] || 0) > (rankWeight[best] || 0) ? cur.rank : best;
  }, "S");

  const now = new Date();
  const todayStr = `${String(now.getDate()).padStart(2, "0")}/${String(now.getMonth() + 1).padStart(
    2,
    "0"
  )}/${now.getFullYear()}`;
  const dateStr = state.saved.certIssuedAt || todayStr;
  const certCode = makeCertCode(rawName || "VSL22", dateStr);

  // 1. Background Surface
  const bgGrad = ctx.createLinearGradient(0, 0, W, H);
  if (isIvory) {
    bgGrad.addColorStop(0, "#fdfbf6");
    bgGrad.addColorStop(0.5, "#f7f3e8");
    bgGrad.addColorStop(1, "#f2ecdd");
  } else {
    bgGrad.addColorStop(0, "#0a0e18");
    bgGrad.addColorStop(0.5, "#101624");
    bgGrad.addColorStop(1, "#090c14");
  }
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, W, H);

  // 2. Soft Dual-Lobe Atmospheric Corner Glows (synced to active accent theme)
  ctx.save();
  ctx.globalAlpha = isIvory ? 0.14 : 0.22;
  const glow1 = ctx.createRadialGradient(220, 140, 20, 220, 140, 560);
  glow1.addColorStop(0, accent);
  glow1.addColorStop(1, "transparent");
  ctx.fillStyle = glow1;
  ctx.fillRect(0, 0, W, H);

  const glow2 = ctx.createRadialGradient(W - 220, H - 140, 20, W - 220, H - 140, 580);
  glow2.addColorStop(0, accentEnd);
  glow2.addColorStop(1, "transparent");
  ctx.fillStyle = glow2;
  ctx.fillRect(0, 0, W, H);
  ctx.restore();

  // 3. Subtle Geometric Dot Watermark Matrix
  ctx.save();
  ctx.fillStyle = isIvory ? "rgba(18, 22, 34, 0.045)" : "rgba(255, 255, 255, 0.035)";
  for (let gx = 80; gx <= W - 80; gx += 42) {
    for (let gy = 80; gy <= H - 80; gy += 42) {
      ctx.beginPath();
      ctx.arc(gx, gy, 1.3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  // 4. Double Diplomatic Border + Geometric Corner Ornaments
  const borderGrad = makeLinearGrad(ctx, 36, 36, W - 36, H - 36, stops);
  ctx.save();
  drawRoundedRectPath(ctx, 34, 34, W - 68, H - 68, 24);
  ctx.lineWidth = 4;
  ctx.strokeStyle = borderGrad;
  ctx.stroke();

  drawRoundedRectPath(ctx, 50, 50, W - 100, H - 100, 16);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = isIvory ? "rgba(18, 22, 34, 0.18)" : "rgba(255, 255, 255, 0.16)";
  ctx.stroke();

  // Architectural Corner Brackets
  const corners = [
    [66, 66, 1, 1],
    [W - 66, 66, -1, 1],
    [66, H - 66, 1, -1],
    [W - 66, H - 66, -1, -1],
  ];
  ctx.lineWidth = 3.2;
  ctx.strokeStyle = borderGrad;
  ctx.lineCap = "round";
  corners.forEach(([cx, cy, dx, dy]) => {
    ctx.beginPath();
    ctx.moveTo(cx, cy + dy * 38);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + dx * 38, cy);
    ctx.stroke();
  });
  ctx.restore();

  // 5. Top Brand Crest (signtype. Hand Squircle + Wordmark)
  const logoSize = 54;
  const brandTotalW = 248;
  const brandX = W / 2 - brandTotalW / 2;
  const brandY = 98;
  ctx.save();
  drawRoundedRectPath(ctx, brandX, brandY, logoSize, logoSize, 15);
  ctx.fillStyle = makeLinearGrad(ctx, brandX, brandY, brandX + logoSize, brandY + logoSize, stops);
  ctx.fill();

  // Hand glyph inside logo badge
  ctx.save();
  ctx.translate(brandX, brandY);
  ctx.scale(logoSize / 32, logoSize / 32);
  const handPath = new Path2D(
    "M11.6 15.6V8.8a1.55 1.55 0 0 1 3.1 0v5.5h.4V7.4a1.55 1.55 0 0 1 3.1 0v6.9h.4V9.3a1.55 1.55 0 0 1 3.1 0v7.2h.4v-3.2a1.45 1.45 0 0 1 2.9 0v5.9c0 4-3.1 7.1-7.2 7.1h-2c-2.9 0-5.3-1.6-6.6-4.2l-2.1-4.1a1.55 1.55 0 0 1 2.65-1.6l1.85 2.2Z"
  );
  ctx.fillStyle = inkOnGrad;
  ctx.fill(handPath);
  ctx.restore();

  ctx.font = '800 38px "Be Vietnam Pro", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = isIvory ? "#141824" : "#f5f3ee";
  ctx.fillText("signtype", brandX + logoSize + 16, brandY + logoSize / 2 + 1);
  const signW = ctx.measureText("signtype").width;
  ctx.fillStyle = accent;
  ctx.fillText(".", brandX + logoSize + 16 + signW, brandY + logoSize / 2 + 1);
  ctx.restore();

  // 6. Main Diploma Header
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  ctx.font = '800 54px "Be Vietnam Pro", system-ui, sans-serif';
  ctx.fillStyle = isIvory ? "#121624" : "#f8fafc";
  ctx.fillText("CERTIFICATE OF COMPLETION", W / 2, 234);

  // Pill subtitle
  const pillText = "CHỨNG NHẬN HOÀN THÀNH KHÓA HỌC NGÔN NGỮ KÝ HIỆU VSL 22";
  ctx.font = '700 18px "JetBrains Mono", monospace';
  const pillW = ctx.measureText(pillText).width + 48;
  drawRoundedRectPath(ctx, W / 2 - pillW / 2, 276, pillW, 38, 19);
  ctx.fillStyle = isIvory ? "rgba(18, 22, 34, 0.06)" : "rgba(255, 255, 255, 0.06)";
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = borderGrad;
  ctx.stroke();
  ctx.fillStyle = accent;
  ctx.fillText(pillText, W / 2, 295);

  // 7. Recipient Name Showcase
  ctx.font = '500 22px "Be Vietnam Pro", system-ui, sans-serif';
  ctx.fillStyle = isIvory ? "#5a6275" : "#9ba3b4";
  ctx.fillText("Trân trọng chứng nhận học viên", W / 2, 384);

  // Auto-fit recipient name cleanly
  let nameSize = 74;
  ctx.font = `800 ${nameSize}px "Be Vietnam Pro", Georgia, serif`;
  while (ctx.measureText(displayName).width > W - 260 && nameSize > 40) {
    nameSize -= 3;
    ctx.font = `800 ${nameSize}px "Be Vietnam Pro", Georgia, serif`;
  }
  if (isPlaceholder) {
    ctx.fillStyle = isIvory ? "rgba(18, 22, 34, 0.25)" : "rgba(255, 255, 255, 0.26)";
  } else {
    ctx.fillStyle = makeLinearGrad(ctx, W / 2 - 360, 440, W / 2 + 360, 490, stops);
  }
  ctx.fillText(displayName, W / 2, 466);

  // Decorative gradient divider rule under name
  const ruleW = Math.min(640, Math.max(360, ctx.measureText(displayName).width + 80));
  ctx.fillStyle = makeLinearGrad(ctx, W / 2 - ruleW / 2, 518, W / 2 + ruleW / 2, 518, stops);
  drawRoundedRectPath(ctx, W / 2 - ruleW / 2, 516, ruleW, 4, 2);
  ctx.fill();

  // 8. Citation Text
  ctx.font = '500 23px "Be Vietnam Pro", system-ui, sans-serif';
  ctx.fillStyle = isIvory ? "#333b4d" : "#cbd5e1";
  ctx.fillText(
    "Đã xuất sắc hoàn thành trọn bộ 12/12 bài học và làm chủ 22 chữ cái Ngôn ngữ Ký hiệu Tiếng Việt (VSL 22)",
    W / 2,
    576
  );
  ctx.fillText(
    "thông qua hệ thống huấn luyện và nhận diện cử chỉ tay bằng Trí tuệ Nhân tạo thời gian thực.",
    W / 2,
    614
  );
  ctx.restore();

  // 9. Three Verified Achievement Stat Pills
  const stats = [
    { val: `${doneCount}/12`, lbl: "BÀI HỌC HOÀN THÀNH" },
    { val: "22/22", lbl: "CHỮ CÁI VSL THÀNH THẠO" },
    { val: `${avgAcc}% · HẠNG ${topRank}`, lbl: "THÀNH TÍCH KIỂM TRA" },
  ];
  const cardW = 330;
  const cardH = 104;
  const gap = 28;
  const totalCardsW = cardW * 3 + gap * 2;
  const startX = W / 2 - totalCardsW / 2;
  const cardY = 678;

  stats.forEach((st, i) => {
    const cx = startX + i * (cardW + gap);
    ctx.save();
    drawRoundedRectPath(ctx, cx, cardY, cardW, cardH, 16);
    ctx.fillStyle = isIvory ? "rgba(18, 22, 34, 0.045)" : "rgba(255, 255, 255, 0.045)";
    ctx.fill();
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = isIvory ? "rgba(18, 22, 34, 0.12)" : "rgba(255, 255, 255, 0.12)";
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = '800 30px "JetBrains Mono", monospace';
    ctx.fillStyle = i === 0 ? accent : isIvory ? "#141824" : "#f8fafc";
    ctx.fillText(st.val, cx + cardW / 2, cardY + 42);

    ctx.font = '700 13px "JetBrains Mono", monospace';
    ctx.fillStyle = isIvory ? "#5a6275" : "#94a3b8";
    ctx.fillText(st.lbl, cx + cardW / 2, cardY + 76);
    ctx.restore();
  });

  // 10. Bottom Official Seal & Signatures Bar
  const footY = 930;

  // Left: Date & Certificate ID
  ctx.save();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = '700 14px "JetBrains Mono", monospace';
  ctx.fillStyle = isIvory ? "#64748b" : "#94a3b8";
  ctx.fillText("NGÀY CẤP CHỨNG NHẬN", 132, footY - 26);
  ctx.font = '800 24px "JetBrains Mono", monospace';
  ctx.fillStyle = isIvory ? "#141824" : "#f8fafc";
  ctx.fillText(dateStr, 132, footY + 6);
  ctx.font = '600 14px "JetBrains Mono", monospace';
  ctx.fillStyle = accent;
  ctx.fillText(`MÃ SỐ: ${certCode}`, 132, footY + 38);
  ctx.restore();

  // Center: Embossed Starburst Foil Ribbon Seal
  ctx.save();
  const sx = W / 2;
  const sy = footY - 2;

  // Ribbon tails
  ctx.fillStyle = makeLinearGrad(ctx, sx - 45, sy + 20, sx + 45, sy + 115, stops);
  ctx.beginPath();
  ctx.moveTo(sx - 34, sy + 30);
  ctx.lineTo(sx - 46, sy + 110);
  ctx.lineTo(sx - 20, sy + 94);
  ctx.lineTo(sx - 2, sy + 112);
  ctx.lineTo(sx - 2, sy + 30);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(sx + 34, sy + 30);
  ctx.lineTo(sx + 46, sy + 110);
  ctx.lineTo(sx + 20, sy + 94);
  ctx.lineTo(sx + 2, sy + 112);
  ctx.lineTo(sx + 2, sy + 30);
  ctx.closePath();
  ctx.fill();

  // 24-point Scalloped Starburst Seal
  const spikes = 24;
  const outerR = 66;
  const innerR = 57;
  ctx.beginPath();
  for (let i = 0; i < spikes * 2; i += 1) {
    const r = i % 2 === 0 ? outerR : innerR;
    const ang = (i * Math.PI) / spikes - Math.PI / 2;
    const px = sx + Math.cos(ang) * r;
    const py = sy + Math.sin(ang) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = makeLinearGrad(ctx, sx - outerR, sy - outerR, sx + outerR, sy + outerR, stops);
  ctx.fill();

  ctx.beginPath();
  ctx.arc(sx, sy, 47, 0, Math.PI * 2);
  ctx.lineWidth = 2;
  ctx.strokeStyle = inkOnGrad;
  ctx.globalAlpha = 0.45;
  ctx.stroke();
  ctx.globalAlpha = 1;

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = inkOnGrad;
  ctx.font = '800 13px "JetBrains Mono", monospace';
  ctx.fillText("★ CERTIFIED ★", sx, sy - 16);
  ctx.font = '800 22px "JetBrains Mono", monospace';
  ctx.fillText("VSL 22", sx, sy + 8);
  ctx.font = '700 11px "JetBrains Mono", monospace';
  ctx.fillText("VERIFIED AI", sx, sy + 28);
  ctx.restore();

  // Right: Stylized Signature + Academy Label
  ctx.save();
  const rx = W - 132;
  // Smooth calligraphic vector signature stroke
  ctx.beginPath();
  ctx.moveTo(rx - 220, footY - 12);
  ctx.bezierCurveTo(rx - 190, footY - 58, rx - 155, footY + 8, rx - 130, footY - 24);
  ctx.bezierCurveTo(rx - 108, footY - 52, rx - 95, footY + 4, rx - 70, footY - 18);
  ctx.bezierCurveTo(rx - 48, footY - 36, rx - 25, footY - 8, rx - 8, footY - 22);
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.strokeStyle = makeLinearGrad(ctx, rx - 220, footY - 30, rx, footY - 10, stops);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(rx - 240, footY + 6);
  ctx.lineTo(rx, footY + 6);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = isIvory ? "rgba(18, 22, 34, 0.25)" : "rgba(255, 255, 255, 0.25)";
  ctx.stroke();

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.font = '800 18px "Be Vietnam Pro", system-ui, sans-serif';
  ctx.fillStyle = isIvory ? "#141824" : "#f8fafc";
  ctx.fillText("signtype. AI Academy", rx, footY + 28);
  ctx.font = '600 13px "JetBrains Mono", monospace';
  ctx.fillStyle = isIvory ? "#64748b" : "#94a3b8";
  ctx.fillText("HỆ THỐNG LUYỆN TẬP VSL 22", rx, footY + 50);
  ctx.restore();
}

function syncCertLockUI({ animateUnveil = false } = {}) {
  const locked = Boolean(state.saved.certLocked && state.saved.graduateName);
  const wrap = el.gradNameInput?.closest(".cert-input-wrap");
  wrap?.classList.toggle("is-locked", locked);
  el.certSealedStage?.classList.toggle("hidden", locked);
  el.certPreviewWrap?.classList.toggle("hidden", !locked);
  if (locked && animateUnveil && el.certPreviewWrap) {
    el.certPreviewWrap.classList.remove("is-unveiling");
    void el.certPreviewWrap.offsetWidth;
    el.certPreviewWrap.classList.add("is-unveiling");
  }
  if (!locked && el.certCanvas) {
    const ctx = el.certCanvas.getContext("2d");
    ctx?.clearRect(0, 0, el.certCanvas.width, el.certCanvas.height);
  }
  if (el.gradNameInput) {
    if (locked) el.gradNameInput.value = state.saved.graduateName;
    el.gradNameInput.readOnly = locked;
    el.gradNameInput.disabled = locked;
    el.gradNameInput.title = locked
      ? "Tên trên chứng nhận đã được khóa cố định sau khi cấp"
      : "Nhập họ và tên của bạn";
  }
  if (el.gradApplyNameBtn) {
    el.gradApplyNameBtn.disabled = locked;
    el.gradApplyNameBtn.textContent = locked ? "🔒 Đã khóa tên" : "Tạo Certificate";
    el.gradApplyNameBtn.title = locked
      ? "Chứng nhận đã được cấp và khóa tên"
      : "Xác nhận và khóa tên trên chứng nhận";
  }
  if (el.gradDownloadBtn) {
    el.gradDownloadBtn.disabled = !locked;
    el.gradDownloadBtn.title = locked
      ? "Tải ảnh Certificate độ phân giải cao (.PNG)"
      : "Hãy nhập tên và bấm Tạo Certificate trước khi tải";
  }
  if (el.certLockHint) {
    el.certLockHint.classList.toggle("is-locked", locked);
    el.certLockHint.textContent = locked
      ? `✓ Đã cấp ngày ${state.saved.certIssuedAt || "hôm nay"} · Tên trên văn bằng đã được khóa cố định.`
      : "⚠️ Kiểm tra kỹ chính tả — chỉ cấp và khóa tên 1 lần duy nhất.";
  }
}

function lockCertificateName(rawName) {
  if (state.saved.certLocked && state.saved.graduateName) return state.saved.graduateName;
  const clean = (rawName || "").trim();
  if (!clean) return "";
  const now = new Date();
  const dateStr = `${String(now.getDate()).padStart(2, "0")}/${String(now.getMonth() + 1).padStart(
    2,
    "0"
  )}/${now.getFullYear()}`;
  state.saved.graduateName = clean;
  state.saved.certLocked = true;
  state.saved.certIssuedAt = dateStr;
  persist();
  syncCertLockUI({ animateUnveil: true });
  renderCertificateCanvas();
  return clean;
}

function downloadCertificatePng() {
  if (!state.saved.certLocked || !state.saved.graduateName) {
    const wrap = el.gradNameInput?.closest(".cert-input-wrap");
    if (wrap) {
      wrap.classList.remove("is-shake");
      void wrap.offsetWidth;
      wrap.classList.add("is-shake");
    }
    el.gradNameInput?.focus();
    return;
  }
  const lockedName = state.saved.graduateName;
  renderCertificateCanvas();

  const slug = (vietnameseNameToVsl(lockedName) || "hoc-vien").toLowerCase().replace(/\s+/g, "-");
  const a = document.createElement("a");
  a.download = `signtype-certificate-${slug}.png`;
  a.href = el.certCanvas.toDataURL("image/png");
  document.body.appendChild(a);
  a.click();
  a.remove();
  spawnHitBurst(el.gradDownloadBtn, { count: 14, floatText: "✓ Đã tải!" });
}

function openSpellerForName() {
  const typedName = state.saved.certLocked
    ? state.saved.graduateName
    : (el.gradNameInput?.value || "").trim();
  el.resultModal?.classList.add("hidden");
  if (state.spellerPracticing) {
    restoreDrillToPractice({ restoreLesson: true, animateComposer: true });
  }
  const vslName = vietnameseNameToVsl(typedName);
  if (vslName && el.spellerInput) {
    el.spellerInput.value = vslName;
    renderSpellerCards(vslName);
  }
  switchView("speller");
  requestAnimationFrame(() => {
    if (el.spellerInput) {
      el.spellerInput.focus();
      if (!vslName) el.spellerInput.select();
    }
  });
}

function renderCertificateView() {
  const completed = isCourseCompleted();
  el.certLockedState?.classList.toggle("hidden", completed);
  el.certStudio?.classList.toggle("hidden", !completed);

  if (!completed) {
    const doneCount = ALL_LESSONS.filter((l) => Boolean(state.saved.completed[l.id])).length;
    const nextLesson = getNextRecommendedLesson();
    if (el.certLockedDesc) {
      el.certLockedDesc.textContent = `Bạn đã hoàn thành ${doneCount}/${ALL_LESSONS.length} bài học. Hãy tiếp tục chinh phục các bài còn lại để mở khóa Chứng nhận Tốt nghiệp VSL 22 nhé!`;
    }
    if (el.certLockedGoBtn) {
      el.certLockedGoBtn.textContent =
        doneCount === 0
          ? `Bắt đầu Bài ${nextLesson.num} →`
          : `Tiếp tục Bài ${nextLesson.num} →`;
    }
    return;
  }

  if (el.gradNameInput) {
    el.gradNameInput.value = state.saved.certLocked ? state.saved.graduateName : "";
  }
  syncCertLockUI();

  const curStyle = state.saved.certStyle === "ivory" ? "ivory" : "dark";
  el.certStyleSwitch?.querySelectorAll(".cert-style-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.certStyle === curStyle);
  });

  const completedEntries = ALL_LESSONS.map((l) => state.saved.completed[l.id]).filter(Boolean);
  const avgAcc = completedEntries.length
    ? Math.round(
        completedEntries.reduce((s, x) => s + (x.bestAcc || 95), 0) / completedEntries.length
      )
    : 100;
  const rankWeight = { S: 3, A: 2, B: 1 };
  const topRank = completedEntries.reduce((best, cur) => {
    return (rankWeight[cur.rank] || 0) > (rankWeight[best] || 0) ? cur.rank : best;
  }, "S");
  if (el.certKpiAcc) el.certKpiAcc.textContent = `${avgAcc}%`;
  if (el.certKpiRank) el.certKpiRank.textContent = `Hạng ${topRank}`;

  renderCertificateCanvas();
  document.fonts?.ready.then(() => {
    if (state.activeView === "certificate" && isCourseCompleted()) {
      renderCertificateCanvas();
    }
  });
}

function openCertificatePage({ triggerFx = true } = {}) {
  el.resultModal?.classList.add("hidden");
  switchView("certificate");

  if (isCourseCompleted()) {
    if (!state.saved.certLocked && !state.saved.graduateName && el.gradNameInput) {
      setTimeout(() => el.gradNameInput?.focus(), 140);
    }
    if (triggerFx) {
      sfxGraduation();
      spawnGrandCelebration();
    }
  }
}

function syncStudyGraduationUI() {
  const showGrad = isCourseCompleted() && !state.reviewingLesson && !state.spellerPracticing;
  if (!el.studyGradStage) return showGrad;

  if (showGrad) {
    stopExamTimer();
    el.studyGradStage.classList.remove("hidden");
    el.guideStage?.classList.add("hidden");
    el.practiceDrillHost?.classList.add("hidden");
    el.phaseStepper?.classList.add("hidden");
    el.contextRight?.classList.add("hidden");
    if (el.stageTag) el.stageTag.textContent = "12/12";
    if (el.lessonTitle) el.lessonTitle.textContent = "Đã tốt nghiệp VSL 22";
    if (el.lessonTrigger) el.lessonTrigger.title = "Đã hoàn thành 12/12 bài — bấm để chọn bài ôn lại";
  } else {
    el.studyGradStage.classList.add("hidden");
    el.practiceDrillHost?.classList.remove("hidden");
    const isCustom = !state.lesson?.id;
    el.phaseStepper?.classList.toggle("hidden", isCustom);
  }
  return showGrad;
}

function animateCounter(node, targetVal, { suffix = "", duration = 460 } = {}) {
  if (!node) return;
  const start = performance.now();
  const to = Math.max(0, Math.round(targetVal));
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    node.textContent = `${Math.round(to * eased)}${suffix}`;
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ==================== Exam Countdown Timer ====================
function stopExamTimer() {
  if (state.examTimerId !== null) {
    clearInterval(state.examTimerId);
    state.examTimerId = null;
  }
  state.examDeadlineMs = null;
}

function startExamTimer(totalSec) {
  stopExamTimer();
  state.examTotalSec = totalSec;
  state.examDeadlineMs = Date.now() + totalSec * 1000;
  renderExamTimer(totalSec);

  state.examTimerId = setInterval(() => {
    if (state.phase !== "exam" || !state.examDeadlineMs) {
      stopExamTimer();
      return;
    }
    const remSec = (state.examDeadlineMs - Date.now()) / 1000;
    if (remSec <= 0) {
      renderExamTimer(0);
      stopExamTimer();
      finishCurrentPhase({ timedOut: true });
      return;
    }
    renderExamTimer(remSec);
  }, 100);
}

function renderExamTimer(remSec) {
  el.examTimerText.textContent = formatSeconds(remSec);
  const ratio = Math.max(0, Math.min(1, remSec / Math.max(state.examTotalSec, 1)));
  el.examTimerFill.style.width = `${ratio * 100}%`;
  const urgent = remSec <= 10;
  el.examTimerPill.classList.toggle("urgent", urgent);
  el.examTimerFill.classList.toggle("urgent", urgent);
}

// ==================== 3-Phase Lesson Engine ====================
function mountDrillIntoSpeller() {
  state.spellerPracticing = true;
  el.spellerContextRightHost.appendChild(el.contextRight);
  el.spellerDrillHost.appendChild(el.drillShell);
  el.spellerComposer.classList.add("hidden");
  el.spellerPracticeWrap.classList.remove("hidden");
  triggerPhaseAnim(el.spellerPracticeWrap);
}

function restoreDrillToPractice({ restoreLesson = false, animateComposer = false } = {}) {
  state.spellerPracticing = false;
  el.practiceContextRightHost.appendChild(el.contextRight);
  el.practiceDrillHost.appendChild(el.drillShell);
  el.spellerPracticeWrap.classList.add("hidden");
  el.spellerComposer.classList.remove("hidden");
  if (animateComposer) triggerPhaseAnim(el.spellerComposer);

  if (restoreLesson) {
    const snap = state.curriculumSnapshot;
    state.curriculumSnapshot = null;
    if (snap && snap.lesson) {
      loadLesson(snap.lesson, { startPhase: snap.phase, guideIdx: snap.guideIdx });
    } else if (!state.lesson.id) {
      const resume = getResumableLesson();
      loadLesson(resume, {
        startPhase: state.saved.lastPhase,
        guideIdx: state.saved.lastGuideIdx || 0,
      });
    }
  }
}

function loadLesson(
  lesson,
  { startPhase = null, guideIdx = 0, keepMount = false, reviewLesson = false } = {}
) {
  if (!keepMount && state.spellerPracticing) {
    restoreDrillToPractice({ restoreLesson: false });
  }
  if (reviewLesson) state.reviewingLesson = true;
  el.studyGradStage?.classList.add("hidden");
  el.practiceDrillHost?.classList.remove("hidden");
  stopExamTimer();
  state.lesson = lesson;
  state.practicedThisLesson = false;
  state.guideLetters = uniqueLessonLetters(lesson);
  state.guideIdx = Math.max(0, Math.min(guideIdx, Math.max(state.guideLetters.length - 1, 0)));
  state.guideVerified = new Set();

  const isCustom = !lesson.id;
  el.phaseStepper.classList.toggle("hidden", isCustom);

  const shortLessonLabel =
    lesson.newLetters && lesson.newLetters.length > 0
      ? lesson.newLetters.length === 1
        ? `Chữ ${lesson.newLetters[0]}`
        : lesson.newLetters.join(" – ")
      : lesson.id === "s4-l11"
      ? "Ghép câu"
      : lesson.id === "s4-l12"
      ? "22 chữ"
      : lesson.title;

  el.stageTag.textContent = lesson.num ? `BÀI ${lesson.num}` : "TÙY CHỈNH";
  el.lessonTitle.textContent = shortLessonLabel;
  const fullTooltip = lesson.num
    ? `${lesson.stageCode} · Bài ${lesson.num}: ${lesson.title}`
    : lesson.title;
  if (el.lessonTrigger) el.lessonTrigger.title = fullTooltip;
  renderLessonDropdownMenu();
  el.resultModal.classList.add("hidden");

  if (lesson.id) {
    state.saved.lastLessonId = lesson.id;
    persist();
  }

  const initialPhase =
    startPhase || (lesson.newLetters && lesson.newLetters.length > 0 ? "guide" : "practice");
  enterPhase(initialPhase);
  syncRoute();
}

function getResumableLesson() {
  if (state.saved.lastLessonId) {
    const found = ALL_LESSONS.find((l) => l.id === state.saved.lastLessonId);
    if (found) return found;
  }
  return getNextRecommendedLesson();
}

function triggerPhaseAnim(container) {
  if (!container) return;
  container.classList.remove("phase-anim");
  void container.offsetWidth;
  container.classList.add("phase-anim");
}

function positionPhaseIndicator({ immediate = false } = {}) {
  const indicator = el.phaseIndicator;
  const activeBtn = el.phaseStepper?.querySelector(".phase-step.active");
  if (!indicator || !activeBtn || el.phaseStepper.classList.contains("hidden")) return;

  if (immediate) indicator.classList.add("no-anim");
  indicator.style.width = `${activeBtn.offsetWidth}px`;
  indicator.style.transform = `translate3d(${activeBtn.offsetLeft}px, 0, 0)`;
  indicator.classList.toggle("is-practice", activeBtn.dataset.phase === "practice");
  indicator.classList.toggle("is-exam", activeBtn.dataset.phase === "exam");
  indicator.style.opacity = "1";
  if (immediate) {
    void indicator.offsetWidth;
    indicator.classList.remove("no-anim");
  }
}

function renderExamLobby() {
  const lesson = state.lesson;
  el.examLobbyKicker.textContent = lesson.num
    ? `CHUẨN BỊ KIỂM TRA · BÀI ${lesson.num}`
    : "CHUẨN BỊ KIỂM TRA";
  el.examLobbyTitle.textContent = `Chọn mức độ cho "${lesson.title}"`;

  const taglines = {
    easy: "Thư giãn, làm quen nhịp thi với đầy đủ gợi ý hỗ trợ.",
    medium: "Thử thách trí nhớ hình dáng, vẫn giữ gợi ý 5 ngón tay.",
    hard: "Thực chiến tốc độ cao, ẩn toàn bộ gợi ý và không bỏ qua.",
  };

  el.lobbyDiffGrid.innerHTML = Object.values(EXAM_DIFFICULTIES)
    .map((diff) => {
      const cfg = getExamConfig(lesson, diff.id);
      const charCount = cfg.tokens.join("").length;
      const isSelected = state.examDifficulty === diff.id;
      const skipLabel = diff.maxSkips === 0 ? "Không bỏ qua" : `Tối đa ${diff.maxSkips} lần`;
      return `
        <button type="button" class="lobby-diff-card${isSelected ? " active" : ""}" data-diff="${diff.id}">
          <div class="lobby-diff-top">
            <span class="lobby-diff-name">${diff.label}</span>
            <span class="lobby-diff-check" aria-hidden="true">✓</span>
          </div>
          <p class="lobby-diff-tagline">${taglines[diff.id]}</p>
          <ul class="lobby-diff-specs">
            <li><span>Số ký hiệu</span><strong>${charCount} chữ</strong></li>
            <li><span>Thời gian</span><strong>${formatSeconds(cfg.timeSec)} (${cfg.secPerChar.toFixed(1)}s/chữ)</strong></li>
            <li><span>Gợi ý</span><strong>${diff.hideFingers ? "Ẩn toàn bộ" : diff.hidePhoto ? "Chỉ 5 ngón" : "Đầy đủ"}</strong></li>
            <li><span>Đạt yêu cầu</span><strong>≥ ${diff.passAcc}%</strong></li>
            <li><span>Bỏ qua</span><strong>${skipLabel}</strong></li>
          </ul>
        </button>
      `;
    })
    .join("");

  el.lobbyDiffGrid.querySelectorAll(".lobby-diff-card").forEach((card) => {
    card.addEventListener("click", () => {
      setExamDifficulty(card.dataset.diff, { restartIfInExam: false });
      renderExamLobby();
    });
  });

  const curDiff = getExamDiff();
  el.startExamBtnLabel.textContent = `Bắt đầu kiểm tra (${curDiff.label})`;
}

function enterPhase(phase, { skipExamLobby = false } = {}) {
  stopExamTimer();
  aiEngine.resetWindows();
  state.aiCooldownUntil = 0;
  state.aiMissCooldownUntil = 0;
  state.aiLastMissLabel = null;
  state.aiHudLockUntil = 0;
  state.phase = phase;
  el.resultModal.classList.add("hidden");
  syncPhaseStepper();

  if (state.lesson.id) {
    state.saved.lastLessonId = state.lesson.id;
    // Save resumable phase ('guide' or 'practice'; don't auto-start timed exam on reload)
    state.saved.lastPhase = phase === "exam" ? "practice" : phase;
    state.saved.lastGuideIdx = state.guideIdx;
    persist();
  }

  if (phase === "guide") {
    state.examStarted = false;
    if (state.guideLetters.length === 0) state.guideLetters = uniqueLessonLetters(state.lesson);
    state.guideIdx = Math.min(state.guideIdx, Math.max(state.guideLetters.length - 1, 0));

    // Mount persistent live webcam dock right beside the step-by-step guide
    mountCamDock(el.guideCamSlot);

    el.guideStage.classList.remove("hidden");
    el.examLobby.classList.add("hidden");
    el.drillShell.classList.add("hidden");
    el.contextRight.classList.add("is-hidden");

    state.blindMode = false;
    syncBlindUI();
    renderGuideStep();
    triggerPhaseAnim(el.guideStage);
    syncRoute();
    return;
  }

  // Phase 3 Lobby: let user pick Easy / Medium / Hard BEFORE starting timer
  if (phase === "exam" && !skipExamLobby) {
    state.examStarted = false;
    el.guideStage.classList.add("hidden");
    el.drillShell.classList.add("hidden");
    el.examLobby.classList.remove("hidden");
    el.contextRight.classList.add("is-hidden");

    state.blindMode = false;
    syncBlindUI();
    renderExamLobby();
    triggerPhaseAnim(el.examLobby);
    syncRoute();
    return;
  }

  // Phase 2 (practice) or Phase 3 (active exam): mount persistent webcam dock into drill layout
  const isExam = phase === "exam";
  state.examStarted = isExam;
  mountCamDock(el.drillCamSlot);

  el.guideStage.classList.add("hidden");
  el.examLobby.classList.add("hidden");
  el.drillShell.classList.remove("hidden");
  el.contextRight.classList.remove("is-hidden");
  triggerPhaseAnim(el.drillShell);

  const examCfg = getExamConfig(state.lesson, state.examDifficulty);
  const diff = examCfg.diff;

  // Separate curated exam drill vs practice drill
  state.activeTokens = isExam ? examCfg.tokens : state.lesson.practiceTokens;
  state.items = flattenTokens(state.activeTokens);
  state.statuses = state.items.map(() => "pending");
  state.cursor = 0;
  state.startTime = null;
  state.lastHitTime = null;
  state.spmSamples = [];
  state.sessionMisses = {};
  state.hits = 0;
  state.misses = 0;
  state.skips = 0;
  state.combo = 0;
  state.maxCombo = 0;

  state.blindMode = isExam ? diff.hidePhoto : Boolean(state.lesson.blindMode);
  syncBlindUI();

  el.examBanner.classList.toggle("hidden", !isExam);
  el.ribbonStage.classList.toggle("exam-mode", isExam);
  syncDifficultyUI();

  renderRibbon();
  updateTargetBlueprint();
  updateTelemetry();
  renderMasteryStrip();

  if (isExam) {
    const timeLimit = examCfg.timeSec;
    startExamTimer(timeLimit);
    setLockRing(
      0,
      "—",
      `Kiểm tra mức ${diff.label}`,
      false,
      `Thời gian: ${formatSeconds(timeLimit)} · ${diff.hintDesc} · Đạt ≥ ${diff.passAcc}%`
    );
  } else {
    setLockRing(
      0,
      "—",
      "Đang chờ tín hiệu tay",
      false,
      "Bật webcam và đưa bàn tay vào khung hình"
    );
  }
  syncRoute();
}

function syncPhaseStepper() {
  const isDone = Boolean(state.lesson.id && state.saved.completed[state.lesson.id]);
  const map = {
    guide: el.phaseBtnGuide,
    practice: el.phaseBtnPractice,
    exam: el.phaseBtnExam,
  };
  Object.entries(map).forEach(([key, btn]) => {
    btn.classList.toggle("active", state.phase === key);
    btn.classList.remove("locked");
    btn.disabled = false;
  });
  el.phaseBtnGuide.classList.toggle("completed", state.phase !== "guide" || isDone);
  el.phaseBtnPractice.title = "Chuyển sang phần Luyện tập";
  el.phaseBtnPractice.classList.toggle(
    "completed",
    state.practicedThisLesson || state.phase === "exam" || isDone
  );
  el.phaseBtnExam.title = "Chuyển sang Bài kiểm tra";
  el.phaseBtnExam.classList.toggle("completed", isDone);
  requestAnimationFrame(() => positionPhaseIndicator());
}

// ==================== Phase 1: Free-Navigation Step-by-Step Guide + Live Camera ====================
function renderGuideStep() {
  aiEngine.resetWindows();
  state.aiMissCooldownUntil = 0;
  state.aiHudLockUntil = 0;
  const total = state.guideLetters.length;
  const letter = state.guideLetters[state.guideIdx] || "A";
  const info = LETTER_INFO[letter] || LETTER_INFO.A;
  const isVerified = state.guideVerified.has(letter);

  el.guideImg.src = info.pose;
  el.guideImg.alt = `Hướng dẫn ký hiệu chữ ${letter}`;
  el.guideLetterChip.textContent = letter;
  triggerElAnim(el.guideImg, "pose-morph");
  triggerElAnim(el.guideLetterChip, "is-pop");
  el.guideStepKicker.textContent =
    state.lesson.newLetters && state.lesson.newLetters.length > 0
      ? `HƯỚNG DẪN CHỮ MỚI · ${state.guideIdx + 1} / ${total}`
      : `ÔN LẠI DÁNG TAY · ${state.guideIdx + 1} / ${total}`;
  el.guideHeading.textContent = `Cách làm chữ ${letter}`;
  el.guideWristBadge.textContent = `Cổ tay: ${info.wrist}`;

  const steps = info.steps && info.steps.length > 0 ? info.steps : [info.cue];
  el.guideStepsList.innerHTML = steps.map((txt) => `<li><span>${txt}</span></li>`).join("");

  if (isVerified) {
    el.guideTryPill.textContent = `✓ Đã làm chuẩn chữ ${letter}!`;
    el.guideTryPill.classList.add("matched");
    setLockRing(1, letter, `Chuẩn dáng chữ ${letter}!`, false, "Bạn có thể chuyển sang chữ tiếp theo bất kỳ lúc nào");
  } else {
    el.guideTryPill.textContent = `Thử giơ chữ ${letter} trước webcam bên cạnh`;
    el.guideTryPill.classList.remove("matched");
    setLockRing(
      0,
      letter,
      `Thực hành thử chữ ${letter}`,
      false,
      "Bật webcam bên trên và làm theo 3 bước bên trái"
    );
  }

  el.guideFingerPills.innerHTML = info.fingers
    .map(
      (fState, idx) => `
        <div class="f-pill state-${fState}">
          <span class="f-name">${FINGER_NAMES[idx]}</span>
          <span class="f-state">${FINGER_STATE_LABELS[fState]}</span>
        </div>
      `
    )
    .join("");

  el.guideDots.innerHTML = state.guideLetters
    .map((l, i) => {
      const cls = `g-dot${i === state.guideIdx ? " active" : ""}${state.guideVerified.has(l) ? " verified" : ""}`;
      return `<button type="button" class="${cls}" data-gidx="${i}" title="Chữ ${l}"></button>`;
    })
    .join("");

  el.guideDots.querySelectorAll(".g-dot").forEach((dot) => {
    dot.addEventListener("click", () => {
      state.guideIdx = Number(dot.dataset.gidx);
      renderGuideStep();
    });
  });

  el.guidePrevBtn.disabled = state.guideIdx === 0;
  el.guidePrevBtn.style.opacity = state.guideIdx === 0 ? "0.4" : "1";

  const isLast = state.guideIdx >= total - 1;
  el.guideNextBtn.disabled = false;
  el.guideNextLabel.textContent = isLast
    ? "Vào phần Luyện tập"
    : `Chữ tiếp theo (${state.guideLetters[state.guideIdx + 1]})`;

  if (state.lesson.id) {
    state.saved.lastGuideIdx = state.guideIdx;
    persist();
  }

  syncPhaseStepper();
}

// ==================== Phase 2 & 3: Ribbon & Caret ====================
function getTarget() {
  return state.items[state.cursor]?.letter || null;
}

function renderRibbon() {
  el.wordRibbon.innerHTML = "";
  let globalIdx = 0;

  state.activeTokens.forEach((word, wIdx) => {
    const group = document.createElement("div");
    group.className = "word-group";
    group.dataset.widx = String(wIdx);

    [...word].forEach((ch) => {
      const span = document.createElement("span");
      span.className = "glyph";
      span.textContent = ch;
      span.dataset.idx = String(globalIdx);
      if (state.statuses[globalIdx] === "done") span.classList.add("done");
      if (state.statuses[globalIdx] === "skipped") span.classList.add("skipped");
      if (globalIdx === state.cursor) span.classList.add("active");
      group.appendChild(span);
      globalIdx += 1;
    });

    el.wordRibbon.appendChild(group);
  });

  highlightCurrentWord();
  requestAnimationFrame(positionCaret);
}

function highlightCurrentWord() {
  const curW = state.items[state.cursor]?.wIdx;
  el.wordRibbon.querySelectorAll(".word-group").forEach((g) => {
    g.classList.toggle("current-word", Number(g.dataset.widx) === curW);
  });
}

function positionCaret() {
  const activeGlyph = el.wordRibbon.querySelector(`.glyph[data-idx="${state.cursor}"]`);
  if (!activeGlyph || state.phase === "guide") {
    el.glidingCaret.style.opacity = "0";
    return;
  }
  const vpRect = el.ribbonViewport.getBoundingClientRect();
  const gRect = activeGlyph.getBoundingClientRect();
  const x = gRect.left - vpRect.left + 2;
  const y = gRect.bottom - vpRect.top + 3;
  const w = Math.max(gRect.width - 4, 16);

  el.glidingCaret.style.opacity = "1";
  el.glidingCaret.style.width = `${w}px`;
  el.glidingCaret.style.transform = `translate3d(${x}px, ${y}px, 0)`;
}

window.addEventListener("resize", () => {
  requestAnimationFrame(() => {
    positionCaret();
    positionNavIndicator({ immediate: true });
    positionPhaseIndicator({ immediate: true });
  });
});

// ==================== Pose & 5-Finger Blueprint ====================
function updateTargetBlueprint(previewLetter = null) {
  const letter = previewLetter || getTarget() || "A";
  const info = LETTER_INFO[letter] || LETTER_INFO.A;
  const diff = getExamDiff();
  const hideClues = state.phase === "exam" && !previewLetter && diff.hideFingers;

  const prevShownLetter = el.bigTargetLetter.textContent;
  el.bigTargetLetter.textContent = letter;
  el.poseImg.src = info.pose;
  el.poseImg.alt = `Dáng tay chữ ${letter}`;
  if (prevShownLetter !== letter) {
    triggerElAnim(el.poseImg, "pose-morph");
    triggerElAnim(el.bigTargetLetter, "is-pop");
  }
  el.poseWristTag.textContent = hideClues
    ? `KIỂM TRA MỨC ${diff.label.toUpperCase()} · ẨN GỢI Ý`
    : `CỔ TAY: ${info.wrist.toUpperCase()} · ${info.group.toUpperCase()}`;
  el.poseCue.textContent = hideClues
    ? "Hãy tự nhớ tư thế 5 ngón tay và hoàn thành trước khi hết giờ."
    : info.cue;

  el.fingerPills.innerHTML = "";
  info.fingers.forEach((fState, idx) => {
    const pill = document.createElement("div");
    pill.className = hideClues ? "f-pill state-fist" : `f-pill state-${fState}`;
    pill.innerHTML = `
      <span class="f-name">${FINGER_NAMES[idx]}</span>
      <span class="f-state">${hideClues ? "???" : FINGER_STATE_LABELS[fState]}</span>
    `;
    el.fingerPills.appendChild(pill);
  });

  if (!previewLetter) {
    el.livePromptText.innerHTML =
      state.phase === "exam"
        ? `Kiểm tra (${diff.label}): giơ tay làm chữ <strong>${letter}</strong> trước webcam`
        : `Giơ tay làm chữ <strong>${letter}</strong> trước webcam để khớp ký hiệu`;
  }
}

function syncDifficultyUI() {
  const diff = getExamDiff();
  if (el.examBanner) el.examBanner.dataset.diff = diff.id;
  if (el.examRuleText) el.examRuleText.textContent = diff.ruleSummary;
  el.examDiffSwitcher?.querySelectorAll(".diff-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.diff === diff.id);
  });
  el.modalDiffGrid?.querySelectorAll(".modal-diff-opt").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.diff === diff.id);
  });
  if (el.modalDiffSummary && state.lesson) {
    const cfg = getExamConfig(state.lesson, diff.id);
    const charCount = cfg.tokens.join("").length;
    el.modalDiffSummary.textContent = `${diff.label} · ${charCount} ký hiệu · ${cfg.timeSec}s · Đạt ≥ ${diff.passAcc}%`;
  }
}

function setExamDifficulty(diffId, { restartIfInExam = false } = {}) {
  if (!EXAM_DIFFICULTIES[diffId]) return;
  state.examDifficulty = diffId;
  state.saved.examDifficulty = diffId;
  persist();
  syncDifficultyUI();
  renderCurriculum();

  if (restartIfInExam && state.phase === "exam" && state.examStarted) {
    enterPhase("exam", { skipExamLobby: true });
  } else if (!el.resultModal.classList.contains("hidden") && state.modalAction === "exam") {
    const cfg = getExamConfig(state.lesson, diffId);
    const examLen = cfg.tokens.join("").length;
    el.resHeadline.textContent = `Thi mức ${cfg.diff.label}: ${examLen} ký hiệu (${cfg.timeSec}s)`;
  }
}

function syncBlindUI() {
  const isExam = state.phase === "exam";
  el.blindVeil.classList.toggle("hidden", !state.blindMode);
  el.toggleBlindBtn.classList.toggle("active-accent", state.blindMode);
  el.blindBtnText.textContent = isExam
    ? "Đang thi"
    : state.blindMode
    ? "Chế độ Mù"
    : "Gợi ý";
  el.toggleBlindBtn.disabled = isExam;
  el.toggleBlindBtn.style.opacity = isExam ? "0.6" : "1";
}

function updateTelemetry() {
  const attempts = state.hits + state.misses;
  const acc = attempts > 0 ? Math.round((state.hits / attempts) * 100) : 100;
  let spm = 0;
  if (state.startTime && state.hits > 0) {
    const mins = Math.max((Date.now() - state.startTime) / 60000, 0.025);
    spm = Math.round(state.hits / mins);
  }

  el.statSpm.textContent = String(spm);
  el.statAcc.textContent = `${acc}%`;
  el.statCombo.textContent = String(state.combo);
  el.statProg.textContent = `${state.cursor}/${state.items.length}`;

  const pct = state.items.length > 0 ? (state.cursor / state.items.length) * 100 : 0;
  el.lessonProgressFill.style.width = `${pct}%`;

  el.bgAura.classList.toggle("hot", state.combo >= 5);
}

// ==================== Circular Lock Ring & AI HUD ====================
let _lastLockRing = { pct: -1, label: null, status: null, isError: null, ood: null };

function mountCamDock(targetSlot) {
  if (!targetSlot || !el.camDock) return;
  if (el.camDock.parentElement !== targetSlot) {
    targetSlot.appendChild(el.camDock);
    if (state.camStream && el.webcamVideo && el.webcamVideo.paused) {
      el.webcamVideo.play().catch(() => {});
    }
  }
  aiEngine.invalidateLayout();
}

function setLockRing(confidence, label, statusText, isError = false, oodText = null) {
  const clamped = Math.max(0, Math.min(1, confidence));
  const pct = Math.round(clamped * 100);
  if (pct !== _lastLockRing.pct) {
    el.lockRingFg.style.strokeDashoffset = (RING_CIRCUMFERENCE * (1 - clamped)).toFixed(2);
    el.hudPct.textContent = `${pct}%`;
    _lastLockRing.pct = pct;
  }
  if (isError !== _lastLockRing.isError) {
    const col = isError ? "var(--danger)" : "var(--accent)";
    el.lockRingFg.style.stroke = col;
    el.hudPct.style.color = col;
    _lastLockRing.isError = isError;
  }
  if (label !== _lastLockRing.label) {
    el.hudLetter.textContent = label;
    _lastLockRing.label = label;
  }
  if (statusText !== _lastLockRing.status) {
    el.hudStatus.textContent = statusText;
    _lastLockRing.status = statusText;
  }
  if (oodText && oodText !== _lastLockRing.ood) {
    el.hudOod.textContent = oodText;
    _lastLockRing.ood = oodText;
  }
}

function flashAuraError() {
  el.bgAura.classList.add("err");
  setTimeout(() => el.bgAura.classList.remove("err"), 260);
}

function flashRibbon(cls) {
  el.ribbonStage.classList.remove("hit", "miss");
  void el.ribbonStage.offsetWidth;
  el.ribbonStage.classList.add(cls);
  setTimeout(() => el.ribbonStage.classList.remove(cls), 260);
}

// ==================== Real Sign Prediction Handler ====================
function handleSignPrediction(label, confidence = 0.96, oodRatio = 0.65) {
  // Phase 1 Guide live practice beside camera
  if (state.phase === "guide") {
    const targetGuide = state.guideLetters[state.guideIdx];
    if (!label || label === "UNKNOWN" || oodRatio > OOD_MAX_RATIO) {
      setLockRing(
        confidence,
        "?",
        "Chưa nhận diện rõ dáng tay",
        true,
        "Hãy chỉnh lại tư thế ngón tay theo hướng dẫn"
      );
      return;
    }
    if (label === targetGuide && confidence >= 0.72) {
      const newlyUnlocked = !state.guideVerified.has(targetGuide);
      state.guideVerified.add(targetGuide);
      if (newlyUnlocked) {
        sfxHit(5);
        renderGuideStep();
        spawnHitBurst(el.guideTryPill, { count: 12, floatText: `✓ Chuẩn ${label}!` });
      }
      setLockRing(
        confidence,
        label,
        `Chuẩn dáng chữ ${label}! Đã mở khóa`,
        false,
        "Khớp hoàn hảo · Có thể chuyển chữ tiếp theo"
      );
      el.guideTryPill.textContent = `✓ Đã xác nhận đúng chữ ${label} (${Math.round(confidence * 100)}%)!`;
      el.guideTryPill.classList.add("matched");
    } else {
      setLockRing(
        confidence,
        label,
        `Đang nhận ${label} — cần làm đúng chữ ${targetGuide}`,
        true,
        "Thử điều chỉnh lại các ngón tay"
      );
      flashAuraError();
    }
    return;
  }

  const target = getTarget();
  if (!target) return;

  if (!label || label === "UNKNOWN" || oodRatio > OOD_MAX_RATIO) {
    setLockRing(
      confidence,
      "?",
      "Chưa nhận diện rõ dáng tay",
      true,
      "Giữ tay rõ trong khung hình và làm đúng dáng"
    );
    flashAuraError();
    return;
  }

  const now = Date.now();
  if (!state.startTime) {
    state.startTime = now;
    state.lastHitTime = now;
  }

  if (label === target) {
    const dtSec = Math.max((now - (state.lastHitTime || now)) / 1000, 0.25);
    state.spmSamples.push(Math.min(180, Math.round(60 / dtSec)));
    state.lastHitTime = now;

    state.hits += 1;
    state.combo += 1;
    state.maxCombo = Math.max(state.maxCombo, state.combo);
    recordLetter(target, true);

    setLockRing(
      confidence,
      label,
      `Khớp chữ ${label}`,
      false,
      "Chính xác · Đã khóa ký hiệu"
    );

    state.statuses[state.cursor] = "done";
    const doneGlyph = el.wordRibbon.querySelector(`.glyph[data-idx="${state.cursor}"]`);
    if (doneGlyph) {
      doneGlyph.classList.remove("active", "wrong-flash");
      doneGlyph.classList.add("done");
    }

    sfxHit(state.combo);
    flashRibbon("hit");
    triggerElAnim(el.statCombo, "is-pop");
    if (doneGlyph) {
      const comboBadge =
        state.combo >= 5 ? `${state.combo}x COMBO!` : state.combo >= 3 ? `${state.combo}x` : "+1";
      spawnHitBurst(doneGlyph, {
        count: state.combo >= 5 ? 12 : 7,
        floatText: comboBadge,
        color: state.combo >= 5 ? "var(--warm)" : null,
      });
    }

    state.cursor += 1;
    if (state.cursor >= state.items.length) {
      finishCurrentPhase({ timedOut: false });
    } else {
      const nextGlyph = el.wordRibbon.querySelector(`.glyph[data-idx="${state.cursor}"]`);
      if (nextGlyph) nextGlyph.classList.add("active");
      highlightCurrentWord();
      positionCaret();
      updateTargetBlueprint();
    }
  } else {
    state.misses += 1;
    state.combo = 0;
    state.sessionMisses[target] = (state.sessionMisses[target] || 0) + 1;
    recordLetter(target, false);

    setLockRing(
      confidence,
      label,
      `Nhận ${label} — cần ${target}`,
      true,
      `Chưa đúng mục tiêu chữ ${target}`
    );

    const curGlyph = el.wordRibbon.querySelector(`.glyph[data-idx="${state.cursor}"]`);
    if (curGlyph) {
      curGlyph.classList.add("wrong-flash");
      setTimeout(() => curGlyph.classList.remove("wrong-flash"), 280);
    }

    sfxMiss();
    flashRibbon("miss");
    flashAuraError();
  }

  updateTelemetry();
  renderMasteryStrip();
  persist();
}

function recordLetter(letter, ok) {
  if (!state.saved.letters[letter]) state.saved.letters[letter] = { hits: 0, misses: 0 };
  if (ok) state.saved.letters[letter].hits += 1;
  else state.saved.letters[letter].misses += 1;
}

function skipCurrent() {
  if (state.phase === "guide" || !getTarget()) return;
  state.statuses[state.cursor] = "skipped";
  state.skips += 1;
  state.combo = 0;
  state.cursor += 1;
  renderRibbon();
  if (state.cursor >= state.items.length) {
    finishCurrentPhase({ timedOut: false });
  } else {
    updateTargetBlueprint();
    updateTelemetry();
    renderMasteryStrip();
  }
}

// Public integration hook for real MediaPipe + ONNX backend
window.onSignPrediction = (label, confidence = 0.92, oodRatio = 0.72) => {
  handleSignPrediction(label, confidence, oodRatio);
};

// ==================== End-of-Phase Analytics & Exam Pass Gate ====================
function finishCurrentPhase({ timedOut = false } = {}) {
  stopExamTimer();
  const elapsedSec = state.startTime ? Math.max((Date.now() - state.startTime) / 1000, 1) : state.examTotalSec;
  const attempts = state.hits + state.misses;
  const acc = attempts > 0 ? Math.round((state.hits / attempts) * 100) : 0;
  const spm = Math.round((state.hits / elapsedSec) * 60);

  el.resSpm.textContent = String(spm);
  el.resAcc.textContent = `${acc}%`;
  el.resHitMiss.textContent = `${state.hits} đúng · ${state.misses} lỗi${state.skips ? ` · ${state.skips} bỏ qua` : ""}`;
  el.resCombo.textContent = `${state.maxCombo}x`;
  el.resDuration.textContent = timedOut
    ? `Hết ${state.examTotalSec}s (${state.cursor}/${state.items.length})`
    : `${elapsedSec.toFixed(1)} giây`;
  el.resRank.classList.remove("failed");

  const weakLetters = Object.entries(state.sessionMisses)
    .sort((a, b) => b[1] - a[1])
    .map(([l]) => l);

  if (weakLetters.length > 0) {
    el.resInsight.textContent = `Cần chú ý: ${weakLetters.slice(0, 3).join(", ")}`;
    el.resDrillWeakBtn.classList.remove("hidden");
    el.resDrillWeakBtn.dataset.weak = weakLetters.join(",");
  } else {
    el.resInsight.textContent = timedOut ? "Hết thời gian làm bài!" : "Không mắc lỗi nào!";
    el.resDrillWeakBtn.classList.add("hidden");
  }

  const isCustom = !state.lesson.id;
  const curDiff = getExamDiff();
  const nextExamCfg = getExamConfig(state.lesson, state.examDifficulty);
  el.modalDiffBox?.classList.add("hidden");

  if (state.phase === "practice" && !isCustom) {
    state.practicedThisLesson = true;
    syncPhaseStepper();
    const examLen = nextExamCfg.tokens.join("").length;
    el.resLessonTag.textContent = `XONG PHẦN LUYỆN TẬP · BÀI ${state.lesson.num}`;
    el.resHeadline.textContent = `Thi mức ${curDiff.label}: ${examLen} ký hiệu (${nextExamCfg.timeSec}s)`;
    el.resRank.textContent = "OK";
    el.resReplayBtn.textContent = "Luyện thêm";
    el.resPrimaryBtn.textContent = "Vào bài kiểm tra →";
    el.modalDiffBox?.classList.remove("hidden");
    syncDifficultyUI();
    state.modalAction = "exam";
    sfxDone();
  } else if (state.phase === "exam" && !isCustom) {
    const passed =
      !timedOut &&
      state.cursor >= state.items.length &&
      acc >= curDiff.passAcc &&
      state.skips <= curDiff.maxSkips &&
      state.hits > 0;

    if (passed) {
      let rank = "B";
      if (acc >= 96 && spm >= 20) rank = "S";
      else if (acc >= 90) rank = "A";

      const wasAllDone = isCourseCompleted();
      const prev = state.saved.completed[state.lesson.id];
      const prevDiffOrder = EXAM_DIFFICULTIES[prev?.bestDiff]?.rankOrder || 0;
      const bestDiff =
        curDiff.rankOrder >= prevDiffOrder ? curDiff.id : prev.bestDiff;

      state.saved.completed[state.lesson.id] = {
        rank,
        bestDiff,
        bestSpm: Math.max(spm, prev?.bestSpm || 0),
        bestAcc: Math.max(acc, prev?.bestAcc || 0),
      };
      persist();
      renderCurriculum();
      updateHeaderProgress();
      syncPhaseStepper();

      const allDoneNow = isCourseCompleted();
      const isLastLesson = state.lesson.id === ALL_LESSONS[ALL_LESSONS.length - 1].id;

      if (allDoneNow && (!wasAllDone || isLastLesson)) {
        state.reviewingLesson = false;
        syncStudyGraduationUI();
        updateTelemetry();
        openCertificatePage({ triggerFx: true });
        return;
      }

      el.resLessonTag.textContent = `ĐẠT KIỂM TRA (${curDiff.label.toUpperCase()}) · HOÀN THÀNH BÀI ${state.lesson.num}`;
      el.resHeadline.textContent =
        rank === "S" ? "Xuất sắc — Đã vượt qua!" : "Chúc mừng — Đã hoàn thành bài!";
      el.resRank.textContent = rank;
      el.resReplayBtn.textContent = "Thi lại mức khác";
      if (allDoneNow) {
        el.resPrimaryBtn.textContent = "✨ Đánh vần tên của bạn →";
        state.modalAction = "speller";
      } else {
        el.resPrimaryBtn.textContent = "Bài tiếp theo →";
        state.modalAction = "next";
      }
      sfxDone();
    } else {
      el.resLessonTag.textContent = timedOut
        ? `HẾT GIỜ KIỂM TRA (${curDiff.label.toUpperCase()}) · BÀI ${state.lesson.num}`
        : `CHƯA ĐẠT (${curDiff.label.toUpperCase()}) · BÀI ${state.lesson.num}`;
      el.resHeadline.textContent = timedOut
        ? `Hoàn thành ${state.cursor}/${state.items.length} ký hiệu trước khi hết ${state.examTotalSec}s`
        : `Cần đạt ≥ ${curDiff.passAcc}% (tối đa ${curDiff.maxSkips} lần bỏ qua)`;
      el.resRank.textContent = timedOut ? "0s" : "!";
      el.resRank.classList.add("failed");
      el.resReplayBtn.textContent = "Xem lại hướng dẫn";
      el.resPrimaryBtn.textContent = "Thi lại ngay →";
      el.modalDiffBox?.classList.remove("hidden");
      syncDifficultyUI();
      state.modalAction = "retryExam";
      sfxMiss();
    }
  } else if (state.spellerPracticing) {
    el.resLessonTag.textContent = "HOÀN THÀNH ĐÁNH VẦN TÊN";
    el.resHeadline.textContent = "Tuyệt vời!";
    el.resRank.textContent = acc >= 95 ? "S" : acc >= 85 ? "A" : "B";
    el.resReplayBtn.textContent = "Luyện lại";
    el.resPrimaryBtn.textContent = "Đổi câu khác →";
    state.modalAction = "spellerComposer";
    sfxDone();
  } else {
    el.resLessonTag.textContent = "HOÀN THÀNH LUYỆN TẬP";
    el.resHeadline.textContent = "Tuyệt vời!";
    el.resRank.textContent = acc >= 95 ? "S" : acc >= 85 ? "A" : "B";
    el.resReplayBtn.textContent = "Luyện lại";
    el.resPrimaryBtn.textContent = "Về giáo trình →";
    state.modalAction = "curriculum";
    sfxDone();
  }

  drawSpmChart(state.spmSamples.length >= 2 ? state.spmSamples : [spm, spm]);
  el.resultModal.classList.remove("hidden");
  animateCounter(el.resSpm, spm, { duration: 480 });
  animateCounter(el.resAcc, acc, { suffix: "%", duration: 480 });
  animateCounter(el.resCombo, state.maxCombo, { suffix: "x", duration: 440 });
  if (state.modalAction !== "retryExam") {
    spawnConfetti(state.modalAction === "next" ? 36 : 20);
  }
  updateTelemetry();
}

function drawSpmChart(samples) {
  const w = 460;
  const h = 110;
  const padX = 12;
  const padY = 14;
  const maxVal = Math.max(...samples, 40);

  const pts = samples.map((val, i) => {
    const x = padX + (i / Math.max(samples.length - 1, 1)) * (w - padX * 2);
    const y = h - padY - (val / maxVal) * (h - padY * 2);
    return [x, y];
  });

  const linePath = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${pts[pts.length - 1][0].toFixed(1)},${h - padY} L${pts[0][0].toFixed(1)},${h - padY} Z`;

  el.spmChart.innerHTML = `
    <defs>
      <linearGradient id="spmGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.32" />
        <stop offset="100%" stop-color="var(--accent)" stop-opacity="0" />
      </linearGradient>
    </defs>
    <line x1="${padX}" y1="${h - padY}" x2="${w - padX}" y2="${h - padY}" stroke="var(--border-strong)" stroke-width="1" />
    <path d="${areaPath}" fill="url(#spmGrad)" />
    <path d="${linePath}" fill="none" stroke="var(--accent)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />
    ${pts.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3" fill="var(--accent)" />`).join("")}
  `;
}

// ==================== Bottom 22-Key Mastery Strip (Preview Only) ====================
function renderMasteryStrip() {
  const target = getTarget();
  el.vslKeyRow.innerHTML = "";

  VSL_LETTERS.forEach((letter) => {
    const st = state.saved.letters[letter];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "k-btn";
    btn.dataset.letter = letter;
    btn.title =
      state.phase === "exam"
        ? `Chữ ${letter} (ẩn gợi ý khi đang thi)`
        : `Xem mẫu tay chữ ${letter}`;

    if (letter === target) btn.classList.add("is-target");
    else if (st && st.hits >= 4 && st.hits >= st.misses * 2) btn.classList.add("is-mastered");
    else if (st && st.misses > st.hits) btn.classList.add("is-weak");
    else if (st && st.hits > 0) btn.classList.add("is-learning");

    btn.innerHTML = `${letter}<span class="k-bar"></span>`;

    btn.addEventListener("mouseenter", () => {
      if (!state.blindMode && state.phase !== "exam") updateTargetBlueprint(letter);
    });
    btn.addEventListener("mouseleave", () => {
      if (state.phase !== "exam") updateTargetBlueprint();
    });
    btn.addEventListener("click", () => {
      if (!state.blindMode && state.phase !== "exam") updateTargetBlueprint(letter);
    });

    el.vslKeyRow.appendChild(btn);
  });
}

// ==================== Curriculum View (Clear 3-Part Syllabus Cards) ====================
function updateHeaderProgress() {
  const done = ALL_LESSONS.filter((l) => Boolean(state.saved.completed[l.id])).length;
  const allDone = done === ALL_LESSONS.length;
  el.headerProgressBadge.textContent = allDone ? `★ ${done}/${ALL_LESSONS.length}` : `${done}/${ALL_LESSONS.length}`;
  el.headerProgressBadge.classList.toggle("is-complete", allDone);
  el.headerProgressBadge.title = allDone
    ? "Đã hoàn thành 12/12 bài! Bấm để mở trang chứng nhận (/certificate)"
    : "Số bài đã hoàn thành";
}

function getNextRecommendedLesson() {
  return ALL_LESSONS.find((l) => !state.saved.completed[l.id]) || ALL_LESSONS[ALL_LESSONS.length - 1];
}

function renderCurriculum() {
  const doneCount = ALL_LESSONS.filter((l) => Boolean(state.saved.completed[l.id])).length;
  const allDone = doneCount === ALL_LESSONS.length;
  const pct = Math.round((doneCount / ALL_LESSONS.length) * 100);
  const masteredCount = VSL_LETTERS.filter((l) => {
    const st = state.saved.letters[l];
    return st && st.hits >= 4 && st.hits >= st.misses * 2;
  }).length;

  el.curDoneCount.textContent = String(doneCount);
  el.curPctLabel.textContent = allDone ? "100% · Đã tốt nghiệp VSL 22!" : `${pct}% hoàn thành`;
  el.curMasteredLetters.textContent = `${masteredCount}/22 chữ cái thành thạo`;
  el.curRingFg.style.strokeDashoffset = String(CUR_RING_CIRC * (1 - doneCount / ALL_LESSONS.length));

  const nextLesson = getNextRecommendedLesson();
  el.curContinueLabel.textContent = allDone
    ? "Đánh vần tên của bạn"
    : doneCount === 0
    ? `Bắt đầu Bài ${nextLesson.num}`
    : `Tiếp tục Bài ${nextLesson.num}`;

  el.curContinueBtn.onclick = () => {
    if (allDone) {
      openSpellerForName();
      return;
    }
    loadLesson(nextLesson, { reviewLesson: true });
    switchView("practice");
  };

  if (allDone) {
    el.curNextFan.innerHTML = `
      <div class="fan-meta">
        <span>★ HOÀN THÀNH 12/12 BÀI · TỐT NGHIỆP</span>
        <strong>Đánh vần tên của bạn ngay →</strong>
      </div>
      <div class="fan-stack">
        ${["V", "S", "L"]
          .map((l) => `<div class="fan-polaroid"><img src="${LETTER_INFO[l].pose}" alt="Chữ ${l}" /></div>`)
          .join("")}
      </div>
    `;
    el.curNextFan.onclick = () => openSpellerForName();
  } else {
    const fanLetters =
      nextLesson.newLetters && nextLesson.newLetters.length > 0
        ? nextLesson.newLetters
        : ["A", "C", "X"];
    el.curNextFan.innerHTML = `
      <div class="fan-meta">
        <span>BÀI TIẾP THEO · ${nextLesson.stageCode}</span>
        <strong>Bài ${nextLesson.num}: ${nextLesson.title}</strong>
      </div>
      <div class="fan-stack">
        ${fanLetters
          .slice(0, 3)
          .map((l) => `<div class="fan-polaroid"><img src="${LETTER_INFO[l].pose}" alt="Chữ ${l}" /></div>`)
          .join("")}
      </div>
    `;
    el.curNextFan.onclick = () => {
      loadLesson(nextLesson, { reviewLesson: true });
      switchView("practice");
    };
  }

  el.stageNavBar.innerHTML = "";
  el.stagesList.innerHTML = "";

  CURRICULUM.forEach((stage) => {
    const color = STAGE_COLORS[stage.stage] || "var(--accent)";
    const stageDone = stage.lessons.filter((l) => state.saved.completed[l.id]).length;

    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "stage-pill";
    pill.style.setProperty("--stage-color", color);
    pill.innerHTML = `
      <div class="stage-pill-left">
        <span class="stage-pill-num">0${stage.stage}</span>
        <span class="stage-pill-title">${STAGE_SHORT_TITLES[stage.stage] || stage.title}</span>
      </div>
      <span class="stage-pill-count">${stageDone}/${stage.lessons.length}</span>
    `;
    pill.addEventListener("click", () => {
      const targetEl = document.getElementById(`stage-block-${stage.stage}`);
      if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    el.stageNavBar.appendChild(pill);

    const block = document.createElement("div");
    block.className = "stage-block";
    block.id = `stage-block-${stage.stage}`;
    block.style.setProperty("--stage-color", color);
    block.innerHTML = `
      <span class="stage-node" aria-hidden="true"></span>
      <div class="stage-block-head">
        <div>
          <span class="stage-kicker-pill">${stage.code}</span>
          <h3>${stage.title}</h3>
          <p>${stage.subtitle}</p>
        </div>
        <span class="stage-progress-pill">${stageDone}/${stage.lessons.length} hoàn thành</span>
      </div>
      <div class="stage-cards"></div>
    `;

    const grid = block.querySelector(".stage-cards");
    stage.lessons.forEach((lesson) => {
      const done = state.saved.completed[lesson.id];
      const isNext = lesson.id === nextLesson.id && !done;
      const pracCount = lesson.practiceTokens.join("").length;
      const examCfg = getExamConfig(lesson, state.examDifficulty);
      const examCount = examCfg.tokens.join("").length;

      const card = document.createElement("div");
      card.className = `l-card${done ? " done" : ""}${isNext ? " is-next" : ""}`;
      card.style.setProperty("--stage-color", color);

      const doneDiffLabel = done?.bestDiff ? ` · ${getExamDiff(done.bestDiff).label}` : "";
      const badgeText = done
        ? `Đạt · Hạng ${done.rank}${doneDiffLabel}`
        : isNext
        ? "TIẾP THEO"
        : "";
      const badgeHtml = badgeText ? `<span class="l-badge">${badgeText}</span>` : "";

      const visualStripHtml =
        lesson.newLetters.length > 0
          ? `<div class="l-pose-strip">${lesson.newLetters
              .map(
                (l) => `
                  <div class="l-pose-tile">
                    <img src="${LETTER_INFO[l].pose}" alt="Chữ ${l}" loading="lazy" />
                    <span>${l}</span>
                  </div>
                `
              )
              .join("")}</div>`
          : `<div class="l-special-pill">${
              lesson.blindMode
                ? "Tổng hợp đủ 22 chữ cái VSL"
                : "Thực hành ghép câu giao tiếp Việt"
            }</div>`;

      card.innerHTML = `
        <span class="l-watermark" aria-hidden="true">${lesson.num}</span>
        <div class="l-card-top">
          <span class="l-num">BÀI ${lesson.num}</span>
          ${badgeHtml}
        </div>
        <div class="l-card-body">
          <h4>${lesson.title}</h4>
          <p>${lesson.goal}</p>
        </div>
        ${visualStripHtml}
        <div class="l-card-foot">
          <span class="l-foot-note">
            <span class="diff-txt-easy">Dễ</span> · <span class="diff-txt-med">Trung bình</span> · <span class="diff-txt-hard">Khó</span>
          </span>
          <span class="l-go">
            ${done ? "Ôn lại" : "Vào học"}
            <svg viewBox="0 0 16 16" fill="none"><path d="M3.5 8h9M8.5 4l4 4-4 4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </span>
        </div>
      `;

      card.addEventListener("pointermove", (ev) => {
        const rect = card.getBoundingClientRect();
        const lx = ev.clientX - rect.left;
        const ly = ev.clientY - rect.top;
        card.style.setProperty("--mx", `${lx}px`);
        card.style.setProperty("--my", `${ly}px`);
        const ry = ((lx / Math.max(rect.width, 1)) - 0.5) * 5.2;
        const rx = (0.5 - (ly / Math.max(rect.height, 1))) * 5.2;
        card.style.setProperty("--rx", `${rx.toFixed(2)}deg`);
        card.style.setProperty("--ry", `${ry.toFixed(2)}deg`);
      });

      card.addEventListener("pointerleave", () => {
        card.style.setProperty("--rx", "0deg");
        card.style.setProperty("--ry", "0deg");
      });

      card.addEventListener("click", () => {
        const full = ALL_LESSONS.find((x) => x.id === lesson.id);
        loadLesson(full, { reviewLesson: true });
        switchView("practice");
      });

      grid.appendChild(card);
    });

    el.stagesList.appendChild(block);
  });
  setupRoadmapReveal();
}

let roadmapObserver = null;
function setupRoadmapReveal() {
  const cards = el.stagesList?.querySelectorAll(".l-card");
  if (!cards || !cards.length) return;
  if (roadmapObserver) roadmapObserver.disconnect();

  if (typeof IntersectionObserver === "undefined") {
    cards.forEach((c) => c.classList.add("reveal-in"));
    return;
  }

  cards.forEach((c) => {
    c.classList.remove("reveal-in");
    c.classList.add("reveal-init");
  });

  roadmapObserver = new IntersectionObserver(
    (entries) => {
      let batch = 0;
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const card = entry.target;
        const delay = Math.min(batch * 55, 220);
        batch += 1;
        setTimeout(() => {
          card.classList.remove("reveal-init");
          card.classList.add("reveal-in");
        }, delay);
        roadmapObserver.unobserve(card);
      });
    },
    { threshold: 0.08, rootMargin: "0px 0px -20px 0px" }
  );

  cards.forEach((c) => roadmapObserver.observe(c));
}

// ==================== Dynamic Custom Name Speller ====================
const SPELLER_RANDOM_POOL = [
  "MINH ANH",
  "SAI GON",
  "HA NOI",
  "CHUC MUNG",
  "HOC GIOI",
  "GIA DINH",
  "TUONG LAI",
  "NGON NGU",
  "THANH CONG",
  "YEU THUONG",
];

const spellerState = {
  timerId: null,
  playing: false,
  playIdx: -1,
  stepMs: 720,
  cardEls: [],
  chars: [],
};

function setSpellerCue(letter, { active = false } = {}) {
  const info = LETTER_INFO[letter];
  if (!info || !el.spCueLetter) return;
  el.spCueLetter.textContent = letter;
  el.spCueWrist.textContent = `CỔ TAY: ${info.wrist.toUpperCase()} · ${info.group.toUpperCase()}`;
  el.spCueDesc.textContent = info.cue;
  el.spellerCueBar?.classList.toggle("is-active", active);
}

function stopSpellerPlayback() {
  if (spellerState.timerId !== null) {
    clearTimeout(spellerState.timerId);
    spellerState.timerId = null;
  }
  spellerState.playing = false;
  spellerState.playIdx = -1;
  el.spellerPlayBtn?.classList.remove("playing");
  if (el.spPlayLabel) el.spPlayLabel.textContent = "Phát tuần tự";
  if (el.spPlayIcon) {
    el.spPlayIcon.innerHTML = `<path d="M4.5 3.2 12.8 8l-8.3 4.8V3.2Z" fill="currentColor"/>`;
  }
  el.spellerCards?.querySelectorAll(".sp-card.is-playing").forEach((c) => c.classList.remove("is-playing"));
  el.spellerCards?.querySelectorAll(".sp-word-group.has-playing").forEach((g) => g.classList.remove("has-playing"));
  el.spellerCueBar?.classList.remove("is-active");
}

function stepSpellerPlayback() {
  if (!spellerState.playing || spellerState.cardEls.length === 0) {
    stopSpellerPlayback();
    return;
  }

  spellerState.playIdx += 1;
  if (spellerState.playIdx >= spellerState.cardEls.length) {
    stopSpellerPlayback();
    return;
  }

  el.spellerCards.querySelectorAll(".sp-card.is-playing").forEach((c) => c.classList.remove("is-playing"));
  el.spellerCards.querySelectorAll(".sp-word-group.has-playing").forEach((g) => g.classList.remove("has-playing"));

  const card = spellerState.cardEls[spellerState.playIdx];
  const letter = spellerState.chars[spellerState.playIdx];
  card.style.setProperty("--step-ms", `${spellerState.stepMs}ms`);
  // Restart sweep bar animation cleanly
  void card.offsetWidth;
  card.classList.add("is-playing");
  card.closest(".sp-word-group")?.classList.add("has-playing");
  setSpellerCue(letter, { active: true });
  beep(420 + (spellerState.playIdx % 7) * 35, 0.045, "sine", 0.025);

  spellerState.timerId = setTimeout(stepSpellerPlayback, spellerState.stepMs);
}

function toggleSpellerPlayback() {
  if (spellerState.playing) {
    stopSpellerPlayback();
    return;
  }
  if (spellerState.cardEls.length === 0) return;
  spellerState.playing = true;
  spellerState.playIdx = -1;
  el.spellerPlayBtn?.classList.add("playing");
  if (el.spPlayLabel) el.spPlayLabel.textContent = "Tạm dừng";
  if (el.spPlayIcon) {
    el.spPlayIcon.innerHTML = `<rect x="3.5" y="3" width="3.2" height="10" rx="1" fill="currentColor"/><rect x="9.3" y="3" width="3.2" height="10" rx="1" fill="currentColor"/>`;
  }
  stepSpellerPlayback();
}

function renderSpellerCards(rawText) {
  stopSpellerPlayback();
  const tokens = textToVslTokens(rawText);
  const chars = tokens.join("");
  const normalizedUpper = tokens.join(" ");

  el.spellerCards.innerHTML = "";
  spellerState.cardEls = [];
  spellerState.chars = [...chars];

  if (el.spellerCount) {
    el.spellerCount.textContent = `${chars.length} ký hiệu`;
  }
  el.spellerClearBtn?.classList.toggle("hidden", !el.spellerInput?.value.trim());

  document.querySelectorAll(".preset[data-val]").forEach((btn) => {
    btn.classList.toggle("active", (btn.dataset.val || "").toUpperCase() === normalizedUpper);
  });

  if (!chars) {
    el.spellerToolbar?.classList.add("hidden");
    el.spellerCards.innerHTML = `<div class="speller-empty">Nhập tên hoặc câu tiếng Việt bất kỳ phía trên để xem từng dáng tay VSL và chạy trình diễn theo nhịp.</div>`;
    return;
  }

  el.spellerToolbar?.classList.remove("hidden");

  let globalIdx = 0;
  tokens.forEach((word) => {
    const group = document.createElement("div");
    group.className = "sp-word-group";
    group.innerHTML = `
      <div class="sp-word-head">
        <span class="sp-word-tag">${word}</span>
        <span class="sp-word-len">${word.length} chữ</span>
      </div>
      <div class="sp-word-row"></div>
    `;
    const row = group.querySelector(".sp-word-row");

    [...word].forEach((ch) => {
      const info = LETTER_INFO[ch];
      const card = document.createElement("div");
      card.className = "sp-card";
      card.style.setProperty("--idx", String(globalIdx));
      card.innerHTML = `
        <img src="${info.pose}" alt="Chữ ${ch}" loading="lazy" />
        <div class="sp-card-foot">
          <span class="sp-card-idx">${String(globalIdx + 1).padStart(2, "0")}</span>
          <strong>${ch}</strong>
        </div>
        <span class="sp-card-bar" aria-hidden="true"></span>
      `;

      const selectCard = () => {
        el.spellerCards.querySelectorAll(".sp-card.is-selected").forEach((c) => c.classList.remove("is-selected"));
        card.classList.add("is-selected");
        setSpellerCue(ch, { active: true });
      };

      card.addEventListener("mouseenter", () => {
        if (!spellerState.playing) setSpellerCue(ch, { active: false });
      });
      card.addEventListener("click", () => {
        stopSpellerPlayback();
        selectCard();
        beep(520, 0.05, "triangle", 0.03);
      });

      row.appendChild(card);
      spellerState.cardEls.push(card);
      globalIdx += 1;
    });

    el.spellerCards.appendChild(group);
  });

  setSpellerCue(chars[0], { active: false });
}

// ==================== Webcam & Real-Time AI Engine ====================

function isPracticeActiveForAi() {
  const modalClosed = el.resultModal.classList.contains("hidden");
  if (!modalClosed) return false;
  const inPractice = $("view-practice")?.classList.contains("active");
  if (inPractice) {
    const inExamLobby = state.phase === "exam" && !state.examStarted;
    return !inExamLobby;
  }
  const inSpeller = $("view-speller")?.classList.contains("active");
  return Boolean(inSpeller && state.spellerPracticing);
}

function isLiveViewActive() {
  const modalClosed = el.resultModal.classList.contains("hidden");
  return Boolean(modalClosed && $("view-live")?.classList.contains("active"));
}

// ==================== Free AI Live Translator (/live) ====================
const LIVE_HOLD_MS = 420;
const LIVE_REPEAT_COOLDOWN_MS = 1150;

const liveState = {
  text: "",
  autoAppend: true,
  holdLabel: null,
  holdStartMs: 0,
  lastAppendedLabel: null,
  lastAppendedMs: 0,
};

function resetLiveHold({ clearLast = false } = {}) {
  liveState.holdLabel = null;
  liveState.holdStartMs = 0;
  if (el.liveHoldFill) el.liveHoldFill.style.width = "0%";
  if (clearLast) {
    liveState.lastAppendedLabel = null;
    liveState.lastAppendedMs = 0;
  }
}

const LIVE_RING_CIRC = 2 * Math.PI * 42;

function setLiveConfRing(ratio) {
  if (!el.liveConfRing) return;
  const clamped = Math.max(0, Math.min(1, Number(ratio) || 0));
  el.liveConfRing.style.strokeDashoffset = (LIVE_RING_CIRC * (1 - clamped)).toFixed(2);
}

function renderLiveTranscript({ animateLast = false } = {}) {
  if (!el.liveTranscript) return;
  const trimmedLen = liveState.text.replace(/\s+/g, "").length;
  if (el.liveCharCount) {
    el.liveCharCount.textContent = `${trimmedLen} ký tự`;
  }
  el.liveCopyBtn?.classList.toggle("has-text", liveState.text.trim().length > 0);
  el.liveOutputBox?.classList.toggle("is-empty", !liveState.text);

  const cursorHtml = `<span class="live-cursor" aria-hidden="true"></span>`;
  if (!liveState.text) {
    el.liveTranscript.innerHTML =
      `<div class="live-empty-state">` +
      `<span class="live-empty-icon" aria-hidden="true">` +
      `<svg viewBox="0 0 24 24" fill="none"><path d="M18 11V6a2 2 0 0 0-4 0v4m0-5V4a2 2 0 0 0-4 0v6m0-5a2 2 0 0 0-4 0v9l-1.5-1.5a2 2 0 0 0-2.8 2.8l4.7 4.7A4 4 0 0 0 9.2 21H14a6 6 0 0 0 6-6v-4a2 2 0 0 0-2 0Z" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>` +
      `</span>` +
      `<span class="live-placeholder">Bật webcam bên phải và giơ tay để AI tự động gõ chữ tại đây...</span>` +
      `</div>`;
    return;
  }
  const chars = [...liveState.text];
  el.liveTranscript.innerHTML =
    chars
      .map((ch, i) => {
        const isSpace = ch === " ";
        const animCls = animateLast && i === chars.length - 1 ? " live-ch" : "";
        return `<span class="${isSpace ? "live-ch is-space" : animCls}">${isSpace ? "&nbsp;" : ch}</span>`;
      })
      .join("") + cursorHtml;
  if (el.liveOutputBox) {
    el.liveOutputBox.scrollTop = el.liveOutputBox.scrollHeight;
  }
}

function appendLiveChar(ch) {
  if (ch === " " && (!liveState.text || liveState.text.endsWith(" "))) return;
  liveState.text += ch;
  renderLiveTranscript({ animateLast: true });
  const pulseTarget = el.liveOutputShell || el.liveOutputBox;
  if (pulseTarget) {
    pulseTarget.classList.remove("just-typed");
    void pulseTarget.offsetWidth;
    pulseTarget.classList.add("just-typed");
    setTimeout(() => pulseTarget?.classList.remove("just-typed"), 260);
  }
  if (ch !== " ") {
    sfxHit(4);
    triggerElAnim(el.liveBigLetter, "is-pop");
    spawnHitBurst(el.liveLetterBox, { count: 9, floatText: `+${ch}` });
  }
}

let _liveTop3Nodes = null;

function renderLiveTop3(top3 = []) {
  if (!el.liveTop3List) return;
  if (!_liveTop3Nodes || _liveTop3Nodes.length !== 3 || !_liveTop3Nodes[0].row.isConnected) {
    el.liveTop3List.innerHTML = "";
    _liveTop3Nodes = [];
    for (let i = 0; i < 3; i += 1) {
      const row = document.createElement("div");
      row.className = "lt3-row";
      const lbl = document.createElement("span");
      lbl.className = "lt3-lbl";
      const track = document.createElement("div");
      track.className = "lt3-track";
      const fill = document.createElement("div");
      fill.className = "lt3-fill";
      track.appendChild(fill);
      const pct = document.createElement("span");
      pct.className = "lt3-pct";
      row.append(lbl, track, pct);
      el.liveTop3List.appendChild(row);
      _liveTop3Nodes.push({ row, lbl, fill, pct, lastLbl: null, lastPct: -1 });
    }
  }

  for (let i = 0; i < 3; i += 1) {
    const item = top3[i];
    const lblText = item ? (item.label === "UNKNOWN" ? "?" : item.label) : "—";
    const pctVal = item ? Math.round(Math.max(0, Math.min(1, item.prob)) * 100) : 0;
    const node = _liveTop3Nodes[i];
    if (node.lastLbl !== lblText) {
      node.lbl.textContent = lblText;
      node.lastLbl = lblText;
    }
    if (node.lastPct !== pctVal) {
      node.fill.style.width = `${pctVal}%`;
      node.pct.textContent = `${pctVal}%`;
      node.lastPct = pctVal;
    }
  }
}

function setLiveRefPose(letter) {
  const info = letter && LETTER_INFO[letter];
  if (info && el.liveRefImg && el.liveRefEmpty) {
    if (el.liveRefImg.dataset.letter !== letter) {
      el.liveRefImg.src = info.pose;
      el.liveRefImg.alt = `Mẫu chữ ${letter}`;
      el.liveRefImg.dataset.letter = letter;
    }
    el.liveRefThumb?.classList.add("has-pose");
    el.liveRefImg.classList.remove("hidden");
    el.liveRefEmpty.classList.add("hidden");
    if (el.liveRefBadge) {
      el.liveRefBadge.textContent = letter;
      el.liveRefBadge.classList.remove("hidden");
    }
  } else if (el.liveRefImg && el.liveRefEmpty) {
    el.liveRefThumb?.classList.remove("has-pose");
    el.liveRefImg.classList.add("hidden");
    el.liveRefEmpty.classList.remove("hidden");
    el.liveRefBadge?.classList.add("hidden");
  }
}

function handleLiveFrameState(frame) {
  const fpsStr = `${Math.round(frame.fps || 0)} FPS`;
  const pct = Math.round(Math.max(0, Math.min(1, frame.confidence || 0)) * 100);

  if (frame.state === "no_hand" || frame.state === "too_small") {
    resetLiveHold({ clearLast: true });
    el.liveLetterBox?.classList.remove("is-locked", "is-warn");
    setLiveConfRing(0);
    if (el.liveBigLetter) el.liveBigLetter.textContent = "—";
    if (el.liveBigConf) el.liveBigConf.textContent = "0%";
    setLiveRefPose(null);
    renderLiveTop3([]);
    if (el.liveStatusPill) {
      el.liveStatusPill.textContent =
        frame.state === "too_small" ? "Đưa tay gần hơn" : "Chưa thấy tay";
      el.liveStatusPill.classList.remove("is-locked", "is-warn");
    }
    setLockRing(
      0,
      "—",
      "Giơ tay bất kỳ chữ VSL nào",
      false,
      `${frame.state === "too_small" ? "Đưa tay lại gần hơn" : "Không thấy bàn tay"} · ${fpsStr}`
    );
    return;
  }

  if (frame.state === "moving") {
    resetLiveHold();
    el.liveLetterBox?.classList.remove("is-locked", "is-warn");
    setLiveConfRing(0.15);
    if (el.liveBigLetter) el.liveBigLetter.textContent = "…";
    if (el.liveBigConf) el.liveBigConf.textContent = "0%";
    if (el.liveStatusPill) {
      el.liveStatusPill.textContent = "Đang ổn định tay";
      el.liveStatusPill.classList.remove("is-locked", "is-warn");
    }
    setLockRing(0.15, "…", "Đang ổn định bàn tay", false, `Giữ yên tay 0.3s · ${fpsStr}`);
    return;
  }

  renderLiveTop3(frame.top3 || frame.top2 || []);

  if (frame.state === "ood" || frame.state === "unknown") {
    resetLiveHold();
    el.liveLetterBox?.classList.remove("is-locked");
    el.liveLetterBox?.classList.add("is-warn");
    setLiveConfRing(frame.confidence || 0);
    if (el.liveBigLetter) el.liveBigLetter.textContent = "?";
    if (el.liveBigConf) el.liveBigConf.textContent = `${pct}%`;
    setLiveRefPose(null);
    if (el.liveStatusPill) {
      el.liveStatusPill.textContent = "Chưa rõ dáng tay";
      el.liveStatusPill.classList.remove("is-locked");
      el.liveStatusPill.classList.add("is-warn");
    }
    setLockRing(frame.confidence, "?", "Chưa rõ dáng tay", true, `Ngoài 22 chữ hoặc chưa rõ · ${fpsStr}`);
    return;
  }

  if (frame.state === "catching") {
    resetLiveHold();
    el.liveLetterBox?.classList.remove("is-locked", "is-warn");
    setLiveConfRing(frame.confidence || 0);
    if (el.liveBigLetter) el.liveBigLetter.textContent = frame.label || "…";
    if (el.liveBigConf) el.liveBigConf.textContent = `${pct}%`;
    setLiveRefPose(frame.label);
    if (el.liveStatusPill) {
      el.liveStatusPill.textContent = `Đang bắt ${frame.label || ""}...`;
      el.liveStatusPill.classList.remove("is-locked", "is-warn");
    }
    setLockRing(frame.confidence, frame.label || "…", `Đang nhận dạng ${frame.label || ""}...`, false, fpsStr);
    return;
  }

  if (frame.state === "stable") {
    el.liveLetterBox?.classList.remove("is-warn");
    el.liveLetterBox?.classList.add("is-locked");
    setLiveConfRing(frame.confidence || 0);
    if (el.liveBigLetter) el.liveBigLetter.textContent = frame.label;
    if (el.liveBigConf) el.liveBigConf.textContent = `${pct}%`;
    setLiveRefPose(frame.label);
    if (el.liveStatusPill) {
      el.liveStatusPill.textContent = `Đã nhận: ${frame.label} (${pct}%)`;
      el.liveStatusPill.classList.remove("is-warn");
      el.liveStatusPill.classList.add("is-locked");
    }
    setLockRing(
      frame.confidence,
      frame.label,
      `Nhận diện chuẩn chữ ${frame.label}`,
      false,
      liveState.autoAppend ? `Giữ yên nhẹ để ghép chữ · ${fpsStr}` : `Chế độ xem trực tiếp · ${fpsStr}`
    );
  }
}

function handleLiveStableSign(label) {
  if (!liveState.autoAppend || !label || label === "UNKNOWN") {
    resetLiveHold();
    return;
  }
  const now = performance.now();
  if (
    liveState.lastAppendedLabel === label &&
    now - liveState.lastAppendedMs < LIVE_REPEAT_COOLDOWN_MS
  ) {
    if (el.liveHoldFill) el.liveHoldFill.style.width = "0%";
    return;
  }

  if (liveState.holdLabel !== label) {
    liveState.holdLabel = label;
    liveState.holdStartMs = now;
  }

  const elapsed = now - liveState.holdStartMs;
  const ratio = Math.max(0, Math.min(1, elapsed / LIVE_HOLD_MS));
  if (el.liveHoldFill) el.liveHoldFill.style.width = `${Math.round(ratio * 100)}%`;

  if (elapsed >= LIVE_HOLD_MS) {
    appendLiveChar(label);
    liveState.lastAppendedLabel = label;
    liveState.lastAppendedMs = now;
    liveState.holdLabel = null;
    liveState.holdStartMs = 0;
    if (el.liveHoldFill) el.liveHoldFill.style.width = "0%";
  }
}

function handleAiFrameState(frame) {
  if (!state.camStream) return;
  if (isLiveViewActive()) {
    handleLiveFrameState(frame);
    return;
  }
  if (!isPracticeActiveForAi()) return;
  if (Date.now() < state.aiHudLockUntil) return;

  const fpsStr = `${Math.round(frame.fps || 0)} FPS`;
  const top2Str =
    frame.top2 && frame.top2.length > 0
      ? frame.top2.map((x) => `${x.label} ${Math.round(x.prob * 100)}%`).join(" · ")
      : "";

  if (frame.state === "no_hand" || frame.state === "too_small") {
    state.aiLastMissLabel = null;
    const target = state.phase === "guide" ? state.guideLetters[state.guideIdx] : getTarget();
    setLockRing(
      0,
      "—",
      target ? `Giơ tay làm chữ ${target}` : "Đưa bàn tay vào khung hình",
      false,
      `${frame.state === "too_small" ? "Đưa tay lại gần hơn" : "Không thấy bàn tay"} · ${fpsStr}`
    );
  } else if (frame.state === "moving") {
    setLockRing(0.15, "…", "Đang ổn định bàn tay", false, `Giữ yên tay 0.3s · ${fpsStr}`);
  } else if (frame.state === "ood") {
    setLockRing(
      frame.confidence,
      "?",
      "Chưa rõ dáng tay",
      true,
      `Điều chỉnh lại tư thế ngón tay · ${fpsStr}`
    );
  } else if (frame.state === "unknown") {
    setLockRing(frame.confidence, "?", "Chưa khớp chữ nào", true, `${top2Str || "Không thuộc 22 chữ"} · ${fpsStr}`);
  } else if (frame.state === "catching") {
    setLockRing(
      frame.confidence,
      frame.label || "…",
      `Đang nhận dạng ${frame.label || ""}...`,
      false,
      `${top2Str ? `${top2Str} · ` : ""}${fpsStr}`
    );
  }
}

function handleAiStablePrediction(label, confidence, oodRatio) {
  if (!state.camStream) return;
  if (isLiveViewActive()) {
    handleLiveStableSign(label);
    return;
  }
  if (!isPracticeActiveForAi()) return;
  const now = Date.now();

  if (state.phase === "guide") {
    const targetGuide = state.guideLetters[state.guideIdx];
    if (label === targetGuide) {
      handleSignPrediction(label, confidence, oodRatio);
      state.aiHudLockUntil = now + 450;
    } else if (now >= state.aiMissCooldownUntil) {
      state.aiMissCooldownUntil = now + 1200;
      state.aiHudLockUntil = now + 600;
      handleSignPrediction(label, confidence, oodRatio);
    }
    return;
  }

  const target = getTarget();
  if (!target) return;

  if (now < state.aiCooldownUntil) return;

  if (label === target) {
    const prevTarget = target;
    handleSignPrediction(label, confidence, oodRatio);
    const nextTarget = getTarget();
    aiEngine.resetWindows();
    // Longer hold/re-trigger cooldown if two consecutive letters are identical
    state.aiCooldownUntil = now + (nextTarget === prevTarget ? 950 : 600);
    state.aiMissCooldownUntil = 0;
    state.aiLastMissLabel = null;
    state.aiHudLockUntil = now + 450;
  } else {
    if (now < state.aiMissCooldownUntil && state.aiLastMissLabel === label) return;
    if (now < state.aiMissCooldownUntil) return;
    state.aiLastMissLabel = label;
    state.aiMissCooldownUntil = now + 1400;
    state.aiHudLockUntil = now + 650;
    handleSignPrediction(label, confidence, oodRatio);
  }
}

async function toggleWebcam() {
  if (state.aiStarting) return;

  if (state.camStream) {
    aiEngine.stop();
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
    el.webcamVideo.srcObject = null;
    el.webcamVideo.classList.add("hidden");
    el.webcamOverlay.classList.add("hidden");
    el.camIdle.classList.remove("hidden");
    el.camLiveDot.classList.remove("on");
    el.camBtnLabel.textContent = "Bật Webcam";
    setLockRing(0, "—", "Đã tắt Webcam", false, "Bấm Bật Webcam để tiếp tục nhận diện AI");
    if (isLiveViewActive()) {
      resetLiveHold({ clearLast: true });
      setLiveConfRing(0);
      setLiveRefPose(null);
      renderLiveTop3([]);
      el.liveLetterBox?.classList.remove("is-locked", "is-warn");
      if (el.liveBigLetter) el.liveBigLetter.textContent = "—";
      if (el.liveBigConf) el.liveBigConf.textContent = "0%";
      if (el.liveStatusPill) {
        el.liveStatusPill.textContent = "Chờ tín hiệu";
        el.liveStatusPill.classList.remove("is-locked", "is-warn");
      }
    }
    return;
  }

  state.aiStarting = true;
  el.camBtnLabel.textContent = "Đang bật...";

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640, max: 960 },
          height: { ideal: 480, max: 720 },
          frameRate: { ideal: 60 },
          facingMode: "user",
        },
        audio: false,
      });
    } catch (_) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
    }
    state.camStream = stream;
    el.webcamVideo.srcObject = stream;
    await el.webcamVideo.play().catch(() => {});
    el.webcamVideo.classList.remove("hidden");
    el.webcamOverlay.classList.remove("hidden");
    el.camIdle.classList.add("hidden");
    el.camLiveDot.classList.add("on");
    el.camBtnLabel.textContent = "Đang nạp AI...";

    await aiEngine.init((statusMsg) => {
      setLockRing(0.25, "AI", statusMsg, false, "Vui lòng chờ trong giây lát...");
    });

    if (!state.camStream) return; // User closed webcam while loading

    el.camBtnLabel.textContent = "Tắt Webcam";
    setLockRing(0, "—", "AI đã sẵn sàng", false, "Đưa tay vào khung hình để nhận diện");
    aiEngine.start(el.webcamVideo, el.webcamOverlay, {
      onFrameState: handleAiFrameState,
      onStablePrediction: handleAiStablePrediction,
    });
  } catch (err) {
    console.error("[Webcam/AI]", err);
    aiEngine.stop();
    if (state.camStream) {
      state.camStream.getTracks().forEach((t) => t.stop());
      state.camStream = null;
    }
    el.webcamVideo.srcObject = null;
    el.webcamVideo.classList.add("hidden");
    el.webcamOverlay.classList.add("hidden");
    el.camIdle.classList.remove("hidden");
    el.camLiveDot.classList.remove("on");
    el.camBtnLabel.textContent = "Bật Webcam";

    const isFileProto = window.location.protocol === "file:";
    const errMsg = isFileProto
      ? "Cần chạy qua HTTP server (python serve.py)"
      : err && err.name === "NotAllowedError"
      ? "Không có quyền truy cập Webcam"
      : "Lỗi khởi tạo AI / Webcam";
    const errSub = isFileProto
      ? "Mở terminal chạy: python serve.py rồi truy cập http://127.0.0.1:8000/study"
      : err?.message || "Kiểm tra kết nối mạng (CDN) và quyền camera";
    setLockRing(0, "!", errMsg, true, errSub);
  } finally {
    state.aiStarting = false;
  }
}

// ==================== History API Sub-Site Router (/study, /roadmap, /speller, /live, /certificate) ====================
function buildRouteInfo() {
  if (state.activeView === "certificate") {
    return { url: "/certificate", title: "Chứng nhận VSL 22 — signtype." };
  }
  if (state.activeView === "curriculum") {
    return { url: "/roadmap", title: "Giáo trình 12 bài — signtype." };
  }
  if (state.activeView === "live") {
    return { url: "/live", title: "Phiên dịch AI — signtype." };
  }
  if (state.activeView === "speller") {
    if (state.spellerPracticing && state.spellerPhrase) {
      const qs = new URLSearchParams({ q: state.spellerPhrase }).toString();
      return {
        url: `/speller/practice?${qs}`,
        title: `Đánh vần "${state.spellerPhrase}" — signtype.`,
      };
    }
    return { url: "/speller", title: "Đánh vần tên — signtype." };
  }

  // Default: Study view (/study when graduated, else /study/lesson-XX/guide|practice|exam[/easy|medium|hard])
  if (isCourseCompleted() && !state.reviewingLesson) {
    return { url: "/study", title: "Hoàn thành 12/12 bài — signtype." };
  }
  const lessonNum = state.lesson?.num || "01";
  const phase = state.phase || "guide";
  const phaseLabel =
    phase === "guide" ? "Hướng dẫn" : phase === "exam" ? "Kiểm tra" : "Luyện tập";

  if (phase === "exam" && state.examStarted) {
    const diff = getExamDiff();
    return {
      url: `/study/lesson-${lessonNum}/exam/${diff.id}`,
      title: `Bài ${lessonNum} · Thi (${diff.label}) — signtype.`,
    };
  }
  return {
    url: `/study/lesson-${lessonNum}/${phase}`,
    title: `Bài ${lessonNum} · ${phaseLabel} — signtype.`,
  };
}

function syncRoute({ replace = false } = {}) {
  if (state.isApplyingRoute || window.location.protocol === "file:") return;
  const { url, title } = buildRouteInfo();
  document.title = title;
  const current = window.location.pathname + window.location.search;
  if (current === url) return;
  try {
    if (replace) window.history.replaceState(null, "", url);
    else window.history.pushState(null, "", url);
  } catch (_) {}
}

function startSpellerPractice(rawText) {
  stopSpellerPlayback();
  const tokens = textToVslTokens(rawText);
  if (!tokens.length) return false;

  if (!state.spellerPracticing && state.lesson.id) {
    state.curriculumSnapshot = {
      lesson: state.lesson,
      phase: state.phase === "exam" ? "practice" : state.phase,
      guideIdx: state.guideIdx,
    };
  }

  const phrase = tokens.join(" ");
  state.spellerPhrase = phrase;
  if (el.spellerInput.value.trim().toUpperCase() !== phrase) {
    el.spellerInput.value = phrase;
    renderSpellerCards(phrase);
  }
  if (el.spellerPracticeTitle) el.spellerPracticeTitle.textContent = `"${phrase}"`;
  mountDrillIntoSpeller();
  loadLesson(
    {
      id: null,
      num: "",
      stageCode: "ĐÁNH VẦN TÊN RIÊNG",
      title: `Đánh vần: "${phrase}"`,
      goal: "Luyện đánh vần chuỗi ký hiệu của riêng bạn.",
      newLetters: [],
      practiceTokens: tokens,
      examTokens: tokens,
      examTimeSec: Math.max(35, tokens.join("").length * 4),
      blindMode: false,
    },
    { startPhase: "practice", keepMount: true }
  );
  requestAnimationFrame(positionCaret);
  syncRoute();
  return true;
}

function applyRouteFromLocation({ initial = false } = {}) {
  state.isApplyingRoute = true;
  try {
    const path = window.location.pathname.replace(/\/+$/, "") || "/";
    const params = new URLSearchParams(window.location.search);

    if (path === "/certificate" || path.startsWith("/certificate/")) {
      if (state.spellerPracticing) restoreDrillToPractice({ restoreLesson: true });
      if (initial) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastLessonId === resume.id ? state.saved.lastPhase : null,
          guideIdx: state.saved.lastLessonId === resume.id ? state.saved.lastGuideIdx || 0 : 0,
        });
      }
      switchView("certificate");
      return;
    }

    if (path === "/live" || path.startsWith("/live/")) {
      if (state.spellerPracticing) restoreDrillToPractice({ restoreLesson: true });
      if (initial) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastLessonId === resume.id ? state.saved.lastPhase : null,
          guideIdx: state.saved.lastLessonId === resume.id ? state.saved.lastGuideIdx || 0 : 0,
        });
      }
      switchView("live");
      return;
    }

    if (path === "/roadmap" || path.startsWith("/roadmap/")) {
      if (state.spellerPracticing) restoreDrillToPractice({ restoreLesson: true });
      if (initial) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastLessonId === resume.id ? state.saved.lastPhase : null,
          guideIdx: state.saved.lastLessonId === resume.id ? state.saved.lastGuideIdx || 0 : 0,
        });
      }
      switchView("curriculum");
      return;
    }

    if (path === "/speller/practice") {
      if (initial) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastLessonId === resume.id ? state.saved.lastPhase : null,
          guideIdx: state.saved.lastLessonId === resume.id ? state.saved.lastGuideIdx || 0 : 0,
        });
      }
      const q = params.get("q") || el.spellerInput.value || "XIN CHAO";
      switchView("speller");
      startSpellerPractice(q);
      return;
    }

    if (path === "/speller" || path.startsWith("/speller/")) {
      if (initial) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastLessonId === resume.id ? state.saved.lastPhase : null,
          guideIdx: state.saved.lastLessonId === resume.id ? state.saved.lastGuideIdx || 0 : 0,
        });
      }
      if (state.spellerPracticing) {
        restoreDrillToPractice({ restoreLesson: true, animateComposer: !initial });
      }
      switchView("speller");
      return;
    }

    // Parse /study[/lesson-XX][/guide|practice|exam][/easy|medium|hard]
    const m = path.match(/^\/study(?:\/lesson-(\d{1,2}))?(?:\/(guide|practice|exam))?(?:\/(easy|medium|hard))?$/);
    if (m) {
      if (state.spellerPracticing) restoreDrillToPractice({ restoreLesson: false });
      const numStr = m[1] ? m[1].padStart(2, "0") : null;
      const lesson =
        (numStr && ALL_LESSONS.find((l) => l.num === numStr)) || getResumableLesson();
      const phase =
        m[2] ||
        (state.saved.lastLessonId === lesson.id ? state.saved.lastPhase : null) ||
        (lesson.newLetters && lesson.newLetters.length > 0 ? "guide" : "practice");
      const diffSlug = m[3];

      if (diffSlug && EXAM_DIFFICULTIES[diffSlug]) {
        state.examDifficulty = diffSlug;
        state.saved.examDifficulty = diffSlug;
        syncDifficultyUI();
      }

      const guideIdx =
        state.saved.lastLessonId === lesson.id ? state.saved.lastGuideIdx || 0 : 0;

      if (numStr) {
        state.reviewingLesson = true;
      } else if (isCourseCompleted()) {
        state.reviewingLesson = false;
      }

      if (state.lesson?.id !== lesson.id) {
        loadLesson(lesson, { startPhase: phase, guideIdx, reviewLesson: Boolean(numStr) });
        if (phase === "exam" && diffSlug) {
          enterPhase("exam", { skipExamLobby: true });
        }
      } else {
        enterPhase(phase, { skipExamLobby: phase === "exam" && Boolean(diffSlug) });
      }
      switchView("practice");
      return;
    }

    // Fallback (/ or /web): load resumable lesson and normalize URL to /study/...
    const bootLesson = getResumableLesson();
    const bootPhase =
      state.saved.lastLessonId === bootLesson.id ? state.saved.lastPhase : null;
    const bootGuideIdx =
      state.saved.lastLessonId === bootLesson.id ? state.saved.lastGuideIdx || 0 : 0;
    state.reviewingLesson = false;
    loadLesson(bootLesson, { startPhase: bootPhase, guideIdx: bootGuideIdx });
    switchView("practice");
  } finally {
    state.isApplyingRoute = false;
  }

  // Canonicalize initial or fallback URL cleanly without adding a duplicate entry
  syncRoute({ replace: true });
}

window.addEventListener("popstate", () => {
  applyRouteFromLocation({ initial: false });
});

// ==================== Navigation & Events ====================
function positionNavIndicator({ immediate = false } = {}) {
  const indicator = el.navIndicator;
  if (!indicator) return;
  const activeBtn = el.navSegment?.querySelector(".seg-btn.active");
  if (!activeBtn) {
    indicator.style.opacity = "0";
    return;
  }

  if (immediate) indicator.classList.add("no-anim");
  indicator.style.width = `${activeBtn.offsetWidth}px`;
  indicator.style.transform = `translate3d(${activeBtn.offsetLeft}px, 0, 0)`;
  indicator.style.opacity = "1";
  if (immediate) {
    void indicator.offsetWidth;
    indicator.classList.remove("no-anim");
  }
}

function switchView(name) {
  state.activeView = name;
  if (name !== "speller") stopSpellerPlayback();
  if (name === "practice" && state.spellerPracticing) {
    restoreDrillToPractice({ restoreLesson: true });
  }
  if (name !== "practice" && state.phase === "exam") {
    stopExamTimer();
    el.toggleBlindBtn.disabled = false;
    el.toggleBlindBtn.style.opacity = "1";
    el.blindBtnText.textContent = "Gợi ý";
  }
  el.navBtns.forEach((b) => {
    const active = b.dataset.view === name;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  el.headerProgressBadge?.classList.toggle("is-viewing", name === "certificate");
  positionNavIndicator();
  el.views.forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "certificate") {
    renderCertificateView();
  } else if (name === "curriculum") {
    setupRoadmapReveal();
  } else if (name === "live") {
    mountCamDock(el.liveCamSlot);
    resetLiveHold({ clearLast: true });
    aiEngine.resetWindows();
    if (!state.camStream) {
      setLiveConfRing(0);
      setLiveRefPose(null);
      setLockRing(
        0,
        "AI",
        "Phiên dịch tự do 22 chữ VSL",
        false,
        "Bật webcam bên trên và giơ bất kỳ chữ nào để AI dịch"
      );
    }
  } else if (name === "practice") {
    const isGradView = syncStudyGraduationUI();
    if (!isGradView) {
      const camTarget = state.phase === "guide" ? el.guideCamSlot : el.drillCamSlot;
      mountCamDock(camTarget);
      syncBlindUI();
      if (!state.camStream) {
        const targetCh = state.phase === "guide" ? state.guideLetters[state.guideIdx] : getTarget();
        if (targetCh) {
          setLockRing(
            0,
            targetCh,
            state.phase === "guide" ? `Thực hành thử chữ ${targetCh}` : `Sẵn sàng làm chữ ${targetCh}`,
            false,
            state.phase === "guide"
              ? "Bật webcam bên trên và làm theo 3 bước bên trái"
              : "Bật webcam bên trên để AI tự chấm điểm"
          );
        }
      }
      requestAnimationFrame(() => {
        positionCaret();
        positionPhaseIndicator({ immediate: true });
      });
    }
  } else if (name === "speller" && state.spellerPracticing) {
    mountCamDock(el.drillCamSlot);
    syncBlindUI();
    requestAnimationFrame(positionCaret);
  }
  syncRoute();
}

el.navBtns.forEach((b) =>
  b.addEventListener("click", () => {
    const viewName = b.dataset.view;
    if (viewName === "practice") {
      if (isCourseCompleted()) {
        state.reviewingLesson = false;
      } else if (!state.lesson.id) {
        const resume = getResumableLesson();
        loadLesson(resume, {
          startPhase: state.saved.lastPhase,
          guideIdx: state.saved.lastGuideIdx || 0,
        });
      }
    }
    switchView(viewName);
  })
);
$("brandHome").addEventListener("click", () => {
  if (isCourseCompleted()) {
    state.reviewingLesson = false;
  } else if (!state.lesson.id) {
    const resume = getResumableLesson();
    loadLesson(resume, {
      startPhase: state.saved.lastPhase,
      guideIdx: state.saved.lastGuideIdx || 0,
    });
  }
  switchView("practice");
});
function closeLessonDropdown() {
  el.lessonDropdown?.classList.remove("open");
  el.lessonMenu?.classList.add("hidden");
  el.lessonTrigger?.setAttribute("aria-expanded", "false");
}

function renderLessonDropdownMenu() {
  if (!el.lessonMenu) return;
  el.lessonMenu.innerHTML = "";
  CURRICULUM.forEach((stage) => {
    const color = STAGE_COLORS[stage.stage] || "var(--accent)";
    const lbl = document.createElement("div");
    lbl.className = "lm-stage-lbl";
    lbl.style.setProperty("--stage-color", color);
    lbl.textContent = `${stage.code} · ${STAGE_SHORT_TITLES[stage.stage] || stage.title}`.toUpperCase();
    el.lessonMenu.appendChild(lbl);

    stage.lessons.forEach((l) => {
      const done = state.saved.completed[l.id];
      const isCur = state.lesson?.id === l.id;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `lm-item${isCur ? " active" : ""}`;
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(isCur));
      btn.innerHTML = `
        <span class="lm-num">${l.num}</span>
        <span class="lm-text">${l.title}</span>
        ${done ? `<span class="lm-status">✓ ${done.rank}</span>` : ""}
      `;
      btn.addEventListener("click", () => {
        const full = ALL_LESSONS.find((x) => x.id === l.id);
        closeLessonDropdown();
        if (full) {
          loadLesson(full, { reviewLesson: true });
          switchView("practice");
        }
      });
      el.lessonMenu.appendChild(btn);
    });
  });
}

el.lessonTrigger?.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = el.lessonMenu?.classList.contains("hidden");
  if (willOpen) {
    renderLessonDropdownMenu();
    el.lessonMenu.classList.remove("hidden");
    el.lessonDropdown.classList.add("open");
    el.lessonTrigger.setAttribute("aria-expanded", "true");
    el.lessonMenu.querySelector(".lm-item.active")?.scrollIntoView({ block: "nearest" });
  } else {
    closeLessonDropdown();
  }
});

document.addEventListener("click", (e) => {
  if (el.lessonDropdown && !el.lessonDropdown.contains(e.target)) {
    closeLessonDropdown();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && el.lessonDropdown?.classList.contains("open")) {
    e.stopPropagation();
    closeLessonDropdown();
  }
}, true);

el.phaseBtnGuide.addEventListener("click", () => {
  state.guideIdx = 0;
  enterPhase("guide");
});
el.phaseBtnPractice.addEventListener("click", () => enterPhase("practice"));
el.phaseBtnExam.addEventListener("click", () => enterPhase("exam"));

el.backToPracticeBtn?.addEventListener("click", () => enterPhase("practice"));
el.startExamBtn?.addEventListener("click", () => enterPhase("exam", { skipExamLobby: true }));

el.examDiffSwitcher?.querySelectorAll(".diff-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    setExamDifficulty(btn.dataset.diff, { restartIfInExam: true });
  });
});

el.modalDiffGrid?.querySelectorAll(".modal-diff-opt").forEach((btn) => {
  btn.addEventListener("click", () => {
    setExamDifficulty(btn.dataset.diff, { restartIfInExam: false });
  });
});

el.guidePrevBtn.addEventListener("click", () => {
  if (state.guideIdx > 0) {
    state.guideIdx -= 1;
    renderGuideStep();
  }
});

el.guideNextBtn.addEventListener("click", () => {
  if (state.guideIdx < state.guideLetters.length - 1) {
    state.guideIdx += 1;
    renderGuideStep();
  } else {
    enterPhase("practice");
  }
});

el.toggleBlindBtn.addEventListener("click", () => {
  if (state.phase === "exam") return;
  state.blindMode = !state.blindMode;
  syncBlindUI();
});

el.toggleSoundBtn.addEventListener("click", () => {
  state.soundOn = !state.soundOn;
  el.toggleSoundBtn.classList.toggle("is-muted", !state.soundOn);
  el.toggleSoundBtn.setAttribute("aria-pressed", String(!state.soundOn));
  el.toggleSoundBtn.title = state.soundOn ? "Tắt âm thanh" : "Bật âm thanh (đang tắt)";
});

el.toggleThemeBtn.addEventListener("click", () => {
  applyTheme(state.saved.theme === "dark" ? "light" : "dark");
});

function closeAccentPopover() {
  el.accentPopover?.classList.add("hidden");
  el.accentTriggerBtn?.setAttribute("aria-expanded", "false");
}

el.accentTriggerBtn?.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = el.accentPopover?.classList.contains("hidden");
  if (willOpen) {
    el.accentPopover.classList.remove("hidden");
    el.accentTriggerBtn.setAttribute("aria-expanded", "true");
  } else {
    closeAccentPopover();
  }
});

el.accentPopover?.querySelectorAll(".accent-opt").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    applyAccent(btn.dataset.accent, { burstEl: btn });
    closeAccentPopover();
  });
});

document.addEventListener("click", (e) => {
  if (el.accentPicker && !el.accentPicker.contains(e.target)) {
    closeAccentPopover();
  }
});

// Subtle living aura parallax & surface spotlight tracking
let auraRafPending = false;
let auraTargetX = 0;
let auraTargetY = 0;
window.addEventListener(
  "pointermove",
  (ev) => {
    auraTargetX = ((ev.clientX / Math.max(window.innerWidth, 1)) - 0.5) * 44;
    auraTargetY = ((ev.clientY / Math.max(window.innerHeight, 1)) - 0.5) * 22;
    if (!auraRafPending) {
      auraRafPending = true;
      requestAnimationFrame(() => {
        el.bgAura?.style.setProperty("--ax", `${auraTargetX.toFixed(1)}px`);
        el.bgAura?.style.setProperty("--ay", `${auraTargetY.toFixed(1)}px`);
        auraRafPending = false;
      });
    }
  },
  { passive: true }
);

document.querySelectorAll(".guide-card, .pose-dock, .live-inspector-card").forEach((surface) => {
  surface.addEventListener("pointermove", (ev) => {
    const rect = surface.getBoundingClientRect();
    surface.style.setProperty("--mx", `${ev.clientX - rect.left}px`);
    surface.style.setProperty("--my", `${ev.clientY - rect.top}px`);
  });
});

$("skipBtn").addEventListener("click", skipCurrent);
$("restartBtn").addEventListener("click", () =>
  enterPhase(state.phase, { skipExamLobby: state.phase === "exam" && state.examStarted })
);

function stepLesson(delta) {
  const idx = ALL_LESSONS.findIndex((l) => l.id === state.lesson.id);
  if (delta > 0 && idx === ALL_LESSONS.length - 1) {
    if (isCourseCompleted()) {
      openSpellerForName();
      return;
    }
    const nextUnfinished = getNextRecommendedLesson();
    if (nextUnfinished && nextUnfinished.id !== state.lesson.id) {
      loadLesson(nextUnfinished);
      return;
    }
  }
  const nextIdx = idx === -1 ? 0 : (idx + delta + ALL_LESSONS.length) % ALL_LESSONS.length;
  loadLesson(ALL_LESSONS[nextIdx]);
}

el.resReplayBtn.addEventListener("click", () => {
  if (state.modalAction === "retryExam") {
    state.guideIdx = 0;
    enterPhase("guide");
  } else {
    enterPhase(state.phase);
  }
});

el.resPrimaryBtn.addEventListener("click", () => {
  if (state.modalAction === "exam" || state.modalAction === "retryExam") {
    enterPhase("exam", { skipExamLobby: true });
  } else if (state.modalAction === "speller") {
    openSpellerForName();
  } else if (state.modalAction === "next") {
    stepLesson(1);
  } else if (state.modalAction === "spellerComposer") {
    el.resultModal.classList.add("hidden");
    restoreDrillToPractice({ restoreLesson: true, animateComposer: true });
    syncRoute();
  } else {
    el.resultModal.classList.add("hidden");
    switchView("curriculum");
  }
});

// 12-Lesson Graduation Celebration, /certificate Page & Speller Redirect Listeners
el.headerProgressBadge?.addEventListener("click", () => {
  if (isCourseCompleted()) {
    openCertificatePage({ triggerFx: true });
  }
});

el.studyGradToSpellerBtn?.addEventListener("click", openSpellerForName);
el.studyGradCelebrateBtn?.addEventListener("click", () => openCertificatePage({ triggerFx: false }));
el.studyGradReviewBtn?.addEventListener("click", () => switchView("curriculum"));

el.certLockedGoBtn?.addEventListener("click", () => {
  loadLesson(getNextRecommendedLesson(), { reviewLesson: true });
  switchView("practice");
});
el.certLockedRoadmapBtn?.addEventListener("click", () => switchView("curriculum"));

el.gradNameInput?.addEventListener("input", (e) => {
  if (state.saved.certLocked) {
    e.target.value = state.saved.graduateName;
  }
});

el.gradNameForm?.addEventListener("submit", (e) => {
  e.preventDefault();
  if (state.saved.certLocked) return;
  const name = (el.gradNameInput?.value || "").trim();
  if (!name) {
    const wrap = el.gradNameInput?.closest(".cert-input-wrap");
    if (wrap) {
      wrap.classList.remove("is-shake");
      void wrap.offsetWidth;
      wrap.classList.add("is-shake");
    }
    el.gradNameInput?.focus();
    return;
  }
  lockCertificateName(name);
  sfxGraduation();
  spawnGrandCelebration();
  spawnHitBurst(el.gradApplyNameBtn, { count: 14, floatText: "🔒 Đã cấp & khóa tên!" });
});

el.certStyleSwitch?.querySelectorAll(".cert-style-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const style = btn.dataset.certStyle === "ivory" ? "ivory" : "dark";
    state.saved.certStyle = style;
    persist();
    el.certStyleSwitch.querySelectorAll(".cert-style-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    renderCertificateCanvas();
  });
});

el.gradDownloadBtn?.addEventListener("click", downloadCertificatePng);
el.gradSpellerBtn?.addEventListener("click", openSpellerForName);
el.gradFireworksBtn?.addEventListener("click", () => {
  spawnGrandCelebration();
});
el.gradRoadmapBtn?.addEventListener("click", () => {
  switchView("curriculum");
});

el.resDrillWeakBtn.addEventListener("click", () => {
  const weak = (el.resDrillWeakBtn.dataset.weak || "").split(",").filter(Boolean);
  if (!weak.length) return;
  const tokens = [];
  for (let i = 0; i < 4; i += 1) tokens.push(weak.join(""));
  const stayInSpeller = state.spellerPracticing;
  if (stayInSpeller && el.spellerPracticeTitle) {
    el.spellerPracticeTitle.textContent = `Ôn chữ hay nhầm: ${weak.join(" – ")}`;
  }
  loadLesson(
    {
      id: null,
      num: "",
      stageCode: "ÔN TẬP TẬP TRUNG",
      title: `Ôn các chữ hay nhầm: ${weak.join(" – ")}`,
      goal: "Luyện tập trung riêng các ký hiệu bạn vừa nhầm.",
      newLetters: weak,
      practiceTokens: tokens,
      examTokens: tokens,
      examTimeSec: 45,
      blindMode: false,
    },
    { startPhase: stayInSpeller ? "practice" : "guide", keepMount: stayInSpeller }
  );
  if (stayInSpeller) requestAnimationFrame(positionCaret);
});

el.toggleCamBtn.addEventListener("click", toggleWebcam);

el.spellerBox?.addEventListener("pointermove", (ev) => {
  const rect = el.spellerBox.getBoundingClientRect();
  el.spellerBox.style.setProperty("--mx", `${ev.clientX - rect.left}px`);
  el.spellerBox.style.setProperty("--my", `${ev.clientY - rect.top}px`);
});

const ALLOWED_VSL_SET = new Set(VSL_LETTERS);
let spellerComposing = false;
let compositionDCount = 0;
let lastDeletedD = { time: 0, pos: -1 };

function normalizeVslChar(ch) {
  if (ch === " ") return " ";
  const base = ch
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D")
    .toUpperCase();
  return base.length === 1 && ALLOWED_VSL_SET.has(base) ? base : "";
}

function sanitizeSpellerString(raw, { expandTelexDd = false } = {}) {
  let out = "";
  for (const ch of raw) {
    if (ch === " ") {
      out += " ";
      continue;
    }
    if (expandTelexDd && (ch === "đ" || ch === "Đ")) {
      out += "DD";
      continue;
    }
    const mapped = normalizeVslChar(ch);
    if (mapped) out += mapped;
  }
  return out;
}

el.spellerInput.addEventListener("paste", () => {
  lastDeletedD = { time: 0, pos: -1 };
});

el.spellerInput.addEventListener("beforeinput", (e) => {
  if (e.inputType === "deleteContentBackward") {
    const start = el.spellerInput.selectionStart ?? 0;
    const end = el.spellerInput.selectionEnd ?? 0;
    if (start === end && start > 0) {
      const deleted = el.spellerInput.value.slice(start - 1, start);
      if (deleted === "D" || deleted === "d") {
        lastDeletedD = { time: performance.now(), pos: start - 1 };
      }
    }
  }
});

el.spellerInput.addEventListener("compositionstart", () => {
  spellerComposing = true;
  compositionDCount = 0;
});

el.spellerInput.addEventListener("compositionend", (e) => {
  spellerComposing = false;
  const expandDd = compositionDCount >= 2;
  compositionDCount = 0;
  const cleaned = sanitizeSpellerString(e.target.value, { expandTelexDd: expandDd });
  if (cleaned !== e.target.value) {
    e.target.value = cleaned;
  }
  renderSpellerCards(cleaned);
});

el.spellerInput.addEventListener("keydown", (e) => {
  if (spellerComposing || e.isComposing) {
    if (e.code === "KeyD") compositionDCount += 1;
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key.length !== 1 || e.key === " ") return;
  if (!normalizeVslChar(e.key)) {
    e.preventDefault();
  }
});

el.spellerInput.addEventListener("input", (e) => {
  if (spellerComposing) return;
  const raw = e.target.value;
  const start = e.target.selectionStart ?? raw.length;
  const insertedData = e.data || "";
  const isTelexDd =
    (insertedData === "đ" || insertedData === "Đ") &&
    performance.now() - lastDeletedD.time < 250;
  if (isTelexDd) lastDeletedD = { time: 0, pos: -1 };

  const cleaned = sanitizeSpellerString(raw, { expandTelexDd: isTelexDd });
  if (cleaned !== raw) {
    const delta = cleaned.length - raw.length;
    e.target.value = cleaned;
    const nextPos = Math.max(0, start + delta);
    e.target.setSelectionRange(nextPos, nextPos);
  }
  renderSpellerCards(cleaned);
});
el.spellerClearBtn?.addEventListener("click", () => {
  el.spellerInput.value = "";
  renderSpellerCards("");
  el.spellerInput.focus();
});

el.spellerPlayBtn?.addEventListener("click", toggleSpellerPlayback);

el.spellerSpeedGroup?.querySelectorAll(".sp-speed-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const ms = Number(btn.dataset.ms) || 720;
    spellerState.stepMs = ms;
    el.spellerSpeedGroup.querySelectorAll(".sp-speed-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
  });
});

el.spellerRandomBtn?.addEventListener("click", () => {
  const current = el.spellerInput.value.trim().toUpperCase();
  const choices = SPELLER_RANDOM_POOL.filter((x) => x !== current);
  const pick = choices[Math.floor(Math.random() * choices.length)] || SPELLER_RANDOM_POOL[0];
  el.spellerInput.value = pick;
  renderSpellerCards(pick);
  toggleSpellerPlayback();
});

el.spellerBackBtn?.addEventListener("click", () => {
  restoreDrillToPractice({ restoreLesson: true, animateComposer: true });
  syncRoute();
});

el.spellerForm.addEventListener("submit", (e) => {
  e.preventDefault();
  startSpellerPractice(el.spellerInput.value.trim());
});

document.querySelectorAll(".preset[data-val]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const val = btn.dataset.val || "";
    el.spellerInput.value = val;
    renderSpellerCards(val);
  });
});

el.liveTranscriptCard?.addEventListener("pointermove", (ev) => {
  const rect = el.liveTranscriptCard.getBoundingClientRect();
  el.liveTranscriptCard.style.setProperty("--mx", `${ev.clientX - rect.left}px`);
  el.liveTranscriptCard.style.setProperty("--my", `${ev.clientY - rect.top}px`);
});

el.liveAutoAppendBtn?.addEventListener("click", () => {
  liveState.autoAppend = !liveState.autoAppend;
  el.liveAutoAppendBtn.classList.toggle("active", liveState.autoAppend);
  if (el.liveAutoAppendLabel) {
    el.liveAutoAppendLabel.textContent = liveState.autoAppend
      ? "Tự ghép chữ: Bật"
      : "Tự ghép chữ: Tắt";
  }
  resetLiveHold({ clearLast: true });
});

el.liveSpaceBtn?.addEventListener("click", () => appendLiveChar(" "));
el.liveBackBtn?.addEventListener("click", () => {
  if (!liveState.text) return;
  liveState.text = liveState.text.slice(0, -1);
  renderLiveTranscript();
});
el.liveClearBtn?.addEventListener("click", () => {
  liveState.text = "";
  resetLiveHold({ clearLast: true });
  renderLiveTranscript();
});
el.liveCopyBtn?.addEventListener("click", async () => {
  if (!liveState.text.trim()) return;
  try {
    await navigator.clipboard.writeText(liveState.text.trim());
    el.liveCopyBtn.classList.add("copied");
    if (el.liveCopyLabel) el.liveCopyLabel.textContent = "✓ Đã chép!";
    setTimeout(() => {
      el.liveCopyBtn?.classList.remove("copied");
      if (el.liveCopyLabel) el.liveCopyLabel.textContent = "Sao chép";
    }, 1400);
  } catch (_) {}
});

// Utility navigation shortcuts ONLY (strictly NO physical A-Y keyboard typing substitute)
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
  if (isLiveViewActive()) {
    if (e.key === " ") {
      e.preventDefault();
      appendLiveChar(" ");
    } else if (e.key === "Backspace") {
      e.preventDefault();
      if (liveState.text) {
        liveState.text = liveState.text.slice(0, -1);
        renderLiveTranscript();
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      liveState.text = "";
      resetLiveHold({ clearLast: true });
      renderLiveTranscript();
    }
    return;
  }
  const inPractice = $("view-practice").classList.contains("active");
  const inSpellerPractice =
    $("view-speller").classList.contains("active") && state.spellerPracticing;
  if ((!inPractice && !inSpellerPractice) || !el.resultModal.classList.contains("hidden")) return;

  if (state.phase === "guide") {
    if (e.key === "ArrowRight" || e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.guideNextBtn.click();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      el.guidePrevBtn.click();
    }
    return;
  }

  if (state.phase === "exam" && !state.examStarted) {
    if (e.key === "Enter") {
      e.preventDefault();
      enterPhase("exam", { skipExamLobby: true });
    }
    return;
  }

  if (e.key === "Escape") {
    e.preventDefault();
    enterPhase(state.phase, { skipExamLobby: state.phase === "exam" && state.examStarted });
    return;
  }
  if (e.key === "Tab") {
    e.preventDefault();
    skipCurrent();
  }
});

// Auto-retry any image once on transient network hiccups (e.g. Cloudflare Tunnel)
document.addEventListener(
  "error",
  (ev) => {
    const img = ev.target;
    if (!(img instanceof HTMLImageElement)) return;
    const retries = Number(img.dataset.retry || 0);
    if (retries >= 2 || !img.src) return;
    img.dataset.retry = String(retries + 1);
    const cleanSrc = img.src.split("?")[0];
    setTimeout(() => {
      img.src = `${cleanSrc}?r=${Date.now()}`;
    }, 300 * (retries + 1));
  },
  true
);

// ==================== Demo / Test Helpers (?demo=graduation | ?demo=reset) ====================
const DEMO_BACKUP_KEY = `${STORAGE_KEY}_demo_backup`;

function runGraduationDemo() {
  try {
    if (!localStorage.getItem(DEMO_BACKUP_KEY)) {
      localStorage.setItem(DEMO_BACKUP_KEY, JSON.stringify(state.saved.completed || {}));
    }
  } catch (_) {}
  ALL_LESSONS.forEach((l, i) => {
    if (!state.saved.completed[l.id]) {
      state.saved.completed[l.id] = {
        rank: i % 3 === 0 ? "S" : "A",
        bestDiff: "medium",
        bestSpm: 22 + (i % 6),
        bestAcc: 94 + (i % 6),
      };
    }
  });
  state.reviewingLesson = false;
  state.saved.graduateName = "";
  state.saved.certLocked = false;
  state.saved.certIssuedAt = "";
  persist();
  updateHeaderProgress();
  renderCurriculum();
  openCertificatePage({ triggerFx: true });
}

function resetGraduationDemo() {
  try {
    const raw = localStorage.getItem(DEMO_BACKUP_KEY);
    state.saved.completed = raw ? JSON.parse(raw) : {};
    localStorage.removeItem(DEMO_BACKUP_KEY);
  } catch (_) {
    state.saved.completed = {};
  }
  state.reviewingLesson = false;
  state.saved.graduateName = "";
  state.saved.certLocked = false;
  state.saved.certIssuedAt = "";
  syncCertLockUI();
  persist();
  updateHeaderProgress();
  renderCurriculum();
  loadLesson(ALL_LESSONS[0]);
  switchView("practice");
}

window.testGraduation = runGraduationDemo;
window.resetDemoProgress = resetGraduationDemo;

// ==================== Boot ====================
const bootParams = new URLSearchParams(window.location.search);
const demoMode = bootParams.get("demo");

state.examDifficulty = state.saved.examDifficulty || "easy";
applyTheme(state.saved.theme || "dark");
applyAccent(state.saved.accent || "emerald");
syncDifficultyUI();
updateHeaderProgress();
renderCurriculum();
el.spellerInput.value = "XIN CHAO";
renderSpellerCards("XIN CHAO");

// Boot from current URL sub-route (/study, /roadmap, /speller) or resume last lesson
applyRouteFromLocation({ initial: true });
if (demoMode === "graduation") {
  runGraduationDemo();
} else if (demoMode === "reset") {
  resetGraduationDemo();
}
requestAnimationFrame(() => {
  positionNavIndicator({ immediate: true });
  positionPhaseIndicator({ immediate: true });
});
document.fonts?.ready.then(() => {
  positionNavIndicator({ immediate: true });
  positionPhaseIndicator({ immediate: true });
});
