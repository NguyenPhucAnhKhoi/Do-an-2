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
    timeMult: 1.6,
    tokenRatio: 0.6,
    minTokens: 3,
    passAcc: 70,
    maxSkips: 3,
    hidePhoto: false,
    hideFingers: false,
    ruleSummary: "Đề gọn · Có gợi ý · Đạt ≥ 70% · Tối đa 3 bỏ qua",
    hintDesc: "Có ảnh mẫu & gợi ý 5 ngón",
  },
  medium: {
    id: "medium",
    label: "Trung bình",
    rankOrder: 2,
    timeMult: 1.15,
    tokenRatio: 1.0,
    minTokens: 1,
    passAcc: 80,
    maxSkips: 2,
    hidePhoto: true,
    hideFingers: false,
    ruleSummary: "Đủ đề · Ẩn ảnh (giữ gợi ý 5 ngón) · Đạt ≥ 80% · Tối đa 2 bỏ qua",
    hintDesc: "Ẩn ảnh mẫu, giữ gợi ý 5 ngón",
  },
  hard: {
    id: "hard",
    label: "Khó",
    rankOrder: 3,
    timeMult: 0.85,
    tokenRatio: 1.0,
    minTokens: 1,
    passAcc: 90,
    maxSkips: 0,
    hidePhoto: true,
    hideFingers: true,
    ruleSummary: "Tốc độ cao · Ẩn toàn bộ gợi ý · Đạt ≥ 90% · Không bỏ qua",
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
  const baseTime = lesson.examTimeSec || Math.max(35, baseTokens.join("").length * 4);
  const timeSec = Math.max(25, Math.round(baseTime * diff.timeMult));
  return { diff, tokens, timeSec };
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

// ==================== DOM ====================
const $ = (id) => document.getElementById(id);

const el = {
  bgAura: $("bgAura"),
  fxLayer: $("fxLayer"),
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
  liveAutoAppendBtn: $("liveAutoAppendBtn"),
  liveAutoAppendLabel: $("liveAutoAppendLabel"),
  liveOutputBox: $("liveOutputBox"),
  liveTranscript: $("liveTranscript"),
  liveHoldFill: $("liveHoldFill"),
  liveSpaceBtn: $("liveSpaceBtn"),
  liveBackBtn: $("liveBackBtn"),
  liveClearBtn: $("liveClearBtn"),
  liveCopyBtn: $("liveCopyBtn"),
  liveCopyLabel: $("liveCopyLabel"),
  liveLetterBox: $("liveLetterBox"),
  liveBigLetter: $("liveBigLetter"),
  liveBigConf: $("liveBigConf"),
  liveRefImg: $("liveRefImg"),
  liveRefEmpty: $("liveRefEmpty"),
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
  "titanium",
  "nebula",
]);

function applyAccent(accent, { burstEl = null } = {}) {
  const safe = VALID_ACCENTS.has(accent) ? accent : "emerald";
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

function loadLesson(lesson, { startPhase = null, guideIdx = 0, keepMount = false } = {}) {
  if (!keepMount && state.spellerPracticing) {
    restoreDrillToPractice({ restoreLesson: false });
  }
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
            <li><span>Thời gian</span><strong>${formatSeconds(cfg.timeSec)}</strong></li>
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
    el.guideCamSlot.appendChild(el.camDock);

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
  el.drillCamSlot.appendChild(el.camDock);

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
function setLockRing(confidence, label, statusText, isError = false, oodText = null) {
  const clamped = Math.max(0, Math.min(1, confidence));
  el.lockRingFg.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - clamped));
  el.lockRingFg.style.stroke = isError ? "var(--danger)" : "var(--accent)";
  el.hudLetter.textContent = label;
  el.hudStatus.textContent = statusText;
  el.hudPct.textContent = `${Math.round(clamped * 100)}%`;
  el.hudPct.style.color = isError ? "var(--danger)" : "var(--accent)";
  if (oodText) el.hudOod.textContent = oodText;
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

      el.resLessonTag.textContent = `ĐẠT KIỂM TRA (${curDiff.label.toUpperCase()}) · HOÀN THÀNH BÀI ${state.lesson.num}`;
      el.resHeadline.textContent =
        rank === "S" ? "Xuất sắc — Đã vượt qua!" : "Chúc mừng — Đã hoàn thành bài!";
      el.resRank.textContent = rank;
      el.resReplayBtn.textContent = "Thi lại mức khác";
      el.resPrimaryBtn.textContent = "Bài tiếp theo →";
      state.modalAction = "next";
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
  const done = Object.keys(state.saved.completed).length;
  el.headerProgressBadge.textContent = `${done}/${ALL_LESSONS.length}`;
}

function getNextRecommendedLesson() {
  return ALL_LESSONS.find((l) => !state.saved.completed[l.id]) || ALL_LESSONS[ALL_LESSONS.length - 1];
}

function renderCurriculum() {
  const doneCount = Object.keys(state.saved.completed).length;
  const pct = Math.round((doneCount / ALL_LESSONS.length) * 100);
  const masteredCount = VSL_LETTERS.filter((l) => {
    const st = state.saved.letters[l];
    return st && st.hits >= 4 && st.hits >= st.misses * 2;
  }).length;

  el.curDoneCount.textContent = String(doneCount);
  el.curPctLabel.textContent = `${pct}% hoàn thành`;
  el.curMasteredLetters.textContent = `${masteredCount}/22 chữ cái thành thạo`;
  el.curRingFg.style.strokeDashoffset = String(CUR_RING_CIRC * (1 - doneCount / ALL_LESSONS.length));

  const nextLesson = getNextRecommendedLesson();
  el.curContinueLabel.textContent =
    doneCount === 0
      ? `Bắt đầu Bài ${nextLesson.num}`
      : doneCount === ALL_LESSONS.length
      ? "Ôn lại Tổng kiểm tra 22 chữ"
      : `Tiếp tục Bài ${nextLesson.num}`;

  el.curContinueBtn.onclick = () => {
    loadLesson(nextLesson);
    switchView("practice");
  };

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
    loadLesson(nextLesson);
    switchView("practice");
  };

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
        loadLesson(full);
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

function renderLiveTranscript({ animateLast = false } = {}) {
  if (!el.liveTranscript) return;
  const cursorHtml = `<span class="live-cursor" aria-hidden="true"></span>`;
  if (!liveState.text) {
    el.liveTranscript.innerHTML = `<span class="live-placeholder">Bật webcam bên phải và giơ tay để AI tự động gõ chữ tại đây...</span>`;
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
  if (el.liveOutputBox) {
    el.liveOutputBox.classList.remove("just-typed");
    void el.liveOutputBox.offsetWidth;
    el.liveOutputBox.classList.add("just-typed");
    setTimeout(() => el.liveOutputBox?.classList.remove("just-typed"), 260);
  }
  if (ch !== " ") {
    sfxHit(4);
    triggerElAnim(el.liveBigLetter, "is-pop");
    spawnHitBurst(el.liveLetterBox, { count: 9, floatText: `+${ch}` });
  }
}

function renderLiveTop3(top3 = []) {
  if (!el.liveTop3List) return;
  const rows = [];
  for (let i = 0; i < 3; i += 1) {
    const item = top3[i];
    const lbl = item ? (item.label === "UNKNOWN" ? "?" : item.label) : "—";
    const pct = item ? Math.round(Math.max(0, Math.min(1, item.prob)) * 100) : 0;
    rows.push(`
      <div class="lt3-row">
        <span class="lt3-lbl">${lbl}</span>
        <div class="lt3-track"><div class="lt3-fill" style="width:${pct}%"></div></div>
        <span class="lt3-pct">${pct}%</span>
      </div>
    `);
  }
  el.liveTop3List.innerHTML = rows.join("");
}

function setLiveRefPose(letter) {
  const info = letter && LETTER_INFO[letter];
  if (info && el.liveRefImg && el.liveRefEmpty) {
    if (el.liveRefImg.dataset.letter !== letter) {
      el.liveRefImg.src = info.pose;
      el.liveRefImg.alt = `Mẫu chữ ${letter}`;
      el.liveRefImg.dataset.letter = letter;
    }
    el.liveRefImg.classList.remove("hidden");
    el.liveRefEmpty.classList.add("hidden");
  } else if (el.liveRefImg && el.liveRefEmpty) {
    el.liveRefImg.classList.add("hidden");
    el.liveRefEmpty.classList.remove("hidden");
  }
}

function handleLiveFrameState(frame) {
  const fpsStr = `${Math.round(frame.fps || 0)} FPS`;
  const pct = Math.round(Math.max(0, Math.min(1, frame.confidence || 0)) * 100);

  if (frame.state === "no_hand" || frame.state === "too_small") {
    resetLiveHold({ clearLast: true });
    el.liveLetterBox?.classList.remove("is-locked", "is-warn");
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
    return;
  }

  state.aiStarting = true;
  el.camBtnLabel.textContent = "Đang bật...";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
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

// ==================== History API Sub-Site Router (/study, /roadmap, /speller) ====================
function buildRouteInfo() {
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

  // Default: Study view (/study/lesson-XX/guide|practice|exam[/easy|medium|hard])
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

      if (state.lesson?.id !== lesson.id) {
        loadLesson(lesson, { startPhase: phase, guideIdx });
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
  const activeBtn = el.navSegment?.querySelector(".seg-btn.active");
  if (!indicator || !activeBtn) return;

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
  positionNavIndicator();
  el.views.forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "curriculum") {
    setupRoadmapReveal();
  } else if (name === "live") {
    el.liveCamSlot?.appendChild(el.camDock);
    resetLiveHold({ clearLast: true });
    aiEngine.resetWindows();
  } else if (name === "practice") {
    const camTarget = state.phase === "guide" ? el.guideCamSlot : el.drillCamSlot;
    camTarget?.appendChild(el.camDock);
    syncBlindUI();
    requestAnimationFrame(() => {
      positionCaret();
      positionPhaseIndicator({ immediate: true });
    });
  } else if (name === "speller" && state.spellerPracticing) {
    el.drillCamSlot?.appendChild(el.camDock);
    syncBlindUI();
    requestAnimationFrame(positionCaret);
  }
  syncRoute();
}

el.navBtns.forEach((b) =>
  b.addEventListener("click", () => {
    const viewName = b.dataset.view;
    // Clicking "Học tập" when coming from custom speller resumes the active curriculum lesson
    if (viewName === "practice" && !state.lesson.id) {
      const resume = getResumableLesson();
      loadLesson(resume, {
        startPhase: state.saved.lastPhase,
        guideIdx: state.saved.lastGuideIdx || 0,
      });
    }
    switchView(viewName);
  })
);
$("brandHome").addEventListener("click", () => {
  if (!state.lesson.id) {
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
        if (full) loadLesson(full);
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

// ==================== Boot ====================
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
requestAnimationFrame(() => {
  positionNavIndicator({ immediate: true });
  positionPhaseIndicator({ immediate: true });
});
document.fonts?.ready.then(() => {
  positionNavIndicator({ immediate: true });
  positionPhaseIndicator({ immediate: true });
});
