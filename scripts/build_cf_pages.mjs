import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DIST = path.join(ROOT, "dist");

const CF_MAX_FILE_BYTES = 25 * 1024 * 1024; // Cloudflare Pages 25 MiB per-file limit

const RUNTIME_MODELS = [
  "hand_landmarker.task",
  "sign_classifier.onnx",
  "labels.json",
  "ood_prototypes.json",
];

function copyFileChecked(src, dest) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing required file: ${path.relative(ROOT, src)}`);
  }
  const stat = fs.statSync(src);
  if (stat.size > CF_MAX_FILE_BYTES) {
    const mb = (stat.size / (1024 * 1024)).toFixed(2);
    throw new Error(
      `File exceeds Cloudflare Pages 25 MiB limit (${mb} MiB): ${path.relative(ROOT, src)}`
    );
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
  return stat.size;
}

function copyDir(srcDir, destDir, skipNames = new Set()) {
  if (!fs.existsSync(srcDir)) return { files: 0, bytes: 0 };
  let files = 0;
  let bytes = 0;
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (skipNames.has(entry.name)) continue;
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);
    if (entry.isDirectory()) {
      const sub = copyDir(srcPath, destPath);
      files += sub.files;
      bytes += sub.bytes;
    } else if (entry.isFile()) {
      bytes += copyFileChecked(srcPath, destPath);
      files += 1;
    }
  }
  return { files, bytes };
}

function build() {
  fs.rmSync(DIST, { recursive: true, force: true });
  fs.mkdirSync(DIST, { recursive: true });

  let totalFiles = 0;
  let totalBytes = 0;

  // 1. Root index.html (enables Cloudflare Pages built-in SPA fallback for /study, /roadmap, /speller, /live)
  totalBytes += copyFileChecked(
    path.join(ROOT, "web", "index.html"),
    path.join(DIST, "index.html")
  );
  totalFiles += 1;

  // 2. Web assets under /web/ (matching <base href="/web/" /> in index.html; omit index.html so /web/ redirects cleanly)
  const webRes = copyDir(
    path.join(ROOT, "web"),
    path.join(DIST, "web"),
    new Set(["index.html"])
  );
  totalFiles += webRes.files;
  totalBytes += webRes.bytes;

  // 3. Browser-runtime AI models under /models/
  for (const name of RUNTIME_MODELS) {
    totalBytes += copyFileChecked(
      path.join(ROOT, "models", name),
      path.join(DIST, "models", name)
    );
    totalFiles += 1;
  }

  // 4. Runtime pose images under /assets/example/ and /assets/pose_web/
  for (const folder of ["example", "pose_web"]) {
    const res = copyDir(
      path.join(ROOT, "assets", folder),
      path.join(DIST, "assets", folder)
    );
    totalFiles += res.files;
    totalBytes += res.bytes;
  }

  // 5. Cloudflare Pages headers & redirects
  for (const cfFile of ["_headers", "_redirects"]) {
    totalBytes += copyFileChecked(
      path.join(ROOT, "cloudflare", cfFile),
      path.join(DIST, cfFile)
    );
    totalFiles += 1;
  }

  const totalMB = (totalBytes / (1024 * 1024)).toFixed(2);
  console.log(
    `[Cloudflare Pages] Built dist/ successfully: ${totalFiles} files, ${totalMB} MB`
  );
}

build();
