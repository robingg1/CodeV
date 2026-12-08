// node runner.mjs --code DIR --out DIR [--mode preview|final] [--dry] [--gl auto|gpu|swiftshader] [--workers N]
//                  [--channels shaded,labels] [--dsl DATA_DIR] [--opts JSON] [--frames f0,f1,… (preview subset)]
//                  [--expected-trace FILE] (IR transaction only: abort before rasterizing if this
//                   re-build's trace is not byte-identical to FILE; absent = today's behaviour, unchanged)
//
// Headless Chromium (Playwright) runs harness.js + the scene code (pvgkit main.js), or with --dsl
// dsl.js replaying a CWM DSL scene baked on the host (DATA_DIR = out/dsl: meta.json xf.bin cam.bin).
// Every request is served from disk through page.route on a private origin; anything else (network)
// is aborted.
// Output contract (pvgharness/render/base.py): out/status.json, out/trace.json,
// out/shots/<shot>/<frame:04d>.png (unless --dry), out/render.log.
// --dsl: trace.json is written by the host; frames go to out/frames/<frame:04d>.png (whole timeline).
// labels channel: out/labels/<key>.lbl = deflate(uint16 [2][h][w]: instance, log-depth) per rendered
// frame (+ out/labels/index.json); the host turns them into the CWM-format aux channels.
import { chromium } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ORIGIN = 'http://pvg.local';
const argv = process.argv.slice(2);
const arg = (k, d = null) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const flag = (k) => argv.includes(k);
const CODE = path.resolve(arg('--code')), OUT = path.resolve(arg('--out'));
const MODE = arg('--mode', 'preview'), DRY = flag('--dry'), GL = arg('--gl', 'auto');
const WORKERS = Math.max(1, parseInt(arg('--workers', '4'), 10));
const DSL = arg('--dsl') ? path.resolve(arg('--dsl')) : null;
const CHANNELS = (arg('--channels', 'shaded') || '').split(',').filter(Boolean);
const OPTS = JSON.parse(arg('--opts', '{}'));
const WANT_LABELS = CHANNELS.includes('labels');
const WANT_ORIENT = CHANNELS.includes('orient');      // DSL only (dsl.js); written next to the labels
const ONLY = arg('--frames') ? new Set(arg('--frames').split(',').map(Number)) : null;   // preview: render just these timeline frames
const PROBE = arg('--probe');            // DSL only: "f0,f1,…" -> out/probe.json (evaluated matrices)
fs.mkdirSync(OUT, { recursive: true });
// world state (pvgharness/worldstate.py): harness-owned shot_code/world_state.json, sampled + applied in the page
const WS_FILE = path.join(CODE, 'world_state.json');
const WORLD_STATE = fs.existsSync(WS_FILE) ? JSON.parse(fs.readFileSync(WS_FILE, 'utf8')) : null;

const status = { ok: false, stage: 'init', error: null, traceback: null, shots: [], timing: {}, gl: null };
const badFrames = [];      // frames whose PNG is not the requested size (canvas backed too small: see pngWH)
const logLines = [];
const log = (s) => { logLines.push(s); process.stdout.write(s + '\n'); };
const t0 = Date.now();
let last = t0;
const stage = (s) => { const now = Date.now(); status.timing[status.stage] = (now - last) / 1000; last = now; status.stage = s; log(`[pvg] stage: ${s}`); };
const finish = (code) => {
  status.timing[status.stage] = (Date.now() - last) / 1000;
  fs.writeFileSync(path.join(OUT, 'status.json'), JSON.stringify(status, null, 2));
  fs.writeFileSync(path.join(OUT, 'render.log'), logLines.join('\n'));
  process.exit(code);
};

const GL_ARGS = {
  gpu: ['--use-gl=angle', '--use-angle=gl-egl', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'],
  swiftshader: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
};
// PVG_THREEJS_GPU_FLAGS overrides the gpu flag list verbatim (tuning a headless GPU stack: on some
// containers --enable-gpu-rasterization / the GPU watchdog lose the context and every frame comes
// back black, while the SwiftShader path renders fine).
if (process.env.PVG_THREEJS_GPU_FLAGS) GL_ARGS.gpu = process.env.PVG_THREEJS_GPU_FLAGS.trim().split(/\s+/);
const MIME = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json' };
const THREE_DIR = path.join(HERE, 'node_modules', 'three');

function resolveUrl(u) {
  const p = decodeURIComponent(new URL(u).pathname);
  const map = [['/kit/', path.join(HERE, 'kit')], ['/three/', THREE_DIR], ['/code/', CODE]];
  if (DSL) map.push(['/data/', DSL]);
  if (p === '/' || p === '/harness.html') return path.join(HERE, 'harness.html');
  if (['/harness.js', '/dsl.html', '/dsl.js', '/labels.js', '/geom.js', '/prims.json', '/worldstate.js'].includes(p)) return path.join(HERE, p.slice(1));
  for (const [pre, dir] of map) {
    if (p.startsWith(pre)) {
      const f = path.resolve(dir, p.slice(pre.length));
      if (f.startsWith(path.resolve(dir) + path.sep)) return f;
    }
  }
  return null;
}

async function openPage(browser) {
  const page = await browser.newPage();
  page.on('console', (m) => log(`[page:${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => log(`[pageerror] ${e.stack || e}`));
  await page.route('**/*', async (route) => {
    const url = route.request().url();
    if (!url.startsWith(ORIGIN)) return route.abort();         // no network
    const f = resolveUrl(url);
    if (!f || !fs.existsSync(f) || !fs.statSync(f).isFile()) return route.fulfill({ status: 404, body: `not found: ${url}` });
    return route.fulfill({ status: 200, body: fs.readFileSync(f), headers: { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' } });
  });
  await page.goto(`${ORIGIN}/${DSL ? 'dsl' : 'harness'}.html`);
  await page.waitForFunction(() => typeof window.pvgBuild === 'function');
  return page;
}

/** width/height from a PNG buffer's IHDR (null if it is not a PNG). */
function pngWH(buf) {
  if (buf.length < 24 || buf.readUInt32BE(0) !== 0x89504e47) return null;
  return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
}

async function launch(mode) {
  return chromium.launch({ headless: true, args: ['--no-sandbox', ...GL_ARGS[mode]] });
}

async function glRenderer(browser) {
  const p = await browser.newPage();
  const r = await p.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return null;
    const e = gl.getExtension('WEBGL_debug_renderer_info');
    return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  });
  await p.close();
  return r;
}

let browser = null;
try {
  stage('launch');
  let mode = GL === 'auto' ? 'gpu' : GL;
  browser = await launch(mode);
  if (!DRY) {
    let r = await glRenderer(browser);
    const isSoftware = !r || /swiftshader|llvmpipe/i.test(r);
    if (GL === 'auto' && isSoftware) {
      log(`[pvg] WARNING: GPU WebGL unavailable (${r}); falling back to SwiftShader (CPU rendering)`);
      await browser.close(); mode = 'swiftshader'; browser = await launch(mode); r = await glRenderer(browser);
    } else if (GL === 'gpu' && isSoftware) {
      throw new Error(`PVG_THREEJS_GL=gpu requested, but Chromium resolved software WebGL (${r})`);
    }
    if (!r) throw new Error('WebGL2 is not available in headless Chromium');
    status.gl = `${mode}: ${r}`;
    log(`[pvg] WebGL: ${status.gl}`);
  }

  stage('build');
  const buildOpts = { mode: MODE, dry: DRY, channels: DRY ? [] : CHANNELS, opts: OPTS, world_state: WORLD_STATE };
  const page = await openPage(browser);
  const res = await page.evaluate((o) => window.pvgBuild(o), buildOpts);
  for (const [k, v] of Object.entries(res.timing || {})) status.timing[`page_${k}`] = Math.round(v * 1000) / 1000;
  if (!res.ok) {
    status.stage = res.stage; status.error = res.error;
    status.traceback = String(res.traceback).replaceAll(`${ORIGIN}/code/`, 'shot_code/');
    throw Object.assign(new Error(res.error), { reported: true });
  }
  let trace;
  if (DSL) trace = JSON.parse(fs.readFileSync(path.join(OUT, 'trace.json'), 'utf8'));
  else { fs.writeFileSync(path.join(OUT, 'trace.json'), res.trace); trace = JSON.parse(res.trace); }
  status.shots = trace.shots;
  // Opt-in IR transaction: compare this build before any frame rasterization.
  const expectedTrace = arg('--expected-trace');
  if (expectedTrace) {
    const canonical = (x) => Array.isArray(x) ? x.map(canonical) : x && typeof x === 'object'
      ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, canonical(x[k])])) : x;
    const expected = JSON.parse(fs.readFileSync(expectedTrace, 'utf8'));
    // world_state is a host-side annotation (worldstate.annotate_trace / render/hud.py), not page output
    const bare = (x) => { const { world_state: _ws, ...rest } = x; return rest; };
    if (JSON.stringify(canonical(bare(trace))) !== JSON.stringify(canonical(bare(expected)))) {
      stage('ir_freeze');
      throw new Error('IR frozen trace differs from the actual re-build; rasterization blocked');
    }
  }
  if (PROBE && DSL) {
    const fr = PROBE.split(',').map(Number);
    fs.writeFileSync(path.join(OUT, 'probe.json'), JSON.stringify(await page.evaluate((f) => window.pvgProbe(f, null), fr)));
  }

  if (!DRY) {
    stage('render');
    // job = [key, camera, frame, png path]; DSL: whole timeline once, main.js: every shot's frames
    const jobs = [];
    if (DSL) for (let f = 0; f < res.nframes; f++) jobs.push([String(f).padStart(4, '0'), null, f, path.join(OUT, 'frames', `${String(f).padStart(4, '0')}.png`)]);
    else for (const s of trace.shots) for (let f = s.frames[0]; f <= s.frames[1]; f++) {
      jobs.push([String(jobs.length).padStart(5, '0'), s.camera, f, path.join(OUT, 'shots', s.name, `${String(f).padStart(4, '0')}.png`)]);
    }
    if (ONLY) jobs.splice(0, jobs.length, ...jobs.filter((j) => ONLY.has(j[2])));
    const wantShaded = CHANNELS.includes('shaded') || !WANT_LABELS;
    const n = Math.max(1, Math.min(WORKERS, Math.ceil(jobs.length / 24)));
    const size = Math.ceil(jobs.length / n);
    const chunks = Array.from({ length: n }, (_, i) => jobs.slice(i * size, (i + 1) * size)).filter((c) => c.length);
    const pages = [page];
    for (let i = 1; i < chunks.length; i++) {
      const p = await openPage(browser);
      const r = await p.evaluate((o) => window.pvgBuild(o), { ...buildOpts, dry: false });
      if (!r.ok) throw new Error(`render worker ${i} failed to build: ${r.error}`);
      pages.push(p);
    }
    status.render_workers = chunks.length;
    if (WANT_LABELS || WANT_ORIENT) {
      fs.mkdirSync(path.join(OUT, 'labels'), { recursive: true });
      fs.writeFileSync(path.join(OUT, 'labels', 'index.json'), JSON.stringify({
        frames: jobs.map(([key, cam, f, png]) => [key, cam, f, path.relative(OUT, png)]), resolution: trace.meta.resolution,
        instances: res.label_instances || null,
      }));
    }
    const [wWant, hWant] = res.frame_size || trace.meta.resolution;
    const t1 = Date.now();
    await Promise.all(chunks.map(async (chunk, ci) => {
      const p = pages[ci];
      for (let k = 0; k < chunk.length; k += 12) {
        const part = chunk.slice(k, k + 12);
        const items = await p.evaluate(([j, o]) => window.pvgRender(j, o), [part.map(([, cam, f]) => [cam, f]),
          { shaded: wantShaded, labels: WANT_LABELS, orient: WANT_ORIENT }]);
        part.forEach(([key, , , png], i) => {
          if (items[i].png) {
            const buf = Buffer.from(items[i].png.split(',')[1], 'base64');
            fs.mkdirSync(path.dirname(png), { recursive: true });
            fs.writeFileSync(png, buf);
            // The page asks for wWant x hWant (renderer.setSize), but under VRAM pressure Chromium backs the
            // canvas at half of it while the GL viewport still uses the full size — the frame then comes back
            // as a 2x crop of one quarter of the image (and, with several --workers pages, only for SOME pages,
            // so the run looks fine until someone looks at the frames). Check every frame, here, before the
            // host rescales them to the label resolution in proxy_post (which would hide it).
            const got = pngWH(buf);
            if (wantShaded && got && (got[0] !== wWant || got[1] !== hWant)) {
              badFrames.push({ frame: key, page: ci, path: path.relative(OUT, png),
                want: [wWant, hWant], got: [...got] });
            }
          }
          if (items[i].lab) fs.writeFileSync(path.join(OUT, 'labels', `${key}.lbl`), Buffer.from(items[i].lab, 'base64'));
          if (items[i].ori) fs.writeFileSync(path.join(OUT, 'labels', `${key}.ori`), Buffer.from(items[i].ori, 'base64'));
        });
      }
    }));
    status.timing.render_frames_s = (Date.now() - t1) / 1000;
    status.frames_rendered = jobs.length;
    log(`[pvg] rendered ${jobs.length} frames (${CHANNELS.join('+')}) with ${chunks.length} page(s)`);
    if (badFrames.length) {
      const b = badFrames[0];
      status.stage = 'render';
      status.error = `${badFrames.length}/${jobs.length} frame(s) came out at the wrong size: the page's canvas was `
        + `backed smaller than the requested ${wWant}x${hWant}, so those frames are a crop of the real image, not `
        + `the whole shot (first: frame ${b.frame} on page ${b.page} came back ${b.got[0]}x${b.got[1]}). `
        + `Cause: GPU memory pressure — retry with PVG_THREEJS_WORKERS=1 (more pages = more renderers, no speed-up).`;
      status.traceback = badFrames.slice(0, 20).map((x) => `frame ${x.frame} page ${x.page} ${x.path}: `
        + `want ${x.want[0]}x${x.want[1]} got ${x.got[0]}x${x.got[1]}`).join('\n')
        + (badFrames.length > 20 ? `\n… ${badFrames.length - 20} more` : '');
      log(`[pvg] ERROR ${status.error}\n${status.traceback}`);
    }
  }
  if (!status.error) {
    stage('done');
    status.ok = true;
  }
} catch (e) {
  if (!e.reported) { status.error = `${e.name}: ${e.message}`; status.traceback = String(e.stack || e); }
  log(`[pvg] ERROR ${status.error}\n${status.traceback}`);
} finally {
  if (browser) await browser.close().catch(() => {});
  finish(status.ok ? 0 : 1);
}
