/**
 * obsidian_studio.js — Lone-Wolf Obsidian + Deep Violet + Blood Crimson Interactive Studio UI
 * covering ALL 27 ComfyUI-ObsidianImage nodes.
 *
 * Includes:
 *  - Live Interactive HTML5 Canvases:
 *      * ObsidianRelightBridge  (draggable 360° Key-Light Azimuth Dome + shadow-lock HUD)
 *      * ObsidianDetailDaemon   (live Sigma Bell-Curve schedule plot + sampler selector)
 *      * ObsidianH3ImageStudio  (live framing canvas + I2I/T2I + 6/8/2-step schedule + lock mode)
 *  - Bespoke Tactile Studio Decks for ALL 24 remaining ObsidianImage nodes:
 *      * Model Studios: Qwen21, FluxKlein, Fibo2, Anima, Universal, LoRAStudio, PromptDirector
 *      * VFX Harmonize & Fusion: 3StageHarmonizePrep, SeamlessPaletteBlend, SeamlessTexturePrep,
 *        LookDevFinish, FrequencySeparation, ForbiddenFaceDetailer, DifferentialInpaint
 *      * Guidance & Sampling: FlowGuidancePro, LanPaintSampler, EditLock, FlowEdit,
 *        AttentionCouple, NAG, NegPiP, TiledDiffusionPro, VAEDecodePro, VAEEncodePro
 *
 * License: GPL-3.0-only
 */
import { app } from "../../scripts/app.js";

const OBSIDIAN_PREFIX = "Obsidian";
const STYLE_ID = "c2c-obsidian-studio-v2";

const PALETTE = {
    studio: { color: "#1d1033", bgcolor: "#0b0912" },
    fusion: { color: "#2b0d24", bgcolor: "#0d0810" },
    inpaint: { color: "#1f1238", bgcolor: "#0c0a14" },
    guidance: { color: "#18102b", bgcolor: "#09080f" },
};

function _pickTheme(nodeClass) {
    if (nodeClass.includes("Studio")) return PALETTE.studio;
    if (nodeClass.includes("Seamless") || nodeClass.includes("Harmonize") || nodeClass.includes("Relight") || nodeClass.includes("LookDev")) return PALETTE.fusion;
    if (nodeClass.includes("LanPaint") || nodeClass.includes("Inpaint") || nodeClass.includes("Forbidden")) return PALETTE.inpaint;
    return PALETTE.guidance;
}

function ensureObsidianStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.obs-dk{box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:5px;padding:6px;
  border-radius:7px;background:#07050d;border:1px solid #2b1d47;color:#ece7f8;
  font:11px/1.3 system-ui,-apple-system,Segoe UI,sans-serif;overflow:hidden;user-select:none}
.obs-dk *{box-sizing:border-box}
.obs-dk__cap{font:700 9px/1 system-ui,sans-serif;letter-spacing:.11em;text-transform:uppercase;color:#8974b8}
.obs-dk__seg{display:flex;gap:2px;padding:2px;border-radius:5px;background:#0e0a1a;border:1px solid #2b1d47}
.obs-dk__seg button{flex:1 1 0;min-width:0;height:21px;padding:0 5px;border:none;border-radius:4px;
  background:transparent;color:#9d90c4;font:600 10px/1 system-ui,sans-serif;cursor:pointer;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:background .12s,color .12s}
.obs-dk__seg button:hover{color:#fff;background:rgba(168,85,247,.18)}
.obs-dk__seg button.is-on{background:#9b5cff;color:#080510;font-weight:700}
.obs-dk__chips{display:flex;flex-wrap:wrap;gap:4px}
.obs-dk__chip{height:20px;padding:0 7px;border-radius:5px;border:1px solid #2d1f4c;
  background:#110c1f;color:#b8aad6;font:600 9.5px/1 ui-monospace,SFMono-Regular,Menlo,monospace;
  cursor:pointer;display:inline-flex;align-items:center;gap:3px;transition:all .12s;white-space:nowrap}
.obs-dk__chip:hover{border-color:#a855f7;color:#fff;background:#1f153b}
.obs-dk__chip.is-on{border-color:#a855f7;background:rgba(155,92,255,.30);color:#f5ecff;
  box-shadow:0 0 8px rgba(155,92,255,.28)}
.obs-dk__chip--crimson{border-color:rgba(255,42,85,.5);background:rgba(255,42,85,.12);color:#ff7e99}
.obs-dk__chip--crimson:hover{border-color:#ff2a55;background:rgba(255,42,85,.28);color:#fff}
.obs-dk__canvas{width:100%;height:112px;display:block;border-radius:6px;border:1px solid #2e1f4f;
  background:#040308;touch-action:none}
.obs-dk__hud{display:flex;flex-wrap:wrap;gap:4px;font:600 9.5px/1.2 ui-monospace,monospace;color:#bfb2de}
.obs-dk__badge{padding:1px 5px;border-radius:4px;background:#140e24;border:1px solid #2e214d;color:#dad0f5}
.obs-dk__badge--v{border-color:rgba(168,85,247,.55);background:rgba(168,85,247,.2);color:#ebd8ff}
`;
    document.head.appendChild(s);
}

const getW = (node, name) => node?.widgets?.find((w) => w?.name === name) ?? null;

function setW(node, name, val) {
    const w = getW(node, name);
    if (!w || w.value === val) return false;
    w.value = val;
    try { w.callback?.(val, app.canvas, node); } catch (_e) { /* ignore */ }
    node.setDirtyCanvas?.(true, true);
    return true;
}

function numW(node, name, fallback = 0) {
    const v = Number(getW(node, name)?.value);
    return Number.isFinite(v) ? v : fallback;
}

function watchW(node, name, fn) {
    const w = getW(node, name);
    if (!w) return;
    w.__obsWatchers ??= [];
    w.__obsWatchers.push(fn);
    if (w.__obsWrapped) return;
    w.__obsWrapped = true;
    const orig = w.callback;
    w.callback = function (...args) {
        const r = orig?.apply(this, args);
        for (const cb of w.__obsWatchers) { try { cb(this.value); } catch (_e) { /* */ } }
        return r;
    };
}

function mkEl(tag, cls = "", text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}

function mountObs(node, id, root, minW, height) {
    root.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,input,select,canvas")) e.stopPropagation();
    });
    const w = node.addDOMWidget(id, id, root, { serialize: false, hideOnZoom: false });
    w.serialize = false;
    w.computeSize = (width) => [Math.max(minW, width || minW), height];
    return w;
}

function mkSeg(node, widgetName, items, onAfter) {
    const seg = mkEl("div", "obs-dk__seg");
    const btns = new Map();
    for (const [val, lbl] of items) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.title = String(val);
        b.onclick = () => { setW(node, widgetName, val); sync(); onAfter?.(val); };
        seg.appendChild(b);
        btns.set(val, b);
    }
    const sync = () => {
        const cur = getW(node, widgetName)?.value;
        for (const [val, b] of btns) b.classList.toggle("is-on", cur === val || String(cur) === String(val));
    };
    watchW(node, widgetName, () => { sync(); onAfter?.(); });
    sync();
    return { el: seg, sync };
}

function mkToggles(node, defs, onAfter) {
    const wrap = mkEl("div", "obs-dk__chips");
    const btns = [];
    for (const [k, lbl] of defs) {
        const b = mkEl("button", "obs-dk__chip", lbl);
        b.type = "button";
        b.onclick = () => { setW(node, k, !Boolean(getW(node, k)?.value)); sync(); onAfter?.(); };
        wrap.appendChild(b);
        btns.push([k, b]);
        watchW(node, k, () => { sync(); onAfter?.(); });
    }
    const sync = () => { for (const [k, b] of btns) b.classList.toggle("is-on", Boolean(getW(node, k)?.value)); };
    sync();
    return { el: wrap, sync };
}

function mkPresets(node, presets, onAfter) {
    const wrap = mkEl("div", "obs-dk__chips");
    for (const [lbl, map, crimson] of presets) {
        const b = mkEl("button", crimson ? "obs-dk__chip obs-dk__chip--crimson" : "obs-dk__chip", lbl);
        b.type = "button";
        b.onclick = () => {
            for (const [k, v] of Object.entries(map)) setW(node, k, v);
            onAfter?.();
        };
        wrap.appendChild(b);
    }
    return wrap;
}

// ── 1. ObsidianRelightBridge — Draggable 360° Key-Light Azimuth Dome Canvas ──────────────────

function attachRelightDome(node) {
    if (node.__obsStudio) return;
    node.__obsStudio = true;
    ensureObsidianStyles();

    const root = mkEl("div", "obs-dk");
    const canvas = mkEl("canvas", "obs-dk__canvas");
    canvas.style.height = "116px";
    canvas.style.cursor = "crosshair";
    canvas.title = "Drag around the dome to steer Key-Light Azimuth";
    const hud = mkEl("div", "obs-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 270));
        const H = Math.max(90, Math.round(r.height || 116));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#040308";
        ctx.fillRect(0, 0, W, H);

        const az = numW(node, "key_light_azimuth_deg", -35);
        const boost = numW(node, "key_light_boost", 0);
        const xfer = numW(node, "plate_lighting_transfer", 0.55);
        const shad = numW(node, "shadow_color_lock", 0.65);

        const cx = W * 0.5, cy = H * 0.52;
        const R = Math.min(W, H) * 0.37;
        const rad = ((az - 90) * Math.PI) / 180;
        const lx = cx + Math.cos(rad) * R;
        const ly = cy + Math.sin(rad) * R;

        // Outer compass rings
        ctx.strokeStyle = "rgba(155,92,255,0.22)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(cx, cy, R * 0.55, 0, Math.PI * 2); ctx.stroke();

        // Lit subject sphere
        const sR = R * 0.42;
        const sx = cx + Math.cos(rad) * sR * 0.55;
        const sy = cy + Math.sin(rad) * sR * 0.55;
        const sg = ctx.createRadialGradient(sx, sy, 2, cx, cy, sR * 1.15);
        sg.addColorStop(0, boost >= 0 ? "#f3e8ff" : "#a78bfa");
        sg.addColorStop(0.55, "#6b21a8");
        sg.addColorStop(1, "#0b0716");
        ctx.fillStyle = sg;
        ctx.beginPath(); ctx.arc(cx, cy, sR, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "rgba(216,180,254,0.45)";
        ctx.stroke();

        // Beam line + draggable light handle
        ctx.strokeStyle = "rgba(192,132,252,0.55)";
        ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(lx, ly); ctx.stroke();
        ctx.fillStyle = "#f5d0fe";
        ctx.beginPath(); ctx.arc(lx, ly, 5.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#9b5cff";
        ctx.lineWidth = 2;
        ctx.stroke();

        hud.textContent = "";
        hud.append(
            mkEl("span", "obs-dk__badge obs-dk__badge--v", `Key ${az.toFixed(0)}°`),
            mkEl("span", "obs-dk__badge", `Xfer ${(xfer * 100).toFixed(0)}%`),
            mkEl("span", "obs-dk__badge", `Shadow ${(shad * 100).toFixed(0)}%`),
            mkEl("span", "obs-dk__badge", `Boost ${boost >= 0 ? "+" : ""}${boost.toFixed(2)}`),
        );
    };

    let drag = false;
    const updateFromEv = (ev) => {
        const r = canvas.getBoundingClientRect();
        const dx = (ev.clientX - r.left) - r.width * 0.5;
        const dy = (ev.clientY - r.top) - r.height * 0.52;
        let deg = (Math.atan2(dy, dx) * 180) / Math.PI + 90;
        if (deg > 180) deg -= 360;
        if (deg < -180) deg += 360;
        setW(node, "key_light_azimuth_deg", Math.round(deg));
        draw();
    };
    canvas.addEventListener("pointerdown", (e) => { e.stopPropagation(); drag = true; canvas.setPointerCapture(e.pointerId); updateFromEv(e); });
    canvas.addEventListener("pointermove", (e) => { if (drag) { e.stopPropagation(); updateFromEv(e); } });
    const end = (e) => { if (drag) { drag = false; try { canvas.releasePointerCapture(e.pointerId); } catch (_e) { /* */ } } };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);

    const presets = mkPresets(node, [
        ["Left 45°", { key_light_azimuth_deg: -45, key_light_boost: 0.15 }],
        ["Right 45°", { key_light_azimuth_deg: 45, key_light_boost: 0.15 }],
        ["Rim Back", { key_light_azimuth_deg: 155, key_light_boost: 0.25 }],
        ["Match Plate", { plate_lighting_transfer: 0.72, shadow_color_lock: 0.80, key_light_boost: 0.0 }],
        ["↺ Reset", { key_light_azimuth_deg: -35, key_light_boost: 0.0, plate_lighting_transfer: 0.55, shadow_color_lock: 0.65 }, true],
    ], draw);

    root.append(mkEl("div", "obs-dk__cap", "360° Key-Light Relight Dome"), canvas, presets, hud);
    mountObs(node, "obs_relight_dome", root, 290, 198);
    for (const k of ["key_light_azimuth_deg", "key_light_boost", "plate_lighting_transfer", "shadow_color_lock"]) watchW(node, k, draw);
    const ro = new ResizeObserver(draw); ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 2. ObsidianDetailDaemon — Live Sigma Detail Bell-Curve Canvas ────────────────────────────

function attachDetailDaemonCanvas(node) {
    if (node.__obsStudio) return;
    node.__obsStudio = true;
    ensureObsidianStyles();

    const root = mkEl("div", "obs-dk");
    const canvas = mkEl("canvas", "obs-dk__canvas");
    canvas.style.height = "92px";
    const hud = mkEl("div", "obs-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 270));
        const H = Math.max(76, Math.round(r.height || 92));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#040308";
        ctx.fillRect(0, 0, W, H);

        const amt = numW(node, "detail_amount", 0.14);
        const st = Math.max(0, Math.min(0.95, numW(node, "start", 0.2)));
        const en = Math.max(st + 0.05, Math.min(1, numW(node, "end", 0.85)));
        const bias = Math.max(0.05, Math.min(0.95, numW(node, "bias", 0.5)));
        const exp = Math.max(0.2, numW(node, "exponent", 1.0));

        const px0 = 12, px1 = W - 12, py0 = 12, py1 = H - 16;
        const gw = px1 - px0, gh = py1 - py0;
        const midY = py0 + gh * 0.5;

        // Zero baseline
        ctx.strokeStyle = "rgba(155,92,255,0.22)";
        ctx.beginPath(); ctx.moveTo(px0, midY); ctx.lineTo(px1, midY); ctx.stroke();

        // Active window
        ctx.fillStyle = "rgba(155,92,255,0.12)";
        ctx.fillRect(px0 + st * gw, py0, (en - st) * gw, gh);

        // Detail boost curve
        ctx.strokeStyle = amt >= 0 ? "#c084fc" : "#ff4d73";
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i <= 60; i++) {
            const t = i / 60;
            let w = 0;
            if (t >= st && t <= en) {
                const u = (t - st) / (en - st);
                w = u <= bias ? Math.pow(u / bias, exp) : Math.pow((1 - u) / (1 - bias), exp);
            }
            const y = midY - Math.max(-1, Math.min(1, amt * 2.0 * w)) * (gh * 0.45);
            const x = px0 + t * gw;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();

        hud.textContent = "";
        hud.append(
            mkEl("span", "obs-dk__badge obs-dk__badge--v", `Detail ${amt >= 0 ? "+" : ""}${amt.toFixed(2)}`),
            mkEl("span", "obs-dk__badge", `${(st * 100).toFixed(0)}%–${(en * 100).toFixed(0)}%`),
        );
    };

    const sampSeg = mkSeg(node, "base_sampler", [
        ["euler", "Euler"], ["dpmpp_2m", "DPM2M"], ["er_sde", "ER-SDE"], ["deis", "DEIS"], ["res_multistep", "RES"],
    ], draw);
    const presets = mkPresets(node, [
        ["Micro Pores", { detail_amount: 0.18, start: 0.25, end: 0.85, bias: 0.55 }],
        ["Hero Crisp", { detail_amount: 0.28, start: 0.20, end: 0.90, bias: 0.50 }],
        ["Soft Clean", { detail_amount: -0.10, start: 0.15, end: 0.75 }],
    ], draw);
    const togs = mkToggles(node, [["smooth", "Smooth"]], draw);

    root.append(canvas, sampSeg.el, presets, togs.el, hud);
    mountObs(node, "obs_detail_daemon", root, 290, 200);
    for (const k of ["detail_amount", "start", "end", "bias", "exponent", "smooth"]) watchW(node, k, draw);
    const ro = new ResizeObserver(draw); ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 3. ObsidianH3ImageStudio — Live Framing + Schedule + Latent Lock Deck ────────────────────

const H3_ASPECTS = [
    ["Auto (Match Source / 1:1)", "Auto", 1.0],
    ["1:1 Square", "1:1", 1.0],
    ["16:9 Cinema", "16:9", 16 / 9],
    ["2.39:1 Anamorphic", "2.39", 2.39],
    ["3:2 Photo", "3:2", 1.5],
    ["4:5 Portrait", "4:5", 0.8],
    ["9:16 Vertical", "9:16", 9 / 16],
];

function attachH3ImageStudio(node) {
    if (node.__obsStudio) return;
    node.__obsStudio = true;
    ensureObsidianStyles();

    const root = mkEl("div", "obs-dk");
    const canvas = mkEl("canvas", "obs-dk__canvas");
    canvas.style.height = "82px";
    const hud = mkEl("div", "obs-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 290));
        const H = Math.max(70, Math.round(r.height || 82));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#040308";
        ctx.fillRect(0, 0, W, H);

        const arStr = String(getW(node, "aspect_ratio")?.value || "Auto (Match Source / 1:1)");
        const found = H3_ASPECTS.find((a) => a[0] === arStr) || H3_ASPECTS[0];
        const ratio = found[2];
        const mp = Math.max(0.5, numW(node, "target_megapixels", 2.0));
        const lock = String(getW(node, "latent_lock_mode")?.value || "mask_differential_lock");
        const estW = Math.round((Math.sqrt(mp * 1e6 * ratio)) / 32) * 32;
        const estH = Math.round((Math.sqrt((mp * 1e6) / ratio)) / 32) * 32;

        const pad = 10, maxH = H - pad * 2, maxW = W - pad * 2;
        let fw = maxH * ratio, fh = maxH;
        if (fw > maxW) { fw = maxW; fh = maxW / ratio; }
        const fx = (W - fw) * 0.5, fy = (H - fh) * 0.5;
        ctx.fillStyle = "#120c24";
        ctx.fillRect(fx, fy, fw, fh);
        ctx.strokeStyle = "#a855f7";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(fx + 0.5, fy + 0.5, fw - 1, fh - 1);

        ctx.fillStyle = "#e9d5ff";
        ctx.font = "700 10px ui-monospace,monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`${estW} × ${estH}`, W * 0.5, H * 0.5);
        ctx.textAlign = "left";

        hud.textContent = "";
        hud.append(
            mkEl("span", "obs-dk__badge obs-dk__badge--v", `${mp.toFixed(1)} MP`),
            mkEl("span", "obs-dk__badge", found[1]),
            mkEl("span", "obs-dk__badge", lock.replace(/_/g, " ")),
        );
    };

    const modeSeg = mkSeg(node, "mode", [
        ["I2I / Masked Edit (<Picture 1>)", "I2I Edit"],
        ["T2I Hero Cinema (Virtual Grounding)", "T2I Cinema"],
    ], draw);
    const schedSeg = mkSeg(node, "schedule_preset", [
        ["official_6step", "6-Step"], ["quality_8step", "8-Step Hero"], ["fast_2step_pdmd", "2-Step pDMD"],
    ], draw);
    const arSeg = mkSeg(node, "aspect_ratio", H3_ASPECTS.map(([v, l]) => [v, l]), draw);
    const lockSeg = mkSeg(node, "latent_lock_mode", [
        ["mask_differential_lock", "Diff Lock"], ["auto_edit_lock", "Auto Lock"], ["off", "Off"],
    ], draw);
    const mpChips = mkPresets(node, [
        ["1.0 MP", { target_megapixels: 1.0 }], ["1.5 MP", { target_megapixels: 1.5 }],
        ["2.0 MP", { target_megapixels: 2.0 }], ["3.0 MP", { target_megapixels: 3.0 }],
    ], draw);

    root.append(canvas, modeSeg.el, schedSeg.el, arSeg.el, lockSeg.el, mpChips, hud);
    mountObs(node, "obs_h3_studio", root, 320, 268);
    for (const k of ["aspect_ratio", "target_megapixels", "latent_lock_mode", "mode", "schedule_preset"]) watchW(node, k, draw);
    const ro = new ResizeObserver(draw); ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 4. Declarative Studio Decks for ALL 24 Remaining ObsidianImage Nodes ─────────────────────

const OBS_DECKS = {
    ObsidianQwen21Studio: {
        id: "qwen21", title: "Qwen 2.1 Variant & Resolution", minW: 310, height: 102,
        segs: [
            { widget: "model_variant", items: [["Qwen Image 2.1 Distilled (CFG 1.0)", "2.1 Distilled"], ["Qwen Image Edit 2509 Base (CFG 3.5 + Zero* + APG)", "2509 Base"]] },
        ],
        presets: [
            ["1024", { resolution: 1024 }], ["1280", { resolution: 1280 }], ["1536", { resolution: 1536 }],
            ["Keep Plate", { camera_view: "none (keep plate / prompt)" }],
            ["50mm Close", { camera_view: "eye-level medium close-up, 50mm prime lens" }],
            ["85mm 3/4", { camera_view: "three-quarter portrait angle, 85mm shallow depth of field" }],
        ],
    },
    ObsidianFluxKleinStudio: {
        id: "flux_klein", title: "Flux 3 Klein Variant & Canvas", minW: 310, height: 92,
        segs: [
            { widget: "variant", items: [["Flux 3 Klein Distilled (16 steps, CFG 1.0)", "16-Step Distill"], ["Flux 3 Klein Base (40 steps, CFG 3.5 + Zero* + APG)", "40-Step Base"]] },
        ],
        presets: [
            ["1:1 1280", { width: 1280, height: 1280 }], ["16:9 1536", { width: 1536, height: 864 }],
            ["4:5 1088", { width: 1088, height: 1344 }], ["9:16 864", { width: 864, height: 1536 }],
        ],
    },
    ObsidianFibo2Studio: {
        id: "fibo2", title: "Fibo 2.0 Mode", minW: 290, height: 64,
        segs: [
            { widget: "variant", items: [["Fibo 2.0 Dev (30 steps, CFG 4.0 + Zero* + APG)", "Dev 30-Step"], ["Fibo 2.0 Edit Turbo (4 steps, CFG 1.0 + FreSca)", "Turbo 4-Step"]] },
        ],
    },
    ObsidianAnimaStudio: {
        id: "anima", title: "Anima Aspect & NAG", minW: 310, height: 102,
        segs: [{ widget: "aspect_ratio", items: H3_ASPECTS.map(([v, l]) => [v, l]) }],
        presets: [["1.0 MP", { target_megapixels: 1.0 }], ["1.5 MP", { target_megapixels: 1.5 }], ["2.0 MP", { target_megapixels: 2.0 }]],
        toggles: [["enable_nag", "NAG Active"]],
    },
    ObsidianUniversalImageStudio: {
        id: "univ_img", title: "Model Family & Aspect", minW: 310, height: 96,
        segs: [{ widget: "model_family", items: [["Ideogram 4.6", "Ideo 4.6"], ["Kromoss / MOSS-Image", "MOSS"], ["Flux.1 Dev / Fill", "Flux.1"], ["SD3.5 Large", "SD3.5"], ["SDXL Photoreal", "SDXL"]] }],
        presets: [["1024²", { width: 1024, height: 1024 }], ["1280²", { width: 1280, height: 1280 }], ["16:9", { width: 1536, height: 864 }], ["4:5", { width: 1024, height: 1280 }]],
    },
    ObsidianLoRAStudio: {
        id: "lora_studio", title: "Curated Hero LoRA Stacks", minW: 315, height: 90,
        presets: [
            ["H3 Fidelity", { curated_preset: "MiniMax H3 Image · Hero Photoreal Fidelity (H3_Image_Fidelity_E10 @ 0.65)" }],
            ["H3 2-Step", { curated_preset: "MiniMax H3 Image · Fast 2-Step pDMD + Fidelity Stack" }],
            ["Qwen Hero", { curated_preset: "Qwen Image 2.1 · Hero Edit Stack (Consistency 0.50 + Elusarcas Detailer 0.55)" }],
            ["Qwen Restore", { curated_preset: "Qwen Image 2.1 · Anti-Grit Clean Restore (AusBoss Restore + Consistency)" }],
            ["MOSS Photo", { curated_preset: "MOSS / General Photoreal · Smartphone Snapshot Photo Reality v1.5" }],
            ["Manual", { curated_preset: "None (Use Manual Slots Below)" }, true],
        ],
    },
    ObsidianPromptDirector: {
        id: "prompt_dir", title: "Model Grammar & Plate Locks", minW: 320, height: 102,
        segs: [{ widget: "model_grammar", items: [
            ["MiniMax H3 Image (<Picture 1> / <Picture 2>)", "H3 <Pic>"],
            ["Qwen Image 2.1 (<image1> / <image2>)", "Qwen 2.1"],
            ["Flux 3 Klein / Natural Cinema Prose", "Flux Prose"],
            ["Fibo 2.0 Structured JSON Field-Lock", "Fibo JSON"],
        ] }],
        toggles: [
            ["lock_lighting_and_color", "Lock Light"],
            ["lock_pose_and_camera", "Lock Pose"],
            ["lock_identity_outside_mask", "Lock ID"],
            ["vfx_lookdev_detail", "VFX LookDev"],
        ],
    },
    Obsidian3StageHarmonizePrep: {
        id: "harm_prep", title: "3-Stage Harmonize Prep", minW: 300, height: 88,
        segs: [{ widget: "bash_comp_mode", items: [["off (pose-safe clean plate)", "Pose-Safe Clean"], ["bbox_bash_comp (3D/prop/same-angle paste)", "BBox Bash-Comp"]] }],
        presets: [["1024", { target_size: 1024, context_scale: 2.4 }], ["1280 Hero", { target_size: 1280, context_scale: 2.6 }], ["1536 Wide", { target_size: 1536, context_scale: 3.0 }]],
    },
    ObsidianSeamlessPaletteBlend: {
        id: "seamless_blend", title: "Rust 32f Seamless Blend Engine", minW: 320, height: 104,
        segs: [{ widget: "blend_engine", items: [
            ["rust_laplacian_fusion (32-bit zero-bleed)", "Rust Lapl"],
            ["hybrid_poisson_plus_laplacian (relight + pores)", "Hybrid P+L"],
            ["poisson_normal_clone (gradient domain)", "Poisson"],
            ["poisson_mixed_clone (preserve plate texture)", "Mixed"],
        ] }],
        presets: [
            ["Zero-Bleed Hero", { blend_engine: "rust_laplacian_fusion (32-bit zero-bleed)", color_match_strength: 0.85, grain_match_strength: 0.85 }],
            ["Relight Seamless", { blend_engine: "hybrid_poisson_plus_laplacian (relight + pores)", poisson_mix: 0.45 }],
        ],
        toggles: [["ecc_register", "ECC Zero-Offset"]],
    },
    ObsidianSeamlessTexturePrep: {
        id: "tex_prep", title: "PBR Texture Prep", minW: 280, height: 62,
        presets: [
            ["Soft Skin", { delight_strength: 0.55, normal_strength: 1.6, roughness_base: 0.50 }],
            ["Weathered Hide", { delight_strength: 0.70, normal_strength: 3.2, roughness_base: 0.68 }],
            ["Wet/Gloss", { delight_strength: 0.60, normal_strength: 2.2, roughness_base: 0.25 }],
        ],
    },
    ObsidianLookDevFinish: {
        id: "obs_lookdev", title: "Cinema Look-Dev Finish", minW: 290, height: 62,
        presets: [
            ["Creature SSS", { mtf_lens_match: 0.6, cavity_ao: 0.28, specular_breakup: 0.18, sss_strength: 0.22 }],
            ["Natural Plate", { mtf_lens_match: 0.55, cavity_ao: 0.16, specular_breakup: 0.12, sss_strength: 0.12 }],
            ["Dry Crisp", { mtf_lens_match: 0.72, cavity_ao: 0.22, specular_breakup: 0.06, sss_strength: 0.0 }],
        ],
    },
    ObsidianFlowGuidancePro: {
        id: "obs_guidance", title: "Flow Guidance Stack", minW: 315, height: 102,
        presets: [
            ["Distilled CFG 1", {
                preset: "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)",
                cfg_zero_star: false, zero_init_steps: 0, apg_enabled: false, skimmed_cfg_strength: 0.0,
                fresca_scale_low: 1.0, fresca_scale_high: 1.15, fresca_cutoff: 18,
            }],
            ["Photoreal Base", {
                preset: "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)",
                cfg_zero_star: true, zero_init_steps: 1, apg_enabled: true, apg_eta: 0.25, apg_norm_threshold: 5.5,
                skimmed_cfg_strength: 0.0, fresca_scale_low: 1.0, fresca_scale_high: 1.24, fresca_cutoff: 16,
            }],
            ["Anti-Burn SDXL", {
                preset: "High-CFG Anti-Burn (Skimmed CFG + APG + FreSca — SDXL / SD3.5)",
                cfg_zero_star: false, zero_init_steps: 0, apg_enabled: true, apg_eta: 0.30, apg_norm_threshold: 6.0,
                skimmed_cfg_strength: 0.55, fresca_scale_low: 1.0, fresca_scale_high: 1.18, fresca_cutoff: 18,
            }],
            ["Custom", { preset: "Custom" }],
        ],
        toggles: [["cfg_zero_star", "CFG-Zero*"], ["apg_enabled", "APG"]],
    },
    ObsidianLanPaintSampler: {
        id: "lanpaint", title: "LanPaint Thinking & Sampler", minW: 300, height: 88,
        segs: [{ widget: "fallback_sampler", items: [["euler", "Euler"], ["dpmpp_2m", "DPM2M"], ["er_sde", "ER-SDE"]] }],
        presets: [
            ["Fast 2-Think", { thinking_steps: 2, step_size: 0.25 }],
            ["Hero 4-Think", { thinking_steps: 4, step_size: 0.22, friction: 0.7 }],
            ["Deep 6-Think", { thinking_steps: 6, step_size: 0.20, friction: 0.75 }],
        ],
    },
    ObsidianEditLock: {
        id: "edit_lock", title: "Latent Edit Lock Mode", minW: 290, height: 60,
        segs: [{ widget: "mode", items: [["mask_differential_lock", "Diff Lock"], ["auto_edit_lock (maskless)", "Maskless"], ["off", "Off"]] }],
    },
    ObsidianFlowEdit: {
        id: "flow_edit", title: "FlowEdit Strength Presets", minW: 280, height: 62,
        presets: [
            ["Subtle", { steps: 24, n_max: 16, src_cfg: 1.5, tgt_cfg: 3.5 }],
            ["Balanced", { steps: 28, n_max: 24, src_cfg: 1.5, tgt_cfg: 4.5 }],
            ["Strong", { steps: 32, n_max: 28, src_cfg: 1.5, tgt_cfg: 5.5 }],
        ],
    },
    ObsidianDifferentialInpaint: {
        id: "diff_inpaint", title: "Differential Inpaint Presets", minW: 280, height: 62,
        presets: [
            ["Tight 12px", { differential_strength: 0.92, inward_feather_px: 12 }],
            ["Hero 24px", { differential_strength: 0.90, inward_feather_px: 24 }],
            ["Soft 40px", { differential_strength: 0.85, inward_feather_px: 40 }],
        ],
    },
    ObsidianFrequencySeparation: {
        id: "freq_sep", title: "Frequency Transfer Mode", minW: 300, height: 62,
        segs: [{ widget: "transfer_mode", items: [
            ["self_enhance (adjust high_freq_gain only)", "Self Enhance"],
            ["take_low_from_secondary (inherit lighting/color from secondary_image)", "Inherit Light"],
            ["take_high_from_secondary (inherit pores/texture from secondary_image)", "Inherit Pores"],
        ] }],
    },
    ObsidianForbiddenFaceDetailer: {
        id: "forb_face", title: "Target Feature & Crop", minW: 310, height: 88,
        segs: [{ widget: "target_feature", items: [
            ["full_face", "Face"], ["lower_face_mouth_muzzle", "Muzzle"], ["eyes_and_brows", "Eyes"], ["nose_and_mouth", "Nose/Mth"], ["custom_mask_region", "Mask"],
        ] }],
        presets: [["768", { crop_size: 768 }], ["1024", { crop_size: 1024 }], ["1280", { crop_size: 1280 }]],
    },
    ObsidianAttentionCouple: {
        id: "attn_couple", title: "Regional Couple Presets", minW: 280, height: 62,
        presets: [
            ["Equal 1.0", { base_strength: 1.0, region_1_strength: 1.0, region_2_strength: 1.0, region_3_strength: 1.0, region_4_strength: 1.0 }],
            ["Hero R1", { base_strength: 0.8, region_1_strength: 1.25, region_2_strength: 0.9 }],
        ],
    },
    ObsidianNAG: {
        id: "obs_nag", title: "NAG Guidance Presets", minW: 270, height: 62,
        presets: [
            ["Gentle", { nag_scale: 3.0, nag_alpha: 0.25, end_percent: 0.75 }],
            ["Balanced", { nag_scale: 4.5, nag_alpha: 0.35, end_percent: 0.85 }],
            ["Strong", { nag_scale: 6.5, nag_alpha: 0.45, end_percent: 0.90 }],
        ],
    },
    ObsidianNegPiP: {
        id: "obs_negpip", title: "NegPiP Repulsion", minW: 270, height: 74,
        presets: [["0.30", { repulsion_strength: 0.3 }], ["0.45", { repulsion_strength: 0.45 }], ["0.70", { repulsion_strength: 0.7 }]],
        toggles: [["cfg1_positive_fallback", "CFG=1 Fallback"]],
    },
    ObsidianTiledDiffusionPro: {
        id: "obs_tiled", title: "Seamless Tile Axes", minW: 260, height: 58,
        toggles: [["tile_x", "Tile X"], ["tile_y", "Tile Y"], ["apply_to_vae", "Apply VAE"]],
    },
    ObsidianVAEDecodePro: {
        id: "obs_vae_dec", title: "VAE Decode & ColorFix", minW: 300, height: 90,
        segs: [
            { widget: "decode_mode", items: [["auto (tiled above 2K)", "Auto 2K+"], ["tiled", "Tiled"], ["standard", "Standard"]] },
            { widget: "colorfix_mode", items: [["off", "Off"], ["wavelet_lowfreq", "Wavelet"], ["adain_rgb", "AdaIN"], ["lab_mean_std", "Lab"]] },
        ],
    },
    ObsidianVAEEncodePro: {
        id: "obs_vae_enc", title: "VAE Encode Tile", minW: 260, height: 74,
        presets: [["512", { tile_size: 512 }], ["1024", { tile_size: 1024 }], ["1536", { tile_size: 1536 }]],
        toggles: [["tiled", "Tiled Encode"]],
    },
};

function attachObsDeclarative(node, cfg) {
    if (node.__obsStudio) return;
    node.__obsStudio = true;
    ensureObsidianStyles();
    const root = mkEl("div", "obs-dk");
    const syncers = [];
    if (cfg.title) root.appendChild(mkEl("div", "obs-dk__cap", cfg.title));
    for (const seg of (cfg.segs || [])) {
        const s = mkSeg(node, seg.widget, seg.items, () => syncers.forEach((f) => f()));
        root.appendChild(s.el);
        syncers.push(s.sync);
    }
    if (cfg.presets?.length) root.appendChild(mkPresets(node, cfg.presets, () => syncers.forEach((f) => f())));
    if (cfg.toggles?.length) {
        const t = mkToggles(node, cfg.toggles);
        root.appendChild(t.el);
        syncers.push(t.sync);
    }
    mountObs(node, `obs_dk_${cfg.id}`, root, cfg.minW || 280, cfg.height || 84);
}

const OBS_BESPOKE = {
    ObsidianRelightBridge: attachRelightDome,
    ObsidianDetailDaemon: attachDetailDaemonCanvas,
    ObsidianH3ImageStudio: attachH3ImageStudio,
};

function wireFlowGuidancePresetSync(node) {
    const MAP = {
        Distilled: {
            cfg_zero_star: false, zero_init_steps: 0, apg_enabled: false, skimmed_cfg_strength: 0.0,
            fresca_scale_low: 1.0, fresca_scale_high: 1.15, fresca_cutoff: 18,
        },
        "Non-Distilled": {
            cfg_zero_star: true, zero_init_steps: 1, apg_enabled: true, apg_eta: 0.25, apg_norm_threshold: 5.5,
            skimmed_cfg_strength: 0.0, fresca_scale_low: 1.0, fresca_scale_high: 1.24, fresca_cutoff: 16,
        },
        "High-CFG": {
            cfg_zero_star: false, zero_init_steps: 0, apg_enabled: true, apg_eta: 0.30, apg_norm_threshold: 6.0,
            skimmed_cfg_strength: 0.55, fresca_scale_low: 1.0, fresca_scale_high: 1.18, fresca_cutoff: 18,
        },
    };
    let syncing = false;
    watchW(node, "preset", (val) => {
        if (syncing) return;
        const s = String(val || "");
        const key = Object.keys(MAP).find((k) => s.startsWith(k));
        if (!key) return;
        syncing = true;
        try {
            for (const [k, v] of Object.entries(MAP[key])) setW(node, k, v);
        } finally {
            syncing = false;
        }
    });
    for (const field of [
        "cfg_zero_star", "zero_init_steps", "apg_enabled", "apg_eta", "apg_norm_threshold",
        "skimmed_cfg_strength", "fresca_scale_low", "fresca_scale_high", "fresca_cutoff",
    ]) {
        watchW(node, field, () => {
            if (syncing) return;
            if (String(getW(node, "preset")?.value || "") !== "Custom") {
                syncing = true;
                try { setW(node, "preset", "Custom"); } finally { syncing = false; }
            }
        });
    }
}

app.registerExtension({
    name: "C2C.ObsidianImage.Studio",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (!name || !name.startsWith(OBSIDIAN_PREFIX)) return;
        const theme = _pickTheme(name);
        const bespoke = OBS_BESPOKE[name];
        const deck = OBS_DECKS[name];
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            if (!this.color) this.color = theme.color;
            if (!this.bgcolor) this.bgcolor = theme.bgcolor;
            if (bespoke) bespoke(this);
            else if (deck) attachObsDeclarative(this, deck);
            if (name === "ObsidianFlowGuidancePro") wireFlowGuidancePresetSync(this);
            return r;
        };
    },
});
