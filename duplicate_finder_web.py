#!/usr/bin/env python3
"""
Duplicate Finder Web UI
Starten: python3 duplicate_finder_web.py
Browser: http://localhost:7331
"""

import os, sys, json, hashlib, threading, time, urllib.request, urllib.error
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler

# ─── Hashing ──────────────────────────────────────────────────────────────────

def quick_hash(path, sample=8192):
    try:
        size = path.stat().st_size
        h = hashlib.md5(str(size).encode())
        with open(path, "rb") as f:
            h.update(f.read(sample))
            if size > sample * 2:
                f.seek(-sample, 2)
                h.update(f.read(sample))
        return h.hexdigest()
    except Exception:
        return None

def full_hash(path, chunk=65536):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while c := f.read(chunk):
                h.update(c)
        return h.hexdigest()
    except Exception:
        return None

# ─── KI-Integration ───────────────────────────────────────────────────────────

TEXT_EXTS  = {".txt",".md",".csv",".json",".xml",".html",".py",".js",
              ".ts",".java",".cpp",".c",".h",".rs",".go",".rb",".sh"}
IMAGE_EXTS = {".jpg",".jpeg",".png",".gif",".bmp",".webp",".tiff"}

def ollama_post(endpoint, payload, host="http://localhost:11434"):
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(f"{host}{endpoint}", data=data,
           headers={"Content-Type":"application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def ollama_ok():
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False

def get_embedding(text, model):
    r = ollama_post("/api/embeddings", {"model": model, "prompt": text[:4000]})
    return r.get("embedding")

def describe_image(path, model):
    import base64
    with open(path,"rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = ollama_post("/api/generate", {
        "model": model,
        "prompt": "Describe this image briefly in 2-3 sentences. Focus on content, subjects, objects.",
        "images": [b64], "stream": False
    })
    return r.get("response","").strip()

def cosine(a, b):
    dot  = sum(x*y for x,y in zip(a,b))
    ma   = sum(x**2 for x in a)**0.5
    mb   = sum(x**2 for x in b)**0.5
    return dot/(ma*mb) if ma and mb else 0.0

# ─── Scan-Engine ──────────────────────────────────────────────────────────────

scan_state = {
    "running": False, "progress": 0, "total": 0,
    "phase": "", "log": [], "result": None, "error": None
}

def log(msg):
    scan_state["log"].append(msg)

def run_scan(directory, min_size_kb, extensions, use_ai, text_model, vision_model, threshold):
    global scan_state
    scan_state.update(running=True, progress=0, total=0,
                      phase="", log=[], result=None, error=None)
    try:
        root = Path(directory)
        if not root.exists():
            raise ValueError(f"Verzeichnis nicht gefunden: {directory}")

        # Dateien einlesen
        scan_state["phase"] = "scan"
        log(f"Scanne {root} …")
        exts = {e.strip().lower() for e in extensions.split(",")} if extensions.strip() else None
        files = []
        for e in root.rglob("*"):
            if not e.is_file(): continue
            if exts and e.suffix.lower() not in exts: continue
            try:
                if e.stat().st_size < min_size_kb * 1024: continue
            except OSError:
                continue
            files.append(e)
        log(f"{len(files)} Dateien gefunden")

        # Schnell-Hash
        scan_state.update(phase="quickhash", total=len(files), progress=0)
        log("Vorfilterung …")
        quick = defaultdict(list)
        for i, f in enumerate(files):
            scan_state["progress"] = i + 1
            h = quick_hash(f)
            if h: quick[h].append(f)

        # Vollständiger Hash
        candidates = [f for g in quick.values() if len(g) > 1 for f in g]
        scan_state.update(phase="fullhash", total=len(candidates), progress=0)
        log(f"{len(candidates)} Kandidaten für vollständigen Hash …")
        full = defaultdict(list)
        for i, f in enumerate(candidates):
            scan_state["progress"] = i + 1
            h = full_hash(f)
            if h: full[h].append(f)

        exact_groups = {h: ps for h, ps in full.items() if len(ps) > 1}
        total_dups   = sum(len(v)-1 for v in exact_groups.values())
        saved        = sum(ps[0].stat().st_size*(len(ps)-1)
                          for ps in exact_groups.values() if ps[0].exists())
        log(f"{total_dups} exakte Duplikate in {len(exact_groups)} Gruppen")

        # Serialisierbare Gruppen
        def file_info(p):
            try:
                s = p.stat()
                return {"path": str(p), "size": s.st_size,
                        "mtime": s.st_mtime, "name": p.name}
            except OSError:
                return {"path": str(p), "size": 0, "mtime": 0, "name": p.name}

        groups_out = []
        for h, ps in exact_groups.items():
            infos = sorted([file_info(p) for p in ps], key=lambda x: x["mtime"])
            groups_out.append({"hash": h[:12], "files": infos, "type": "exact"})

        # Semantische Analyse
        semantic_out = []
        if use_ai:
            if not ollama_ok():
                log("⚠ Ollama nicht erreichbar – KI-Analyse übersprungen")
            else:
                log("KI-Analyse gestartet …")
                exact_paths = {str(p) for g in exact_groups.values() for p in g}
                ai_files    = [f for f in files if str(f) not in exact_paths]

                text_files  = [f for f in ai_files if f.suffix.lower() in TEXT_EXTS]
                image_files = [f for f in ai_files if f.suffix.lower() in IMAGE_EXTS]

                embeddings = {}
                if text_files:
                    scan_state.update(phase="ai_text", total=len(text_files), progress=0)
                    log(f"Erstelle Embeddings für {len(text_files)} Textdateien …")
                    for i, f in enumerate(text_files):
                        scan_state["progress"] = i + 1
                        try:
                            content = f.read_text(errors="ignore")[:4000]
                            emb = get_embedding(content, text_model)
                            if emb: embeddings[str(f)] = (f, emb)
                        except Exception:
                            pass

                    paths = list(embeddings.values())
                    for i in range(len(paths)):
                        for j in range(i+1, len(paths)):
                            pa, ea = paths[i]
                            pb, eb = paths[j]
                            sim = cosine(ea, eb)
                            if sim >= threshold:
                                semantic_out.append({
                                    "file_a": file_info(pa),
                                    "file_b": file_info(pb),
                                    "similarity": round(sim * 100, 1),
                                    "type": "semantic_text"
                                })

                if image_files:
                    scan_state.update(phase="ai_images", total=len(image_files), progress=0)
                    log(f"Analysiere {len(image_files)} Bilder …")
                    img_embs = {}
                    for i, f in enumerate(image_files):
                        scan_state["progress"] = i + 1
                        try:
                            desc = describe_image(f, vision_model)
                            emb  = get_embedding(desc, text_model)
                            if emb: img_embs[str(f)] = (f, emb)
                        except Exception:
                            pass

                    img_list = list(img_embs.values())
                    for i in range(len(img_list)):
                        for j in range(i+1, len(img_list)):
                            pa, ea = img_list[i]
                            pb, eb = img_list[j]
                            sim = cosine(ea, eb)
                            if sim >= threshold:
                                semantic_out.append({
                                    "file_a": file_info(pa),
                                    "file_b": file_info(pb),
                                    "similarity": round(sim * 100, 1),
                                    "type": "semantic_image"
                                })

                log(f"{len(semantic_out)} semantisch ähnliche Paare")

        scan_state["result"] = {
            "exact": groups_out,
            "semantic": semantic_out,
            "stats": {
                "total_files": len(files),
                "duplicate_files": total_dups,
                "duplicate_groups": len(exact_groups),
                "saved_bytes": int(saved),
                "semantic_pairs": len(semantic_out)
            }
        }
        log("Scan abgeschlossen.")
    except Exception as e:
        scan_state["error"] = str(e)
        log(f"Fehler: {e}")
    finally:
        scan_state["running"] = False
        scan_state["phase"]   = "done"

# ─── HTTP-Server ──────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Duplicate Finder</title>
<style>
  :root{--bg:#fff;--bg2:#f7f7f5;--bg3:#f0efea;--text:#1a1a18;--text2:#6b6b67;--text3:#9d9d98;--border:#e0dfd8;--accent:#534AB7;--accent2:#EEEDFE;--danger:#A32D2D;--danger2:#FCEBEB;--success:#3B6D11;--success2:#EAF3DE;--warn:#854F0B;--warn2:#FAEEDA;--radius:8px;--radius-lg:12px}
  @media(prefers-color-scheme:dark){:root{--bg:#1c1c1a;--bg2:#242422;--bg3:#2c2c2a;--text:#e8e8e2;--text2:#9d9d98;--text3:#6b6b67;--border:#3a3a38;--accent2:#26215C;--danger2:#501313;--success2:#173404;--warn2:#412402}}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:15px;background:var(--bg3);color:var(--text);min-height:100vh}
  a{color:var(--accent)}
  .shell{max-width:900px;margin:0 auto;padding:2rem 1.5rem}
  h1{font-size:22px;font-weight:500;margin-bottom:.25rem}
  .sub{color:var(--text2);font-size:14px;margin-bottom:2rem}
  .card{background:var(--bg);border:0.5px solid var(--border);border-radius:var(--radius-lg);padding:1.25rem 1.5rem;margin-bottom:1.25rem}
  .section-label{font-size:12px;font-weight:500;text-transform:uppercase;letter-spacing:.06em;color:var(--text3);margin-bottom:.75rem}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
  .grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:.75rem}
  @media(max-width:600px){.grid2,.grid3{grid-template-columns:1fr}}
  label{font-size:13px;color:var(--text2);display:block;margin-bottom:.35rem}
  input[type=text],input[type=number],select{width:100%;padding:8px 10px;border:0.5px solid var(--border);border-radius:var(--radius);background:var(--bg);color:var(--text);font-size:14px;outline:none;transition:border-color .15s}
  input:focus,select:focus{border-color:var(--accent)}
  .toggle-row{display:flex;align-items:center;gap:10px;padding:.6rem 0}
  .toggle{position:relative;width:40px;height:22px;flex-shrink:0}
  .toggle input{opacity:0;width:0;height:0}
  .slider{position:absolute;inset:0;background:var(--border);border-radius:11px;transition:.2s;cursor:pointer}
  .slider:before{content:"";position:absolute;width:16px;height:16px;left:3px;top:3px;background:var(--bg);border-radius:50%;transition:.2s}
  input:checked+.slider{background:var(--accent)}
  input:checked+.slider:before{transform:translateX(18px)}
  .toggle-label{font-size:14px}
  .toggle-desc{font-size:12px;color:var(--text3)}
  .btn{display:inline-flex;align-items:center;gap:6px;padding:9px 20px;border:0.5px solid var(--border);border-radius:var(--radius);background:var(--bg);color:var(--text);font-size:14px;cursor:pointer;transition:background .15s,transform .1s}
  .btn:hover{background:var(--bg2)}
  .btn:active{transform:scale(.98)}
  .btn-primary{background:var(--accent);color:#fff;border-color:var(--accent)}
  .btn-primary:hover{opacity:.9}
  .btn-danger{background:var(--danger);color:#fff;border-color:var(--danger)}
  .btn-danger:hover{opacity:.9}
  .btn-sm{padding:5px 12px;font-size:13px}
  .btn-row{display:flex;gap:.75rem;flex-wrap:wrap}
  .progress-wrap{display:none;margin-top:1rem}
  .progress-wrap.show{display:block}
  .progress-bar-bg{height:6px;background:var(--bg3);border-radius:3px;overflow:hidden}
  .progress-bar{height:6px;background:var(--accent);border-radius:3px;width:0%;transition:width .3s}
  .phase-label{font-size:13px;color:var(--text2);margin-bottom:.4rem}
  .log-box{background:var(--bg2);border:0.5px solid var(--border);border-radius:var(--radius);padding:.75rem 1rem;font-size:13px;color:var(--text2);max-height:140px;overflow-y:auto;font-family:monospace;line-height:1.7;margin-top:.75rem}
  .stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:.75rem;margin-bottom:1.25rem}
  .stat{background:var(--bg2);border-radius:var(--radius);padding:.85rem 1rem}
  .stat-n{font-size:24px;font-weight:500;line-height:1}
  .stat-l{font-size:13px;color:var(--text2);margin-top:.3rem}
  .red{color:var(--danger)}
  .green{color:var(--success)}
  .warn{color:var(--warn)}
  .badge{display:inline-block;padding:2px 8px;border-radius:20px;font-size:11px;font-weight:500}
  .badge-exact{background:var(--danger2);color:var(--danger)}
  .badge-sem{background:var(--warn2);color:var(--warn)}
  .group-card{border:0.5px solid var(--border);border-radius:var(--radius-lg);overflow:hidden;margin-bottom:.85rem}
  .group-head{display:flex;align-items:center;gap:10px;padding:.75rem 1rem;background:var(--bg2);border-bottom:0.5px solid var(--border);font-size:13px;color:var(--text2)}
  .group-head .hash{font-family:monospace;font-size:12px}
  .group-head .size{margin-left:auto;font-size:12px}
  .file-row{display:flex;align-items:center;gap:10px;padding:.6rem 1rem;border-bottom:0.5px solid var(--border);font-size:13px}
  .file-row:last-child{border-bottom:none}
  .file-row.keep{background:var(--success2)}
  .file-row.del{background:var(--danger2)}
  .file-path{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:monospace;font-size:12px}
  .file-meta{font-size:11px;color:var(--text3);white-space:nowrap}
  .chk{width:16px;height:16px;cursor:pointer;accent-color:var(--danger);flex-shrink:0}
  .keep-badge{font-size:10px;background:var(--success2);color:var(--success);padding:1px 6px;border-radius:20px;white-space:nowrap}
  .sim-bar-wrap{height:4px;width:80px;background:var(--bg3);border-radius:2px;display:inline-block;vertical-align:middle}
  .sim-bar{height:4px;background:var(--warn);border-radius:2px}
  #results{display:none}
  #empty{display:none;text-align:center;padding:3rem;color:var(--text2)}
  .action-bar{position:sticky;bottom:1rem;display:flex;gap:.75rem;align-items:center;background:var(--bg);border:0.5px solid var(--border);border-radius:var(--radius-lg);padding:.85rem 1.25rem;box-shadow:0 2px 12px rgba(0,0,0,.08)}
  .sel-count{font-size:13px;color:var(--text2);margin-right:auto}
  .error-box{background:var(--danger2);border:0.5px solid var(--danger);border-radius:var(--radius);padding:.75rem 1rem;font-size:13px;color:var(--danger);margin-top:.75rem}
</style>
</head>
<body>
<div class="shell">

  <h1>Duplicate Finder</h1>
  <p class="sub">Findet exakte &amp; semantisch ähnliche Dateien — mit lokaler KI</p>

  <!-- Settings -->
  <div class="card">
    <div class="section-label">Verzeichnis</div>
    <input type="text" id="dir" placeholder="/Users/dein-name/Downloads" style="margin-bottom:1rem">

    <div class="grid3">
      <div>
        <label>Mindestgröße (KB)</label>
        <input type="number" id="minsize" value="1" min="0">
      </div>
      <div>
        <label>Dateiendungen (leer = alle)</label>
        <input type="text" id="ext" placeholder=".jpg,.png,.pdf">
      </div>
      <div>
        <label>KI-Schwelle</label>
        <select id="threshold">
          <option value="0.98">0.98 — fast identisch</option>
          <option value="0.95" selected>0.95 — sehr ähnlich</option>
          <option value="0.90">0.90 — ähnlich</option>
          <option value="0.85">0.85 — grob ähnlich</option>
        </select>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="section-label">KI-Analyse (Ollama)</div>
    <div class="toggle-row">
      <label class="toggle">
        <input type="checkbox" id="use_ai">
        <span class="slider"></span>
      </label>
      <div>
        <div class="toggle-label">Semantische Analyse aktivieren</div>
        <div class="toggle-desc">Findet ähnliche (nicht identische) Texte &amp; Bilder via Ollama</div>
      </div>
    </div>
    <div id="ai-opts" style="display:none;margin-top:1rem">
      <div class="grid2">
        <div>
          <label>Text-Modell</label>
          <input type="text" id="model" value="llama3.2">
        </div>
        <div>
          <label>Vision-Modell (Bilder)</label>
          <input type="text" id="vmodel" value="llava">
        </div>
      </div>
    </div>
  </div>

  <div class="btn-row" style="margin-bottom:1.5rem">
    <button class="btn btn-primary" onclick="startScan()">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
      Scan starten
    </button>
    <button class="btn" onclick="checkOllama()">Ollama prüfen</button>
  </div>

  <!-- Progress -->
  <div class="progress-wrap" id="prog">
    <div class="card" style="padding:1rem 1.25rem">
      <div class="phase-label" id="phase-label">Initialisierung …</div>
      <div class="progress-bar-bg"><div class="progress-bar" id="pbar"></div></div>
      <div class="log-box" id="logbox"></div>
    </div>
  </div>

  <!-- Results -->
  <div id="results">
    <div class="stats-grid" id="stats"></div>

    <div id="exact-section">
      <div class="section-label" style="margin-bottom:.75rem">Exakte Duplikate</div>
      <div id="exact-list"></div>
    </div>

    <div id="sem-section" style="margin-top:1.5rem">
      <div class="section-label" style="margin-bottom:.75rem">Semantisch ähnlich</div>
      <div id="sem-list"></div>
    </div>

    <div class="action-bar" id="action-bar" style="display:none">
      <span class="sel-count" id="sel-count">0 Dateien ausgewählt</span>
      <button class="btn btn-sm" onclick="selectAll()">Alle vorgeschlagenen</button>
      <button class="btn btn-sm" onclick="selectNone()">Keine</button>
      <button class="btn btn-sm btn-danger" onclick="deleteSelected()">
        Ausgewählte löschen
      </button>
    </div>
  </div>

  <div id="empty">
    <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" style="color:var(--text3);margin-bottom:1rem"><path d="M9 12l2 2 4-4"/><path d="M21 12c0 4.97-4.03 9-9 9S3 16.97 3 12 7.03 3 12 3s9 4.03 9 9z"/></svg>
    <div style="font-size:16px;font-weight:500;margin-bottom:.5rem">Keine Duplikate gefunden</div>
    <div style="font-size:14px;color:var(--text3)">Alle Dateien sind einzigartig.</div>
  </div>

</div>

<script>
const $ = id => document.getElementById(id);

$('use_ai').addEventListener('change', e => {
  $('ai-opts').style.display = e.target.checked ? 'block' : 'none';
});

let scanInterval = null;
let resultData   = null;

const PHASES = {
  scan:      "Dateien scannen …",
  quickhash: "Schnell-Hash (Vorfilterung) …",
  fullhash:  "Vollständiger Hash-Vergleich …",
  ai_text:   "KI: Textdateien analysieren …",
  ai_images: "KI: Bilder analysieren …",
  done:      "Abgeschlossen"
};

function startScan() {
  const dir = $('dir').value.trim();
  if (!dir) { alert("Bitte ein Verzeichnis eingeben."); return; }

  $('results').style.display    = 'none';
  $('empty').style.display      = 'none';
  $('prog').classList.add('show');
  $('logbox').innerHTML = '';
  $('pbar').style.width = '0%';

  const body = {
    directory: dir,
    min_size: parseInt($('minsize').value) || 1,
    extensions: $('ext').value.trim(),
    use_ai: $('use_ai').checked,
    model: $('model').value.trim() || 'llama3.2',
    vision_model: $('vmodel').value.trim() || 'llava',
    threshold: parseFloat($('threshold').value)
  };

  fetch('/api/scan', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body)
  }).then(r => r.json()).then(d => {
    if (d.error) { showError(d.error); return; }
    if (scanInterval) clearInterval(scanInterval);
    scanInterval = setInterval(pollStatus, 600);
  });
}

function pollStatus() {
  fetch('/api/status').then(r => r.json()).then(s => {
    const ph = PHASES[s.phase] || s.phase;
    $('phase-label').textContent = ph;
    if (s.total > 0) {
      $('pbar').style.width = Math.round(s.progress / s.total * 100) + '%';
    }
    const lb = $('logbox');
    lb.innerHTML = s.log.map(l => `<div>${esc(l)}</div>`).join('');
    lb.scrollTop = lb.scrollHeight;

    if (!s.running) {
      clearInterval(scanInterval);
      if (s.error) { showError(s.error); return; }
      if (s.result) { showResults(s.result); }
    }
  });
}

function showError(msg) {
  $('prog').classList.remove('show');
  const div = document.createElement('div');
  div.className = 'error-box';
  div.textContent = 'Fehler: ' + msg;
  $('prog').after(div);
}

function humanSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1048576) return (bytes/1024).toFixed(1) + ' KB';
  if (bytes < 1073741824) return (bytes/1048576).toFixed(1) + ' MB';
  return (bytes/1073741824).toFixed(2) + ' GB';
}

function fmtDate(ts) {
  return new Date(ts * 1000).toLocaleDateString('de-DE', {
    day:'2-digit', month:'2-digit', year:'numeric',
    hour:'2-digit', minute:'2-digit'
  });
}

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function showResults(data) {
  $('prog').classList.remove('show');
  resultData = data;
  const st = data.stats;

  if (!st.duplicate_files && !st.semantic_pairs) {
    $('empty').style.display = 'block';
    return;
  }

  // Stats
  $('stats').innerHTML = `
    <div class="stat"><div class="stat-n">${st.total_files.toLocaleString()}</div><div class="stat-l">Dateien gescannt</div></div>
    <div class="stat"><div class="stat-n red">${st.duplicate_files}</div><div class="stat-l">Exakte Duplikate</div></div>
    <div class="stat"><div class="stat-n warn">${st.semantic_pairs}</div><div class="stat-l">KI-ähnliche Paare</div></div>
    <div class="stat"><div class="stat-n green">${humanSize(st.saved_bytes)}</div><div class="stat-l">Einsparpotenzial</div></div>
  `;

  // Exakte Gruppen
  const el = $('exact-list');
  el.innerHTML = '';
  if (data.exact.length === 0) {
    $('exact-section').style.display = 'none';
  } else {
    $('exact-section').style.display = 'block';
    data.exact.forEach((g, gi) => {
      const gc = document.createElement('div');
      gc.className = 'group-card';
      gc.innerHTML = `
        <div class="group-head">
          <span class="badge badge-exact">Exakt</span>
          <span class="hash">${esc(g.hash)}…</span>
          <span class="size">${humanSize(g.files[0].size)}</span>
        </div>
        ${g.files.map((f, fi) => `
          <div class="file-row ${fi===0?'keep':'del'}">
            <input class="chk" type="checkbox" data-path="${esc(f.path)}"
              ${fi > 0 ? 'checked' : ''} onchange="updateBar()">
            <span class="file-path" title="${esc(f.path)}">${esc(f.path)}</span>
            <span class="file-meta">${fmtDate(f.mtime)}</span>
            ${fi===0?'<span class="keep-badge">behalten</span>':''}
          </div>
        `).join('')}
      `;
      el.appendChild(gc);
    });
  }

  // Semantische Paare
  const sl = $('sem-list');
  sl.innerHTML = '';
  if (data.semantic.length === 0) {
    $('sem-section').style.display = 'none';
  } else {
    $('sem-section').style.display = 'block';
    data.semantic.forEach((p, pi) => {
      const gc = document.createElement('div');
      gc.className = 'group-card';
      const simPct = p.similarity;
      gc.innerHTML = `
        <div class="group-head">
          <span class="badge badge-sem">${p.type==='semantic_image'?'Bild':'Text'}</span>
          <span>Ähnlichkeit: <strong>${simPct}%</strong></span>
          <span class="sim-bar-wrap"><span class="sim-bar" style="width:${simPct}%"></span></span>
        </div>
        ${[p.file_a, p.file_b].map((f,fi) => `
          <div class="file-row">
            <input class="chk" type="checkbox" data-path="${esc(f.path)}"
              ${fi===1?'checked':''} onchange="updateBar()">
            <span class="file-path" title="${esc(f.path)}">${esc(f.path)}</span>
            <span class="file-meta">${humanSize(f.size)} · ${fmtDate(f.mtime)}</span>
          </div>
        `).join('')}
      `;
      sl.appendChild(gc);
    });
  }

  $('results').style.display = 'block';
  updateBar();
}

function getChecked() {
  return [...document.querySelectorAll('.chk:checked')].map(c => c.dataset.path);
}

function updateBar() {
  const n = getChecked().length;
  $('sel-count').textContent = n + ' Datei' + (n===1?'':'en') + ' ausgewählt';
  $('action-bar').style.display = n > 0 ? 'flex' : 'none';
}

function selectAll() {
  document.querySelectorAll('.chk').forEach(c => {
    if (!c.closest('.file-row.keep')) c.checked = true;
  });
  updateBar();
}
function selectNone() {
  document.querySelectorAll('.chk').forEach(c => c.checked = false);
  updateBar();
}

function deleteSelected() {
  const paths = getChecked();
  if (!paths.length) return;
  if (!confirm(`${paths.length} Datei(en) unwiderruflich löschen?`)) return;

  fetch('/api/delete', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({paths})
  }).then(r => r.json()).then(d => {
    const rows = document.querySelectorAll('.chk:checked');
    rows.forEach(chk => {
      chk.closest('.file-row').remove();
    });
    updateBar();
    alert(`${d.deleted} Datei(en) gelöscht. ${d.errors.length ? 'Fehler: '+d.errors.join(', ') : ''}`);
    // Gruppen ohne Duplikate entfernen
    document.querySelectorAll('.group-card').forEach(gc => {
      const rows = gc.querySelectorAll('.file-row');
      if (rows.length <= 1) gc.remove();
    });
  });
}

function checkOllama() {
  fetch('/api/ollama').then(r => r.json()).then(d => {
    alert(d.ok
      ? '✓ Ollama läuft auf localhost:11434'
      : '✗ Ollama nicht erreichbar.\nStarte mit: ollama serve\nModell laden: ollama pull llama3.2');
  });
}
</script>
</body>
</html>"""

# ─── Request-Handler ──────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass  # Stille Logs

    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self.send_json({
                "running":  scan_state["running"],
                "progress": scan_state["progress"],
                "total":    scan_state["total"],
                "phase":    scan_state["phase"],
                "log":      scan_state["log"],
                "result":   scan_state["result"],
                "error":    scan_state["error"],
            })
        elif self.path == "/api/ollama":
            self.send_json({"ok": ollama_ok()})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = json.loads(self.rfile.read(length))

        if self.path == "/api/scan":
            if scan_state["running"]:
                self.send_json({"error": "Scan läuft bereits."})
                return
            t = threading.Thread(target=run_scan, daemon=True, kwargs={
                "directory":   body.get("directory", ""),
                "min_size_kb": body.get("min_size", 1),
                "extensions":  body.get("extensions", ""),
                "use_ai":      body.get("use_ai", False),
                "text_model":  body.get("model", "llama3.2"),
                "vision_model":body.get("vision_model", "llava"),
                "threshold":   body.get("threshold", 0.95),
            })
            t.start()
            self.send_json({"ok": True})

        elif self.path == "/api/delete":
            paths   = body.get("paths", [])
            deleted = 0
            errors  = []
            for p in paths:
                try:
                    Path(p).unlink()
                    deleted += 1
                except Exception as e:
                    errors.append(f"{p}: {e}")
            self.send_json({"deleted": deleted, "errors": errors})
        else:
            self.send_response(404); self.end_headers()

# ─── Start ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser
    port = 7331
    server = HTTPServer(("localhost", port), Handler)
    url = f"http://localhost:{port}"
    print(f"\n  Duplicate Finder gestartet")
    print(f"  Browser: {url}")
    print(f"  Stoppen: Ctrl+C\n")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server gestoppt.")
