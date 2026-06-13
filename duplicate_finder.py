#!/usr/bin/env python3
"""
Duplicate File Finder — findet exakte & semantische Duplikate mit lokaler KI (Ollama).

Verwendung:
    python duplicate_finder.py /pfad/zum/ordner [Optionen]

Optionen:
    --ai            Semantische Analyse via Ollama (langsamer, findet ähnliche Dateien)
    --model NAME    Ollama-Modell (Standard: llama3.2 für Text, llava für Bilder)
    --min-size KB   Minimale Dateigröße in KB (Standard: 1)
    --ext .jpg,.png Nur diese Dateiendungen scannen
    --dry-run       Nur anzeigen, nicht löschen
    --auto          Automatisch löschen ohne Rückfrage (behält älteste Datei)
"""

import os
import sys
import hashlib
import json
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ─── Farben für Terminal ────────────────────────────────────────────────────

RED     = "\033[91m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
BLUE    = "\033[94m"
CYAN    = "\033[96m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"

def col(text, color): return f"{color}{text}{RESET}"
def bold(text): return col(text, BOLD)
def dim(text): return col(text, DIM)

# ─── Hashing ────────────────────────────────────────────────────────────────

def file_hash(path: Path, chunk_size: int = 65536) -> str | None:
    """SHA-256 Hash einer Datei."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                h.update(chunk)
        return h.hexdigest()
    except (PermissionError, OSError):
        return None

def quick_hash(path: Path, sample_bytes: int = 8192) -> str | None:
    """Schneller Hash (Anfang + Ende + Größe) für Vorfilterung."""
    try:
        size = path.stat().st_size
        h = hashlib.md5()
        h.update(str(size).encode())
        with open(path, "rb") as f:
            h.update(f.read(sample_bytes))
            if size > sample_bytes * 2:
                f.seek(-sample_bytes, 2)
                h.update(f.read(sample_bytes))
        return h.hexdigest()
    except (PermissionError, OSError):
        return None

# ─── Datei-Scanner ──────────────────────────────────────────────────────────

def scan_files(root: Path, min_size: int, extensions: set[str] | None) -> list[Path]:
    """Alle Dateien im Verzeichnis einlesen."""
    files = []
    skipped = 0
    print(f"\n{col('►', CYAN)} Scanne {bold(str(root))} ...")

    for entry in root.rglob("*"):
        if not entry.is_file():
            continue
        if extensions and entry.suffix.lower() not in extensions:
            continue
        try:
            if entry.stat().st_size < min_size:
                continue
        except OSError:
            skipped += 1
            continue
        files.append(entry)

    print(f"  {col(len(files), GREEN)} Dateien gefunden"
          + (f", {col(skipped, YELLOW)} übersprungen" if skipped else ""))
    return files

def find_exact_duplicates(files: list[Path]) -> dict[str, list[Path]]:
    """Exakte Duplikate per Hash finden."""
    print(f"\n{col('►', CYAN)} Suche exakte Duplikate ...")

    # Schritt 1: Schneller Vorfilter
    quick = defaultdict(list)
    for i, f in enumerate(files):
        print(f"\r  Vorfilter: {i+1}/{len(files)}", end="", flush=True)
        h = quick_hash(f)
        if h:
            quick[h].append(f)
    print()

    # Schritt 2: Vollständiger Hash nur für Kandidaten
    candidates = [f for group in quick.values() if len(group) > 1 for f in group]
    print(f"  {col(len(candidates), YELLOW)} Kandidaten für vollständigen Hash-Vergleich")

    full = defaultdict(list)
    for i, f in enumerate(candidates):
        print(f"\r  Hash: {i+1}/{len(candidates)}", end="", flush=True)
        h = file_hash(f)
        if h:
            full[h].append(f)
    print()

    return {h: paths for h, paths in full.items() if len(paths) > 1}

# ─── Ollama KI-Integration ──────────────────────────────────────────────────

TEXT_EXTS  = {".txt", ".md", ".csv", ".json", ".xml", ".html", ".py", ".js",
              ".ts", ".java", ".cpp", ".c", ".h", ".rs", ".go", ".rb", ".sh"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}

def ollama_available(host: str = "http://localhost:11434") -> bool:
    try:
        urllib.request.urlopen(f"{host}/api/tags", timeout=3)
        return True
    except Exception:
        return False

def ollama_request(endpoint: str, payload: dict, host: str = "http://localhost:11434") -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{host}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())

def get_text_embedding(text: str, model: str = "llama3.2") -> list[float] | None:
    """Text-Embedding von Ollama."""
    try:
        result = ollama_request("/api/embeddings", {"model": model, "prompt": text[:4000]})
        return result.get("embedding")
    except Exception:
        return None

def describe_image(path: Path, model: str = "llava") -> str | None:
    """Bildbeschreibung via Ollama Vision."""
    try:
        import base64
        with open(path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        result = ollama_request("/api/generate", {
            "model": model,
            "prompt": "Beschreibe dieses Bild kurz in 2-3 Sätzen. Fokus auf Inhalt, Personen, Objekte.",
            "images": [img_b64],
            "stream": False
        })
        return result.get("response", "").strip()
    except Exception:
        return None

def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x**2 for x in a) ** 0.5
    mag_b = sum(x**2 for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)

def find_semantic_duplicates(
    files: list[Path],
    text_model: str = "llama3.2",
    vision_model: str = "llava",
    threshold: float = 0.95
) -> list[tuple[Path, Path, float]]:
    """Semantisch ähnliche Dateien via Ollama finden."""
    print(f"\n{col('►', CYAN)} Semantische KI-Analyse (Ollama) ...")

    text_files  = [f for f in files if f.suffix.lower() in TEXT_EXTS]
    image_files = [f for f in files if f.suffix.lower() in IMAGE_EXTS]

    results = []

    # Text-Duplikate via Embeddings
    if text_files:
        print(f"  Erstelle Embeddings für {len(text_files)} Textdateien (Modell: {text_model})")
        embeddings = {}
        for i, f in enumerate(text_files):
            print(f"\r  Embedding: {i+1}/{len(text_files)}", end="", flush=True)
            try:
                content = f.read_text(errors="ignore")[:4000]
                emb = get_text_embedding(content, text_model)
                if emb:
                    embeddings[f] = emb
            except Exception:
                pass
        print()

        paths = list(embeddings.keys())
        pairs_checked = 0
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                sim = cosine_similarity(embeddings[paths[i]], embeddings[paths[j]])
                pairs_checked += 1
                if sim >= threshold:
                    results.append((paths[i], paths[j], sim))
        print(f"  {col(pairs_checked, DIM)} Paare verglichen, "
              f"{col(len(results), YELLOW)} ähnliche gefunden")

    # Bilder via Vision-Modell
    if image_files:
        print(f"\n  Analysiere {len(image_files)} Bilder (Modell: {vision_model})")
        descriptions = {}
        for i, f in enumerate(image_files):
            print(f"\r  Bild {i+1}/{len(image_files)}: {f.name[:30]}", end="", flush=True)
            desc = describe_image(f, vision_model)
            if desc:
                # Embedding der Beschreibung für Vergleich
                emb = get_text_embedding(desc, text_model)
                if emb:
                    descriptions[f] = (desc, emb)
        print()

        img_paths = list(descriptions.keys())
        img_pairs = 0
        for i in range(len(img_paths)):
            for j in range(i + 1, len(img_paths)):
                _, emb_i = descriptions[img_paths[i]]
                _, emb_j = descriptions[img_paths[j]]
                sim = cosine_similarity(emb_i, emb_j)
                img_pairs += 1
                if sim >= threshold:
                    results.append((img_paths[i], img_paths[j], sim))
        if img_pairs:
            print(f"  {col(img_pairs, DIM)} Bildpaare verglichen")

    return results

# ─── Anzeige & Interaktion ──────────────────────────────────────────────────

def human_size(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"

def format_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")

def print_header():
    print(f"""
{col('╔══════════════════════════════════════════╗', CYAN)}
{col('║', CYAN)}    {bold('Duplicate File Finder')} mit lokaler KI    {col('║', CYAN)}
{col('╚══════════════════════════════════════════╝', CYAN)}""")

def show_exact_group(hash_val: str, paths: list[Path], idx: int, total: int) -> list[Path]:
    """Exakte Duplikat-Gruppe anzeigen und zur Auswahl auffordern."""
    stats = []
    for p in paths:
        try:
            s = p.stat()
            stats.append((p, s.st_size, s.st_mtime))
        except OSError:
            stats.append((p, 0, 0))

    stats.sort(key=lambda x: x[2])  # Älteste zuerst

    print(f"\n{col('─' * 60, DIM)}")
    print(f"{bold(f'Gruppe {idx}/{total}')} — {col('EXAKT GLEICH', RED)} — "
          f"Hash: {dim(hash_val[:12]+'...')}")
    print(f"Größe: {col(human_size(stats[0][1]), YELLOW)}\n")

    for i, (p, size, mtime) in enumerate(stats):
        marker = col(" ★ (älteste)", GREEN) if i == 0 else col(" ← Duplikat", RED)
        print(f"  [{col(str(i+1), CYAN)}] {p}")
        print(f"      {dim(format_time(mtime))} · {human_size(size)}{marker}")

    print(f"\n  [{col('k', GREEN)}] Älteste behalten, Rest löschen")
    print(f"  [{col('s', YELLOW)}] Überspringen")
    print(f"  [{col('n', CYAN)}] Nummern eingeben (z.B. 2,3 löschen)")
    print(f"  [{col('q', RED)}] Beenden")

    to_delete = []
    while True:
        choice = input(f"\n{col('Auswahl', BOLD)}: ").strip().lower()
        if choice == "q":
            return None  # Signal zum Beenden
        elif choice == "s":
            return []
        elif choice == "k":
            to_delete = [p for p, _, _ in stats[1:]]
            break
        elif choice.replace(",", "").replace(" ", "").isdigit():
            nums = [int(x.strip()) - 1 for x in choice.split(",")]
            valid = [stats[n][0] for n in nums if 0 <= n < len(stats)]
            to_delete = valid
            break
        else:
            print(f"  {col('Ungültige Eingabe', RED)}")

    return to_delete

def show_semantic_pair(path_a: Path, path_b: Path, sim: float,
                       idx: int, total: int) -> list[Path]:
    """Semantisch ähnliches Paar anzeigen."""
    print(f"\n{col('─' * 60, DIM)}")
    print(f"{bold(f'Paar {idx}/{total}')} — {col('SEMANTISCH ÄHNLICH', YELLOW)} — "
          f"Ähnlichkeit: {col(f'{sim:.1%}', CYAN)}\n")

    for label, p in [("A", path_a), ("B", path_b)]:
        try:
            s = p.stat()
            print(f"  [{col(label, CYAN)}] {p}")
            print(f"      {dim(format_time(s.st_mtime))} · {human_size(s.st_size)}")
        except OSError:
            print(f"  [{col(label, CYAN)}] {p} {col('(nicht mehr vorhanden)', DIM)}")

    print(f"\n  [{col('a', RED)}] A löschen  [{col('b', RED)}] B löschen")
    print(f"  [{col('s', YELLOW)}] Überspringen  [{col('q', RED)}] Beenden")

    while True:
        choice = input(f"\n{col('Auswahl', BOLD)}: ").strip().lower()
        if choice == "q":
            return None
        elif choice == "s":
            return []
        elif choice == "a":
            return [path_a]
        elif choice == "b":
            return [path_b]
        else:
            print(f"  {col('Ungültige Eingabe', RED)}")

def delete_files(paths: list[Path], dry_run: bool) -> int:
    """Dateien löschen."""
    deleted = 0
    for p in paths:
        if dry_run:
            print(f"  {col('[DRY-RUN]', YELLOW)} Würde löschen: {p}")
            deleted += 1
        else:
            try:
                p.unlink()
                print(f"  {col('✓', GREEN)} Gelöscht: {p}")
                deleted += 1
            except OSError as e:
                print(f"  {col('✗', RED)} Fehler beim Löschen: {p}: {e}")
    return deleted

# ─── Hauptprogramm ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Duplicate File Finder mit lokaler KI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("directory", type=Path, help="Zu scannender Ordner")
    parser.add_argument("--ai", action="store_true",
                        help="Semantische Analyse via Ollama aktivieren")
    parser.add_argument("--model", default="llama3.2",
                        help="Ollama Text-Modell (Standard: llama3.2)")
    parser.add_argument("--vision-model", default="llava",
                        help="Ollama Vision-Modell für Bilder (Standard: llava)")
    parser.add_argument("--threshold", type=float, default=0.95,
                        help="Ähnlichkeitsschwelle 0.0-1.0 (Standard: 0.95)")
    parser.add_argument("--min-size", type=int, default=1,
                        help="Minimale Dateigröße in KB (Standard: 1)")
    parser.add_argument("--ext", type=str, default="",
                        help="Kommagetrennte Dateiendungen, z.B. .jpg,.png")
    parser.add_argument("--dry-run", action="store_true",
                        help="Nur anzeigen, nicht löschen")
    parser.add_argument("--auto", action="store_true",
                        help="Automatisch löschen ohne Rückfrage")

    args = parser.parse_args()

    if not args.directory.exists():
        print(f"{col('Fehler:', RED)} Verzeichnis nicht gefunden: {args.directory}")
        sys.exit(1)

    extensions = None
    if args.ext:
        extensions = {e.strip().lower() for e in args.ext.split(",")}

    print_header()

    if args.dry_run:
        print(f"\n{col('⚠ DRY-RUN Modus — keine Dateien werden gelöscht', YELLOW)}")

    # Dateien scannen
    files = scan_files(args.directory, args.min_size * 1024, extensions)
    if not files:
        print(f"\n{col('Keine Dateien gefunden.', YELLOW)}")
        return

    # Exakte Duplikate finden
    exact_groups = find_exact_duplicates(files)

    total_exact = sum(len(v) - 1 for v in exact_groups.values())
    saved_bytes = sum(
        paths[0].stat().st_size * (len(paths) - 1)
        for paths in exact_groups.values()
        if paths[0].exists()
    )

    print(f"\n{col('═' * 60, CYAN)}")
    print(f"  Exakte Duplikate:  {col(total_exact, RED)} Dateien in "
          f"{col(len(exact_groups), YELLOW)} Gruppen")
    print(f"  Einsparpotenzial:  {col(human_size(int(saved_bytes)), GREEN)}")

    # Semantische Analyse
    semantic_pairs = []
    if args.ai:
        if not ollama_available():
            print(f"\n{col('⚠ Ollama nicht erreichbar', YELLOW)} (localhost:11434)")
            print(f"  Starte Ollama mit: {col('ollama serve', CYAN)}")
            print(f"  Modell laden mit:  {col(f'ollama pull {args.model}', CYAN)}")
        else:
            print(f"\n  {col('✓', GREEN)} Ollama verbunden")
            # Nur Dateien die noch kein exaktes Duplikat haben
            exact_paths = {p for group in exact_groups.values() for p in group}
            ai_files = [f for f in files if f not in exact_paths]

            if ai_files:
                semantic_pairs = find_semantic_duplicates(
                    ai_files, args.model, args.vision_model, args.threshold
                )
                print(f"  Semantische Duplikate: {col(len(semantic_pairs), YELLOW)} Paare")

    print(f"{col('═' * 60, CYAN)}")

    if not exact_groups and not semantic_pairs:
        print(f"\n{col('✓ Keine Duplikate gefunden!', GREEN)}\n")
        return

    total_deleted = 0
    total_freed   = 0

    # ── Exakte Duplikate verarbeiten ──
    if exact_groups:
        print(f"\n{bold('=== EXAKTE DUPLIKATE ===')} ({len(exact_groups)} Gruppen)")

        groups = list(exact_groups.items())
        for idx, (hash_val, paths) in enumerate(groups, 1):
            if args.auto:
                # Automatisch: älteste behalten
                sorted_paths = sorted(paths, key=lambda p: p.stat().st_mtime
                                      if p.exists() else 0)
                to_delete = sorted_paths[1:]
                print(f"\nGruppe {idx}/{len(groups)}: {col(len(to_delete), RED)} "
                      f"Duplikat(e) werden gelöscht ...")
                for p in to_delete:
                    try:
                        total_freed += p.stat().st_size
                    except OSError:
                        pass
            else:
                result = show_exact_group(hash_val, paths, idx, len(groups))
                if result is None:
                    print(f"\n{col('Abgebrochen.', YELLOW)}")
                    break
                to_delete = result

            for p in to_delete:
                try:
                    total_freed += p.stat().st_size
                except OSError:
                    pass
            total_deleted += delete_files(to_delete, args.dry_run)

    # ── Semantische Duplikate verarbeiten ──
    if semantic_pairs:
        print(f"\n{bold('=== SEMANTISCH ÄHNLICHE DATEIEN ===')} ({len(semantic_pairs)} Paare)")

        for idx, (path_a, path_b, sim) in enumerate(semantic_pairs, 1):
            if not path_a.exists() or not path_b.exists():
                continue

            if args.auto:
                # Automatisch: neuere löschen
                stat_a = path_a.stat()
                stat_b = path_b.stat()
                to_delete = [path_b if stat_a.st_mtime <= stat_b.st_mtime else path_a]
            else:
                result = show_semantic_pair(path_a, path_b, sim, idx, len(semantic_pairs))
                if result is None:
                    print(f"\n{col('Abgebrochen.', YELLOW)}")
                    break
                to_delete = result

            for p in to_delete:
                try:
                    total_freed += p.stat().st_size
                except OSError:
                    pass
            total_deleted += delete_files(to_delete, args.dry_run)

    # ── Zusammenfassung ──
    print(f"\n{col('═' * 60, CYAN)}")
    action = "Würde löschen" if args.dry_run else "Gelöscht"
    print(f"  {action}:  {col(total_deleted, RED)} Dateien")
    print(f"  Freigegeben: {col(human_size(total_freed), GREEN)}")
    print(f"{col('═' * 60, CYAN)}\n")

if __name__ == "__main__":
    main()
