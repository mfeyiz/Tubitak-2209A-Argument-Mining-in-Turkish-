"""
pipeline.py — Sentetik veri üretim hattı (CLI).

Örnekler:
  # Ağsız kuru çalıştırma (hattı sınamak için)
  python -m src.synth.pipeline --backend mock --n 30 --out data/synthetic/deneme --augment dropout,counterfactual

  # Claude ile (ANTHROPIC_API_KEY veya `ant auth login`)
  python -m src.synth.pipeline --backend anthropic --n 500 --out data/synthetic/claude_v1 \\
      --verify --augment dropout,counterfactual --workers 4 --max-requests 2000

  # DeepSeek ile (DEEPSEEK_API_KEY)
  python -m src.synth.pipeline --backend openai_compat --preset deepseek --n 500 \\
      --out data/synthetic/deepseek_v1 --verify

  # Yerel model (Ollama / vLLM)
  python -m src.synth.pipeline --backend openai_compat --preset ollama --model qwen2.5:14b --n 100 --out ...

Çıktılar (--out altında):
  accepted.jsonl   kabul edilen temel kayıtlar (devam ettirme için de kullanılır)
  augmented.jsonl  artırılmış türevler
  rejected.jsonl   reddedilen denemeler ve nedenleri
  synthetic.json   eğitim için birleşik dışa aktarım (data_utils biçimi)
  manifest.json    yapılandırma, sürüm, arka uç, kullanım
  stats.json       dağılımlar, ilk-kelime çeşitliliği, ret nedenleri, doğrulama skorları

ÖNEMLİ: Sentetik veri YALNIZCA eğitime girer. `src/data_utils.py --synthetic-dir` bunu
otomatik uygular ve doğrulama/test cümleleriyle çakışan sentetik birimleri atar.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.synth.augment import connective_dropout, counterfactual  # noqa: E402
from src.synth.dedup import NearDupIndex, seed_index_from_dirs  # noqa: E402
from src.synth.judge import judge_record, passes  # noqa: E402
from src.synth.llm import PRESETS, Backend, RefusalError, call_with_retry, make_backend  # noqa: E402
from src.synth.prompts import build_generation_prompt  # noqa: E402
from src.synth.records import build_record, validate_record_graph  # noqa: E402
from src.synth.skeleton import SkeletonConfig, sample_skeleton  # noqa: E402
from src.synth.topics import all_topics, load_topics_file  # noqa: E402
from src.synth.validate import ShortcutGuard, check_generation, first_word  # noqa: E402

PIPELINE_VERSION = "1.0.0"


# ──────────────────────────────────────────────
# Yardımcılar
# ──────────────────────────────────────────────
def _read_jsonl(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class JsonlWriter:
    def __init__(self, path: str):
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, obj: Dict):
        with self.lock:
            self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.f.flush()

    def close(self):
        self.f.close()


def _git_hash() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _guard_add_record(guard: ShortcutGuard, rec: Dict):
    d = rec["data"]
    rel_of = {r["from"]: "support" for r in d["support"]}
    rel_of.update({r["from"]: "attack" for r in d["attack"]})
    for e in d["edus"]:
        if e.get("connective_mode") == "explicit":
            continue
        key = rel_of.get(e["id"]) if e["label"] == "evidence" else ("claim" if e["label"] == "claim" else None)
        if key:
            guard.counts[key][first_word(e["text"])] += 1


# ──────────────────────────────────────────────
# Tek örnek üretimi (işçi iş parçacığında)
# ──────────────────────────────────────────────
def generate_one(i: int, args, backend: Backend, judge_backend: Optional[Backend],
                 index: NearDupIndex, sk_cfg: SkeletonConfig, topics: List[str]) -> Dict:
    seed = args.seed * 1_000_003 + i
    sk = sample_skeleton(f"{args.run_id}-{i:06d}", seed, sk_cfg, topics)
    result = {"i": i, "seed": seed, "skeleton": sk}
    try:
        out = call_with_retry(backend, build_generation_prompt(sk), {"task": "generate", "seed": seed, "skeleton": sk})
    except RefusalError as e:
        return dict(result, status="rejected", reasons=[f"red: {e}"])
    except Exception as e:  # ağ / ayrıştırma
        return dict(result, status="rejected", reasons=[f"llm: {type(e).__name__}: {e}"])

    errors, warnings = check_generation(sk, out, strict_connectives=args.strict_connectives)
    if errors:
        return dict(result, status="rejected", reasons=errors, raw=out)

    provenance = {
        "run_id": args.run_id, "pipeline_version": PIPELINE_VERSION,
        "backend": backend.name, "model": getattr(backend, "model", "mock"),
        "seed": seed, "warnings": warnings, "augmentation": None, "parent": None,
    }
    rec = build_record(sk, out, f"syn-{args.run_id}-{i:06d}", provenance)
    g_err = validate_record_graph(rec)
    if g_err:
        return dict(result, status="rejected", reasons=g_err, raw=out)

    # Birim düzeyinde yakın-kopya (salt-okunur ön denetim; kesin denetim ana iş parçacığında)
    texts = [e["text"] for e in rec["data"]["edus"]]
    for t in texts:
        j, src = index.check(t)
        if j >= args.dedup_threshold:
            return dict(result, status="rejected", reasons=[f"kopya: J={j:.2f} ~ {src}"], raw=out)

    if judge_backend is not None:
        try:
            scores = judge_record(judge_backend, rec, seed)
        except Exception as e:
            return dict(result, status="rejected", reasons=[f"dogrulama: {type(e).__name__}: {e}"], raw=out)
        rec["data"]["synthetic"]["judge"] = scores
        ok, why = passes(scores, args.min_judge_comp, args.min_judge_rel)
        if not ok:
            return dict(result, status="rejected", reasons=[why], raw=out, judge=scores)

    return dict(result, status="candidate", record=rec, out=out)


# ──────────────────────────────────────────────
# İstatistik
# ──────────────────────────────────────────────
def _entropy(c: Counter) -> float:
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values()) if n else 0.0


def compute_stats(base: List[Dict], aug: List[Dict], rejected_reasons: Counter, guard: ShortcutGuard,
                  usage: Dict, judge_usage: Optional[Dict], elapsed: float) -> Dict:
    allr = base + aug
    lab, rel, mode, evt, genre, ncl, nev = Counter(), Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    fw = {"support": Counter(), "attack": Counter(), "claim": Counter()}
    none_pairs, cc_rel = 0, 0
    judge_scores = []
    for r in allr:
        d = r["data"]
        rel_of = {x["from"]: "support" for x in d["support"]}
        rel_of.update({x["from"]: "attack" for x in d["attack"]})
        claims = [e for e in d["edus"] if e["label"] == "claim"]
        evs = [e for e in d["edus"] if e["label"] == "evidence"]
        ncl[len(claims)] += 1
        nev[len(evs)] += 1
        linked = {(x["from"], x["to"]) for x in d["support"] + d["attack"]}
        none_pairs += sum((e["id"], c["id"]) not in linked for e in evs for c in claims)
        cc_rel += sum(1 for x in d["support"] + d["attack"] if x["from"].startswith("c"))
        for e in d["edus"]:
            lab[e["label"]] += 1
            mode[e["connective_mode"]] += 1
            if e.get("evidence_type"):
                evt[e["evidence_type"]] += 1
            k = rel_of.get(e["id"]) if e["label"] == "evidence" else ("claim" if e["label"] == "claim" else None)
            if k:
                fw[k][first_word(e["text"])] += 1
        rel.update({"support": len(d["support"]), "attack": len(d["attack"])})
        genre[d["type"]] += 1
        if d["synthetic"].get("judge") and not d["synthetic"].get("augmentation"):
            judge_scores.append(d["synthetic"]["judge"])

    def mean(key):
        return round(sum(s[key] for s in judge_scores) / len(judge_scores), 3) if judge_scores else None

    return {
        "kayit": {"temel": len(base), "artirilmis": len(aug), "toplam": len(allr),
                  "artirim_turleri": dict(Counter(r["data"]["synthetic"]["augmentation"] for r in aug))},
        "bilesen_dagilimi": dict(lab),
        "iliski_dagilimi": dict(rel, none_cifti=none_pairs, iddia_iddia=cc_rel),
        "paragraf_basina_iddia": dict(sorted(ncl.items())),
        "paragraf_basina_kanit": dict(sorted(nev.items())),
        "baglac_kipi": dict(mode),
        "kanit_tipi": dict(evt),
        "tur": dict(genre),
        "ilk_kelime": {k: {"entropi_bit": round(_entropy(c), 2), "benzersiz": len(c),
                           "en_sik_pay": round(c.most_common(1)[0][1] / sum(c.values()), 3) if c else None,
                           "en_sik": c.most_common(8)} for k, c in fw.items()},
        "kisayol_korumasi": guard.report(),
        "dogrulama_ortalama": {"component_acc": mean("component_acc"), "link_f1": mean("link_f1"),
                               "relation_f1": mean("relation_f1"), "n": len(judge_scores)},
        "ret_nedenleri": dict(rejected_reasons.most_common()),
        "kullanim": {"uretici": usage, "dogrulayici": judge_usage},
        "sure_sn": round(elapsed, 1),
    }


# ──────────────────────────────────────────────
# Ana akış
# ──────────────────────────────────────────────
def run(args) -> Dict:
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    args.run_id = args.run_id or os.path.basename(os.path.normpath(args.out))
    backend = make_backend(args)
    judge_backend = None
    if args.verify:
        if args.judge_model and args.backend != "mock":
            jargs = argparse.Namespace(**vars(args))
            jargs.model = args.judge_model
            judge_backend = make_backend(jargs)
        else:
            judge_backend = backend

    topics = load_topics_file(args.topics_file) if args.topics_file else all_topics()
    sk_cfg = SkeletonConfig()
    if args.p_attack is not None:
        sk_cfg.p_attack = args.p_attack

    acc_path = os.path.join(args.out, "accepted.jsonl")
    aug_path = os.path.join(args.out, "augmented.jsonl")
    rej_path = os.path.join(args.out, "rejected.jsonl")

    # ── Yakın-kopya indeksi: gerçek veri + diğer sentetik klasörler + bu koşunun önceki çıktısı ──
    index = NearDupIndex(threshold=args.dedup_threshold)
    seed_dirs = [args.raw_dir] + [d for d in (args.extra_dedup_dirs or []) if
                                  os.path.abspath(d) != os.path.abspath(args.out)]
    n_seeded = seed_index_from_dirs(index, seed_dirs)
    guard = ShortcutGuard(max_share=args.shortcut_max_share, warmup=args.shortcut_warmup)

    base = _read_jsonl(acc_path)
    done_ids = set()
    for rec in base:
        for e in rec["data"]["edus"]:
            index.add(e["text"], rec["id"])
        _guard_add_record(guard, rec)
        done_ids.add(int(rec["id"].rsplit("-", 1)[1]))
    prev_rejected = _read_jsonl(rej_path)
    tried = done_ids | {r["i"] for r in prev_rejected}
    next_i = (max(tried) + 1) if tried else 0
    rejected_reasons = Counter(r["reasons"][0].split(":")[0] for r in prev_rejected if r.get("reasons"))

    print(f"[synth] koşu={args.run_id} arka_uç={backend.name} hedef={args.n} mevcut={len(base)} "
          f"indeks={n_seeded} birim", flush=True)

    acc_w, rej_w = JsonlWriter(acc_path), JsonlWriter(rej_path)
    max_attempts = args.max_attempts or args.n * 4
    attempts = 0
    commit_lock = threading.Lock()

    def requests_used() -> int:
        u = backend.calls + (judge_backend.calls if judge_backend is not None and judge_backend is not backend else 0)
        return u

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = set()
        while True:
            budget_ok = args.max_requests is None or requests_used() < args.max_requests
            while (len(base) + len(futures) < args.n and attempts < max_attempts and budget_ok
                   and len(futures) < args.workers * 2):
                futures.add(pool.submit(generate_one, next_i, args, backend, judge_backend, index, sk_cfg, topics))
                next_i += 1
                attempts += 1
            if not futures:
                break
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                if res["status"] == "candidate":
                    rec = res["record"]
                    with commit_lock:
                        reason = None
                        for e in rec["data"]["edus"]:  # kesin denetim (eşzamanlı üretilen kopyalar)
                            j, src = index.check(e["text"])
                            if j >= args.dedup_threshold:
                                reason = f"kopya: J={j:.2f} ~ {src}"
                                break
                        if reason is None:
                            reason = guard.admit(res["skeleton"], res["out"])
                        if reason is None and len(base) < args.n:
                            for e in rec["data"]["edus"]:
                                index.add(e["text"], rec["id"])
                            base.append(rec)
                            acc_w.write(rec)
                            continue
                        res = dict(res, status="rejected", reasons=[reason or "hedef doldu"])
                rejected_reasons[res["reasons"][0].split(":")[0]] += 1
                rej_w.write({"i": res["i"], "seed": res["seed"], "reasons": res["reasons"],
                             "skeleton": res["skeleton"].to_dict(), "raw": res.get("raw"),
                             "judge": res.get("judge")})
            if len(base) % 10 == 0:
                print(f"[synth] kabul={len(base)}/{args.n} deneme={attempts} istek={requests_used()}", flush=True)
            if not budget_ok and not futures:
                print("[synth] --max-requests bütçesi doldu", flush=True)
                break
    acc_w.close()
    rej_w.close()

    # ── Artırım ──
    aug: List[Dict] = []
    if os.path.exists(aug_path):
        os.remove(aug_path)  # artırım her koşuda temel kayıtlardan deterministik yeniden üretilir
    kinds = [k.strip() for k in (args.augment or "").split(",") if k.strip()]
    import random as _r
    rng = _r.Random(args.seed)
    if "dropout" in kinds:
        for rec in base:
            if rng.random() < args.dropout_rate:
                new = connective_dropout(rec, rec["id"] + "-nd")
                if new:
                    aug.append(new)
    if "counterfactual" in kinds:
        chosen = [rec for rec in base if rng.random() < args.cf_rate]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(counterfactual, backend, rec, rec["id"] + "-cf", args.seed + k)
                    for k, rec in enumerate(chosen)]
            for f in futs:
                try:
                    new, why = f.result()
                except Exception as e:
                    new, why = None, f"cf: {type(e).__name__}"
                if new:
                    aug.append(new)
                else:
                    rejected_reasons[why.split(":")[0] if why else "cf"] += 1
    with open(aug_path, "w", encoding="utf-8") as f:
        for r in aug:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── Dışa aktarım + rapor ──
    with open(os.path.join(args.out, "synthetic.json"), "w", encoding="utf-8") as f:
        json.dump(base + aug, f, ensure_ascii=False, indent=1)
    stats = compute_stats(base, aug, rejected_reasons, guard, backend.usage(),
                          judge_backend.usage() if judge_backend is not None and judge_backend is not backend else None,
                          time.time() - t0)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    cfg = {k: v for k, v in vars(args).items() if k not in ("func",)}
    manifest = {
        "pipeline_version": PIPELINE_VERSION, "git": _git_hash(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg, "skeleton_config": vars(sk_cfg),
        "note": "Sentetik veri yalnızca eğitimde kullanılmalıdır; test/doğrulamaya girmez.",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)

    print(f"[synth] bitti: temel={len(base)} artırılmış={len(aug)} → {args.out}/synthetic.json", flush=True)
    print(f"[synth] ret nedenleri: {dict(rejected_reasons.most_common(6))}", flush=True)
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Türkçe argüman madenciliği — sentetik veri üretim hattı")
    g = p.add_argument_group("çıktı")
    g.add_argument("--n", type=int, required=True, help="kabul edilecek temel kayıt sayısı")
    g.add_argument("--out", type=str, required=True, help="çıktı klasörü (ör. data/synthetic/claude_v1)")
    g.add_argument("--run-id", type=str, default=None)
    g.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("LLM")
    g.add_argument("--backend", choices=["anthropic", "openai_compat", "mock"], default="mock")
    g.add_argument("--model", type=str, default=None)
    g.add_argument("--effort", type=str, default="medium", help="anthropic: low|medium|high|xhigh|max")
    g.add_argument("--no-fallbacks", action="store_true", help="anthropic: sunucu taraflı yedek modeli kapat")
    g.add_argument("--preset", choices=list(PRESETS.keys()), default=None, help="openai_compat hazır ayarı")
    g.add_argument("--base-url", type=str, default=None)
    g.add_argument("--api-key-env", type=str, default=None)
    g.add_argument("--temperature", type=float, default=0.9, help="openai_compat örnekleme sıcaklığı")
    g.add_argument("--no-json-mode", action="store_true", help="openai_compat: response_format kullanma")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--max-requests", type=int, default=None, help="toplam LLM isteği üst sınırı (maliyet koruması)")
    g.add_argument("--max-attempts", type=int, default=None, help="varsayılan: 4 × n")

    g = p.add_argument_group("kalite")
    g.add_argument("--raw-dir", type=str, default="data/raw", help="yakın-kopya için gerçek veri klasörü")
    g.add_argument("--extra-dedup-dirs", nargs="*", default=["data/synthetic"],
                   help="ek yakın-kopya kaynakları (diğer sentetik koşular)")
    g.add_argument("--dedup-threshold", type=float, default=0.75)
    g.add_argument("--shortcut-max-share", type=float, default=0.08)
    g.add_argument("--shortcut-warmup", type=int, default=60)
    g.add_argument("--strict-connectives", action="store_true", help="bağlaç talimatı ihlalini hata say")
    g.add_argument("--verify", action="store_true", help="kör yeniden etiketleme ile doğrula")
    g.add_argument("--judge-model", type=str, default=None, help="doğrulayıcı için farklı model (aynı arka uç)")
    g.add_argument("--min-judge-comp", type=float, default=0.80)
    g.add_argument("--min-judge-rel", type=float, default=0.75)

    g = p.add_argument_group("yapı ve artırım")
    g.add_argument("--topics-file", type=str, default=None, help="satır başına bir konu")
    g.add_argument("--p-attack", type=float, default=None, help="kanıt ilişkilerinde çürütme oranı")
    g.add_argument("--augment", type=str, default="", help="virgüllü: dropout,counterfactual")
    g.add_argument("--dropout-rate", type=float, default=0.3)
    g.add_argument("--cf-rate", type=float, default=0.25)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
