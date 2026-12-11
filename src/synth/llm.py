"""
llm.py — LLM arka uçları.

  anthropic      : Claude (resmi `anthropic` SDK). Varsayılan model claude-opus-5-5.
                   Anahtar: ANTHROPIC_API_KEY (veya `ant auth login` profili).
  openai_compat  : OpenAI uyumlu herhangi bir uç nokta (`openai` SDK):
                   DeepSeek, vLLM, Ollama, LM Studio, OpenRouter ...
                   --base-url, --model ve --api-key-env ile ayarlanır.
                   Hazır ayar: --preset deepseek | ollama | vllm
  mock           : Ağ gerektirmeyen, deterministik sahte arka uç. YALNIZCA test ve kuru
                   çalıştırma içindir; çıktısı eğitimde kullanılmamalıdır.

SDK'lar yalnızca ilgili arka uç seçildiğinde içe aktarılır.
"""

import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional


class LLMError(RuntimeError):
    pass


class RefusalError(LLMError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class Backend:
    name = "base"

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def _account(self, r: LLMResult):
        with self._lock:
            self.calls += 1
            self.input_tokens += r.input_tokens
            self.output_tokens += r.output_tokens

    def complete(self, prompt: Dict[str, str], meta: Optional[Dict] = None) -> LLMResult:
        raise NotImplementedError

    def usage(self) -> Dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


# ──────────────────────────────────────────────
# Claude (Anthropic SDK)
# ──────────────────────────────────────────────
class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium",
                 max_tokens: int = 16000, use_fallbacks: bool = True):
        super().__init__()
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("`pip install anthropic` gerekli") from e
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks

    def complete(self, prompt: Dict[str, str], meta: Optional[Dict] = None) -> LLMResult:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=prompt["system"],
            messages=[{"role": "user", "content": prompt["user"]}],
            output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            # Güvenlik sınıflandırıcısı reddederse istek sunucu tarafında yedek modelle yeniden çalışır.
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise RefusalError(f"model reddetti: {getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise LLMError("max_tokens sınırına ulaşıldı (çıktı kesildi)")
        text = "".join(b.text for b in resp.content if b.type == "text")
        r = LLMResult(text=text, model=resp.model,
                      input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
        self._account(r)
        return r


# ──────────────────────────────────────────────
# OpenAI uyumlu uç noktalar (DeepSeek, vLLM, Ollama ...)
# ──────────────────────────────────────────────
PRESETS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "model": "deepseek-chat", "api_key_env": "DEEPSEEK_API_KEY"},
    "ollama":   {"base_url": "http://localhost:11434/v1", "model": "qwen2.5:14b", "api_key_env": "OLLAMA_API_KEY"},
    "vllm":     {"base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen2.5-14B-Instruct", "api_key_env": "VLLM_API_KEY"},
}


class OpenAICompatBackend(Backend):
    name = "openai_compat"

    def __init__(self, base_url: str, model: str, api_key_env: str = "OPENAI_API_KEY",
                 temperature: float = 0.9, json_mode: bool = True, max_tokens: int = 4000):
        super().__init__()
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMError("`pip install openai` gerekli") from e
        key = os.environ.get(api_key_env, "yerel-anahtar-gerekmez")
        self.client = OpenAI(base_url=base_url, api_key=key, max_retries=4)
        self.model = model
        self.temperature = temperature
        self.json_mode = json_mode
        self.max_tokens = max_tokens

    def complete(self, prompt: Dict[str, str], meta: Optional[Dict] = None) -> LLMResult:
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": prompt["system"]},
                      {"role": "user", "content": prompt["user"]}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("max_tokens sınırına ulaşıldı (çıktı kesildi)")
        u = getattr(resp, "usage", None)
        r = LLMResult(text=choice.message.content or "", model=resp.model,
                      input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                      output_tokens=getattr(u, "completion_tokens", 0) or 0)
        self._account(r)
        return r


# ──────────────────────────────────────────────
# Mock (test / kuru çalıştırma)
# ──────────────────────────────────────────────
class MockBackend(Backend):
    """Ağ gerektirmeyen sahte arka uç. Metin kalitesi düşüktür; yalnız boru hattını sınamak içindir."""
    name = "mock"

    _SUBJ = ["belediye", "veliler", "esnaf", "öğrenciler", "uzmanlar", "sakinler", "işverenler", "hekimler",
             "gençler", "emekliler", "yerel yönetim", "sendika temsilcileri"]
    _VERB = ["açıkça görüyor", "rapor etti", "yakından izliyor", "dile getiriyor", "kayda geçirdi",
             "tartışıyor", "hesapladı", "fark etti"]
    _OBJ = ["maliyetlerin arttığını", "bekleme sürelerinin kısaldığını", "şikâyetlerin azaldığını",
            "bütçenin yetmediğini", "katılımın düştüğünü", "memnuniyetin yükseldiğini",
            "altyapının yetersiz kaldığını", "erişimin kolaylaştığını", "denetimin zayıf olduğunu"]
    _WHEN = ["geçen yıl", "son üç ayda", "pilot dönemde", "kış aylarında", "ilk haftalarda", "iki yıldır"]
    _CLAIM = ["{t} konusunda atılacak adım yerinde olur", "{t} bence ertelenmemeli",
              "{t} beklenen faydayı sağlamaz", "{t} yeniden düşünülmeli", "{t} kamu yararına bir karardır",
              "{t} için acele edilmemeli", "{t} desteklenmeyi hak ediyor"]
    _OTHER = ["mesele {w} yerel basında da yer aldı", "toplantıya {w} farklı kesimlerden katılım oldu",
              "konu {w} meclis gündemine taşındı"]

    def _sentence(self, rng):
        return f"{rng.choice(self._WHEN)} {rng.choice(self._SUBJ)} {rng.choice(self._OBJ)} {rng.choice(self._VERB)}"

    def complete(self, prompt: Dict[str, str], meta: Optional[Dict] = None) -> LLMResult:
        meta = meta or {}
        task = meta.get("task")
        rng = random.Random(meta.get("seed", 0))
        if task == "generate":
            sk = meta["skeleton"]
            units = []
            for u in sk.units:
                if u.label == "claim":
                    base = rng.choice(self._CLAIM).format(t=sk.topic) + ", çünkü " + self._sentence(rng)
                elif u.label == "evidence":
                    base = self._sentence(rng) + " ve " + self._sentence(rng)
                else:
                    base = rng.choice(self._OTHER).format(w=rng.choice(self._WHEN))
                cap = (lambda x: {"i": "İ", "ı": "I"}.get(x[0], x[0].upper()) + x[1:])
                follows_join = bool(units) and units[-1]["text"].endswith(",")
                if u.connective_mode == "explicit" and u.connective:
                    text = f"{cap(u.connective)} {base}."
                elif u.connective_mode == "suffix":
                    text = f"{cap(base)} olmasına rağmen,"
                else:
                    text = (base if follows_join else cap(base)) + "."
                units.append({"id": u.id, "text": text})
            out = json.dumps({"units": units}, ensure_ascii=False)
        elif task == "judge":
            out = json.dumps(meta["gold"], ensure_ascii=False)
        elif task == "counterfactual":
            ev = meta["evidence_text"]
            out = json.dumps({"text": ev.replace(" ve ", " ama yine de ", 1)}, ensure_ascii=False)
        else:
            raise LLMError(f"mock: bilinmeyen görev {task}")
        r = LLMResult(text=out, model="mock", input_tokens=len(prompt["user"]) // 4, output_tokens=len(out) // 4)
        self._account(r)
        return r


def make_backend(args) -> Backend:
    if args.backend == "mock":
        return MockBackend()
    if args.backend == "anthropic":
        return AnthropicBackend(model=args.model or "claude-opus-5-5", effort=args.effort,
                                use_fallbacks=not args.no_fallbacks)
    if args.backend == "openai_compat":
        p = PRESETS.get(args.preset or "", {})
        base_url = args.base_url or p.get("base_url")
        model = args.model or p.get("model")
        if not base_url or not model:
            raise LLMError("openai_compat için --preset veya --base-url ile --model gerekli")
        return OpenAICompatBackend(base_url=base_url, model=model,
                                   api_key_env=args.api_key_env or p.get("api_key_env", "OPENAI_API_KEY"),
                                   temperature=args.temperature, json_mode=not args.no_json_mode)
    raise LLMError(f"bilinmeyen arka uç: {args.backend}")


# ──────────────────────────────────────────────
# JSON ayıklama
# ──────────────────────────────────────────────
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str) -> Dict:
    """Model çıktısından ilk JSON nesnesini çıkarır (kod bloğu / ön-metin toleranslı)."""
    text = text.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise LLMError("çıktıda JSON bulunamadı")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError as e:
                    raise LLMError(f"geçersiz JSON: {e}") from e
    raise LLMError("JSON nesnesi kapanmadı")


def call_with_retry(backend: Backend, prompt: Dict[str, str], meta: Dict, attempts: int = 3) -> Dict:
    """complete + parse_json; ayrıştırma hatasında yeniden dener (ağ yeniden denemesi SDK'da)."""
    last = None
    for k in range(attempts):
        try:
            res = backend.complete(prompt, meta)
            return parse_json(res.text)
        except RefusalError:
            raise
        except LLMError as e:
            last = e
            time.sleep(0.5 * (k + 1))
    raise last
