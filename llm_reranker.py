"""
Re-ranking engine supporting both:
1. Dense semantic embedding re-ranking (`semantic_zero_shot`, default `all-MiniLM-L6-v2`)
   — a Sentence-BERT bi-encoder, NOT a generative LLM.
2. Generative LLM re-ranking (`openai`, `gemini`, `huggingface`).
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


class LLMReranker:
    """
    Candidate re-ranker for recommendation pipelines.

    Note on terminology:
    - `mode="semantic_zero_shot"` uses a Sentence-BERT embedding model (e.g.,
      `all-MiniLM-L6-v2`) to score candidates by cosine similarity against the
      user's textual profile. This is dense semantic re-ranking, not a generative LLM.
    - `mode="openai" | "gemini" | "huggingface"` uses a generative LLM to
      listwise re-rank candidates.
    """

    DEFAULT_MODELS = {
        "semantic_zero_shot": "all-MiniLM-L6-v2",
        "openai": "gpt-4o-mini",
        "gemini": "gemini-2.0-flash",
        "huggingface": "Qwen/Qwen2.5-0.5B-Instruct",
    }

    def __init__(self, mode: str = "semantic_zero_shot", model_name: Optional[str] = None):
        valid_modes = set(self.DEFAULT_MODELS.keys())
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(valid_modes)}.")

        self.mode = mode
        # If caller passed the semantic default model name while choosing a generative mode,
        # substitute the appropriate default generative model.
        if not model_name or (mode != "semantic_zero_shot" and model_name == "all-MiniLM-L6-v2"):
            self.model_name = self.DEFAULT_MODELS[mode]
        else:
            self.model_name = model_name

        self.is_generative_llm = mode != "semantic_zero_shot"
        self.embedder = None
        self.tokenizer = None
        self.hf_model = None
        self.device = "cpu"

        if self.mode == "semantic_zero_shot":
            from sentence_transformers import SentenceTransformer

            print(f"🔎 Loading Sentence-BERT embedding model for semantic re-ranking: {self.model_name}")
            self.embedder = SentenceTransformer(self.model_name)
        elif self.mode == "openai":
            self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not self.api_key:
                raise EnvironmentError("OPENAI_API_KEY environment variable is required for --llm-mode openai.")
            print(f"🤖 Initialized OpenAI generative LLM re-ranker: {self.model_name}")
        elif self.mode == "gemini":
            self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not self.api_key:
                raise EnvironmentError("GEMINI_API_KEY environment variable is required for --llm-mode gemini.")
            print(f"🤖 Initialized Google Gemini generative LLM re-ranker: {self.model_name}")
        elif self.mode == "huggingface":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

            print(f"🤖 Loading local HuggingFace LLM re-ranker ({self.model_name}) on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.hf_model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)
            self.hf_model.eval()

    @property
    def strategy_label(self) -> str:
        """Accurate human-readable label distinguishing semantic vs generative re-ranking."""
        if self.mode == "semantic_zero_shot":
            return f"Semantic Re-rank ({self.model_name})"
        return f"LLM Re-rank ({self.model_name})"

    def rerank(
        self,
        user_profile: str,
        candidates: Sequence[Dict],
        top_k: int = 10,
        item_emb_cache: Optional[Dict] = None,
    ) -> List:
        """
        Re-ranks `candidates` (list of `{'id': item_id, 'text': item_text}`)
        and returns a list of up to `top_k` item IDs.
        """
        if not candidates:
            return []

        if self.mode == "semantic_zero_shot":
            return self._rerank_semantic(user_profile, candidates, top_k=top_k, item_emb_cache=item_emb_cache)
        if self.mode == "openai":
            return self._rerank_openai(user_profile, candidates, top_k=top_k)
        if self.mode == "gemini":
            return self._rerank_gemini(user_profile, candidates, top_k=top_k)
        if self.mode == "huggingface":
            return self._rerank_huggingface(user_profile, candidates, top_k=top_k)

        return [c["id"] for c in candidates[:top_k]]

    # ──────────────────────────────────────────────────────────────────────
    # 1. DENSE SEMANTIC RE-RANKING (Sentence-BERT Cosine Similarity)
    # ──────────────────────────────────────────────────────────────────────
    def _rerank_semantic(
        self,
        user_profile: str,
        candidates: Sequence[Dict],
        top_k: int = 10,
        item_emb_cache: Optional[Dict] = None,
    ) -> List:
        user_emb = self.embedder.encode(
            user_profile,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        if user_emb.dim() == 1:
            user_emb = user_emb.unsqueeze(0)

        cand_embs = []
        missing_indices = []
        missing_texts = []

        for idx, cand in enumerate(candidates):
            cid = cand["id"]
            if item_emb_cache is not None and cid in item_emb_cache:
                cand_embs.append(item_emb_cache[cid])
            else:
                cand_embs.append(None)
                missing_indices.append(idx)
                missing_texts.append(cand["text"])

        if missing_texts:
            encoded_missing = self.embedder.encode(
                missing_texts,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            for idx, emb in zip(missing_indices, encoded_missing):
                cand_embs[idx] = emb

        cand_matrix = torch.stack([e.to(user_emb.device) for e in cand_embs], dim=0)
        scores = F.cosine_similarity(user_emb, cand_matrix, dim=-1)
        ranked_positions = torch.argsort(scores, descending=True).tolist()
        return [candidates[pos]["id"] for pos in ranked_positions[:top_k]]

    # ──────────────────────────────────────────────────────────────────────
    # 2. GENERATIVE LLM LISTWISE PROMPTING & RESPONSE PARSING
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _build_prompt(user_profile: str, candidates: Sequence[Dict], top_k: int) -> str:
        lines = [
            "You are a recommendation re-ranking engine.",
            "Given a user's preference profile and a numbered list of candidate items,",
            f"select and rank the top {top_k} most relevant candidates in descending order of relevance.",
            "Return ONLY a JSON array of 1-based candidate numbers (for example: [4, 1, 9, ...]).",
            "",
            f"User Profile:\n{user_profile}",
            "",
            "Candidate Items:",
        ]
        for idx, cand in enumerate(candidates, start=1):
            text = str(cand["text"]).replace("\n", " ").strip()[:240]
            lines.append(f"{idx}. {text}")
        lines.append("")
        lines.append(f"Top {top_k} ranked candidate numbers as JSON array:")
        return "\n".join(lines)

    @staticmethod
    def _parse_ranked_indices(raw_text: str, candidates: Sequence[Dict], top_k: int) -> List:
        n = len(candidates)
        chosen: List[int] = []
        seen = set()

        # First try extracting a JSON array of integers
        match = re.search(r"\[[\s\d,]+\]", raw_text)
        nums: List[int] = []
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    nums = [int(x) for x in parsed if isinstance(x, int) or str(x).isdigit()]
            except (ValueError, TypeError):
                nums = []

        # Fallback: extract integers in order of appearance
        if not nums:
            nums = [int(tok) for tok in re.findall(r"\b\d+\b", raw_text)]

        for one_based in nums:
            zero_based = one_based - 1
            if 0 <= zero_based < n and zero_based not in seen:
                seen.add(zero_based)
                chosen.append(candidates[zero_based]["id"])
                if len(chosen) >= top_k:
                    break

        # Pad with remaining base-model candidate order if LLM returned fewer than top_k
        if len(chosen) < top_k:
            for idx, cand in enumerate(candidates):
                if idx not in seen:
                    chosen.append(cand["id"])
                    if len(chosen) >= top_k:
                        break

        return chosen

    def _rerank_openai(self, user_profile: str, candidates: Sequence[Dict], top_k: int = 10) -> List:
        prompt = self._build_prompt(user_profile, candidates, top_k)
        payload = json.dumps({
            "model": self.model_name,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": "You re-rank recommendation candidates accurately and output only a JSON array of candidate numbers."},
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return self._parse_ranked_indices(content, candidates, top_k)
        except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
            print(f"⚠️ OpenAI re-rank request failed ({exc}); falling back to base candidate order.")
            return [c["id"] for c in candidates[:top_k]]

    def _rerank_gemini(self, user_profile: str, candidates: Sequence[Dict], top_k: int = 10) -> List:
        prompt = self._build_prompt(user_profile, candidates, top_k)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["candidates"][0]["content"]["parts"][0]["text"]
            return self._parse_ranked_indices(content, candidates, top_k)
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            print(f"⚠️ Gemini re-rank request failed ({exc}); falling back to base candidate order.")
            return [c["id"] for c in candidates[:top_k]]

    def _rerank_huggingface(self, user_profile: str, candidates: Sequence[Dict], top_k: int = 10) -> List:
        prompt = self._build_prompt(user_profile, candidates, top_k)
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            input_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = prompt

        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=3072).to(self.device)
        with torch.no_grad():
            output_ids = self.hf_model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        content = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return self._parse_ranked_indices(content, candidates, top_k)
