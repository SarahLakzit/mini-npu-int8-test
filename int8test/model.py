"""A minimal, readable SmolLM-135M (Llama architecture) forward pass.

Only what the INT8 experiment needs: RMSNorm, RoPE, grouped-query causal
attention, SwiGLU MLP, tied embeddings. No KV cache (sequences are tiny).
Everything is plain numpy so every step can be audited.
"""

import numpy as np

from .quantize import roundtrip


class Linear:
    """y = x @ W.T, optionally with INT8-roundtripped weights."""

    def __init__(self, weight, quantize=False):
        w = np.asarray(weight, dtype=np.float32)
        self.weight = roundtrip(w) if quantize else w

    def __call__(self, x):
        return x @ self.weight.T


def rmsnorm(x, weight, eps):
    x = x.astype(np.float32)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def apply_rope(x, positions, theta):
    """x: (T, heads, head_dim); Llama-style half-split rotary embedding."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) / half))
    angles = np.outer(np.asarray(positions, dtype=np.float32), inv_freq)
    cos = np.cos(angles)[:, None, :]  # (T, 1, half)
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin,
                           x2 * cos + x1 * sin], axis=-1)


class SmolLM:
    def __init__(self, store, config, quantize=False):
        self.config = config
        self.quantize = quantize
        eps = float(config["rms_norm_eps"])
        self.eps = eps
        self.n_layers = int(config["num_hidden_layers"])
        self.n_heads = int(config["num_attention_heads"])
        self.n_kv_heads = int(config["num_key_value_heads"])
        self.hidden = int(config["hidden_size"])
        self.head_dim = self.hidden // self.n_heads
        self.theta = float(config.get("rope_theta", 10000.0))

        embed = store.load("model.embed_tokens.weight")
        self.embed = Linear(embed, quantize=quantize)  # tied lm_head too
        self.final_norm = store.load("model.norm.weight").astype(np.float32)

        self.layers = []
        for i in range(self.n_layers):
            prefix = f"model.layers.{i}."
            self.layers.append({
                "q": Linear(store.load(prefix + "self_attn.q_proj.weight"), quantize),
                "k": Linear(store.load(prefix + "self_attn.k_proj.weight"), quantize),
                "v": Linear(store.load(prefix + "self_attn.v_proj.weight"), quantize),
                "o": Linear(store.load(prefix + "self_attn.o_proj.weight"), quantize),
                "gate": Linear(store.load(prefix + "mlp.gate_proj.weight"), quantize),
                "up": Linear(store.load(prefix + "mlp.up_proj.weight"), quantize),
                "down": Linear(store.load(prefix + "mlp.down_proj.weight"), quantize),
                "in_norm": store.load(prefix + "input_layernorm.weight").astype(np.float32),
                "post_norm": store.load(prefix + "post_attention_layernorm.weight").astype(np.float32),
            })

    def linear_weight_names(self):
        names = ["model.embed_tokens.weight (tied lm_head)"]
        for i in range(self.n_layers):
            for proj in ("self_attn.q_proj", "self_attn.k_proj",
                         "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                names.append(f"model.layers.{i}.{proj}.weight")
        return names

    def _attention(self, layer, x, positions):
        T = x.shape[0]
        q = layer["q"](x).reshape(T, self.n_heads, self.head_dim)
        k = layer["k"](x).reshape(T, self.n_kv_heads, self.head_dim)
        v = layer["v"](x).reshape(T, self.n_kv_heads, self.head_dim)
        q = apply_rope(q, positions, self.theta)
        k = apply_rope(k, positions, self.theta)
        # grouped-query: repeat each KV head for its share of query heads
        repeats = self.n_heads // self.n_kv_heads
        k = np.repeat(k, repeats, axis=1)
        v = np.repeat(v, repeats, axis=1)
        q = q.transpose(1, 0, 2)  # (H, T, D)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(self.head_dim, dtype=np.float32)
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(causal[None, :, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out = probs @ v  # (H, T, D)
        out = out.transpose(1, 0, 2).reshape(T, self.hidden)
        return layer["o"](out)

    def _mlp(self, layer, x):
        return layer["down"](_silu(layer["gate"](x)) * layer["up"](x))

    def hidden_states(self, token_ids, capture_linear_inputs=False):
        """Run the transformer. Returns final hidden states (T, hidden).

        If capture_linear_inputs is True, also returns a dict mapping
        "layers.{i}.{proj}" -> the FP32 input activations of that Linear.
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        T = ids.shape[0]
        positions = np.arange(T)
        embed_matrix = self.embed.weight  # (vocab, hidden)
        x = embed_matrix[ids].astype(np.float32)
        captured = {}
        for i, layer in enumerate(self.layers):
            h = rmsnorm(x, layer["in_norm"], self.eps)
            attn_out = self._attention_with_capture(layer, h, positions, i, captured,
                                                    capture_linear_inputs)
            x = x + attn_out
            h2 = rmsnorm(x, layer["post_norm"], self.eps)
            x = x + self._mlp_with_capture(layer, h2, i, captured,
                                           capture_linear_inputs)
        return x, captured

    def _attention_with_capture(self, layer, x, positions, index, captured, capture):
        if capture:
            captured[f"layers.{index}.q_proj.input"] = x.copy()
            captured[f"layers.{index}.k_proj.input"] = x.copy()
            captured[f"layers.{index}.v_proj.input"] = x.copy()
        # run attention while also capturing the o_proj input
        T = x.shape[0]
        q = layer["q"](x).reshape(T, self.n_heads, self.head_dim)
        k = layer["k"](x).reshape(T, self.n_kv_heads, self.head_dim)
        v = layer["v"](x).reshape(T, self.n_kv_heads, self.head_dim)
        q = apply_rope(q, positions, self.theta)
        k = apply_rope(k, positions, self.theta)
        repeats = self.n_heads // self.n_kv_heads
        k = np.repeat(k, repeats, axis=1)
        v = np.repeat(v, repeats, axis=1)
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(self.head_dim, dtype=np.float32)
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(causal[None, :, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out = probs @ v
        out = out.transpose(1, 0, 2).reshape(T, self.hidden)
        if capture:
            captured[f"layers.{index}.o_proj.input"] = out.copy()
        return layer["o"](out)

    def _mlp_with_capture(self, layer, x, index, captured, capture):
        if capture:
            captured[f"layers.{index}.gate_proj.input"] = x.copy()
            captured[f"layers.{index}.up_proj.input"] = x.copy()
        hidden = _silu(layer["gate"](x)) * layer["up"](x)
        if capture:
            captured[f"layers.{index}.down_proj.input"] = hidden.copy()
        return layer["down"](hidden)

    def logits(self, token_ids):
        x, _ = self.hidden_states(token_ids)
        h = rmsnorm(x, self.final_norm, self.eps)
        return self.embed(h)  # tied lm_head

    def greedy_generate(self, prompt_ids, steps):
        ids = list(int(t) for t in prompt_ids)
        for _ in range(steps):
            next_id = int(np.argmax(self.logits(ids)[-1]))
            ids.append(next_id)
        return ids


def _silu(x):
    return x / (1.0 + np.exp(-x))
