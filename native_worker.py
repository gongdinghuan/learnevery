"""JSON-lines worker for the pinned llama.cpp b12894 Windows x64 C ABI.

The struct layouts match include/llama.h at ba16f3f8c. Keep the bundled DLLs
and these declarations together. stdout is reserved for replies to the GUI.
"""

import ctypes as C
import base64
import hashlib
import json
import os
from pathlib import Path
import sys


P = C.c_void_p
I = C.c_int32
U = C.c_uint32
F = C.c_float
B = C.c_bool
S = C.c_char_p
TOKENS = C.POINTER(I)
ROOT = Path(__file__).resolve().parent

# Memory and throughput knobs, measured on an 8 GB GPU (RTX 5060) with the bundled
# Q4_K_M chat and Q8_0 embedding models. Change them only with fresh numbers.
CHAT_CONTEXT = 4096      # prompt + answer tokens. 8192 cost 579 MiB more VRAM for identical output.
CHAT_PROMPT = 3072        # maximum prompt tokens, leaving CHAT_ANSWER room for the reply
CHAT_ANSWER = 1024        # maximum answer tokens
CHAT_BATCH = 512         # prompt-processing micro-batch. 2048/4096 used 1-2 GiB more and were not faster.
EMBED_CONTEXT = 2048     # tokens per embedding decode. 4096/8192 were slower and used more VRAM.
EMBED_SEQUENCES = 12      # passages per embedding decode. 24/32/48 were slower and used more VRAM.


def fields(kind, names):
    return [(name, kind) for name in names.split()]


class ModelParams(C.Structure):
    _fields_ = (fields(P, "devices tensor_buft_overrides")
                + fields(I, "n_gpu_layers split_mode load_mode lazy_mode main_gpu")
                + fields(P, "tensor_split progress_callback progress_callback_user_data kv_overrides")
                + fields(B, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"))


class ContextParams(C.Structure):
    _fields_ = (fields(U, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq")
                + fields(I, "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type")
                + fields(F, "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow")
                + fields(U, "yarn_orig_ctx") + fields(P, "cb_eval cb_eval_user_data")
                + fields(I, "type_k type_v") + fields(C.c_size_t, "moe_cache_size")
                + fields(F, "moe_cache_cpu_share") + fields(P, "abort_callback abort_callback_data")
                + fields(B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified")
                + fields(P, "samplers") + fields(C.c_size_t, "n_samplers") + fields(P, "ctx_other"))


class Batch(C.Structure):
    _fields_ = [("n_tokens", I), ("token", TOKENS), ("embd", C.POINTER(F)), ("pos", TOKENS),
                ("n_seq_id", TOKENS), ("seq_id", C.POINTER(TOKENS)), ("logits", C.POINTER(C.c_int8))]


class SamplerParams(C.Structure):
    _fields_ = fields(B, "no_perf")


def bind(lib, name, returns, *arguments):
    method = getattr(lib, name)
    method.argtypes = arguments
    method.restype = returns
    return method


GRAMMAR = r'''
root ::= "{" ws "\"claims\"" ws ":" ws "[" ws (claim (ws "," ws claim)*)? ws "]" ws "}"
claim ::= "{" ws "\"answer\"" ws ":" ws string ws "," ws "\"source\"" ws ":" ws [1-9] ws "," ws "\"quote\"" ws ":" ws string ws "}"
string ::= "\"" ([^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
hex ::= [0-9a-fA-F]
ws ::= [ \t\n\r]*
'''.strip().encode()


class Engine:
    def __init__(self, role, gpu_layers):
        folder = ROOT / "runtime" / "llama"
        with (folder / "llama.dll").open("rb") as dll:
            if hashlib.file_digest(dll, "sha256").hexdigest() != "9a58302d3d9a2c28d7494b737f51249cb221e4c1863bf089890a84535c1d1639":
                raise RuntimeError("推理库版本不匹配。请使用离线包中的 b12894 运行时。")
        self.dll_directory = os.add_dll_directory(str(folder))
        ggml = C.CDLL(str(folder / "ggml.dll"))
        bind(ggml, "ggml_backend_load_all_from_path", None, S)(os.fsencode(folder))
        lib = self.lib = C.CDLL(str(folder / "llama.dll"))
        signatures = {
            "backend_init": (None,), "backend_free": (None,),
            "model_default_params": (ModelParams,), "context_default_params": (ContextParams,),
            "model_load_from_file": (P, S, ModelParams), "model_free": (None, P),
            "init_from_model": (P, P, ContextParams), "free": (None, P), "model_get_vocab": (P, P),
            "model_n_embd_out": (I, P), "get_memory": (P, P), "memory_clear": (None, P, B),
            "tokenize": (I, P, S, I, TOKENS, I, B, B), "vocab_eos": (I, P),
            "batch_get_one": (Batch, TOKENS, I), "decode": (I, P, Batch),
            "batch_init": (Batch, I, I, I), "batch_free": (None, Batch),
            "get_embeddings_seq": (C.POINTER(F), P, I), "vocab_is_eog": (B, P, I),
            "token_to_piece": (I, P, I, P, I, I, B), "sampler_sample": (I, P, P, I),
            "sampler_chain_default_params": (SamplerParams,), "sampler_chain_init": (P, SamplerParams),
            "sampler_init_grammar": (P, P, S, S), "sampler_init_greedy": (P,),
            "sampler_chain_add": (None, P, P), "sampler_free": (None, P),
        }
        for name, signature in signatures.items():
            bind(lib, "llama_" + name, *signature)
        lib.llama_backend_init()
        self.model = self.ctx = None
        options = lib.llama_model_default_params()
        options.n_gpu_layers = gpu_layers
        self.model = lib.llama_model_load_from_file(os.fsencode(ROOT / "models" / (role + ".gguf")), options)
        if not self.model:
            raise RuntimeError("无法读取本地模型权重")
        context = lib.llama_context_default_params()
        if role == "embed":
            context.n_ctx, context.n_batch, context.n_ubatch = EMBED_CONTEXT, EMBED_CONTEXT, EMBED_CONTEXT
            context.embeddings = True
            context.pooling_type = 3  # LLAMA_POOLING_TYPE_LAST
            context.n_seq_max = EMBED_SEQUENCES
            context.kv_unified = True
        else:
            context.n_ctx = CHAT_CONTEXT
            context.n_batch = context.n_ubatch = CHAT_BATCH
        context.n_threads = context.n_threads_batch = min(8, os.cpu_count() or 1)
        self.ctx = lib.llama_init_from_model(self.model, context)
        if not self.ctx:
            raise RuntimeError("无法分配模型上下文")
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.dimension = lib.llama_model_n_embd_out(self.model)
        self.memory = lib.llama_get_memory(self.ctx)
        self.embedding_batch = lib.llama_batch_init(EMBED_CONTEXT, 0, 1) if role == "embed" else None

    def tokens(self, text, *, special):
        raw = text.encode()
        tokens = (I * (len(raw) + 16))()
        count = self.lib.llama_tokenize(self.vocab, raw, len(raw), tokens, len(tokens), True, special)
        if count < 0:
            raise ValueError("分词失败")
        return list(tokens[:count])

    def decode(self, tokens):
        array = (I * len(tokens))(*tokens)
        batch = self.lib.llama_batch_get_one(array, len(tokens))
        if self.lib.llama_decode(self.ctx, batch) != 0:
            raise RuntimeError("本机模型解码失败，请检查可用显存或缩短提问。")

    def embed(self, texts):
        raw = bytearray()
        sequences = []
        used = 0
        eos = self.lib.llama_vocab_eos(self.vocab)
        for text in texts:
            tokens = self.tokens(text, special=False)
            if not tokens or tokens[-1] != eos:
                tokens.append(eos)
            if len(tokens) > EMBED_CONTEXT:
                raise ValueError(f"查询超过 {EMBED_CONTEXT} 个词元，请缩短问题。")
            if used + len(tokens) > EMBED_CONTEXT or len(sequences) == EMBED_SEQUENCES:
                raw.extend(self._embed_batch(sequences))
                sequences, used = [], 0
            sequences.append(tokens)
            used += len(tokens)
        if sequences:
            raw.extend(self._embed_batch(sequences))
        return {"dimension": self.dimension, "f32": base64.b64encode(raw).decode("ascii")}

    def _embed_batch(self, sequences):
        # Each passage has its own positions and sequence ID, including its EOS.
        self.lib.llama_memory_clear(self.memory, False)
        batch = self.embedding_batch
        cursor = 0
        for seq, tokens in enumerate(sequences):
            for position, token in enumerate(tokens):
                batch.token[cursor] = token
                batch.pos[cursor] = position
                batch.n_seq_id[cursor] = 1
                batch.seq_id[cursor][0] = seq
                batch.logits[cursor] = 1
                cursor += 1
        batch.n_tokens = cursor
        if self.lib.llama_decode(self.ctx, batch) != 0:
            raise RuntimeError("批量生成文档向量失败。")
        raw = bytearray()
        for seq in range(len(sequences)):
            data = self.lib.llama_get_embeddings_seq(self.ctx, seq)
            if not data:
                raise RuntimeError("未产生文档向量。")
            raw.extend(C.string_at(data, self.dimension * C.sizeof(F)))
        return raw

    def chat(self, messages, max_tokens=CHAT_ANSWER, grammar=None):
        lib = self.lib
        # Qwen3-4B-Instruct-2507's ChatML template. Escape control tokens in document data.
        prompt = "".join("<|im_start|>" + msg["role"] + "\n" + msg["content"].replace("<|", "<｜")
                         + "<|im_end|>\n" for msg in messages) + "<|im_start|>assistant\n"
        tokens = self.tokens(prompt, special=True)
        if len(tokens) > CHAT_PROMPT:
            raise ValueError("提问和引用过长，请将问题拆开。")
        lib.llama_memory_clear(self.memory, False)
        for offset in range(0, len(tokens), CHAT_BATCH):
            self.decode(tokens[offset:offset + CHAT_BATCH])
        chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
        try:
            rules = grammar.encode() if isinstance(grammar, str) else (grammar or GRAMMAR)
            grammar_sampler = lib.llama_sampler_init_grammar(self.vocab, rules, b"root")
            if not grammar_sampler:
                raise RuntimeError("无法加载回答的 JSON 约束。")
            lib.llama_sampler_chain_add(chain, grammar_sampler)
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_greedy())
            output = bytearray()
            piece = C.create_string_buffer(1024)
            for _ in range(max(1, int(max_tokens))):
                token = lib.llama_sampler_sample(chain, self.ctx, -1)
                if lib.llama_vocab_is_eog(self.vocab, token):
                    break
                count = lib.llama_token_to_piece(self.vocab, token, piece, len(piece), 0, False)
                if count < 0:
                    piece = C.create_string_buffer(-count)
                    count = lib.llama_token_to_piece(self.vocab, token, piece, len(piece), 0, False)
                output.extend(piece.raw[:count])
                self.decode([token])
            return json.loads(output)
        finally:
            lib.llama_sampler_free(chain)

    def close(self):
        if self.embedding_batch is not None:
            self.lib.llama_batch_free(self.embedding_batch)
        if self.ctx:
            self.lib.llama_free(self.ctx)
        if self.model:
            self.lib.llama_model_free(self.model)
        self.lib.llama_backend_free()


def main():
    role = sys.argv[1]
    engine = Engine(role, int(sys.argv[2]))
    try:
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if isinstance(request, dict) and "payload" in request:
                    payload = request["payload"]
                    options = {key: request[key] for key in ("max_tokens", "grammar") if key in request}
                else:                      # older callers send the payload directly
                    payload, options = request, {}
                if role == "embed":
                    value = engine.embed(payload)
                else:
                    value = engine.chat(payload, **options)
                reply = {"value": value}
            except Exception as error:
                reply = {"error": str(error)}
            print(json.dumps(reply, ensure_ascii=True, allow_nan=False), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
