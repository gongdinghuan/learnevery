# 离线包第三方组件

模型以原始 GGUF 文件分发，包内改名用于程序定位。SHA-256 用于开发者在重新组装时核对版本。

| 文件 | 来源 | SHA-256 |
| --- | --- | --- |
| models/chat.gguf | [Qwen3-4B-Instruct-2507 Q4_K_M，Unsloth 量化](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) | 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597 |
| models/embed.gguf | [Qwen3-Embedding-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/blob/main/Qwen3-Embedding-0.6B-Q8_0.gguf) | 06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439 |
| Windows x64 CUDA 13.5 llama.cpp ZIP | [ggml-org，b12894](https://github.com/ggml-org/llama.cpp/releases/tag/b12894) | a8fdf61ce0a9db79844be792d74a1e660f19dcffa6cd1a0d1140637e89e1c170 |
| Windows x64 CUDA 13.5 runtime ZIP | [ggml-org，b12894](https://github.com/ggml-org/llama.cpp/releases/tag/b12894) | c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba |

两份 Qwen 模型均附 Apache License 2.0。llama.cpp 使用 MIT 许可。程序通过该构建的 C 接口加载原生库，其结构体定义对应提交 ba16f3f8c。程序目录中的 CUDA、cuBLAS 组件由 NVIDIA 发布。相关许可附在 licenses 目录，OpenMP 许可随 DLL 分发。

Python 3.12.13 Windows x64 可携带运行时含 Tcl/Tk。Python 许可在 runtime/python/LICENSE.txt。NumPy 2.3.5（含 OpenBLAS）及 pypdf 6.21.4 的许可保存在各自的 dist-info 目录。

向量检索索引使用 faiss-cpu 1.16.0（Meta Platforms, Inc.，MIT 许可；Windows x64 轮子来自 PyPI），其运行依赖 packaging 26.4（Apache-2.0 / BSD-2-Clause 双许可）。两者的许可见 runtime/python/Lib/site-packages 下各自的 dist-info 目录。faiss 只处理内存中的向量，不读取文档内容，也不访问网络。
