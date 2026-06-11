# SGLang AFD (Attention-FFN Disaggregation) 使用指南

## 概述

AFD（Attention-FFN Disaggregation）将 MoE 模型的推理拆分为两个独立进程：

- **ATTN 进程**：负责 Attention 计算、KV Cache 管理、调度
- **FFN 进程**：负责 MoE/FFN 专家计算

两个进程通过 NCCL P2P 通信交换隐状态张量，实现 Attention 和 FFN 的解耦部署。这种架构允许为 Attention 和 FFN 分配不同数量的 GPU，充分利用 MoE 模型中 Attention 计算量小、FFN 计算量大的特点。

## 适用模型

当前支持 MoE 架构的模型，例如：
- Qwen3-30B-A3B (Qwen3 MoE)
- DeepSeek-V2 系列

## 前置条件

- 至少 2 张 GPU（ATTN 和 FFN 各至少 1 张）
- GPU 之间支持 NCCL P2P 通信（同节点内 NVLink/PCIe）
- 已安装 SGLang 及其依赖

## 快速开始

以 Qwen3-30B-A3B 为例，使用 2 张 GPU 做 Attention、2 张 GPU 做 FFN：

### 1. 启动 FFN 服务（先启动）

```bash
CUDA_VISIBLE_DEVICES=6,7 python -m sglang.srt.afd.ffn_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 2 \
    --ep-size 2 \
    --afd-config '{
        "afd_role": "ffn",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "num_afd_stages": 2,
        "afd_extra_config": {"afd_size": "2a2f"}
    }'
```

### 2. 启动 ATTN 服务

```bash
CUDA_VISIBLE_DEVICES=4,5 python -m sglang.launch_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 2 \
    --disable-cuda-graph \
    --disable-overlap-schedule \
    --afd-config '{
        "afd_role": "attention",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "num_afd_stages": 2,
        "afd_extra_config": {"afd_size": "2a2f"}
    }'
```

> **注意**：FFN 服务需要先启动，因为 ATTN 侧初始化 P2P connector 时会与 FFN 侧建立 NCCL 连接。

### 3. 发送请求

ATTN 服务启动后，即可通过标准 OpenAI API 发送请求：

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3-30B-A3B-Thinking-2507",
        "messages": [{"role": "user", "content": "你好，请介绍一下自己"}],
        "max_tokens": 256
    }'
```

## `--afd-config` 参数说明

`--afd-config` 接受一个 JSON 字符串，包含以下字段：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `afd_role` | `"attention"` \| `"ffn"` | `"attention"` | 当前进程的角色 |
| `afd_connector` | `string` | `"p2pconnector"` | 通信连接器类型，可选 `"p2pconnector"`、`"dummy"` |
| `afd_host` | `string` | `"127.0.0.1"` | NCCL 通信地址（FFN 侧的 IP） |
| `afd_port` | `int` | `1239` | NCCL 通信端口 |
| `num_afd_stages` | `int` | `3` | 流水线 stage 数量 |
| `num_attention_servers` | `int` | `1` | Attention 服务实例数 |
| `num_ffn_servers` | `int` | `1` | FFN 服务实例数 |
| `afd_server_rank` | `int` | `0` | 当前服务的 rank |
| `afd_extra_config` | `dict` | `{}` | 额外配置，如 `{"afd_size": "2a2f"}` |

### `afd_extra_config.afd_size` 格式

`afd_size` 指定 ATTN 和 FFN 的 GPU 数量比例，格式为 `{attn_count}a{ffn_count}f`：

| 配置 | 含义 |
|------|------|
| `"2a2f"` | 2 张 ATTN GPU + 2 张 FFN GPU（对称） |
| `"4a4f"` | 4 张 ATTN GPU + 4 张 FFN GPU（对称） |
| `"4a2f"` | 4 张 ATTN GPU + 2 张 FFN GPU（非对称，每个 FFN rank 对应 2 个 ATTN rank） |

## 更多部署示例

### 示例 1：单机 1A1F（最小配置）

适合调试和功能验证。

**FFN 服务**：
```bash
CUDA_VISIBLE_DEVICES=1 python -m sglang.srt.afd.ffn_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --afd-config '{
        "afd_role": "ffn",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "afd_extra_config": {"afd_size": "1a1f"}
    }'
```

**ATTN 服务**：
```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --disable-cuda-graph \
    --disable-overlap-schedule \
    --afd-config '{
        "afd_role": "attention",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "afd_extra_config": {"afd_size": "1a1f"}
    }'
```

### 示例 2：4A2F 非对称配置

Attention 使用 4 张 GPU，FFN 使用 2 张 GPU 并开启 Expert Parallelism。

**FFN 服务**：
```bash
CUDA_VISIBLE_DEVICES=4,5 python -m sglang.srt.afd.ffn_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 2 \
    --ep-size 2 \
    --afd-config '{
        "afd_role": "ffn",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "num_afd_stages": 2,
        "afd_extra_config": {"afd_size": "4a2f"}
    }'
```

**ATTN 服务**：
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m sglang.launch_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 4 \
    --disable-cuda-graph \
    --disable-overlap-schedule \
    --afd-config '{
        "afd_role": "attention",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "num_afd_stages": 2,
        "afd_extra_config": {"afd_size": "4a2f"}
    }'
```

### 示例 3：FFN 侧启用 CUDA Graph

FFN 侧支持 CUDA Graph 加速（ATTN 侧不支持）。不传 `--disable-cuda-graph` 即默认开启：

```bash
CUDA_VISIBLE_DEVICES=6,7 python -m sglang.srt.afd.ffn_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 2 \
    --ep-size 2 \
    --afd-config '{
        "afd_role": "ffn",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "afd_extra_config": {"afd_size": "2a2f"}
    }'
```

如需禁用 CUDA Graph（调试用）：

```bash
CUDA_VISIBLE_DEVICES=6,7 python -m sglang.srt.afd.ffn_server \
    --model-path /data/models/Qwen3-30B-A3B-Thinking-2507 \
    --tp-size 2 \
    --ep-size 2 \
    --disable-cuda-graph \
    --afd-config '{
        "afd_role": "ffn",
        "afd_connector": "p2pconnector",
        "afd_host": "127.0.0.1",
        "afd_port": 29500,
        "afd_extra_config": {"afd_size": "2a2f"}
    }'
```

## 约束与限制

| 约束 | 说明 |
|------|------|
| ATTN 侧必须 `--disable-cuda-graph` | Attention 的动态 shape 不兼容 CUDA Graph |
| ATTN 侧必须 `--disable-overlap-schedule` | 重叠调度与 AFD 的 P2P 同步冲突 |
| 仅支持单节点 | `--nnodes` 必须为 1 |
| 不支持 Pipeline Parallelism | `--pp-size` 必须为 1 |
| ATTN 侧 TP > 1 自动启用 DP | ATTN 侧 `--tp-size > 1` 时自动设置 `dp_size=tp_size` 并启用 DP Attention，每个 GPU 独立运行完整 attention |
| 不兼容 MoE A2A | `--moe-a2a-backend` 必须为 `none`（默认） |
| 不兼容 Two Batch Overlap | `--enable-two-batch-overlap` 不可启用 |
| 两侧 `afd_host` 和 `afd_port` 必须一致 | ATTN 和 FFN 通过该地址建立 NCCL 连接 |
| 两侧 `afd_size` 必须一致 | 决定 NCCL 进程组拓扑 |

## 架构说明

```
┌─────────────────────────────┐     NCCL P2P      ┌──────────────────────────┐
│        ATTN 进程             │ ◄──────────────► │       FFN 进程            │
│                             │                    │                          │
│  ┌─ Layer 0 ──────────────┐ │                    │  ┌─ Layer 0 ───────────┐ │
│  │ Attention + LayerNorm  │─┼── send hidden ──►  │  │ MoE Expert 计算     │ │
│  │ postprocess_layer() ◄──┼─┼── recv ffn_out ──  │  │ (Router + Experts)  │ │
│  └────────────────────────┘ │                    │  └─────────────────────┘ │
│                             │                    │                          │
│  ┌─ Layer 1 ──────────────┐ │                    │  ┌─ Layer 1 ───────────┐ │
│  │ Attention + LayerNorm  │─┼── send hidden ──►  │  │ MoE Expert 计算     │ │
│  │ postprocess_layer() ◄──┼─┼── recv ffn_out ──  │  │ (Router + Experts)  │ │
│  └────────────────────────┘ │                    │  └─────────────────────┘ │
│         ...                 │                    │         ...              │
│                             │                    │                          │
│  LM Head → 输出 token       │                    │                          │
└─────────────────────────────┘                    └──────────────────────────┘
```

每一层的流程：
1. ATTN 侧执行 `forward_attn_only()`：Self-Attention + post_attention_layernorm
2. ATTN 侧通过 NCCL 发送 post-layernorm 的 hidden_states 给 FFN
3. FFN 侧执行 `compute_ffn_output()`：MoE 路由 + 专家计算
4. FFN 侧通过 NCCL 返回 FFN 输出给 ATTN
5. ATTN 侧执行 `postprocess_layer()`：残差连接

## 故障排查

### FFN 服务连接超时

确认 ATTN 和 FFN 的 `afd_host`、`afd_port` 一致，且 FFN 服务先于 ATTN 服务启动。

### ATTN 侧断言失败：`Cuda graph is not supported for AFD attention side`

ATTN 侧必须加 `--disable-cuda-graph` 参数。

### FFN 侧权重加载失败

确认 `--model-path` 指向正确的模型路径，且 FFN 进程有访问权限。FFN 会加载完整模型权重（仅使用 MLP 部分）。

### NCCL 通信错误

检查 `CUDA_VISIBLE_DEVICES` 是否正确设置，确保 ATTN 和 FFN 使用不同的 GPU。
