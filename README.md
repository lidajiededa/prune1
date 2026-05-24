# Qwen3-30B-A3B 结构化剪枝与全量知识蒸馏流程

本项目提供一套面向 `Qwen/Qwen3-30B-A3B` 的端到端流程：

1. 使用校准集评估每个候选 decoder layer span 的冗余度。
2. 从原始 `Qwen3-30B-A3B` 中结构化剪掉 8 个完整 decoder block。
3. 使用剪枝前模型作为 teacher，离线生成 top-k logits 蒸馏缓存。
4. 在 8 卡 Ascend 910B NPU 上对剪枝后 student 做全量参数知识蒸馏，恢复精度。

核心思想是**整层剪枝 + 离线 top-k 知识蒸馏**。训练阶段只加载剪枝后的 student，不同时加载 teacher 和 student，因此比在线蒸馏更不容易 OOM。

## 环境准备

Ascend 910B 机器需要先安装匹配版本的 CANN、`torch-npu`、PyTorch、Transformers。然后在本项目目录执行：

```bash
pip install -e .
```

建议运行前设置 8 卡：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_CONNECT_TIMEOUT=7200
export TOKENIZERS_PARALLELISM=false
```

### NPU 环境自检

正式跑 30B 前，先做 8 卡 NPU/HCCL 自检：

```bash
bash scripts/check_npu_8npu.sh
```

如果还要检查 vLLM/vLLM-Ascend 是否可 import：

```bash
CHECK_VLLM=1 bash scripts/check_npu_8npu.sh
```

期望每个 rank 输出里包含：

```json
{
  "npu_available": true,
  "npu_device_count": 8,
  "checks": {
    "torch_npu_import": "ok",
    "npu_basic_tensor": "ok",
    "hccl_process_group": "ok"
  },
  "status": "ok"
}
```

如果这里失败，先不要跑剪枝或蒸馏；优先检查 CANN、`torch-npu`、HCCL 网络和 `ASCEND_RT_VISIBLE_DEVICES`。

### 建议的真机 smoke test 顺序

1. NPU/HCCL 自检：

```bash
bash scripts/check_npu_8npu.sh
```

2. 小样本剪枝 smoke test：

```bash
python -m qwen_pruner.cli \
  --model Qwen/Qwen3-30B-A3B \
  --calibration-file data/calib.jsonl \
  --output output/prune-smoke \
  --method contiguous \
  --prune-count 1 \
  --max-samples 2 \
  --seq-len 256 \
  --device npu \
  --device-map auto \
  --dtype bf16 \
  --trust-remote-code
```

3. 小样本 cache smoke test：

```bash
MAX_SAMPLES=4 SEQ_LEN=256 TOP_K=8 \
bash scripts/build_kd_cache_8npu.sh \
  Qwen/Qwen3-30B-A3B \
  data/sft.jsonl \
  output/kd-cache-smoke
```

4. cache 校验：

```bash
python -m qwen_pruner.distill.validate_topk_cache \
  --cache-dir output/kd-cache-smoke \
  --max-files -1
```

5. 训练 smoke test：

```bash
NUM_EPOCHS=1 \
GRADIENT_ACCUMULATION_STEPS=2 \
SAVE_STEPS=1 \
bash scripts/train_kd_8npu.sh \
  output/prune-smoke \
  output/kd-cache-smoke \
  output/kd-train-smoke
```

这些 smoke test 都通过后，再放大到正式的 `SEQ_LEN=2048`、`TOP_K=64`、剪 8 层和 50k 蒸馏数据。

## 数据集格式

剪枝校准和知识蒸馏都可以使用 JSONL/JSON/CSV/TXT。推荐使用 JSONL，每一行是一条样本。

### 推荐格式：messages

适合指令微调和对话场景。脚本会调用 tokenizer 的 chat template，把 messages 转成 Qwen3 的真实训练文本。

```jsonl
{"messages":[{"role":"user","content":"介绍一下结构化剪枝的主要思路。"},{"role":"assistant","content":"结构化剪枝会移除完整的网络结构，例如层、注意力头或 FFN 通道..."}]}
{"messages":[{"role":"system","content":"你是一个严谨的助手。"},{"role":"user","content":"给出一段 NPU 部署建议。"},{"role":"assistant","content":"建议优先使用 BF16，并控制序列长度..."}]}
```

支持的 role 包括 `system`、`user`、`assistant`。也兼容部分常见旧字段，例如 `from/value`、`human/gpt`。

### 简单文本格式：text

适合纯语言建模或已经拼好的 prompt-response 文本。

```jsonl
{"text":"用户：请解释 MoE 模型的 active parameters。\n助手：MoE 模型每个 token 只激活部分专家..."}
{"text":"Qwen3-30B-A3B 结构化剪枝流程包括校准、裁层、蒸馏和评估。"}
```

### prompt/response 格式

脚本也支持把 `prompt`/`instruction`/`question` 和 `response`/`answer`/`output` 拼接起来。

```jsonl
{"prompt":"为什么要用离线知识蒸馏？","response":"因为 30B teacher 和 student 同时训练会显著增加显存压力..."}
{"instruction":"写一个模型部署检查清单。","output":"1. 检查 CANN 和 torch-npu 版本..."}
```

### 蒸馏数据建议

蒸馏数据应尽量贴近最终部署流量。建议：

- 至少准备几万条高质量样本，领域越窄越要贴近真实请求。
- `messages` 中最好包含 assistant 答案，因为当前脚本默认对整段文本做 next-token 蒸馏。
- 如果显存紧张，先用 `SEQ_LEN=2048`；长上下文场景再逐步升到 4096。
- 同一份 `data/sft.jsonl` 可以同时用于剪枝校准和蒸馏缓存构建，但校准只需要较少样本。

## 第 1 步：准备校准集

校准集用于选择要剪掉的 8 层。它不需要很大，建议从训练/业务数据中抽取 128 到 512 条。

示例路径：

```bash
data/calib.jsonl
```

## 第 2 步：剪掉 Qwen3-30B-A3B 的 8 层

本项目现在支持 4 种选层方法：

| 方法 | 思路 | 适用场景 |
| --- | --- | --- |
| `contiguous` | LaCo 风格，选择前后隐藏态最相似的连续层段 | 快速预筛，开销小 |
| `block_influence` | ShortGPT 风格，按单层输入/输出 Block Influence 选择冗余层 | 快速非连续裁层对比 |
| `loss_delta_span` | Bonsai 风格 forward-only 扰动评估，删除候选层段后看校准 CE loss | 校准集答案质量高，想直接优化 next-token loss |
| `kl_delta_span` | teacher-output preservation，删除候选层段后看剪枝 student 与原 teacher top-k logits 的 KL 偏移 | 推荐最终剪 8 层使用，和后续知识蒸馏目标一致 |

对于 `Qwen3-30B-A3B` 剪 8 层，推荐优先使用 `kl_delta_span`。它比隐藏态相似度更慢，但更贴近最终目标：删掉一段层之后，模型输出分布尽量接近剪枝前 teacher。

```bash
python -m qwen_pruner.cli \
  --model Qwen/Qwen3-30B-A3B \
  --calibration-file data/calib.jsonl \
  --output output/qwen3-30b-a3b-pruned-40l \
  --method kl_delta_span \
  --prune-count 8 \
  --protect-first 1 \
  --protect-last 1 \
  --max-samples 256 \
  --seq-len 2048 \
  --selection-top-k 64 \
  --selection-temperature 2.0 \
  --device npu \
  --device-map auto \
  --dtype bf16 \
  --trust-remote-code
```

如果想先快速试跑，可以把 `--method kl_delta_span` 换成 `--method contiguous`，确认流程没问题后再用 `kl_delta_span` 做最终选层。

输出目录 `output/qwen3-30b-a3b-pruned-40l` 是 Hugging Face 兼容格式，并包含：

```text
prune_report.json
```

其中会记录：

- 剪枝前层数
- 剪枝后层数
- 被剪掉的 layer id
- 保留的 layer id
- 参数减少比例
- 剪枝后 `config.json` 与 safetensors 权重层号一致性校验结果

如果你想手动指定剪掉哪些层，可以跳过自动评分：

```bash
python -m qwen_pruner.cli \
  --model Qwen/Qwen3-30B-A3B \
  --output output/qwen3-30b-a3b-pruned-manual \
  --layers-to-remove 20,21,22,23,24,25,26,27 \
  --device npu \
  --device-map auto \
  --dtype bf16 \
  --trust-remote-code
```

### vLLM 兼容性校验

剪枝脚本会保留原模型的 `model_type`、`architectures`、tokenizer、MoE 参数等字段，只更新与层数相关的字段，例如：

- `num_hidden_layers`
- `layer_types`
- `mlp_only_layers`
- `max_window_layers`

保存时，`model.layers` 会被重新编号为连续的 `0..39`。也就是说，剪枝 8 层后的目录应该满足：

```text
config.json: num_hidden_layers = 40
safetensors: model.layers.0.* ... model.layers.39.*
```

剪枝完成后可以显式运行一次结构校验：

```bash
python -m qwen_pruner.validate_pruned_model \
  --model-dir output/qwen3-30b-a3b-pruned-40l
```

期望输出中包含：

```json
{
  "num_hidden_layers": 40,
  "layer_ids_in_weights": [0, 1, 2, "...", 39],
  "status": "ok"
}
```

如果你的剪枝前模型可以被 vLLM 拉起，剪枝后模型在同一 vLLM 版本下也应该能按 Hugging Face 本地模型目录加载。vLLM 官方文档说明，vLLM 会加载 Hugging Face 兼容模型，并根据 `config.json` 中的 `architectures` 字段匹配已注册实现；本项目不会修改这个字段。

可以先做一个 vLLM smoke test：

```bash
vllm serve output/qwen3-30b-a3b-pruned-40l \
  --served-model-name qwen3-30b-a3b-pruned-40l \
  --tensor-parallel-size 8 \
  --max-model-len 2048 \
  --trust-remote-code
```

或者用 Python 离线加载测试：

```bash
python - <<'PY'
from vllm import LLM, SamplingParams

llm = LLM(
    model="output/qwen3-30b-a3b-pruned-40l",
    tensor_parallel_size=8,
    max_model_len=2048,
    trust_remote_code=True,
)
outputs = llm.generate(["请用一句话介绍结构化剪枝。"], SamplingParams(max_tokens=32))
print(outputs[0].outputs[0].text)
PY
```

如果 vLLM 报 layer 权重缺失、unexpected layer id 或 `num_hidden_layers` 不一致，先运行上面的 `validate_pruned_model`；如果校验为 `ok`，问题通常来自 vLLM 版本、Ascend vLLM 后端、量化格式或启动参数，而不是剪枝后目录结构。

## 第 3 步：用剪枝前 teacher 生成蒸馏缓存

这一步只加载原始未剪枝模型 `Qwen/Qwen3-30B-A3B`，对蒸馏数据生成 top-k teacher logits。默认 `TOP_K=64`，可以显著降低缓存大小和训练时显存占用。

```bash
MAX_SAMPLES=50000 \
SEQ_LEN=2048 \
TOP_K=64 \
TEMPERATURE=2.0 \
bash scripts/build_kd_cache_8npu.sh \
  Qwen/Qwen3-30B-A3B \
  data/sft.jsonl \
  output/kd-cache-qwen3-30b-a3b-top64
```

缓存目录结构示例：

```text
output/kd-cache-qwen3-30b-a3b-top64/
  metadata.json
  samples/
    sample_00_00000000.pt
    sample_00_00000001.pt
    ...
```

注意：

- 生成缓存阶段是 teacher forward，不更新参数。
- `--device-map auto` 会尝试把 30B-A3B teacher 分布到可见 NPU。
- 如果缓存构建速度不够，可以分多份数据或用 `--rank-index/--rank-count` 手动并行生成不同切片。
- cache 脚本默认拒绝写入已有 `.pt` 样本的目录，避免新旧参数混在一起；如需断点续跑，显式设置 `RESUME_CACHE=1`。

### 8 卡切成两个实例并行构建缓存

如果单个 teacher 实例没有吃满 8 张卡，或者 `device_map auto` 的流水效率一般，可以把 8 张 910B 切成两个 4 卡实例并行生成缓存：

```bash
MAX_SAMPLES=50000 \
SEQ_LEN=2048 \
TOP_K=64 \
TEMPERATURE=2.0 \
CACHE_SHARDS=2 \
CARD_GROUPS='0,1,2,3;4,5,6,7' \
bash scripts/build_kd_cache_parallel_8npu.sh \
  Qwen/Qwen3-30B-A3B \
  data/sft.jsonl \
  output/kd-cache-qwen3-30b-a3b-top64
```

这个脚本会启动两个后台进程：

- shard 0 使用 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`
- shard 1 使用 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`

两个 shard 会写入同一个 `samples/` 目录，文件名会带 shard id 和全局样本 id，例如：

```text
sample_00_00000000.pt
sample_01_00000001.pt
sample_00_00000002.pt
sample_01_00000003.pt
```

所有 shard 完成后，脚本会统一生成：

```text
metadata.json
cache_summary.json
logs/shard_0.log
logs/shard_1.log
```

注意：

- `MAX_SAMPLES=50000` 表示全局最多处理前 5 万条样本，不是每个 shard 各 5 万条。
- 两个实例各自加载一份 teacher，因此每个 4 卡组都要能放下 `Qwen3-30B-A3B` teacher。
- 如果 4 卡放不下或 OOM，就改回 `scripts/build_kd_cache_8npu.sh` 单实例 8 卡。
- 如果想开 4 个实例，每个实例 2 卡，可以设置：

```bash
CACHE_SHARDS=4 \
CARD_GROUPS='0,1;2,3;4,5;6,7' \
bash scripts/build_kd_cache_parallel_8npu.sh ...
```

但 30B-A3B teacher 通常不建议少于 4 卡一个实例，除非你使用更低精度 checkpoint 或确认显存充足。

### 当前离线缓存实现原理

默认脚本 `scripts/build_kd_cache_8npu.sh` 使用 Transformers 直接加载 teacher：

```text
AutoModelForCausalLM.from_pretrained(...)
teacher(**encoded, use_cache=False).logits
torch.topk(logits[:, :-1, :], k=TOP_K)
```

每条样本会保存为一个 `.pt` 文件，字段包括：

```text
input_ids      int32   [SEQ_LEN]
attention_mask uint8   [SEQ_LEN]
labels         int64   [SEQ_LEN]
topk_indices   int32   [SEQ_LEN - 1, TOP_K]
topk_logits    fp16    [SEQ_LEN - 1, TOP_K]
kd_mask        bool    [SEQ_LEN - 1]
```

后续训练只读取这些 top-k teacher 信息，不再加载 teacher。

### 使用 vLLM-Ascend 构建缓存

如果你的环境已经能用 vLLM-Ascend 拉起剪枝前 teacher，也可以用 vLLM prompt logprobs 来构建同样格式的蒸馏缓存：

```bash
MAX_SAMPLES=50000 \
SEQ_LEN=2048 \
TOP_K=64 \
VLLM_BATCH_SIZE=8 \
TENSOR_PARALLEL_SIZE=8 \
bash scripts/build_kd_cache_vllm_ascend_8npu.sh \
  Qwen/Qwen3-30B-A3B \
  data/sft.jsonl \
  output/kd-cache-qwen3-30b-a3b-top64-vllm
```

vLLM 返回的是 prompt token 的 top logprobs，不是 raw logits。对当前 top-k KL 蒸馏来说可以直接使用，因为同一 token position 的 `log_softmax` 常数项在 top-k 内重新 softmax 时会抵消。训练脚本不需要修改，仍然读取同样的 cache 格式。

构建完成后同样先校验：

```bash
python -m qwen_pruner.distill.validate_topk_cache \
  --cache-dir output/kd-cache-qwen3-30b-a3b-top64-vllm \
  --max-files 128
```

注意：

- 需要 vLLM/vLLM-Ascend 版本支持 `prompt_logprobs`。
- `prompt_logprobs` 对齐的是 prompt 中第 `i` 个 token 在前文条件下的 logprob；脚本会转换为 `[SEQ_LEN - 1, TOP_K]` 的 next-token 蒸馏格式。
- 如果 vLLM-Ascend 的某个版本不支持 prompt logprobs，脚本会在 `llm.generate` 阶段失败；这时回退到 Transformers cache builder。
- vLLM 路径更适合 teacher inference 已经被 vLLM 优化得很好的环境；如果 prompt logprobs 后端实现较慢，速度未必一定快于 Transformers。

### 训练前校验缓存

正式蒸馏前建议先校验 cache，确认 `metadata.json`、样本数量和 tensor shape 一致：

```bash
python -m qwen_pruner.distill.validate_topk_cache \
  --cache-dir output/kd-cache-qwen3-30b-a3b-top64 \
  --max-files 128
```

输出 `status: ok` 后再启动训练。若想完整扫描全部缓存文件，可以使用：

```bash
python -m qwen_pruner.distill.validate_topk_cache \
  --cache-dir output/kd-cache-qwen3-30b-a3b-top64 \
  --max-files -1
```

## 第 4 步：8 卡 910B 全量参数知识蒸馏

训练阶段只加载剪枝后的 student：`output/qwen3-30b-a3b-pruned-40l`。

默认训练策略：

- FSDP `FULL_SHARD`
- BF16 mixed precision
- gradient checkpointing
- per-device batch size = 1
- gradient accumulation = 32
- top-k KL 蒸馏 loss + 少量 CE loss
- 默认保存 FSDP 本地分片 checkpoint，避免 rank0 聚合 30B 权重导致 CPU OOM

启动命令：

```bash
NUM_EPOCHS=2 \
PER_DEVICE_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=32 \
LEARNING_RATE=1e-5 \
TEMPERATURE=2.0 \
CE_WEIGHT=0.2 \
KD_WEIGHT=0.8 \
bash scripts/train_kd_8npu.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full
```

如果显存仍然紧张：

```bash
CPU_OFFLOAD=1 \
GRADIENT_ACCUMULATION_STEPS=64 \
bash scripts/train_kd_8npu.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full
```

`CPU_OFFLOAD=1` 会降低 NPU 显存压力，但训练速度会下降。

## 第 5 步：保存格式说明

默认输出是 FSDP local shard，适合大模型训练中断恢复和避免保存 OOM。

训练会保存三类 checkpoint：

- `step-N/`：每隔 `SAVE_STEPS` 个 optimizer step 保存一次，默认 `SAVE_STEPS=500`。
- `epoch-N/`：每个 epoch 结束保存一次，默认开启。
- `final/`：训练全部结束后保存一次。

注意：`SAVE_STEPS` 是 optimizer step，不是 micro step。默认单机 8 卡配置下：

```text
PER_DEVICE_BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=32
effective_global_batch = 8 * 1 * 32 = 256
```

所以：

```text
500 optimizer steps ~= 128000 条样本
```

如果蒸馏数据只有 50k 条，单机 8 卡 1 个 epoch 约为 `50000 / 256 ~= 196` 个 optimizer step，中间不会触发 `step-500/`，但会保存 `epoch-1/` 和最终的 `final/`。

可以调整保存频率：

```bash
SAVE_STEPS=100 \
bash scripts/train_kd_8npu.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full
```

如果不想每个 epoch 保存：

```bash
SAVE_EACH_EPOCH=0 \
bash scripts/train_kd_8npu.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full
```

默认目录示例：

```text
output/qwen3-30b-a3b-pruned-40l-kd-full/final/
  rank00000.pt
  rank00001.pt
  ...
  config.json
  tokenizer.json
```

如果确认 CPU 内存足够，并且需要直接导出 Hugging Face 格式模型，可以在训练时加：

```bash
SAVE_HF_MODEL=1 \
bash scripts/train_kd_8npu.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full-hf
```

30B 规模全量权重聚合会占用较多 CPU 内存；如果导出阶段 OOM，保留默认分片 checkpoint，再在内存更大的机器上做合并导出。

## 多机多卡全量蒸馏训练

如果有两台或多台 8 卡 910B 机器，可以使用 `scripts/train_kd_multinode.sh` 启动多机 FSDP。训练代码会把 FSDP `FULL_SHARD` 扩展到所有机器的所有 NPU，`WORLD_SIZE = 机器数 * 每机卡数`，通常可以明显缩短一个 epoch 的 wall-clock 时间。

多机训练前需要满足：

- 每台机器都安装相同版本的 CANN、`torch-npu`、PyTorch、Transformers 和本项目代码。
- 每台机器上的 `STUDENT_MODEL`、`CACHE_DIR`、`OUTPUT_DIR` 路径必须一致。
- 推荐把剪枝后 student、蒸馏 cache、输出目录放在共享文件系统，例如 NAS、NFS、并行文件系统。
- 如果没有共享文件系统，至少要把 student 和 cache 预先同步到每台机器的相同路径；但 checkpoint 输出仍建议使用共享目录。
- 所有机器之间需要网络互通，node0 的 `MASTER_ADDR:MASTER_PORT` 能被其它机器访问。

### 两台机器示例

假设：

- node0 IP：`10.0.0.10`
- node1 IP：`10.0.0.11`
- 每台机器 8 张 910B
- 共享路径下已经有：
  - `output/qwen3-30b-a3b-pruned-40l`
  - `output/kd-cache-qwen3-30b-a3b-top64`

在 node0 执行：

```bash
NNODES=2 \
NODE_RANK=0 \
MASTER_ADDR=10.0.0.10 \
MASTER_PORT=29501 \
NUM_EPOCHS=2 \
PER_DEVICE_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=16 \
LEARNING_RATE=1e-5 \
bash scripts/train_kd_multinode.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full-2node
```

在 node1 执行：

```bash
NNODES=2 \
NODE_RANK=1 \
MASTER_ADDR=10.0.0.10 \
MASTER_PORT=29501 \
NUM_EPOCHS=2 \
PER_DEVICE_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=16 \
LEARNING_RATE=1e-5 \
bash scripts/train_kd_multinode.sh \
  output/qwen3-30b-a3b-pruned-40l \
  output/kd-cache-qwen3-30b-a3b-top64 \
  output/qwen3-30b-a3b-pruned-40l-kd-full-2node
```

两台机器的命令需要在较短时间内都启动起来，否则 rendezvous 会等待或超时。

### 四台机器示例

四台机器时，只需要把 `NNODES=4`，并分别设置：

```bash
NODE_RANK=0
NODE_RANK=1
NODE_RANK=2
NODE_RANK=3
```

其它参数保持一致，`MASTER_ADDR` 仍然填写 node0 的 IP。

### 梯度累积怎么设置

有效全局 batch 为：

```text
effective_global_batch = NNODES * 8 * PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
```

如果希望和单机默认配置保持相同全局 batch：

| 机器数 | world size | per-device batch | gradient accumulation | effective global batch |
| --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 32 | 256 |
| 2 | 16 | 1 | 16 | 256 |
| 4 | 32 | 1 | 8 | 256 |

如果你更想缩短 epoch 时间，也可以保持 `GRADIENT_ACCUMULATION_STEPS=32`，但全局 batch 会随机器数增大。这样 optimizer step 会变少，建议观察验证集指标，必要时略调 learning rate 或增加 epoch。

训练开始时，rank0 会打印类似信息：

```text
Distributed training: world_size=16, per_device_batch_size=1, gradient_accumulation_steps=16, effective_global_batch=256
```

### 多机 OOM 或通信问题处理

- 如果 NPU 显存 OOM：保持 `PER_DEVICE_BATCH_SIZE=1`，降低 `SEQ_LEN` 重新构建 cache，或设置 `CPU_OFFLOAD=1`。
- 如果启动卡住：检查 `MASTER_ADDR`、`MASTER_PORT`、防火墙、HCCL 网络配置。
- 如果数据读取慢：把 `output/kd-cache-*` 放到高吞吐共享存储，或把 cache 复制到每台机器本地同一路径。
- 如果保存 checkpoint 慢：默认 FSDP local shard 会每个 global rank 保存一个 `rankxxxxx.pt`，多机时文件数会等于总 rank 数。

## 推荐参数起点

| 项目 | 推荐值 |
| --- | --- |
| 剪枝层数 | 8 |
| 剪枝策略 | `contiguous` |
| 校准样本数 | 256 |
| 蒸馏样本数 | 50k 起步 |
| 序列长度 | 2048 |
| top-k | 64 |
| temperature | 2.0 |
| CE/KD 权重 | 0.2 / 0.8 |
| learning rate | `1e-5` |
| per-device batch size | 1 |
| gradient accumulation | 32 或 64 |
| 训练精度 | BF16 |

## 精度恢复建议

先跑一个小规模闭环：

1. 用 256 条校准数据剪 8 层。
2. 用 5k 到 10k 条样本构建蒸馏缓存。
3. 全量蒸馏几百到一两千 step。
4. 在你的业务评测集上比较 teacher、剪枝未蒸馏 student、蒸馏后 student。

如果精度损失偏大，优先尝试：

- 增加蒸馏数据量。
- 提高领域数据占比。
- 将 `NUM_EPOCHS` 从 2 增加到 3。
- 将 `TOP_K` 从 64 增加到 128。
- 降低剪枝层数，先试 6 层。
- 对比 `--method block_influence` 选出的非连续层。
