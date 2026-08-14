# PyTorch 基线到 MindSpore 推理制品转换工具开发规格

> **当前实现调整（2026-08-14）**：当前项目名称为 **Torch2MindSpore OneClick**，仓库为 <https://github.com/Lin-Shy/torch2mindspore-oneclick>。本文件保留最初的技术设计和验收背景。根据后续产品决策，当前版本已经删除面向高级用户的 CLI 子命令与可选参数，只提供 `setup_environment.cmd` 和 `convert_model.cmd` 两个普通用户入口。CPU、输出目录、伴随文件发现、安全检查、数值验证和原子覆盖均采用固定策略；本文后续涉及 `inspect`、`verify`、`schema`、显式配置覆盖、跳过验证、设备选择、MindIR 导出和 JSON 输出的内容不再代表当前用户界面。实际操作以 [README](README.md) 和 [使用说明](docs/使用说明.md) 为准。

> 文档状态：可用于新项目立项与实现
> 规格版本：1.0
> 编制日期：2026-08-14
> 适用源产物：`2605-large-urban` 六场景 PyTorch production baseline 体系
> 目标框架基线：MindSpore 2.9.0
> 目标范围：只生成 MindSpore 推理制品，不迁移训练流程，不接入原项目代码

## 1. 执行摘要

本工具应作为一个全新的独立 Python 项目开发，拥有独立仓库、独立虚拟环境、独立依赖和独立发布流程。它不能导入 `2605-large-urban` 的 Python 包，也不能依赖该项目的运行环境；它只读取该项目已经生成的模型产物。

产品层面的主调用应保持为单文件路径：

```powershell
pt2ms "D:\path\to\fold-01\checkpoint_best.pt"
```

但必须区分两个概念：

- **CLI 最小输入**：用户在命令行中只传一个 `checkpoint_best.pt` 路径。
- **可靠转换所需的物理最小单元**：`checkpoint_best.pt`、同一目标目录的 `args.json`、同折 `calibration.json`，以及校准文件显式引用的 `.npz` 文件。`feature_manifest.json` 是推荐的交叉校验输入，但不是转换权重的硬依赖。

当前 `.pt` 文件本身不足以成为完全自描述、可长期演进的单文件输入，原因包括：

1. checkpoint 不保存目标身份，无法仅凭文件内容判断它属于超压峰值（代码标识 `peak`）、冲量（代码标识 `impulse`）还是到达时间（代码标识 `arrival`）。
2. checkpoint 不保存完整网络构造参数。尤其 Transformer 的注意力头数、激活函数和 pre-norm 语义不能从权重 shape 唯一恢复。
3. 最终物理量预测可能经过折级校准；部分地形校准还需要同折 `.npz` 参考场。

因此，工具应实现“**单路径调用 + 伴随文件自动发现 + 严格语义验证**”，而不是声称任意孤立 `.pt` 都能可靠转换。

输出不是一个裸 `.ckpt`，而是一个自描述的推理制品目录，至少包含 MindSpore 权重、网络规格、输入标准化、输出反变换、校准资源、来源哈希和数值对齐报告。

### 1.1 文档迁移后的路径约定

本文档将被复制到一个全新的转换器仓库，因此不把文档所在目录、转换器仓库目录或调用命令时的工作目录视为源项目根目录。全文使用以下显式占位符：

| 占位符 | 含义 | 是否为转换运行时依赖 |
|---|---|---|
| `<CONVERTER_ROOT>` | 新建的 `torch2mindspore-oneclick` 仓库绝对根目录 | 开发/构建时需要；wheel 安装后不需要 |
| `<SOURCE_PROJECT_ROOT>` | `2605-large-urban` 源代码仓库绝对根目录，仅用于开发时核对源契约 | 否 |
| `<MODEL_BASELINES_ROOT>` | `model_baselines` 产物根目录；可位于源项目内，也可单独复制到其他位置 | 否，单文件主调用不要求配置 |
| `<BASELINE_ARTIFACT_ROOT>` | `<MODEL_BASELINES_ROOT>/production`，只用于真实矩阵集成测试 | 否 |
| `<CHECKPOINT_PATH>` | 本次要转换的 `checkpoint_best.pt` 绝对路径，或可解析为绝对路径的用户输入路径 | 是 |

在源项目仍保持当前布局时，关系为：

```text
<MODEL_BASELINES_ROOT>  = <SOURCE_PROJECT_ROOT>/external_artifacts/model_baselines
<BASELINE_ARTIFACT_ROOT> = <MODEL_BASELINES_ROOT>/production
```

这只是位置关系示例，不是运行时耦合。若整个 `model_baselines` 已复制到独立磁盘，`<MODEL_BASELINES_ROOT>` 直接指向复制后的绝对路径即可；普通 `pt2ms <CHECKPOINT_PATH>` 不读取 `<SOURCE_PROJECT_ROOT>`。

规则：

- 第 23 节中的源代码路径必须相对于 `<SOURCE_PROJECT_ROOT>` 解析，不能相对于 `<CONVERTER_ROOT>` 解析。
- 产物路径从用户给出的 `<CHECKPOINT_PATH>` 向上按固定层级发现，不能从进程当前工作目录猜测。
- CLI 接收到路径后立即执行 `resolve()`，后续发现、哈希、错误报告和安全边界检查都使用规范化绝对路径。
- 输出制品不得记录 `<SOURCE_PROJECT_ROOT>` 或源机器的绝对路径。

## 2. 背景与源产物上下文

### 2.1 六场景体系

源项目对外只使用以下六个场景标识：

- `city1`
- `city2`
- `city3`
- `terrain1`
- `terrain2`
- `rigid_ground`

六个场景并列，不建立“三城市”或“两地形”的外部分类层。转换工具、日志、文档、测试、制品目录和清单不得引入真实城市或真实地形名称。

### 2.2 目标与单位

源项目包含三个回归目标：

| 对外名称 | 代码标识 | 原始单位 | 展示说明 |
|---|---|---:|---|
| 超压峰值 | `peak` | Pa | 展示时可换算为 kPa；模型与制品内部保持 Pa |
| 冲量 | `impulse` | Pa·s | 保持 Pa·s |
| 到达时间 | `arrival` | s | 保持 s |

代码、JSON、CLI 和目录中使用 `peak`、`impulse`、`arrival`；面向用户的正文、表题和报告使用中文名称。

### 2.3 模型体系

每个场景、每个目标分别训练四类模型：

- DNN：多层全连接回归器。
- CNN：对有序表格特征执行一维卷积。
- RNN：把每个标量特征视为一个序列 token，当前 production 使用 GRU。
- Transformer：把每个标量特征投影为 token，执行 pre-norm Transformer encoder。

production 目录当前包含 72 个 suite：

```text
6 scenes × 3 targets × 4 model families = 72 suites
```

每个 suite 有五折，每折保存：

- `checkpoint_best.pt`
- `checkpoint_last.pt`

production 当前共有 720 个 `.pt`。本工具的正式支持范围只包括 `checkpoint_best.pt`，因为它保存了推理需要的特征归一化和目标变换元数据；`checkpoint_last.pt` 缺少这些内容，默认必须拒绝。

### 2.4 网络实现变体

源代码存在多个模型项目入口。`city1`、`city2`、`city3`、`terrain1`、`terrain2` 的同模型族 `model.py` 内容一致，而 `rigid_ground` 使用另一套参数命名和 head 组织。这里描述的是源代码布局差异，不是场景分类；六个场景在身份、注册、校验和输出上始终并列。因此转换器需要理解：

- 四个模型族的核心结构；
- `standard` 源布局变体；
- `rigid_ground_legacy` 源布局变体。

目标侧不需要复制 12 个模型项目。应把它们归一化为四个 MindSpore 模型类，并由 `layout_variant` 和模型参数控制细节。

当前 72 个 suite 的 fold-01 best checkpoint 形成 29 种不同的参数结构签名。差异主要来自：

- 输入特征维数：当前范围为 40–145；
- DNN 隐藏层宽度、归一化类型；
- CNN 展平维度；
- Transformer 位置参数长度；
- `standard` 与 `rigid_ground_legacy` 的模块命名和 head 组织差异。

转换器不得只针对一个固定的 49 维输入编写。

## 3. 项目目标与非目标

### 3.1 项目目标

1. 用户每次只需指定一个 `checkpoint_best.pt` 路径。
2. 工具自动发现同一最小推理单元内的伴随文件。
3. 工具独立重建与源 checkpoint 完全匹配的 PyTorch 参考模型。
4. 工具独立重建语义等价的 MindSpore 推理模型。
5. 工具进行确定性的参数映射，不使用模糊后缀匹配作为正确性依据。
6. 工具保存 MindSpore `.ckpt`，并生成完整的推理 sidecar 元数据。
7. 工具在写出正式制品前完成 PyTorch 与 MindSpore 前向数值对齐。
8. 工具保留场景身份、目标身份、模型族、fold、suite、数据指纹和源文件 SHA256。
9. 工具对未知结构、未知校准类型和缺失语义严格失败。
10. 输出制品可以在没有源项目代码的环境中被独立检查和加载。

### 3.2 非目标

以下内容不属于 1.0 范围：

- 不迁移训练、优化器、损失函数、早停或五折划分流程。
- 不执行新训练或微调。
- 不在原项目中增加 MindSpore 依赖。
- 不修改原 `.pt` 或原 production 目录。
- 不提供隐式批量转换。需要批量时由外部脚本逐个调用单文件命令。
- 不把原始爆源参数和空间坐标转换为工程特征；1.0 推理运行时接收已经按 `feature_columns` 生成的特征。
- 不改变原模型的 `quality_pass`、`quality_review` 或 `quality_blocked` 状态。
- 不导入或回退其他场景、旧数据指纹或 research 产物。
- 不把转换成功解释为模型科学质量合格。
- 默认不导出 MindIR。MindIR 可作为通过 `.ckpt` 对齐后的可选增强功能。

## 4. 核心产品决策：单路径调用，但不是孤立单文件契约

### 4.1 推荐用户体验

主命令：

```powershell
pt2ms "D:\artifacts\...\fold-01\checkpoint_best.pt"
```

默认输出：

```text
./outputs/<scene>-<target>-<family>-<suite>-fold-01/
```

成功时打印：

```text
Converted: city1 / arrival / dnn / fold-01
Artifact:  D:\new-project\outputs\city1-arrival-dnn-...-fold-01
Parity:    PASS (max_abs=..., max_rel=...)
Source:    sha256:...
```

### 4.2 自动发现规则

若输入为：

```text
<target_dir>/fold-XX/checkpoint_best.pt
```

则发现：

```text
checkpoint     = <target_dir>/fold-XX/checkpoint_best.pt
args           = <target_dir>/args.json
feature        = <target_dir>/feature_manifest.json         # 可选但推荐
calibration    = <target_dir>/fold-XX/calibration.json
references     = calibration.json 中受支持的 *_file 字段
```

禁止在其他 fold、其他 suite 或其他场景中搜索缺失文件。禁止“找一个相同文件名凑齐”。

### 4.3 真正的物理最小单元

对于没有外部参考文件的校准：

```text
<target_dir>/
  args.json
  feature_manifest.json              # 推荐
  fold-XX/
    checkpoint_best.pt
    calibration.json
```

对于 `terrain_hybrid_blend`：

```text
<target_dir>/
  args.json
  feature_manifest.json              # 推荐
  fold-XX/
    checkpoint_best.pt
    calibration.json
    terrain_neighbor_reference.npz
    terrain_neighbor_reference_train.npz
    terrain_residual_reference.npz
    terrain_residual_reference_train.npz
```

运行时实际推理通常只读取非 `_train` 的 physics/residual reference，但制品打包应复制校准 JSON 显式引用的全部文件，以保证审计完整和未来兼容。

截至 2026-08-14，对 `<BASELINE_ARTIFACT_ROOT>` 的只读契约审计结果为：

| 检查项 | 结果 |
|---|---:|
| `checkpoint_best.pt` | 360 |
| 找不到同目标 `args.json` | 0 |
| 找不到同折 `calibration.json` | 0 |
| 找不到 `feature_manifest.json` 的 checkpoint 单元 | 185 |
| calibration 显式引用文件 | 40 |
| 缺失、绝对路径或逃逸 fold 的引用 | 0 |

因此，`args.json` 与 `calibration.json` 可以作为当前 production 的可靠自动发现契约；`feature_manifest.json` 必须保持“存在即严格交叉校验、缺失只告警”的可选语义。

### 4.4 孤立 `.pt` 的处理规则

若输入 `.pt` 已被单独复制，无法找到 `args.json`：

- 默认退出，错误码 `E_ARGS_NOT_FOUND`；
- 显示预期路径；
- 提示使用 `--args <path>` 显式提供；
- 不从权重 shape 猜测 Transformer heads、activation 或 target；
- 不根据父目录中的自然语言名称猜测真实场景。

允许的显式覆盖：

```powershell
pt2ms checkpoint_best.pt `
  --args D:\bundle\args.json `
  --calibration D:\bundle\calibration.json `
  --output D:\converted
```

显式覆盖只改变文件位置，不允许覆盖内容中的 scene、target、family 或 fingerprint 冲突。

### 4.5 未来真正实现“单 `.pt` 自描述”的生产端建议

若未来允许调整 PyTorch 产出格式，应在 checkpoint 中新增：

```json
{
  "artifact_schema_version": 2,
  "target_key": "arrival",
  "suite_name": "city1-arrival-dnn-cv",
  "model_config": {
    "hidden_dims": [256, 128, 64],
    "activation": "silu",
    "norm": "batch_norm",
    "dropout": 0.1
  },
  "calibration_manifest": {
    "type": "none",
    "files": []
  }
}
```

在当前产物契约下不应假设这些字段存在。

## 5. 源产物契约

### 5.1 `checkpoint_best.pt`

当前 best checkpoint 是一个字典，关键字段如下：

| 字段 | 类型 | 必需 | 语义 |
|---|---|---|---|
| `model` | string | 是 | 模型族：`dnn`、`cnn`、`rnn`、`transformer` |
| `state_dict` | dict[str, Tensor] | 是 | PyTorch 参数与持久状态 |
| `epoch` | int | 是 | 最佳 epoch |
| `fold_index` | int | 是 | 1–5 |
| `feature_mean` | list[float] | 是 | 输入特征均值，顺序与 `feature_columns` 相同 |
| `feature_std` | list[float] | 是 | 输入特征标准差 |
| `feature_columns` | list[string] | 是 | 模型输入列及严格顺序 |
| `target_scale` | float | 是 | 目标变换缩放 |
| `target_mode` | string | 是 | 目标变换类型 |
| `target_min` | float | 是 | 训练配置下界 |
| `target_pred_min` | float | 是 | 变换空间预测下界 |
| `target_pred_max` | float | 是 | 变换空间预测上界 |
| `target_prediction_bounds` | object | 是 | 变换空间裁剪描述 |
| `target_value_min` | float | 是 | 原始目标训练值下界 |
| `target_value_max` | float | 是 | 原始目标训练值上界 |
| `target_value_bounds` | object | 是 | 原始目标空间范围描述 |
| `scene_id` | string | 是 | 六场景标识 |
| `dataset_fingerprint` | string | 是 | 当前场景数据指纹 |

best checkpoint 不包含 `target_key`、`suite_name` 或完整模型构造参数，因此 `args.json` 是必需伴随文件。

读取规则：

```python
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
    mmap=True,
)
```

若运行平台或旧 checkpoint 不支持 `mmap=True`，允许仅对 mmap 失败回退为 `mmap=False`；不得回退为 `weights_only=False`。

### 5.2 `checkpoint_last.pt`

当前 last checkpoint 只保证：

```text
model
state_dict
scene_id
dataset_fingerprint
```

缺少输入归一化、目标变换和 fold 元数据。1.0 必须拒绝它：

```text
E_UNSUPPORTED_CHECKPOINT_KIND
Only checkpoint_best.pt is a complete supported inference checkpoint.
```

### 5.3 `args.json`

`args.json` 是 suite/target 级配置。转换器至少读取并验证：

#### 身份字段

```text
scene
city                    # 兼容别名；若与 scene 同时存在必须相同
target_key
model_family
suite_name
dataset_fingerprint
```

#### 通用网络字段

```text
activation
dropout
norm
batch_norm
```

#### DNN 字段

```text
hidden_dims             # 例如 "256,128,64"
```

#### CNN 字段

```text
cnn_channels            # 例如 "32,64"
cnn_kernel_size
```

#### RNN 字段

```text
rnn_hidden_dim
rnn_layers
rnn_cell                # gru 或 lstm；当前 production 为 gru
rnn_bidirectional
```

#### Transformer 字段

```text
transformer_d_model
transformer_heads
transformer_layers
transformer_ff_dim
```

#### 输入/输出字段

```text
feature_mode
calibration_feature_mode
target_mode
target_log_scale
target_min_value
```

配置中的绝对 `data_root`、`output_root`、`device` 和训练参数不应原样复制到输出制品；应只保留与推理和审计相关的白名单字段，避免泄漏无效机器路径。

### 5.4 `feature_manifest.json`

其核心字段为：

```text
scene
target
feature_mode
feature_count
feature_columns
calibration_feature_mode
calibration_feature_count
calibration_feature_columns
dataset_fingerprint
```

用途：

- 与 checkpoint 的 `feature_columns`、`feature_mean`、`feature_std` 做交叉校验；
- 确认 feature count；
- 为校准所需特征提供清单；
- 为下游特征生成器提供契约。

若该文件缺失，权重转换和标准化特征推理仍可进行；工具应记录 warning，而不是失败。若文件存在但与 checkpoint 或 args 冲突，必须失败。

### 5.5 `calibration.json`

当前 360 个 best fold 的校准类型分布为：

| 类型 | 当前数量 | 外部引用 |
|---|---:|---|
| `none` | 145 | 无 |
| `feature_bins` | 180 | 无 |
| `logratio_ridge` | 25 | 无 |
| `terrain_hybrid_blend` | 10 | `.npz` 参考文件 |

转换器必须把校准视为最终推理语义的一部分，即使 `type=none` 也要保留标准化后的校准文件。

1.0 只承诺上述四种 production 类型。遇到其他类型必须返回 `E_UNSUPPORTED_CALIBRATION_TYPE`，不能按 `none` 处理。

### 5.6 校准引用文件

只允许读取 `calibration.json` 中下列白名单键指向的文件：

```text
reference_file
validation_reference_file
physics_reference_file
physics_validation_reference_file
residual_reference_file
residual_validation_reference_file
```

安全规则：

- 引用必须是相对文件名；
- 解析后的绝对路径必须仍位于 calibration 所在 fold 目录内；
- 禁止 `..` 跳转；
- 禁止自动搜索同名文件；
- 使用 `numpy.load(..., allow_pickle=False)`；
- 记录每个文件的 SHA256。

### 5.7 registry 与 manifest

每文件转换不强制要求全局 `registry.json` 和 suite manifest，因为用户可能只复制了最小单元。

若工具能从输入路径向上发现全局 registry/manifest，则应进行增强校验：

- suite、scene、target、family 身份一致；
- checkpoint 路径已注册；
- dataset fingerprint 一致；
- manifest 中源文件 SHA256 一致；
- 不从 registry 选择或替换另一个 checkpoint。

全局 registry 只用于验证，不用于隐式模型发现。

## 6. 独立项目建议结构

以下目录树相对于 `<CONVERTER_ROOT>`，不是相对于源项目：

```text
torch2mindspore-oneclick/
  README.md
  pyproject.toml
  requirements/
    base.txt
    dev.txt
  src/
    torch2mindspore/
      __init__.py
      cli.py
      errors.py
      hashing.py
      discovery.py
      source_schema.py
      canonical_spec.py
      pytorch_reader.py
      artifact_writer.py
      validator.py
      calibration.py
      target_transform.py
      source_models/
        __init__.py
        common.py
        dnn.py
        cnn.py
        rnn.py
        transformer.py
      mindspore_models/
        __init__.py
        common.py
        dnn.py
        cnn.py
        rnn.py
        transformer.py
      mapping/
        __init__.py
        common.py
        dnn.py
        cnn.py
        rnn.py
        transformer.py
      runtime/
        __init__.py
        loader.py
        predictor.py
  tests/
    unit/
    integration/
    golden/
  docs/
    artifact_schema.md
    mapping_contract.md
    troubleshooting.md
  outputs/                    # gitignore
```

模块职责：

| 模块 | 职责 |
|---|---|
| `discovery.py` | 从一个 checkpoint 路径发现伴随文件，阻止跨目录回退 |
| `source_schema.py` | 校验 checkpoint、args、feature manifest、calibration |
| `canonical_spec.py` | 将源产物归一化为框架无关 `ModelSpec` |
| `source_models/` | 独立复刻 PyTorch 推理网络，供 strict load 与对齐 |
| `mindspore_models/` | MindSpore `nn.Cell` 实现 |
| `mapping/` | 确定性权重映射和覆盖率审计 |
| `target_transform.py` | 目标反变换与边界裁剪 |
| `calibration.py` | 当前 production 校准的可移植实现与资源打包 |
| `artifact_writer.py` | 原子写出目录、清单和哈希 |
| `validator.py` | 结构、参数、前向和重载验证 |
| `runtime/` | 加载转换制品，对已工程化特征执行推理 |

`source_models` 不能 import 原项目。它们是源产物格式契约的一部分，应通过 golden tests 与当前源实现保持一致。

## 7. 环境与依赖

### 7.1 推荐基线

```text
Python        3.11.x
PyTorch      >=2.6,<2.7
MindSpore    ==2.9.0
NumPy        ==1.26.4
Pydantic     >=2.10,<3
pytest       >=8,<9                 # dev
pytest-cov   >=5,<7                 # dev
ruff         >=0.9,<1               # dev
```

选择 Python 3.11 的原因：

- 在 MindSpore 2.9 官方 Python 3.9–3.12 范围内；
- PyTorch 2.6 支持 `weights_only=True` 和 mmap checkpoint 读取。
- 源项目正式训练使用 `torch2-py39` 与 CUDA，但转换器只执行 CPU 安全读取和确定性推理对齐，不复用训练环境。两套环境的兼容门禁是 checkpoint schema、strict load 和数值 parity，而不是 Python 小版本或 CUDA 环境相同。

### 7.2 Windows CPU 开发环境

转换与数值对齐不需要 CUDA。Windows 上建议使用 CPU 版 MindSpore：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.* --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install mindspore==2.9.0 `
  -i https://repo.mindspore.cn/pypi/simple `
  --trusted-host repo.mindspore.cn `
  --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -c "import mindspore; mindspore.run_check()"
```

不要在 Windows 环境中把 NVIDIA GPU 作为验收目标。MindSpore 官方当前支持组合以 GPU+Linux 和 CPU+Windows 为主。若最终消费端是 Ascend，应在 Linux+Ascend 环境追加制品加载和前向 smoke test。

### 7.3 API 选择

1.0 使用标准 `mindspore.nn`、`mindspore.ops` 和 `mindspore.Tensor`。

不以 `mindspore.mint` 为核心依赖，因为 MindSpore 2.9 中 mint 仍属于实验性接口并主要面向 Ascend，不能作为 Windows CPU 对齐环境的可移植基础。

### 7.4 跨仓库开发配置

普通转换不需要环境变量，只使用用户传入的 checkpoint 路径。只有开发期的源契约核对和真实产物矩阵测试需要显式配置外部绝对根目录。建议使用带项目前缀的环境变量：

```powershell
$env:PT2MS_SOURCE_PROJECT_ROOT = 'D:\path\to\2605-large-urban'
$env:PT2MS_MODEL_BASELINES_ROOT = 'E:\model-artifacts\model_baselines'
$env:PT2MS_BASELINE_ARTIFACT_ROOT = 'E:\model-artifacts\model_baselines\production'
```

三者没有隐式默认值：

- `PT2MS_SOURCE_PROJECT_ROOT` 只供开发者阅读源实现或运行契约提取测试，发布 wheel 和运行时不得依赖它。
- `PT2MS_MODEL_BASELINES_ROOT` 只供 registry/manifest 增强校验或测试工具使用。
- `PT2MS_BASELINE_ARTIFACT_ROOT` 只供真实 checkpoint 测试矩阵使用。
- 主命令不得在这些根目录中搜索替代 checkpoint；它始终以本次 `<CHECKPOINT_PATH>` 为唯一锚点。

## 8. CLI 规格

### 8.1 最简调用

```powershell
pt2ms D:\path\to\fold-01\checkpoint_best.pt
```

等价于：

```powershell
pt2ms convert D:\path\to\fold-01\checkpoint_best.pt --verify
```

### 8.2 完整参数

```text
pt2ms [convert] CHECKPOINT
  [--output OUTPUT_ROOT]
  [--args ARGS_JSON]
  [--feature-manifest FEATURE_MANIFEST_JSON]
  [--calibration CALIBRATION_JSON]
  [--device CPU|GPU|Ascend]
  [--format ckpt]
  [--verify | --no-verify]
  [--export-mindir]
  [--keep-verification-arrays]
  [--force]
  [--json]
```

默认值：

```text
output                    ./outputs
device                    CPU
format                    ckpt
verify                    true
export_mindir             false
keep_verification_arrays  true
force                     false
```

`--no-verify` 只允许开发调试，若使用则输出 manifest 必须标记：

```json
{
  "conversion_status": "unverified",
  "deployable": false
}
```

### 8.3 辅助命令

```powershell
pt2ms inspect checkpoint_best.pt
pt2ms verify outputs\artifact-id
pt2ms schema
pt2ms --version
```

- `inspect`：只发现和校验输入，不写转换制品。
- `verify`：重新加载既有 MindSpore 制品并重跑 verification vectors。
- `schema`：输出支持的源契约版本、校准类型和输出 schema 版本。

### 8.4 输出覆盖

- 目标目录不存在：正常创建。
- 目标目录存在：默认失败 `E_OUTPUT_EXISTS`。
- `--force`：只允许替换精确解析出的单个 artifact 目录，先写临时目录并验证成功，再执行原子替换。
- 禁止递归删除用户指定的宽泛 output root。

### 8.5 退出码

```text
0   success
2   CLI usage error
10  source discovery error
11  source schema error
12  identity/fingerprint conflict
13  unsupported model or calibration
20  PyTorch strict-load failure
21  MindSpore mapping/load failure
22  numerical parity failure
23  artifact reload failure
30  output I/O or hashing failure
```

## 9. Canonical `ModelSpec`

所有源文件先转换为一个框架无关、不可变的 `ModelSpec`。网络构造、映射、写出和验证都只消费该对象，避免各阶段重新解释 args。

建议 schema：

```json
{
  "schema_version": 1,
  "source_contract": "six_scene_pytorch_baseline_v1",
  "identity": {
    "scene": "city1",
    "target": "arrival",
    "model_family": "dnn",
    "suite_name": "city1-arrival-dnn-cv",
    "fold_index": 1,
    "dataset_fingerprint": "..."
  },
  "layout_variant": "standard",
  "input": {
    "dtype": "float32",
    "feature_count": 49,
    "feature_columns": ["..."],
    "feature_mean": [0.0],
    "feature_std": [1.0],
    "feature_mode": "arrival_production_inferredstage"
  },
  "network": {
    "activation": "silu",
    "dropout": 0.1,
    "norm": "batch_norm",
    "hidden_dims": [256, 128, 64]
  },
  "output": {
    "dtype": "float32",
    "shape": [null, 1],
    "target_scale": 3.0,
    "target_mode": "direct",
    "transformed_min": 0.0,
    "transformed_max": 1.0,
    "raw_min": 0.0,
    "raw_max": 1.0
  },
  "calibration": {
    "type": "none",
    "source_file": "calibration.json",
    "reference_files": []
  }
}
```

构建时必须验证：

```text
args.scene == checkpoint.scene_id
args.model_family == checkpoint.model
args.dataset_fingerprint == checkpoint.dataset_fingerprint
args.target_key in {peak, impulse, arrival}
len(feature_columns) == len(feature_mean) == len(feature_std)
feature_manifest.feature_columns == checkpoint.feature_columns    # 文件存在时
feature_manifest.dataset_fingerprint == checkpoint fingerprint    # 文件存在时
fold_index in [1, 5]
所有数值有限
所有 std >= 0
```

`scene` 与兼容字段 `city` 同时存在且不相等时必须报错。

## 10. 源 PyTorch 参考模型

数值验证要求工具独立构造 PyTorch 参考模型并执行：

```python
pt_model.load_state_dict(checkpoint["state_dict"], strict=True)
pt_model.eval()
```

禁止直接把 checkpoint 的 state dict 当作无结构张量集合。strict load 是确认 `ModelSpec` 能解释源权重的第一道门禁。

### 10.1 通用激活

```text
relu -> torch.nn.ReLU(inplace=True)
gelu -> torch.nn.GELU(approximate="none")
silu -> torch.nn.SiLU()
```

MindSpore 侧必须选择数学语义一致的实现；GELU 不得无说明地切换为 tanh 近似。

### 10.2 DNN

结构：

```text
for each (src, dst) in hidden dims:
  Linear(src, dst)
  BatchNorm1d(dst) | LayerNorm(dst) | no norm
  Dropout(p) when p > 0
  Activation
Linear(last_hidden, 1)
```

注意：Dropout 没有参数，但会改变 `Sequential` 中后续层的数字索引。必须按 args 精确构造源模型，不能只根据带参数层重排 state dict 名称。

### 10.3 CNN

结构：

```text
input [B, F]
unsqueeze -> [B, 1, F]

for channels:
  Conv1d(in_ch, out_ch, kernel, padding=kernel//2, bias=True)
  BatchNorm1d(out_ch)
  Activation
  Dropout(p) when p > 0

Flatten(start_dim=1)
LayerNorm(last_channels * F)
Linear(flattened, 128)
Activation
[standard layout only: Dropout(p) when p > 0]
Linear(128, 64)
Activation
Linear(64, 1)
```

`standard` 与 `rigid_ground_legacy` 的 head dropout 组织不同。虽然 eval 模式下 Dropout 不改变数值，但它改变源 state dict 的 head 数字索引，必须保留源布局变体。

### 10.4 RNN

结构：

```text
input [B, F]
unsqueeze(-1) -> [B, F, 1]
Linear(1, hidden_dim)
GRU or LSTM(
  input_size=hidden_dim,
  hidden_size=hidden_dim,
  num_layers=layers,
  batch_first=True,
  bidirectional=bidirectional,
  dropout=p when layers > 1 else 0
)
pool final hidden state
Linear(head_dim, 64)
SiLU
Linear(64, 1)
```

当前 production 为单层、单向 GRU，但代码应从 args 构造并对不支持的未来组合显式失败，不得把所有输入硬编码为当前值。

### 10.5 Transformer

结构：

```text
input [B, F]
unsqueeze(-1) -> [B, F, 1]
Linear(1, d_model)
add learned position [1, F, d_model]
N × TransformerEncoderLayer(
  nhead=heads,
  dim_feedforward=ff_dim,
  activation=GELU,
  batch_first=True,
  norm_first=True
)
mean(dim=1)
LayerNorm(d_model)
Linear(d_model, 64)
SiLU
Linear(64, 1)
```

在 `standard` 源布局中，mean 后的 LayerNorm 是独立 `norm`；在 `rigid_ground_legacy` 源布局中，它是 `head` 的第一层。计算语义相同，但源参数名不同。

Transformer 的 `heads` 不能由 `[3*d_model, d_model]` 的 QKV 权重 shape 推断，因此 `args.json` 不可省略。

## 11. MindSpore 模型实现要求

### 11.1 通用要求

- 继承 `mindspore.nn.Cell`。
- 计算入口为 `construct`。
- 输入 dtype 为 `mindspore.float32`。
- 输入 shape 为 `[batch, feature_count]`。
- 输出 shape 为 `[batch, 1]`。
- 转换和对齐阶段使用 eval 状态。
- 不在网络内部实现业务特征工程。
- 不在网络内部读取 JSON 或 NPZ。
- 不在权重转换阶段启用混合精度。

### 11.2 推荐算子

| PyTorch | MindSpore 2.9 |
|---|---|
| `nn.Linear` | `nn.Dense` |
| `nn.Conv1d` | `nn.Conv1d`，显式 `pad_mode="pad"`、`has_bias=True` |
| `nn.BatchNorm1d` | `nn.BatchNorm1d` |
| `nn.LayerNorm` | `nn.LayerNorm` |
| `nn.Dropout` | `nn.Dropout(p=...)` |
| `nn.ReLU` | `nn.ReLU` |
| `nn.GELU` | `nn.GELU(approximate=False)` 或经验证的精确实现 |
| `nn.SiLU` | `nn.SiLU` 或 `x * sigmoid(x)` |
| `nn.GRU` | `nn.GRU`，经门顺序和参数布局验证后使用 |
| `nn.TransformerEncoderLayer` | 同名标准 API，显式 `batch_first=True`、`norm_first=True` |

### 11.3 RNN 兜底策略

如果 MindSpore 2.9 `nn.GRU` 的参数布局无法稳定映射，应实现一个仅用于当前 production 合同的 reference GRU Cell：

```text
r = sigmoid(x_r + h_r)
z = sigmoid(x_z + h_z)
n = tanh(x_n + r * h_n)
h = (1 - z) * n + z * h_prev
```

并按 PyTorch `[r, z, n]` 门顺序切分权重。内置 GRU 和 reference GRU 必须在相同权重、相同输入上对齐后，才能选择性能更好的实现作为正式网络。

### 11.4 Transformer 兜底策略

优先使用 MindSpore 2.9 标准 Transformer encoder。若 Q/K/V 参数布局或 forward 语义不能通过对齐门禁，应实现自定义 pre-norm encoder：

```text
x = x + self_attention(norm1(x))
x = x + linear2(dropout(gelu(linear1(norm2(x)))))
```

PyTorch `in_proj_weight` 和 `in_proj_bias` 按首维等分为 Q、K、V。禁止在未验证情况下调整 head 数、缩放因子、LayerNorm epsilon 或 GELU 近似方式。

## 12. 权重映射规范

### 12.1 总原则

1. 先构造并 strict-load PyTorch 参考模型。
2. 再构造 MindSpore 模型。
3. 映射按语义层执行，不以字符串后缀模糊匹配作为主逻辑。
4. 每个源 tensor 必须恰好被消费一次，或出现在明确忽略白名单。
5. 每个目标 Parameter 必须恰好被赋值一次。
6. 映射前后检查 shape、dtype 和有限性。
7. 保存后以 `strict_load=True` 重载 MindSpore checkpoint。

### 12.2 基础映射

| 源参数语义 | 目标参数语义 | 变换 |
|---|---|---|
| Dense weight | Dense weight | 通常直接复制；以目标 shape 验证为准 |
| Dense bias | Dense bias | 直接复制 |
| Conv1d weight | Conv1d weight | 直接复制 `[out, in, kernel]` |
| Conv1d bias | Conv1d bias | 直接复制 |
| LayerNorm weight | LayerNorm gamma | 直接复制 |
| LayerNorm bias | LayerNorm beta | 直接复制 |
| BatchNorm weight | BatchNorm gamma | 直接复制 |
| BatchNorm bias | BatchNorm beta | 直接复制 |
| BatchNorm running_mean | moving_mean | 直接复制 |
| BatchNorm running_var | moving_variance | 直接复制 |
| BatchNorm num_batches_tracked | 无 | 明确忽略并写入报告 |
| learned position | learned position | 直接复制 |

MindSpore BatchNorm momentum 与 PyTorch 的参数语义不同，但本项目只迁移推理持久状态，不迁移训练更新过程。推理对齐重点是 gamma、beta、moving mean、moving variance。

### 12.3 RNN 映射

需要处理：

```text
weight_ih_l{k}
weight_hh_l{k}
bias_ih_l{k}
bias_hh_l{k}
以及可能的 _reverse 后缀
```

若目标 MindSpore GRU 使用相同拆分布局，可直接按层映射；若目标使用打包 Parameter，则映射器负责拼接。无论采用哪种方式，必须用门级 reference test 证明 `[r, z, n]` 顺序与 bias 计算一致。

### 12.4 Transformer 映射

PyTorch 每层关键字段：

```text
self_attn.in_proj_weight       [3*d_model, d_model]
self_attn.in_proj_bias         [3*d_model]
self_attn.out_proj.weight
self_attn.out_proj.bias
linear1.weight
linear1.bias
linear2.weight
linear2.bias
norm1.weight
norm1.bias
norm2.weight
norm2.bias
```

若 MindSpore 目标实现使用分离 Q/K/V：

```python
q_w, k_w, v_w = np.split(in_proj_weight, 3, axis=0)
q_b, k_b, v_b = np.split(in_proj_bias, 3, axis=0)
```

若目标实现同样使用合并 QKV，则直接复制并校验 shape。不得基于参数遍历顺序盲目 zip。

### 12.5 映射报告

`verification/parameter_mapping.json` 至少包含：

```json
{
  "source_tensor_count": 23,
  "target_parameter_count": 20,
  "mapped": [
    {
      "source": "net.0.weight",
      "target": "net.0.weight",
      "source_shape": [256, 49],
      "target_shape": [256, 49],
      "transform": "identity",
      "status": "ok"
    }
  ],
  "ignored": [
    {
      "source": "net.1.num_batches_tracked",
      "reason": "PyTorch-only BatchNorm counter"
    }
  ],
  "unmapped_source": [],
  "uninitialized_target": []
}
```

只要 `unmapped_source` 或 `uninitialized_target` 非空，转换必须失败。

## 13. 输入预处理与输出后处理

### 13.1 特征输入边界

1.0 runtime 接受：

- 已按 `feature_columns` 顺序排列的二维数组；或
- `dict[str, array]` / DataFrame 风格的工程特征，由 runtime 负责重排。

1.0 不接受原始空间点并自行生成工程特征。原始点到工程特征属于源项目的 physics feature pipeline，迁移它会扩大为另一个独立项目。

### 13.2 标准化

严格使用 checkpoint 内元数据：

```python
safe_std = np.where(feature_std > 1e-12, feature_std, 1.0)
x_normalized = (x - feature_mean) / safe_std
x_tensor = x_normalized.astype(np.float32)
```

规则：

- 输入列缺失时失败；
- 多余列允许存在，但只按 `feature_columns` 选择；
- NaN/Inf 输入失败；
- 标准化 shape 不一致失败；
- 不重新拟合 scaler。

### 13.3 变换空间裁剪

MindSpore 网络输出记为 `pred_t`。先按 checkpoint 的 `target_prediction_bounds` 或 `target_pred_min/max` 裁剪，再执行反变换。

### 13.4 目标反变换

令 `v = pred_t * target_scale`：

```text
target_mode == rigid_peak_ratio:
    raw = exp(v) * physics_baseline

target_mode == peak_absolute_log1p:
    raw = expm1(v) - 101325.0

target_mode in {log1p, residual_ridge, log_ratio_ridge}:
    raw = expm1(v)

otherwise:
    raw = v
```

`rigid_peak_ratio` 需要输入工程特征中的 `rigid_kinney_peak_pa` 作为 physics baseline；缺失必须失败。

### 13.5 校准

校准发生在目标反变换之后。1.0 runtime 至少支持当前 production 四种类型：

- `none`：原样返回。
- `feature_bins`：根据指定 key 和区间 edges 乘以 factors。
- `logratio_ridge`：构造校准特征，标准化，计算 log-ratio 修正并限制 factor 范围。
- `terrain_hybrid_blend`：读取 physics/residual reference，计算冻结近邻场并按 stage 策略融合。

校准实现建议保持 NumPy CPU 代码，不强制把它编入 MindSpore 图。这样制品中的 `model.ckpt` 表示神经网络，sidecar 表示可审计的业务后处理。

### 13.6 原始目标空间裁剪

应用校准后，再按制品中定义的目标值上界策略裁剪。不得用 target display unit 改写内部数值；超压峰值内部始终为 Pa。

## 14. 输出推理制品格式

### 14.1 目录结构

```text
<artifact_id>/
  manifest.json
  model.ckpt
  model_spec.json
  preprocessing.json
  postprocessing.json
  calibration/
    calibration.json
    *.npz                         # 有引用时
  source/
    args.inference.json
    feature_manifest.json         # 源文件存在时
  verification/
    report.json
    parameter_mapping.json
    input.npy
    pytorch_output.npy
    mindspore_output.npy
  model.mindir                    # 仅 --export-mindir 且验证通过时
```

### 14.2 `artifact_id`

```text
<scene>-<target>-<model_family>-<suite_name>-fold-XX-<source_sha256[:12]>
```

因为所有源文件通常都叫 `checkpoint_best.pt`，输出不能只使用源文件 stem。

### 14.3 `manifest.json`

建议内容：

```json
{
  "artifact_schema_version": 1,
  "artifact_id": "...",
  "created_at": "2026-08-14T00:00:00Z",
  "converter": {
    "name": "torch2mindspore-oneclick",
    "version": "0.1.0",
    "python": "3.11.x",
    "torch": "2.6.x",
    "mindspore": "2.9.0",
    "device": "CPU"
  },
  "identity": {
    "scene": "city1",
    "target": "arrival",
    "model_family": "dnn",
    "suite_name": "...",
    "fold_index": 1,
    "dataset_fingerprint": "..."
  },
  "source": {
    "contract": "six_scene_pytorch_baseline_v1",
    "checkpoint_file": "checkpoint_best.pt",
    "checkpoint_sha256": "...",
    "args_sha256": "...",
    "calibration_sha256": "..."
  },
  "runtime_contract": {
    "input": "engineered_features",
    "input_dtype": "float32",
    "input_shape": [null, 49],
    "network_output": "transformed_target",
    "final_output": "calibrated_raw_target"
  },
  "files": [
    {"path": "model.ckpt", "sha256": "...", "bytes": 123}
  ],
  "validation": {
    "status": "pass",
    "max_abs_error": 0.0,
    "max_rel_error": 0.0,
    "atol": 0.00001,
    "rtol": 0.00001
  },
  "conversion_status": "verified",
  "deployable": true
}
```

manifest 中不保存源机器绝对路径。完整路径可打印到本地日志，但不写入可分发制品。

### 14.4 `.ckpt` 保存

使用 MindSpore 官方 `save_checkpoint`。保存后必须：

1. 新建同规格 MindSpore 网络；
2. `load_checkpoint`；
3. `load_param_into_net(..., strict_load=True)`；
4. 验证未加载网络参数列表和未消费 checkpoint 参数列表均为空；
5. 重跑 verification vectors。

只有完成该流程，`deployable` 才能为 true。

## 15. 数值验证方案

### 15.1 验证层级

#### Level 1：源文件与身份

- SHA256 完成；
- checkpoint schema 完整；
- args/checkpoint/feature/calibration 身份一致；
- dataset fingerprint 非空且一致；
- 所有引用文件存在且位于 fold 目录。

#### Level 2：PyTorch 结构

- 独立参考模型构造成功；
- `load_state_dict(strict=True)` 成功；
- 参数 shape 与 config 一致；
- eval 前向无 NaN/Inf。

#### Level 3：MindSpore 参数

- 所有源 tensor 已映射或明确忽略；
- 所有目标 Parameter 已赋值；
- `strict_load=True` 成功；
- 保存后重载成功。

#### Level 4：网络前向对齐

在不依赖源数据集的标准化输入空间生成固定测试向量：

```text
seed = 20260814
batch cases = 1, 7, 32
patterns:
  zeros
  ones
  negative ones
  deterministic linspace
  standard normal
  clipped large values in [-5, 5]
```

相同 `float32` 数组分别送入 PyTorch 和 MindSpore eval 模型。

初始验收阈值：

| 模型族 | atol | rtol |
|---|---:|---:|
| DNN | 1e-5 | 1e-5 |
| CNN | 1e-5 | 1e-5 |
| RNN | 1e-4 | 1e-4 |
| Transformer | 1e-4 | 1e-4 |

阈值只能基于跨平台试验数据收紧或放宽，并在版本说明中记录；不能为通过某个失败样本临时扩大。

#### Level 5：后处理一致性

对 `target_mode`、边界裁剪和当前校准类型建立纯函数单元测试。没有工程特征/校准输入时，不能声称已完成完整物理量端到端对齐；manifest 应分别报告：

```text
network_parity: pass
postprocess_schema_validation: pass
real_sample_end_to_end_parity: not_run | pass | fail
```

#### Level 6：真实样本黄金测试

新项目测试环境若配置 `PT2MS_BASELINE_ARTIFACT_ROOT` 和受控黄金输入，则针对每种结构签名至少执行一次真实工程特征对齐：

```text
engineered features
-> reorder and normalize
-> PyTorch/MindSpore forward
-> transformed clip
-> inverse target
-> calibration
-> final raw target
```

正式发布前应覆盖当前 29 种参数结构签名。

### 15.2 不确定性

1.0 只交付确定性推理制品。MC Dropout 不属于验收范围。转换 artifact 仍可保留 dropout 概率以完整描述结构，但 runtime 默认始终 eval。

这避免了 MindSpore 中单独启用 Dropout、同时保持 BatchNorm inference 状态所带来的额外语义和随机数对齐问题。

## 16. 安全、完整性与可恢复性

### 16.1 PyTorch 反序列化

- 强制 `weights_only=True`；
- 强制 `map_location="cpu"`；
- 优先 `mmap=True`；
- 绝不自动使用 `weights_only=False`；
- 错误信息提示用户重新导出安全 checkpoint，而不是放宽安全限制。

### 16.2 NPZ

- 强制 `allow_pickle=False`；
- 检查数组 dtype、shape 和有限性；
- 拒绝对象数组。

### 16.3 路径

- 所有自动发现路径都基于输入 checkpoint 的已解析绝对路径；
- calibration reference 必须留在 fold 目录；
- 不接受 URL；
- 不自动下载模型；
- 不跟随指向 fold 外部的危险链接。

### 16.4 原子写出

流程：

```text
outputs/.tmp-<uuid>/
  写出全部文件
  计算哈希
  重载验证
  写最终 manifest
  原子重命名为 artifact_id
```

任一步失败都删除本次临时目录，不修改已存在的正式 artifact。

### 16.5 日志

日志不得输出：

- state tensor 全量数值；
- 源机器敏感绝对路径到可分发 JSON；
- 真实场景名称；
- 无必要的数据样本。

## 17. 错误模型

建议定义稳定错误码：

| 错误码 | 含义 |
|---|---|
| `E_CHECKPOINT_NOT_FOUND` | 输入路径不存在 |
| `E_UNSUPPORTED_CHECKPOINT_KIND` | 不是支持的 best checkpoint |
| `E_UNSAFE_CHECKPOINT` | `weights_only=True` 无法安全加载 |
| `E_ARGS_NOT_FOUND` | 未发现 `args.json` |
| `E_CALIBRATION_NOT_FOUND` | 未发现同折 calibration |
| `E_REFERENCE_NOT_FOUND` | 校准引用文件缺失 |
| `E_REFERENCE_PATH_ESCAPE` | 引用逃逸 fold 目录 |
| `E_SCENE_CONFLICT` | scene/city/checkpoint 冲突 |
| `E_TARGET_UNKNOWN` | 目标缺失或非法 |
| `E_MODEL_FAMILY_CONFLICT` | args 与 checkpoint 模型族冲突 |
| `E_FINGERPRINT_CONFLICT` | 数据指纹冲突 |
| `E_FEATURE_CONTRACT_CONFLICT` | 特征列、均值、标准差或 manifest 冲突 |
| `E_UNSUPPORTED_MODEL_CONFIG` | 未支持的网络配置 |
| `E_UNSUPPORTED_CALIBRATION_TYPE` | 未支持校准类型 |
| `E_SOURCE_STRICT_LOAD` | PyTorch 参考模型 strict load 失败 |
| `E_PARAMETER_MAPPING` | 参数未完全映射或 shape 错误 |
| `E_MS_STRICT_LOAD` | MindSpore strict load 失败 |
| `E_NUMERICAL_PARITY` | 前向结果超过阈值 |
| `E_ARTIFACT_RELOAD` | 写出后无法重载或复验 |
| `E_OUTPUT_EXISTS` | 输出已存在且未指定 force |

错误消息必须包含：

```text
error_code
简短原因
相关文件角色
期望值与实际值
下一步操作
```

不得在错误后自动换用其他 checkpoint。

## 18. 测试策略

### 18.1 单元测试

#### discovery

- 标准目录自动发现；
- 显式 args/calibration 覆盖；
- checkpoint 被单独复制；
- fold 路径异常；
- reference `..` 逃逸；
- scene/city 冲突。

#### schema

- checkpoint 必需字段；
- best/last 区分；
- 非法目标；
- 非法模型族；
- fingerprint 冲突；
- 特征长度冲突；
- NaN/Inf。

#### model spec

- DNN hidden dims 解析；
- CNN channels/kernel 解析；
- RNN cell/layers/direction；
- Transformer d_model/heads/layers/ff_dim；
- `standard`/`rigid_ground_legacy` 源布局变体；并验证该字段不参与场景分组或回退。

#### mapping

- Dense；
- Conv1d；
- BatchNorm 状态名；
- LayerNorm；
- GRU 门顺序；
- Transformer QKV split/merge；
- ignored tensor 白名单；
- 源/目标覆盖率。

#### preprocessing/postprocessing

- 特征重排；
- std=0 处理；
- 各 target mode 反变换；
- prediction bounds；
- 四种当前 calibration；
- NPZ `allow_pickle=False`。

### 18.2 集成测试

最少矩阵：

```text
standard source layout × {dnn, cnn, rnn, transformer}
rigid_ground_legacy source layout × {dnn, cnn, rnn, transformer}
```

随后扩展到当前 29 种参数结构签名。

每个 integration case 必须检查：

```text
source discovery
schema validation
PyTorch strict load
MindSpore mapping
MindSpore strict load
network parity
artifact write
artifact reload
manifest hashes
```

### 18.3 Fixtures

仓库不应提交大体积生产 checkpoint。建议：

- 单元测试用小尺寸、确定性合成模型；
- golden metadata 使用匿名化小 JSON；
- 大模型集成测试由 `PT2MS_BASELINE_ARTIFACT_ROOT` 指向外部只读目录；
- CI 无真实模型时运行全部单元测试和小模型集成测试；
- 发布候选在受控环境运行真实 29-signature matrix。

### 18.4 测试不得做的事

- 不修改源 production 文件；
- 不回退 research；
- 不用另一个场景 checkpoint 补测试；
- 不把 `quality_blocked` 变成通过模型；
- 不因 MindSpore 不可用而静默跳过发布门禁。

## 19. CI 与发布

### 19.1 基础 CI

```text
lint
type/schema checks
unit tests
small synthetic PyTorch->MindSpore conversions
artifact reload tests
wheel build
```

### 19.2 平台 CI

最低平台：

```text
Windows x64 + Python 3.11 + MindSpore CPU
Linux x86_64 + Python 3.11 + MindSpore CPU
```

若制品最终用于 Ascend，再增加：

```text
Linux + 对应 CANN + MindSpore 2.9 + Ascend smoke test
```

### 19.3 版本策略

转换器版本与 artifact schema 分开：

```text
converter_version       0.x / 1.x
artifact_schema_version 1
source_contract         six_scene_pytorch_baseline_v1
```

任何会改变网络数值、参数映射或后处理语义的变更必须：

- 增加 converter minor/major 版本；
- 重跑真实 signature matrix；
- 在 manifest 中记录新版本；
- 不覆盖旧 artifact。

## 20. 实施阶段

### Phase 0：项目骨架与环境

交付：

- 新仓库；
- Python 3.11 独立 venv；
- PyTorch/MindSpore CPU 环境验证；
- CLI 空壳；
- CI。

完成标准：`pt2ms --version` 和 MindSpore `run_check()` 通过。

### Phase 1：源契约与单路径发现

交付：

- checkpoint 安全读取；
- args/feature/calibration/reference 发现；
- `ModelSpec`；
- `pt2ms inspect`；
- 身份和 fingerprint 门禁。

完成标准：对当前 72 suite 的任意 best checkpoint 都能正确 inspect，不写制品。

### Phase 2：DNN 与 CNN

交付：

- 两类 PyTorch reference models；
- 两类 MindSpore models；
- Dense/Conv/BN/LN 映射；
- 数值对齐；
- `.ckpt` 写出和重载。

完成标准：覆盖 DNN/CNN 当前所有结构签名。

### Phase 3：RNN 与 Transformer

交付：

- GRU 参数布局验证；
- Transformer QKV 与 pre-norm 对齐；
- 必要的 custom reference cells；
- 全模型族对齐。

完成标准：四模型族均通过阈值，源和目标参数覆盖率 100%。

### Phase 4：完整推理 sidecar

交付：

- preprocessing/postprocessing；
- 四种 production calibration；
- terrain reference 打包；
- runtime loader；
- artifact manifest。

完成标准：制品在新进程中独立加载并对已工程化特征完成确定性推理。

### Phase 5：真实产物验收

交付：

- 当前 29-signature matrix 报告；
- Windows CPU 验收；
- 目标硬件 smoke test；
- 开发者与使用者文档；
- 0.1.0 wheel。

完成标准：所有被验收 checkpoint 都单文件调用成功，无跨场景回退，无数值门禁失败。

## 21. 1.0 验收标准

### 功能

- [ ] `pt2ms checkpoint_best.pt` 是完整可用主路径。
- [ ] 自动发现 args、calibration 和 reference。
- [ ] 支持 DNN、CNN、RNN、Transformer。
- [ ] 支持 `standard` 与 `rigid_ground_legacy` 源布局；六场景仍按场景 ID 并列验收。
- [ ] 输出 `.ckpt` 和完整 sidecar。
- [ ] 输出可由独立 runtime 加载。

### 正确性

- [ ] PyTorch reference strict load 通过。
- [ ] 100% 源参数已消费或明确忽略。
- [ ] 100% 目标参数已初始化。
- [ ] MindSpore strict load 通过。
- [ ] 前向误差满足模型族阈值。
- [ ] 保存后重载误差仍满足阈值。
- [ ] fingerprint 和身份全链一致。

### 安全性

- [ ] 所有 `.pt` 使用 `weights_only=True`。
- [ ] 所有 `.npz` 使用 `allow_pickle=False`。
- [ ] reference 不得逃逸 fold 目录。
- [ ] 输出原子写入。
- [ ] 默认不覆盖已有制品。

### 易用性

- [ ] 正常使用只需一个 checkpoint 路径。
- [ ] 缺失伴随文件时给出精确路径和修复建议。
- [ ] 日志明确显示 identity、输出位置和 parity 状态。
- [ ] `inspect` 可在转换前检查最小单元。
- [ ] 文档包含 Windows CPU 从零安装步骤。

## 22. 已知风险与控制

| 风险 | 影响 | 控制措施 |
|---|---|---|
| 单 `.pt` 缺少完整网络语义 | 构造错误网络 | 必须发现或显式提供 args；禁止猜测 |
| BatchNorm 参数名和训练语义不同 | 推理偏差 | 显式映射四个持久状态；eval 对齐 |
| GRU 门顺序或 bias 布局不同 | 大幅数值错误 | 门级测试；必要时 custom GRU |
| Transformer QKV/LayerNorm 差异 | 隐蔽数值误差 | 语义映射；pre-norm 明确；逐层对齐 |
| GELU 近似方式不同 | 小但累计的偏差 | 使用 exact GELU；固定版本 |
| CNN padding 默认值不同 | shape/数值错误 | 显式 `pad_mode`、padding、bias |
| 特征顺序错误 | 完全错误预测 | checkpoint `feature_columns` 是唯一顺序真值 |
| 校准文件漏打包 | 网络值对但最终值错 | calibration 必需；引用递归白名单打包 |
| 旧/跨场景 checkpoint | 科学身份错误 | scene/target/family/fingerprint 门禁 |
| Windows GPU 不支持 | 环境失败 | Windows CPU 转换；Linux 目标硬件验收 |
| 输出只含 `.ckpt` 不可自描述 | 难以部署 | artifact 目录 + manifest + model spec + sidecar |

## 23. 源项目事实入口（跨仓库路径）

以下文件只用于开发时理解源契约。所有路径都以 `<SOURCE_PROJECT_ROOT>` 为显式绝对根目录；它们不能相对于 `<CONVERTER_ROOT>`、文档目录或当前工作目录解析。新项目运行时不得 import 它们：

```text
<MODEL_BASELINES_ROOT>/registry.json

<SOURCE_PROJECT_ROOT>/projects/shared/physics-core/src/physics_core/training_core.py
<SOURCE_PROJECT_ROOT>/projects/shared/physics-core/src/physics_core/training.py
<SOURCE_PROJECT_ROOT>/projects/shared/physics-core/src/physics_core/features.py
<SOURCE_PROJECT_ROOT>/projects/services/prediction-api/src/prediction_api/services/model_registry.py
<SOURCE_PROJECT_ROOT>/projects/services/prediction-api/src/prediction_api/services/prediction_loader.py

<SOURCE_PROJECT_ROOT>/projects/models/urban-dnn-physics-three-targets/src/urban_dnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/urban-cnn-physics-three-targets/src/urban_cnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/urban-rnn-physics-three-targets/src/urban_rnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/urban-transformer-physics-three-targets/src/urban_transformer_three_targets/model.py

<SOURCE_PROJECT_ROOT>/projects/models/terrain-dnn-physics-three-targets/src/terrain_dnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/terrain-cnn-physics-three-targets/src/terrain_cnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/terrain-rnn-physics-three-targets/src/terrain_rnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/terrain-transformer-physics-three-targets/src/terrain_transformer_three_targets/model.py

<SOURCE_PROJECT_ROOT>/projects/models/rigid-ground-dnn-physics-three-targets/src/rigid_ground_dnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/rigid-ground-cnn-physics-three-targets/src/rigid_ground_cnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/rigid-ground-rnn-physics-three-targets/src/rigid_ground_rnn_three_targets/model.py
<SOURCE_PROJECT_ROOT>/projects/models/rigid-ground-transformer-physics-three-targets/src/rigid_ground_transformer_three_targets/model.py
```

上述 `urban-*`、`terrain-*` 名称只是源仓库中的历史模块路径。转换器的公共 schema 仍只注册六个并列 scene ID，不创建同名场景分类层。

若开发环境没有 `<SOURCE_PROJECT_ROOT>`，转换器仍应能够依据已版本化的源契约 schema、独立参考模型和 golden fixtures 完成构建与普通转换；此时只跳过明确标记为“源仓库契约漂移检查”的开发测试，不能跳过 MindSpore 参数映射和数值对齐门禁。

关键事实：

- checkpoint 保存逻辑在 `training_core.py` 的 fold 训练段；
- 输入列重排和标准化逻辑在 `prediction_loader.py::_feature_matrix_for_checkpoint`；
- 目标反变换在 `training_core.py::_inverse_target`；
- calibration 及 terrain reference 在 `training_core.py` 和 `prediction_loader.py`；
- production 模型身份和 fingerprint 门禁在 `model_registry.py`；
- 四类 PyTorch 网络结构在对应模型项目的 `model.py`。

## 24. 官方技术资料

- MindSpore 2.9 模型迁移：<https://www.mindspore.cn/tutorials/en/r2.9.0/model_migration/model_migration.html>
- MindSpore 安装选择器：<https://www.mindspore.cn/install/en>
- MindSpore `save_checkpoint`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/mindspore/mindspore.save_checkpoint.html>
- MindSpore `load_checkpoint`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/mindspore/mindspore.load_checkpoint.html>
- MindSpore `load_param_into_net`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/mindspore/mindspore.load_param_into_net.html>
- MindSpore `GRU`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/nn/mindspore.nn.GRU.html>
- MindSpore `TransformerEncoderLayer`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/nn/mindspore.nn.TransformerEncoderLayer.html>
- MindSpore `Conv1d`：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/nn/mindspore.nn.Conv1d.html>
- MindSpore MindIR 导出：<https://www.mindspore.cn/docs/en/r2.9.0/api_python/mindspore/mindspore.export.html>
- PyTorch 安全加载：<https://docs.pytorch.org/docs/stable/generated/torch.load.html>
- PyTorch serialization：<https://docs.pytorch.org/docs/stable/notes/serialization.html>

## 25. 最终建议

新项目 1.0 应坚持以下边界：

1. 命令行只要求一个 `checkpoint_best.pt` 路径。
2. 物理上自动发现同目标 `args.json` 和同折校准资源。
3. 孤立 `.pt` 缺少 args 时严格失败，不猜测。
4. 输出一个自描述 artifact 目录，而不是一个失去上下文的裸 `.ckpt`。
5. 先保证 `.ckpt` + sidecar + 数值对齐；MindIR 后置。
6. 只做确定性推理，不迁移训练和 MC Dropout。
7. 新项目内保留 PyTorch reference models，作为转换正确性的永久 oracle。
8. 任何未知结构或未知校准都 fail closed。

这套设计同时满足两点：对使用者而言每次只传一个 `.pt` 路径；对开发和科学审计而言，转换过程仍然拥有构造正确 MindSpore 网络、恢复输入输出语义和复现最终预测所必需的全部上下文。
