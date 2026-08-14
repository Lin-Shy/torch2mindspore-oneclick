# Torch2MindSpore OneClick

Torch2MindSpore OneClick 是一个面向普通用户的 PyTorch 到 MindSpore 一键模型转换工具。用户不需要学习命令行参数，只需准备完整的 `checkpoint_best.pt` 推理单元，然后把 checkpoint 交给运行脚本即可。

项目仓库：<https://github.com/Lin-Shy/torch2mindspore-oneclick>

工具会自动完成文件发现、模型检查、PyTorch 到 MindSpore 权重转换、数值一致性验证和制品写出。所有安全与正确性检查固定开启，不能被跳过。

## 第一次使用：安装环境

确保电脑已经安装 Python 3.11，然后双击：

```text
setup_environment.cmd
```

脚本会在项目目录创建 `.venv` 并安装 PyTorch 2.6 CPU、MindSpore 2.9 CPU 和转换工具。首次安装需要联网，可能耗时数分钟。

## 转换模型

推荐直接把 `checkpoint_best.pt` 文件拖到：

```text
convert_model.cmd
```

也可以双击 `convert_model.cmd`，粘贴 checkpoint 完整路径后按回车。

如果习惯在 PowerShell 中运行，只需：

```powershell
.\convert_model.cmd "D:\模型目录\fold-01\checkpoint_best.pt"
```

转换结果固定保存在项目根目录的 `outputs` 中。重复转换同一个 checkpoint 时，工具会安全替换它对应的同一个制品目录，不需要用户处理覆盖选项。

## 模型文件要求

checkpoint 必须保留在完整目录中：

```text
<target_dir>/
  args.json
  feature_manifest.json          # 可选
  fold-01/
    checkpoint_best.pt
    calibration.json
    ...校准引用文件
```

`fold-01` 也可以是 `fold-02` 至 `fold-05`。不要只复制一个 `.pt` 文件；模型结构、特征顺序和校准规则需要由同一目录中的伴随文件确定。

## 如何判断成功

成功时窗口会显示：

```text
转换成功
模型：terrain2 / peak / dnn / fold-01
输出：...\outputs\artifact-id
验证：通过（最大绝对误差 ...，最大相对误差 ...）
```

只有通过完整验证的模型才会写成可部署制品。如果任何文件缺失、模型身份不一致或跨框架误差超限，转换会停止并显示原因。

## 详细说明

- [使用说明](docs/使用说明.md)
- [故障排查](docs/troubleshooting.md)
