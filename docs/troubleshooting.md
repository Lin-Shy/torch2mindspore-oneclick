# 故障排查

转换失败时，窗口会显示 `E_*` 错误码和具体原因。普通用户不需要修改参数，只需根据下表恢复正确的模型文件。

| 错误码 | 常见原因 | 处理方法 |
|---|---|---|
| `E_CHECKPOINT_NOT_FOUND` | 路径错误或文件已移动 | 重新选择真实存在的 `checkpoint_best.pt` |
| `E_UNSUPPORTED_CHECKPOINT_KIND` | 使用了 `checkpoint_last.pt`，或 checkpoint 不在 fold 目录中 | 使用原目录中的 `fold-01` 至 `fold-05/checkpoint_best.pt` |
| `E_ARGS_NOT_FOUND` | fold 上一级缺少 `args.json` | 从同一模型的原始生产目录恢复该文件 |
| `E_CALIBRATION_NOT_FOUND` | checkpoint 同目录缺少 `calibration.json` | 从同一 fold 恢复该文件 |
| `E_REFERENCE_NOT_FOUND` | calibration 引用的 NPZ/JSON 文件缺失 | 把原引用文件恢复到 calibration 所在目录 |
| `E_REFERENCE_PATH_ESCAPE` | calibration 中记录了目录或绝对路径 | 使用原始、未经修改的 calibration 和同目录引用文件 |
| `E_SCENE_CONFLICT` / `E_FINGERPRINT_CONFLICT` | 混用了其他场景或数据版本的文件 | 恢复同一训练任务生成的完整目录 |
| `E_SOURCE_STRICT_LOAD` | 配置与 checkpoint 网络结构不一致 | 不要手动拼接文件，恢复 checkpoint 原始目录 |
| `E_PARAMETER_MAPPING` | 权重 shape 或映射覆盖率异常 | 确认模型文件完整；仍失败时把完整错误信息交给维护人员 |
| `E_NUMERICAL_PARITY` | PyTorch 与 MindSpore 输出误差超限 | 不要使用该转换结果，把错误信息交给维护人员 |
| `E_ARTIFACT_RELOAD` | 写出的模型无法严格重载 | 检查磁盘状态并重新运行；仍失败时联系维护人员 |
| `E_IO` | 输出目录不可写、磁盘空间不足或文件被占用 | 关闭占用程序、确认磁盘空间后重试 |

## 环境安装失败

如果 `setup_environment.cmd` 失败，请检查：

- Python 版本必须是 3.11；
- 网络可以访问 PyTorch 和 MindSpore 软件源；
- 项目目录具有写权限；
- 杀毒软件没有阻止 `.venv` 中的 Python。

安装成功时应看到 MindSpore CPU 检查通过的信息。
