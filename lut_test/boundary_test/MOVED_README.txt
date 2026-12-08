归档位置：lut_test/boundary_test

本目录由原项目根目录的 boundary_test 整体移动而来。
未继续运行任何模型、指令级、RTL或综合实验。
实验原始结果、配置、历史日志和冻结参考文件按字节保持不变。

为适应新层级，只调整了common.py的仓库/归档定位及每次执行的工作区保护快照，
run.py的保护入口，以及README、HTML和报告生成器中的运行路径。
数值引擎engine.py、计时配置和结果均未改动。
旧内容保存在relocation_originals，原哈希见relocation_manifest.json。
manifest.json更新为迁移后的文件清单；历史结果中的版本/哈希仍代表当时的实验。

后续需要复现时使用aichip，先执行阶段0建立当前工作区的保护快照：
Set-Location 'E:\Projects\codex\6053_project\lut_test\boundary_test'
python -B run.py --stage 0

冻结源使用同仓库的lut_test/project，无需更改仓库顶层的原始实现。
当前整理不执行上述命令；缓存留在本地并被Git忽略。
