# ESG 服务器项目盘点

2026-12-24 · ESGAIserver · [返回平台方案](README.md)

按两个指定根目录的一级条目盘点，orc 下进入实际仓库。共 19 项，其中 16 项有代码、2 项为空、1 项为资源。逐项查看目录和可用的项目说明，抽读代表性源码、索引与部署说明。下表是静态证据和接入建议，不能据此认定服务在线或某权重正在生产使用。未逐行审计全仓、递归清点第三方库或核验样本。

## /home/pzq/projects

| 项目 | 现有能力与证据（相对项目根） | 建议接入点与边界 |
|---|---|---|
| knowledge | 企业文档问答，src/ingest.py、src/rag_agent.py 管理入库和检索 | 后续单独记录文档快照、分块策略、嵌入版本和检索评测。首期不接文档内容 |
| VideoInspector | server/README.md、server/model_spec.py、tools/model_build.py 描述整帧检测、人体裁剪分类、DeepStream 构建和分版本目录 | 首个发布目标。复用 model.gies 和 artifact_version。API-v1.md 仍标为草案，不能依赖未确认的热切换接口 |
| helmet | train.py、utils/fetch_false_no_helmet.py、utils/eval_final_20261223.py，含现场难例与固定评估 | 首个检测项目。分别展示新旧场景、暗光、软帽和现场代理指标，补全事件真值 |
| yoloConst | utils/check_dataset_integrity.py、src/bev_processor.py、README.md，人员与设备地面距离报警 | 把标定矩阵与摄像头绑定，回放验证距离误差和越界事件 |
| smoke | train.py、server/README.md、server/main.py，人体与抽烟行为两阶段检测 | 单列抽烟任务，记录人体模型和单阶段回退模式，避免与火灾烟雾合并 |
| gprBox | scripts/train.py、scripts/eval_cross_dataset.py、deploy/README.md，GPR 漏失检测、跨集测试和 CPU 服务 | 保留切片与拼接参数，cavities 与 lose 需要类别映射。用 CPU 目标验收耗时 |
| huawei | scripts/build_unified_val.py 按组冻结划分，deepstream_worker.py 有影子处理路径，docs/pcu_calculation_rules.md 定义业务规则 | 借鉴分组划分。过线计数按时段和车型核对，保存区域、跟踪器及换算规则版本 |
| harness | scripts/build_clean_dataset.py、train.py、train_cls.py，人员框清洗与检测、分类训练 | 分开登记两种输出，检查上游裁剪和 wear 语义 |
| ppeVest | training/manifest.py、scripts/evaluate_thresholds.py，带来源和摘要的分类清单、固定现场集阈值扫描 | 第二个任务模板。保留 letterbox、增强来源、类别顺序和工作阈值 |
| BarriGuard | README.md、deploy/app、check_deploy.py，水马与灯具、镜头偏移和持续观测 | 复用静态发布检查思路。绑定参考图库和时间窗，按完整周期回放 |

## /home/lsb

| 项目或目录 | 现有能力与证据 | 建议接入点与边界 |
|---|---|---|
| fire_smoke_detection | train_yolo26s.py 支持 --check，prepare_ecdet_coco.py，scripts/realtime_app.py、scripts/vlm_review.py | 借鉴训练前检查。区分检测、跟踪确认和视觉语言模型复核的各段耗时、漏报 |
| monthly_report | 目录为空 | 暂无接入对象 |
| harness_detection | README.md、live_harness.py，人体裁剪后由视觉语言模型判断橙色后扣式安全带 | 现有普通佩戴标签不足以证明款式判断准确。需补颜色、款式、不可判定真值 |
| model | 可见 Qwen2.5-VL-7B-Instruct-AWQ 子目录 | 仅登记资源引用，来源和使用权限待核实 |
| life_jacket | tools/split_finetune_dataset.py、utils/finetune_yolo26s.py、experiments/index.csv，分组划分和继承参数的微调 | 第二个只读索引。必须捕获父权重、实际生效参数和提前停止原因 |
| HK-plate-recognition | tools/clean_hk_plate_dataset.py、tools/image_quality_audit.py，有源图去重。docs/architecture.md 标注方案待实测 | 先接质量报告。四角点与整牌识别分别验收，限制原图和号码访问 |
| Algorithm_management | 目录为空 | 可作为将来的服务部署位置，本次只在 Windows 工作区交付文档 |
| server_inspector | README.md、inspector.py，按项目聚合容器、GPU、磁盘和重启信息 | 优先链接现有页面。若需同步，只取允许的状态字段，独立标识模型质量 |
| orc/orc | README.md、scripts/benchmark_osd_cells.py，视频时间叠字识别与离线 A/B 对比 | 复用离线对照思路。区分视频源异常、识别失败和服务故障 |

## 首批数据对接

静态读取两个 experiments/index.csv 得到以下快照。数量是索引行数，未验证每行产物是否存在。

| 目标字段 | helmet（7 行） | life_jacket（2 行） |
|---|---|---|
| 唯一来源 | 项目 + run_id | 项目 + run_id |
| 任务上下文 | group 另存实验组，任务由项目声明 | task |
| 数据引用 | data | dataset |
| 训练信息 | model、config | model、epochs、lr0、freeze、device |
| 证据引用 | summary、results、log、metrics_summary | summary、weights |
| 状态 | 2 行固定独立测试已评，2 行训练后待独测，2 行仅旧场景评估，1 行基线评估完成 | 1 行第 10 轮后停止，1 行完成 |

保留 date 原值及 status 原文。训练、评估、发布分列，缺证据显示未知。摘要只供阅读，结构化指标从经确认的报告导入。旧路径没有内容摘要时只做引用，不能冒充冻结版本。索引更新时保存来源行修订历史，冲突进入复核。
