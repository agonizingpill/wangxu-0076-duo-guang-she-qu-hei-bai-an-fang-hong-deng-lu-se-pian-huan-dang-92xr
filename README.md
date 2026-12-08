# 惰光 · 社区黑白暗房红灯滤色片换档复照

青迳社区暗房由三个志愿值班员轮换黑白课。红灯滤色片换装时，肉眼亮度不能说明不同相纸的感光变化。旧流程偶尔拿错相纸批次，把未曝光条与实物混记，或在旧序号已经变更时继续签原任务。本服务跟踪灯框与序号、传感器剂量、同批次对照纸条和换档签单。数据与阈值均为合成课堂模拟。

| 角色 | 职责 |
|---|---|
| operator | 开复照、录三通道、提交估计及独立实纸执据 |
| admin | 录参考照度和签物理换档 |
| viewer | 查设备、相纸、模型及换档证 |

1. 09:00 查 `RED-HALL` 当前装片 `R-OLD`。
2. 09:03 核 `R-NEW` 适配矩形框，与相纸批 `RC-J08` 同次测试。
3. 09:10 抄传感器三通道和试照分钟数。
4. 09:15 模型给出相纸增雾预测。漏蓝高则提示保持旧片。
5. 09:25 修正后复测，另留未照纸条和同批曝光纸条。
6. 09:35 核实物差值 0.013 与候选装片序号。
7. 09:40 主管用现场定位签交换序号。

## 启动

```sh
cp .env.example .env
docker compose config --quiet
docker compose up -d --build --wait
docker compose exec -T backend python -m scripts.seed_demo
```

查 `docker compose port gateway 80`、`GET /health`、`GET /openapi.json`。 `POST /auth/login` 接收 `username`、`password` 返回 Bearer Token。演示账号 `admin`、`operator`、`viewer` 的密码依次为 `admin-wangxu-demo`、`operator-wangxu-demo`、`viewer-wangxu-demo`。

读 `GET /darkrooms/RED-HALL`。 用 `POST /filter-trials` 开案，在试验子路径 `/photometer`、`/fog-model`、`/paper-exposure` 和 `/replacement` 依次提交，或读取 `GET /jobs/{id}`、`GET /filter-trials/{code}`。

## 500 张历史单批量重放

旧释放规则只看 `预测增雾 + 训练集均方根误差 <= 0.05`，而训练 RMSE 是样本内残差、偏乐观；绿色通道读数偏低的压线单因此出现“预测 ready、同批纸条实测超雾”。新规则（`domain/fog_gate.py`，版本 `pcr-conservative-v2`）在同一条“标准化剂量 → 两主成分 → 岭回归”模型上改用：

```
upper_fog = predicted + 1.645 * 5折交叉验证RMSE * (1 + 杠杆系数)
          + 密度测量缓冲 0.0025
          + 低绿亏量补偿（绿通道相对蓝通道历史关系异常偏低时）
```

`upper_fog <= 0.05` 才给 `ready`；重放终判还必须同时满足同批纸条差值在 `[-0.010, 0.050]`。因此压线超雾单一律 `hold`，清晰安全单（纸条差值 ≤ 0.04）几乎全部放行。

批量重放入口（容器内）：

```sh
# 零参数：库中已有 history_orders / filter_trials 就按库重放；
# 否则生成确定性的 500 张历史单（含 56 张低绿压线单、12 张已签换档证、
# 以及晚到参考纸样），重放后打印 JSON 报告并自检全部安全指标
docker compose exec -T backend python -m scripts.replay_history

# 重放外部夹具（JSON 数组或 {"orders":[...]}，亦支持 CSV）
docker compose exec -T backend python -m scripts.replay_history \
  --input /tmp/orders.json --label grader-500 --strict --output /tmp/report.json

# 等价入口：python -m scripts.replay / python -m scripts.batch_replay
```

报告关键字段：`total=500`、`throughput_per_sec`（整批计算+落库耗时，本机约 3000–7500 笔/秒，要求 ≥125）、`false_release`（必须为 0）、`safe_block_rate`、`certificates_preserved`、`idempotency`（二次重放后 `paper_allocations`/`paper_exposures` 不增加、最新结论一致）、`checks`。

HTTP 等价面（operator/admin 可触发，任意登录角色可回读）：

| 方法与路径 | 用途 |
|---|---|
| `POST /replay/run` | 内联 `{"orders":[...]}` 重放；不传 orders 则重放库内历史单 |
| `POST /replay/history`、`POST /replay`、`POST /batch-replay` | 重放库内 `history_orders`（无则回退 `filter_trials` 最新仪表/纸条链） |
| `GET /replay/batches`、`GET /replay/batches/{id}` | 批次列表与每单明细 |
| `GET /replay/orders`、`GET /replay/orders/{code}` | 每张原复照单的最新放行结果（含预测/上界/纸条实测/依据） |
| `GET /filter-trials/{code}` | 原接口响应新增 `replay` 字段，结果直接回读在原单上 |

持久化（迁移 `030_replay_history.sql`）：`history_orders` 为原复照单台账，`replay_batches`/`replay_order_results` 保留每次重放，`replay_latest` 是每单最新结论，`paper_allocations` 以 `order_code` 唯一约束保证**同一张单重试预测/重复重放只占一对纸**。

晚到参考纸样的处理：重放始终用当前 `photometry_reference`（含晚到记录）重算指纹并复核**未签单**；已有 `filter_releases` 换档证只做快照比对、绝不 UPDATE/DELETE，也不改动 `installed_filters`，证书内原预测的 `training_sha256` 保持历史值。

回归测试（无需外部服务的门控单测 + 有 `DATABASE_URL` 时自动运行的库集成测试）：

```sh
cd backend && python -m pytest tests/ -q
```


| 技术 | 用途 |
|---|---|
| Python 3.12 / FastAPI | 资产、相纸和换装接口 |
| NumPy / scikit-learn | 主成分和岭回归 |
| PostgreSQL | 独立读数、纸片与实物签 |
| Redis / Nginx | worker 心跳、网关 |
| Docker Compose | 五服务 |

`.env.example` 提供三端口、数据库、JWT 和 seed 配置。初次可覆写 `DEMO_ADMIN_PASSWORD`、`DEMO_OPERATOR_PASSWORD`、`DEMO_VIEWER_PASSWORD`，关闭 demo 用 `SEED_DEMO=false`。本机进入 `backend/` 安装依赖，设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET`、`PROJECT_ID` 后运行 `uvicorn main:app` 和 `python -m core.queue_worker`。

模型只用同相纸类历史，将通道读数乘试照时间。标准化剂量后取两主成分并拟合增雾，记录 explained variance、残差与参考摘要。释放规则审查预测加均方根误差、同批相纸实测和物理序号。 `PaperClass` 见 `backend/domain/contracts.py`、迁移 010。MIT License，见 [LICENSE](LICENSE)。

## 目录结构

```text
├── backend/                       FastAPI 应用、业务处理和后台任务
│   ├── main.py                    应用入口，注册 API 路由并在启动时执行数据库迁移
│   ├── Dockerfile                 构建 API 和 worker 共用的 Python 镜像
│   ├── requirements.txt           Python 依赖清单
│   ├── core/                      运行配置、权限、数据库、审计与任务队列
│   │   ├── config.py              读取数据库、Redis 和应用运行配置
│   │   ├── auth_routes.py         登录和身份查询接口
│   │   ├── jobs.py                后台任务入队与状态查询
│   │   └── queue_worker.py        从 PostgreSQL 取任务，执行后记录结果并更新 Redis 心跳
│   ├── domain/                    暗房灯框、滤片标定、相纸试照及换档签收
│   │   ├── routes.py              业务 API 的路由入口
│   │   ├── filter_calibration.py  提交相纸起雾预测，复核试照证据后签发换档
│   │   ├── fog_gate.py            保守上界释放门控（交叉验证 RMSE + 低绿补偿）与批量评分
│   │   ├── replay.py              500 单批量重放引擎、幂等占纸、证书封存与结果回读
│   │   ├── replay_routes.py       /replay/* 与 /batch-replay HTTP 接口
│   │   ├── history_data.py        确定性 500 张历史单、压线队列、已签证书与晚到纸样
│   │   ├── principal_response.py  用主成分回归估计相纸起雾程度
│   │   ├── exposure_trials.py     管理相纸批次和对照试照
│   │   ├── installation.py        核对已用滤片、候选滤片及实体灯框的兼容性
│   │   ├── tasks.py               为 worker 注册本项目的异步任务
│   │   └── seed.py                准备业务演示数据
│   ├── migrations/                按编号执行的 PostgreSQL 迁移，覆盖暗房器材、滤片曝光、换装凭证与重放台账
│   │   ├── 001_core.sql           创建账号、审计事件和任务队列表
│   │   ├── 020_filter_exposure.sql
│   │   └── 030_replay_history.sql 历史单、重放批次/结果/最新结论与占纸台账
│   ├── scripts/                   演示环境初始化与批量重放命令
│   │   ├── seed_demo.py           初始化演示账号并导入业务样例
│   │   ├── replay_history.py      `python -m scripts.replay_history` 批量重放入口
│   │   ├── replay.py / batch_replay.py  等价短入口
│   │   └── ...
│   └── tests/                     门控回归与重放集成测试（`pytest`）
├── gateway/                       Nginx 网关配置
│   └── default.conf               转发 HTTP 请求到 API，并限制登录频率
├── .env.example                   本地启动所需的环境变量示例
└── docker-compose.yml             编排网关、API、worker、PostgreSQL 与 Redis
```
