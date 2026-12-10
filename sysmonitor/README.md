# sysmonitor — 本地 AI 工作站实时监控

终端里的 nvtop 式监控（另有同数据的 **Web 看板**），**只呈现当前的压力与负载**（不画时间曲线）：
**GPU 算力/显存/带宽 + CPU/内存/磁盘 + 网络收发 + 磁盘 I/O + 全系统进程 + LLM 模型吞吐**
（t/s 生成速率、p/s Prompt 处理速率、Prompt 进度动画、slots 占用/排队、累计 tokens）。
数据源：`nvidia-smi`、`psutil`、同构网关 `GET /v1/gateway/status`；若网关返回 404（如 DGX Spark 独立栈），回退 `GET /v1/models`，以 OpenAI 兼容模式报告服务在线与模型列表。

所有百分比都是一行式**当前值仪表**：`▰▱▱▱▱▱` ▰=已占用、▱=余量，即采即画。
配色语义：压力类（算力/带宽/CPU/交换/磁盘）按值分级着色 —— <span>绿 &lt;60%</span>、
<span>黄 60–85%</span>、<span>红 ≥85%</span>；容量类（显存/内存）固定青蓝 ——
模型常驻显存是"占"不是"忙"，避免误读为过载。

## 快速开始

```bash
cd ~/AI
python3 sysmonitor/sysmon.py            # 图形界面（推荐，需要 256 色终端 ≥100x30）
python3 sysmonitor/sysmon_web.py        # 浏览器看板 http://<本机IP>:8088（局域网可访问）
python3 sysmonitor/sysmon_text.py -w    # 文本刷新版（适合 ssh / 窄终端 / 录日志）
```

依赖：Python 3 + `psutil`（`pip install psutil`）。无 NVIDIA 显卡时自动隐藏 GPU 面板；
网关不可达时 LLM 面板显示离线，其余照常。

## 四个脚本

| 脚本 | 用途 |
|---|---|
| `sysmon.py` | curses 交互式 TUI，全功能 + 快捷键 |
| `sysmon_text.py` | 纯文本快照/刷新，可管道、可重定向日志 |
| `sysmon_web.py` | **Web GUI**：浏览器实时看板（支持跟随系统 / 浅色 / 深色，内含 7 套暗色配色，自动刷新，见下） |
| `sysmon_capture.py` | 离线渲染一屏存 `sysmon_screenshot.txt`（写文档/报告用；环境变量 `CAP_ROWS/CAP_COLS/CAP_FRAMES` 控制画布） |

## sysmon.py（curses 版）

```bash
python3 sysmon.py                       # 默认：数据 1s 刷新、catppuccin-mocha 主题
python3 sysmon.py -i 0.5                # 数据采样间隔（动画独立 ~8fps，不受 -i 影响）
python3 sysmon.py --theme dracula       # 指定配色主题
python3 sysmon.py --gateway http://192.168.0.103:8000   # 远程网关
python3 sysmon.py --no-anim             # 静止模式（无动画）
python3 sysmon.py --list-themes         # 列出全部主题
```

### 快捷键

| 键 | 作用 |
|---|---|
| `M` / `m` | 模型管理：选模型与布局（单卡 / 多卡 TP / 每卡一副本负载均衡）加载、卸载单模型、全部卸载——全部经网关 API，只改当次运行，不写 models.json |
| `Space` | 暂停/继续数据采样（数据与动效全冻结便于读数；标题墙钟继续走） |
| `A` / `a` | 开/关动画（脉冲、转圈、仪表微光、网速箭头、数值滑行；关闭即回退精确静态值） |
| `P` | 进程表排序循环：显存 → %CPU → %MEM |
| `T` | 下一个配色主题 |
| `Shift+Tab` | 上一个配色主题 |
| `q` / `Esc` | 退出 |

### 模型管理（M 键，与 Web 面板同源）

按 `M` 进入全屏模型管理界面，与网关**轻耦合**：所有能力都是调用网关
`/v1/gateway/*` API（`modes` / `load` / `unload` / `unload_all` / `ops`），
sysmonitor 不实现任何加载/卸载逻辑；网关新增布局模式时界面自动可用。

- 左栏选模型（● = 已加载），右栏选布局：`dual` 单卡（可与视频并存）、`tp` 多卡单引擎
  （整池换单请求上下文）、`replica` 每卡一副本（聚合吞吐≈×卡数）、`auto` 按 models.json 缺省
- `↑↓` 选择、`←→` 切栏、`Enter` 按选中布局异步加载（状态行轮询 `ops/{request_id}` 进度）、
  `u` 卸载选中模型、`U` 全部卸载（均有 `y` 确认；正忙/加载中的后端网关会拒绝或跳过）、
  `r` 刷新目录、`q`/`Esc` 返回监控主画面
- 布局标注 `ctx 上限需宿主执行` 时，须先在宿主跑对应 `start.sh` 命令落 `gw.max_len` 再加载才有增益；
  这里的加载只改当次运行，持久化（写 models.json）仍走 `start.sh --tp/--replicas`
- 退出管理界面不影响网关侧正在执行的加载；网关离线时其余监控面板照常

### 动效设计（参考 btop/htop 惯例，克制不扰读）

| 动效 | 表现 | 说明 |
|---|---|---|
| 平滑过渡 | 仪表条与数字在采样间隔内 ease-out 滑行（~0.5s 收敛） | 条不再每秒一跳；`A` 关/`Space` 暂停时直接显示真实值 |
| 微光扫掠 | 已填充段一个亮格自左向右漂移，其余略暗 | btop 式 shimmer；窄条（<10格）自动跳过 |
| 流向箭头 | 网速 `↓↑` 有流量时与 `⇣⇡` 交替 | 一眼区分"在流动"与"静止" |
| 进度分层 | Prompt 进度条实心段亮、余量段暗 | 与仪表同一视觉语言 |
| 阶段动画 | `⠋` Prompt 转圈 / `●○` 生成脉冲 / `◐` 加载 / 排队脉冲 | 原有保留 |

### 界面结构

```
 SYSMON  主机名  运行1d21h  时间                       ● Σ 317.3 t/s · 3912 p/s  ← 顶栏：吞吐+时长
[GPU 0] RTX PRO 6000 ...                │[GPU 1] ...          ← 每卡：温度/功耗/风扇
算力 100.0% ▰▰▰▰▰▰▰▰▰▰▰ (红)            │算力 ...              ← 三条当前值仪表
显存  93.9% ▰▰▰▰▰▰▰▰▱ (蓝) 89.8G/95.6G  │显存 ...              空闲量在明细里
带宽  52.0% ▰▰▰▰▰▱▱▱ (黄)               │带宽 ...
─────────────────────────────────────────
 LLM  Σ  317.3 t/s  3912 p/s  请求 5 ▲1排队              ● 网关   ← 聚合头（活动有脉冲）
  qwen3.8-flash-next vLLM ·GPU0,1  ⠼ Prompt ▰▰▰▰▱▱ 82% 320Ktok 12s  ← 第一行：阶段动画
  t/s   317.2  p/s   2200  ACT ▰▰▱▱ 2/2 ○+1排队  Σprompt 823M  Σgen 2.9M ← 第二行：当前值
─────────────────────────────────────────
CPU 42.3% ▰▰▰▰▱▱ load 3.9 3.0 1.8 3.96GHz │内存  70.2% ▰▰▰▰▰▰▱ 86.6G/123.3G 可用36.7G
每核 24: ▄▂█▁▆...（当前值方块）             │交换 / 磁盘 各一行仪表
 0:.. 1:.. 每核数字表（补足到右列同高）     │网络  ↓入 ↑出        ← 网卡实时速率
                                          │enp131s0 ↓14.8K/s ▱▱ ↑11.9K/s ▱▱ 192.168…
                                          │Σ累计 ↓10.0G ↑3.4G（开机以来）
                                          │磁盘 I/O  util=繁忙度
                                          │nvme0n1 12.3% ▰▰▱▱▱ 读23.1M/s 写4.5M/s
─────────────────────────────────────────
进程表（全系统，P 键切换排序 显存→%CPU→%MEM）：GPU/PID/USER/%CPU/%MEM/RSS/VRAM + 显存仪表 + 模型/命令行
```

### 显示区域

| 区域 | 内容 |
|---|---|
| GPU 面板 | 每卡：温度/功耗/风扇 + 算力、显存（已用/总量/空闲）、带宽 三条仪表 |
| LLM 面板 | 阶段动画、当前 t/s 与 p/s、ACT slot 占用仪表+排队、累计 Σ（见下表） |
| CPU 面板 | 总体仪表 + load/频率 + 每核方块图 + 每核数字表 |
| 系统仪表 | 内存（蓝，容量）、交换、磁盘（含读/写速率明细） |
| 网络 | 每活动网卡（排除 lo/veth/docker）当前 ↓入/↑出 速率 + mini 仪表 + IP + 累计流量；满格=链路速率（未知取本批最活跃口） |
| 磁盘 I/O | 物理盘 util（busy_time 差分，即盘繁忙度）+ 读/写吞吐 + IOPS，util 高=盘是瓶颈 |
| 进程表 | 全系统进程（内核线程除外）；`P` 键循环排序 显存→%CPU→%MEM；GPU 显存行带仪表与模型标签，busy 行分级高亮 |

### LLM 面板字段

| 字段 | 含义 |
|---|---|
| 阶段动画 | `⠋ Prompt ▰▱ %` 预填充中（转圈+进度条+已处理 tok+耗时）；`● 生成中` 呼吸脉冲；`◐ 加载` 转圈；`空闲 3m12s` 距上次活动 |
| `t/s` | 当前生成 tokens 速率（绿）；无活动显示 `--` |
| `p/s` | 当前 Prompt 处理 tokens 速率（琥珀）；与 t/s 独立，多路并发时可同时有值。只统计**真正计算**的 token，不含 prefix cache 命中 |
| `ACT ▰▰▱▱ 2/2` | slot 占用仪表（进行中/slot 上限）；超限画满并显示 `○+N排队`（黄，脉冲） |
| `Σprompt` `Σgen` | 自模型加载以来累计（K=千 M=百万 tokens；换模型/重启清零）。注意 Σprompt 来自引擎 prompt 计数器，**含 prefix cache 命中**，与 p/s 口径不同 |
| `● 网关` | 网关连接状态；有吞吐时脉冲动画 |

速率与进度的来源（网关侧统一采集，后台每 2s 采样，与监控端轮询频率无关）：

- **vLLM**：p/s = `iteration_tokens_total`（每个 step 实际计算的 token 数，含 prefill+decode）差分减去同期 generation 增量——实时、且 prefix cache 命中不会被计入。`prompt_tokens_total` 不能用来算速率：它按请求结束一次性入账、还含 cache 命中，会出现"一直没值/结束时虚高几个数量级"
- **llama.cpp**：读 slot 日志的 `prompt processing` 行（引擎每秒打印），按"最近是否打印过"判活跃、按 slot 合并多路并发；n_tokens 每请求重新计数，不能跨请求比增长
- vLLM 没有单请求进度，预填充时只显示 `⠋ Prompt <已处理tok> <耗时>`，**不画百分比进度条**（llama.cpp 有真实进度条）
- 一个 step 就算完的大 prefill（≥2K token）会把最近一次实测速率保留约 4 秒，避免一闪而过

### 颜色语义

| 颜色 | 含义 |
|---|---|
| 绿 ▰ | 压力 < 60% |
| 黄 ▰ | 压力 60–85%（忙） |
| 红 ▰ | 压力 ≥ 85%（满载/告警，温度同理） |
| 蓝 ▰ | 容量占用类：显存、内存（不表示压力） |
| 紫 | 模型名标签 |
| 主题强调底 | 面板标题/状态栏（深字浅底，随主题） |

## 主题（CLI 7 套暗色；Web 另有浅色）

CLI：`catppuccin-mocha`（默认）、`tokyo-night`、`nord`、`dracula`、`gruvbox-dark`、`one-dark`、`solarized-dark`
Web：`catppuccin-latte`（浅色）+ 上述 7 套暗色配色，并支持“跟随系统”

- 运行时：`T` / `Shift+Tab` 循环切换（curses 版）
- 启动指定：`--theme <名>` 或环境变量 `SYSMON_THEME=<名>`，也可直接给 JSON 文件路径
- 自定义：复制 `themes/catppuccin-mocha.json` 改色即可被自动发现。值为 256 色索引
  （0-255），`header` 可写 `{"fg":0,"bg":111}`；未写的角色沿用内置兜底（Tokyo Night 系）。
  语义角色：`header border dim accent ok warn crit mem cpu disk model` + `gpu`（面板色数组）

## sysmon_web.py（Web GUI）

```bash
python3 sysmon_web.py                     # http://<本机>:8088/（0.0.0.0，局域网可看）
python3 sysmon_web.py -i 0.5 --port 9000  # 采样间隔 / 端口（或 SYSMON_WEB_PORT）
python3 sysmon_web.py --gateway http://192.168.0.103:8000
```

- **数据与 CLI 完全一致**：直接复用 `sysmon.py` 的同一套采集器（GPU/LLM/CPU/内存/磁盘/网络/磁盘 I/O/进程），
  后台线程采样、页面轮询最新快照；纯 Python 标准库，无额外依赖
- **同语义可视化**：▰▱ 横条 = 当前值仪表，绿黄红压力分级 / 青蓝容量占用与 CLI 相同；条带光泽扫掠 = CLI 的 glint，
  宽度缓动 = CLI 的 ease-out 平滑，网速箭头流动、Prompt braille 转圈、生成脉冲、排队闪烁一应俱全
- **同快捷键**：`Space` 暂停（画面冻结后台仍采样）、`P` 进程排序循环、`T` 在浅色与暗色配色间循环；也可用顶栏“外观 / 配色”下拉与按钮
- **主题与告警**：读取 `themes/*.json`（含自定义），7 套暗色精选底色与 CLI 同名主题同色系，另有 `catppuccin-latte` 浅色；支持 `?theme=nord` 或 `?theme=light` 直链分享。Web 健康告警默认压缩为一行状态条，显示温度 83°C（预警）/88°C（严重）、压力 85%、排队与网关离线分级统计；点击“详情”展开完整告警列表
- **模型管理面板**（与 CLI 的 `M` 键同源）：左侧模型列表（运行状态每秒随快照刷新），右侧该模型的
  布局目录（单卡 / 多卡 TP / 每卡一副本负载均衡 / auto，含 note、ctx 与"当前布局"标记）；
  「按选中布局加载」走异步 `load(wait=false)` + 状态条轮询 `ops/{id}`，「卸载该模型」「全部卸载」
  （浏览器确认框）分别调 `unload` / `unload_all`。全部经 `ANY /api/gw/<path>` 轻量代理转发到网关
  `/v1/gateway/<path>`（白名单：modes/load/unload/unload_all/ops/status/gpus，4xx/5xx 原样透传），
  业务逻辑全在网关，只改当次运行、不写 models.json
- 网关离线时看板明确横幅提示，其余面板照常
- API：`GET /api/snapshot`（全量 JSON）、`/api/themes`、`/api/theme?name=`；`ANY /api/gw/*`（网关管理代理）；可对接其它仪表盘

### DGX Spark 双机模式（独立栈）

head 节点读取 `~/gateway/vllm_service.sh` 的 `PEER`（当前 `192.168.177.12`），每 5 秒通过 SSH
调用两台共同的 `~/sysmonitor/sysmon_peer.py`，在快照中返回 `cluster.nodes[]`。Web 与 9001 控制台
分别显示 head/worker 的：

- `nvidia-smi` 计算利用率、温度和功耗
- OS 统一内存已用/可用（Linux `MemTotal-MemAvailable`）
- vLLM 计算进程驻留量（`nvidia-smi --query-compute-apps` 汇总）
- `vllm_node` 容器状态与 SSH 在线状态

GB10 无独立显存容量，`nvidia-smi` 的 memory total 为 `[N/A]`；界面显示为**统一内存**，并将
vLLM 驻留量与 OS 占用分开，避免把两者混为同一指标。可用 `SYSMON_CLUSTER=0` 临时关闭对端采集。

### 常驻部署（compose）

`sysmon-web` 服务已加入 compose（容器名 `ai-sysmon-web`，`restart: unless-stopped`，
随 `scripts/start.sh` / `docker compose up -d` 常驻，宿主机重启后自恢复）：

- **宿主视图**：`network_mode: host`（真实网卡计数，并直接占用宿主 8088）+ `pid: host`
  （进程表/CPU 为宿主真实数据）+ 挂载 `/:/host-root:ro`（磁盘用量看宿主根分区，
  由 `SYSMON_DISK_PATH=/host-root` 指定；宿主机上手动运行时不设，默认看 `/`）
  + nvidia runtime（容器内 `nvidia-smi` 取 GPU 面板数据）
- **代码热更新**：`sysmonitor/` 只读 bind-mount 进容器——改完代码 `docker restart ai-sysmon-web`
  即生效，无需 rebuild（只有改 `docker/sysmonitor/Dockerfile` 的依赖才需要 build）
- **与 CLI 共存（互不影响）**：常驻容器与手动 `python3 sysmonitor/sysmon.py` 是两个独立进程，
  各自采样、各自读网关，随时可同开；若还想手动再起一个 Web 版，用 `--port 9100` 换端口
- 常用操作：
  ```bash
  docker logs -f ai-sysmon-web      # 服务日志
  docker restart ai-sysmon-web      # 改代码后重启生效
  docker compose -f compose.yaml -f compose.selected.yaml stop sysmon-web   # 临时停用
  ```

## sysmon_text.py（文本版）

```bash
python3 sysmon_text.py                  # 单次快照（适合脚本/巡检）
python3 sysmon_text.py -w -i 2          # 持续刷新（默认 2s）
python3 sysmon_text.py -w -a            # 动画模式：数据间隔内 ~8fps 重绘 spinner/脉冲（需 tty）
python3 sysmon_text.py --no-color       # 去色（重定向文件时用，或设 NO_COLOR=1）
python3 sysmon_text.py -w >> monitor.log  # 记录时间序列日志
```

文本版无交互按键；区块顺序 CPU→内存→磁盘→GPU→LLM→网络→磁盘 I/O→进程 Top；
所有占用同样用 ▰▱ 仪表条按上述颜色语义着色；
`-w` 下每轮重打数据（含网关请求），`-a` 的动画帧复用快照不额外打接口。

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `SYSMON_GATEWAY` | 网关地址 | `http://localhost:8000` |
| `SYSMON_THEME` | 配色主题名或 JSON 路径 | catppuccin-mocha |
| `SYSMON_WEB_PORT` | Web GUI 端口 | 8088 |
| `NO_COLOR` | 置任意值 = 文本版去色 | — |
| `CAP_ROWS/CAP_COLS/CAP_FRAMES` | capture 画布与帧数 | 44/140/12 |

## 目录

```
sysmonitor/
├── sysmon.py            # curses TUI
├── sysmon_text.py       # 文本版
├── sysmon_web.py        # Web GUI（标准库 HTTP + 采样线程）
├── web/                 # Web 前端（index.html / style.css / app.js）
├── sysmon_capture.py    # 离线截图渲染
├── theme.py             # 主题加载器（三版共用）
└── themes/*.json        # 7 套配色
```

## 排障

- **主题键按了没反应**：部分终端把 Shift+Tab 映射成别的序列，`T` 正循环总可用。
- **动画静止**：按 `A` 确认未关动画；数据暂停（`Space`）时相位也会冻结。
- **LLM 面板显示"--"或离线**：先查同构网关 `curl <网关>/v1/gateway/status`；404 时 sysmonitor 会回退
  `/v1/models`，此时服务在线但 token 速率不可用。速率仍需至少 2 个采样窗口才有值。
- **DGX 对端不显示**：确认 head 可 `ssh 192.168.177.12 python3 ~/sysmonitor/sysmon_peer.py`，并检查
  `~/gateway/vllm_service.sh` 的 `PEER`；可用 `SYSMON_CLUSTER=0` 只保留 head 监控。
- **显存表是蓝的不是红的**：有意设计——显存/内存是容量占用（蓝），算力/CPU 才是压力（绿黄红）。
- **颜色发灰/错乱**：终端未开 256 色，设 `TERM=xterm-256color`；纯 8 色终端自动回退到语义基础色。
- **字符显示成口框**：字体需支持 Block Elements（U+2580-259F、▰▱）与 Braille（⠋ 等），
  JetBrains Mono / Sarasa / Nerd Font 均覆盖。

## 说明

早期版本提供过 60 点滚动负载图（面积/波柱/频谱/热力 4 风格 + `C` 键切换），
后按使用反馈移除：日常值守只关心**此刻**的压力与负载，当前值仪表更直观且省屏。
