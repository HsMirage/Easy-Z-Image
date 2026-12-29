<h1 align="center">Easy-Z-Image</h1>

<p align="center"><strong>用自己的显卡运行 Z-Image-Turbo，直接调用生图接口，或让多台机器共同处理任务。</strong></p>

<p align="center"><img src="https://img.shields.io/badge/GPU-CUDA-467F27?style=flat-square" alt="GPU CUDA"> <img src="https://img.shields.io/badge/API-OpenAI_compatible-107C77?style=flat-square" alt="API OpenAI compatible"> <img src="https://img.shields.io/badge/Worker-Python_3.11-2966A4?style=flat-square" alt="Worker Python 3.11"></p>

<p align="center"><a href="#本地生图">本地生图</a> &nbsp;·&nbsp; <a href="#任务队列">任务队列</a> &nbsp;·&nbsp; <a href="#配置速查">配置速查</a> &nbsp;·&nbsp; <a href="README.en.md">English</a></p>

## 先选运行方式

| 目标 | 需要启动 | 默认端口 |
| --- | --- | --- |
| 从本机应用或脚本生图 | GPU 节点上的 `openai_compat_server.py` | `8787` |
| 统一登录、分配配额、排队生图 | 一个 Server 和一个或多个 `worker.py` | 服务端 `8000`，节点接口 `8787` |

**Worker** 在显卡上执行生成任务，支持单卡和多卡分片，无需 NVLink。**Server** 管理用户、队列、作品与审核。仓库提供后端 API 和 GPU 节点，独立的网页前端需另行准备。

## 本地生图

准备 Python 3.11、Git、NVIDIA 显卡和匹配的 CUDA 环境。建议预留约 25 GB 模型空间。以下命令从仓库根目录开始。

### 1. 准备 GPU 节点

Linux 下创建独立环境。以下示例使用 CUDA 12.1 对应的 PyTorch。

```bash
cd Z-Image-worker
python3.11 -m venv venv
source venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python download_model.py
```

<details>
<summary>Windows 安装与启动</summary>

在 [Z-Image-worker](Z-Image-worker/) 目录双击 [StartWorker.bat](Z-Image-worker/StartWorker.bat)。使用 `[6]` 安装依赖，`[7]` 下载模型。

只需要本地 API 时，在已装好依赖的 Python 环境中运行下方独立服务。接入队列时使用 `[5]` 配置 Worker、`[1]` 启动，`[3]` 检查状态。

</details>

<details>
<summary>显存较小或有多张显卡</summary>

单卡可从 16 GB 显存起步。显存紧张时，`USE_CPU_OFFLOAD=true` 可把部分计算所需的数据放到内存中，速度会下降。原项目给出的低显存参考是 4 GB 显存和 12 GB 内存，实际需求受分辨率和运行环境影响。

多卡模式从 `MULTI_GPU_MODE=auto` 开始，建议总显存至少 16 GB。可用 `MULTI_GPU_DEVICES` 选择设备。详见[节点部署说明](Z-Image-worker/SETUP.md)。

</details>

### 2. 只在本机启动

在 `Z-Image-worker` 目录新建 `.env`，写入下面一行。这里的配置由[节点配置模块](Z-Image-worker/config.py)读取。

```dotenv
OPENAI_COMPAT_HOST=127.0.0.1
```

> [!IMPORTANT]
> 默认监听所有网卡，且 `OPENAI_COMPAT_API_KEY` 为空时不校验调用密钥。跨机器使用前请限制网络访问并设置独立密钥。不要把 `.env` 提交到仓库。

在同一目录启动服务。

```bash
python openai_compat_server.py
```

### 3. 生成第一张图

新开终端，先看[健康状态](http://127.0.0.1:8787/health)，再发送请求。若已设接口密钥，需额外传入 `Authorization: Bearer <密钥>` 请求头。

```bash
curl -fsS http://127.0.0.1:8787/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"水彩画，清晨的湖面上停着一艘红色小船","size":"1024x1024","response_format":"url"}'
```

首次调用可能需要等待模型加载。成功后打开响应中 `data[0].url` 指向的图片。也可把 `response_format` 改为 `b64_json` 获取图片数据。

## 任务队列

**先启动服务端**。另开终端，从仓库根目录进入 `Z-Image-sever`。目录名中的 `sever` 是仓库实际拼写。

```bash
cd Z-Image-sever
python -m pip install -r requirements.txt
cp -n .env.example .env
```

参考[服务端配置模板](Z-Image-sever/.env.example)替换 `SECRET_KEY` 和 `WORKER_API_KEY`。使用 Linux DO 登录时填好 OAuth 凭据、回调地址和实际前端地址，然后运行 `python run.py`。访问[接口文档](http://127.0.0.1:8000/docs)确认服务可用。

**再接入节点**。在每台 GPU 机器的 `Z-Image-worker/.env` 设置以下内容，沿用前面设置的本机监听地址。跨机器时把 `127.0.0.1` 换成该节点能访问的服务端地址。

```dotenv
WORKER_ID=gpu-01
REMOTE_API_BASE=http://127.0.0.1:8000
WORKER_API_KEY=替换为服务端的同名密钥
```

每个节点使用不同的 `WORKER_ID`。先停掉独立生图服务，再从节点目录运行 `python worker.py`。确认节点持续上报心跳，提交任务后观察排队和完成状态。

## 配置速查

| 需求 | 配置或接口 |
| --- | --- |
| 查询模型、使用聊天格式生图 | `GET /v1/models`、`POST /v1/chat/completions` |
| 修改模型和服务端口 | `MODEL_ID` 默认 `Tongyi-MAI/Z-Image-Turbo`，`OPENAI_COMPAT_PORT` 默认 `8787` |
| 节点只处理队列 | `WORKER_ENABLE_OPENAI_COMPAT_API=false`，关闭随 Worker 启动的生图接口 |
| 设置登录回调 | `LINUX_DO_CLIENT_ID`、`LINUX_DO_CLIENT_SECRET`、`LINUX_DO_REDIRECT_URI`、`FRONTEND_URL` |
| 配置管理员 | 在服务端设置 `ADMIN_USERNAME` 和 `ADMIN_PASSWORD` |

<details>
<summary>每日配额与作品广场</summary>

服务端按 Linux DO 信任等级分配每日额度。0–1 级为 1 张，2 级为 5 张，3–4 级为 20 张，管理员为 1,000 张。管理员可以为单个用户调整额度。

服务端还提供作品分享、审核、点赞、评论和聊天室接口。作品默认经审核后公开，可使用 NSFW 标记区分内容。详见[服务端配置](Z-Image-sever/app/config.py)和[路由实现](Z-Image-sever/app/api/)。

</details>

## 来源与许可

基于 [Linux DO](https://linux.do) 社区 RyanVan 的 Z-Image 项目扩展，使用 [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) 模型。项目附有 [MIT 许可](Z-Image-sever/LICENSE)。

---

**相关项目**　[AIPlanHub](https://mirageai.vip/aiplanhub/) · 对比编程、图像、视频与音频订阅方案。
