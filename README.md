# 📡 随机信号分析智能体

基于大语言模型（DeepSeek）驱动的随机信号分析与图像处理智能体，支持自然语言交互、自动工具调用、RAG 知识库检索，以及多格式文件上传与下载。

## 功能实现

### 信号处理
| 功能 | 说明 |
|------|------|
| 波形生成 | 正弦波、三角波、方波（可调占空比）、白噪声、直流信号 |
| 信号运算 | 两段信号的加法 / 乘法叠加 |
| 信号放大 | 可调倍率增益，原始 vs 放大对比显示 |
| 频谱分析 | FFT 幅度谱 + 可选相位谱 |
| 时频分析 | STFT 短时傅里叶变换、CWT 连续小波变换 |
| 功率谱估计 | Welch 法 PSD |
| 滤波器设计 | 巴特沃斯低通 / 高通 / 带通 / 带阻滤波 |
| 统计与检验 | 均值、方差、标准差、RMS、自/互相关、各态历经性检验 |

### 图像处理
| 功能 | 说明 |
|------|------|
| 2D FFT | 图像二维傅里叶变换，对数幅度谱 |
| 梯度图 | Sobel 算子计算梯度幅值 |
| 高斯模糊 | 可调核大小与标准差 |
| 锐化 | 非锐化掩模（Unsharp Masking），可调强度与半径 |
| 边缘检测 | Canny 算法，自动阈值估计 |
| 小波变换 | 2D DWT 多级分解，显示各子带系数 |

### 交互与扩展
- **自然语言驱动**：LLM 自动分析用户需求，调用对应工具，支持最多 3 轮迭代调优
- **文件上传**：支持 `.wav` / `.m4a` / `.png` / `.jpg` / `.txt` / `.csv`，自动存入信号缓冲区
- **文件下载**：缓冲区中的信号可导出为 CSV / WAV / PNG 格式
- **RAG 知识库**：基于 TF-IDF 的本地检索（零延迟加载，完全离线），可选 SentenceTransformer 语义升级
- **图文混排**：一次对话可返回多张图片（<=3 张）+ 文字说明

## 项目架构

```mermaid
graph TB
    subgraph Web[Web 交互层]
        UI[Streamlit UI]
        UP[文件上传]
        DL[文件下载]
        CHAT[聊天界面]
    end

    subgraph Agent[Agent 核心层]
        LLM[DeepSeek LLM]
        RAG[RAG 知识库]
        TOOL_MAP[工具调度器]
        BUF[信号缓冲区]
    end

    subgraph Tools[信号处理工具箱]
        WAVE[波形生成器]
        OP[信号运算器]
        AMP[放大器]
        FFT[FFT 频谱分析]
        STFT[STFT 时频分析]
        WAVELET[小波变换]
        PSD[功率谱密度]
        FILTER[滤波器设计]
        STAT[统计与相关性]
        IMG_FFT[图像 2D FFT]
        IMG_GRAD[图像梯度]
        IMG_BLUR[图像模糊]
        IMG_SHARP[图像锐化]
        IMG_EDGE[边缘检测]
        IMG_WAVELET[图像小波变换]
    end

    UI --> CHAT
    CHAT --> Agent
    UP --> BUF
    BUF --> DL
    Agent --> LLM
    Agent --> RAG
    LLM --> TOOL_MAP
    TOOL_MAP --> Tools
    Tools --> BUF
    BUF --> Tools
```

## 模块内容

```
Agent/
├── web_demo.py          # Streamlit Web 入口，UI + 文件上传/下载
├── demo.py              # 命令行演示脚本
├── config.example.py    # API 配置模板（复制为 config.py 并填入密钥）
├── CLAUDE.md            # 项目开发指引
├── knowledge/           # RAG 知识库原始文档（.txt/.md）
├── knowledge_cache/     # RAG 向量缓存（自动生成）
└── src/
    ├── core.py          # Agent 核心：LLM 对话管理、工具调度、图文输出
    ├── tools.py         # 基础工具（日期、搜索、计算等）
    ├── utils.py         # 工具函数（JSON 模式生成、图片转 HTML）
    ├── signal_tools.py  # 信号处理工具箱（生成/运算/变换/滤波/图像处理）
    ├── signal_buffer.py # 信号缓冲区（跨工具的命名信号存储）
    └── rag.py           # SimpleRAG：TF-IDF 检索（零延迟），可选语义升级
```

### 模块说明

- **core.py** — Agent 主控，管理对话历史，接收用户输入，调用 LLM，解析 tool_calls，分发到信号处理函数，收集图文结果返回前端
- **signal_tools.py** — 所有信号处理与图像处理函数的实现，每个函数都有独立的参数说明，处理结果自动存入缓冲区
- **signal_buffer.py** — 全局单例，以名称-数据键值对存储 numpy 数组及采样率，供所有工具读写
- **rag.py** — 基于 TF-IDF（scikit-learn）的轻量 RAG，字符级 n-gram 适合中文，零延迟加载完全离线；可选 SentenceTransformer 语义升级

## 快速开始

1. **配置 API 密钥**
   ```bash
   cp config.example.py config.py
   # 编辑 config.py，填入你的 DeepSeek API Key
   ```

2. **启动 Web 服务**
   ```bash
   conda activate happy_llm
   streamlit run web_demo.py
   ```

3. **命令行演示**
   ```bash
   conda activate happy_llm
   python demo.py
   ```

## 环境依赖

- Python 3.12
- Conda 环境：`happy_llm`

### 核心依赖

| 包 | 用途 |
|---|------|
| openai | DeepSeek API 调用 |
| streamlit | Web UI 框架 |
| numpy | 数值计算 |
| scipy | 滤波器、STFT、Welch PSD、图像处理 |
| matplotlib | 数据可视化 |
| pywt | 小波变换 |
| scikit-learn | RAG TF-IDF 向量检索（零延迟加载） |
| scikit-image | Canny 边缘检测、图像缩放 |
| pydub + ffmpeg | m4a 音频解码 |
| sentence-transformers | （可选）RAG 语义检索升级 |
| PyPDF2 | PDF 转文本 |
