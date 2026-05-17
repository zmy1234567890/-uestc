import streamlit as st
from src.core import Agent
from src.tools import add, count_letter_in_string, compare, get_current_datetime, search_wikipedia, get_current_temperature
from openai import OpenAI
from src.utils import fig_to_html
from src.rag import SimpleRAG
from src.signal_buffer import buffer
import matplotlib.pyplot as plt
import io
import numpy as np
import base64
from pydub import AudioSegment
# 把 conda 环境的 Library/bin 加入 PATH，pydub 靠它找 ffmpeg
import os, sys
_conda_lib_bin = os.path.join(os.path.dirname(sys.executable), "Library", "bin")
os.environ["PATH"] = _conda_lib_bin + ";" + os.environ.get("PATH", "")
from config import DEEPSEEK_API_KEY, OPENAI_BASE_URL

# --- 页面配置 ---
st.set_page_config(
    page_title="随机信号分析智能体",  # 页面标题
    page_icon="📡",  # 页面图标
    layout="centered",  # 页面布局
    initial_sidebar_state="auto",  # 侧边栏初始状态
)

# --- OpenAI客户端初始化 ---
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=OPENAI_BASE_URL,
    timeout=120,
)

# --- RAG 初始化（懒加载，不阻塞页面启动） ---
@st.cache_resource
def load_rag():
    rag = SimpleRAG()
    if not rag.load_cache():
        rag.load_directory("knowledge")
    return rag

rag = load_rag()

# --- Agent初始化 ---
@st.cache_resource
def load_agent():
    """创建并缓存Agent实例。"""
    return Agent(
        client=client,
        model="deepseek-v4-flash",
        tools=[get_current_datetime, search_wikipedia, get_current_temperature],
        rag=rag,
    )

agent = load_agent()  # 加载Agent

# --- 文件上传 (侧边栏) ---
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = set()

with st.sidebar:
    st.header("📂 文件上传")
    uploaded_file = st.file_uploader(
        "上传信号/音频/图片文件",
        type=["wav", "m4a", "png", "jpg", "jpeg", "txt", "csv"],
        help="上传后自动存入信号缓冲区，agent 可通过信号名称引用。同名文件重新上传会覆盖缓冲区中的数据。",
        key="file_uploader",
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name
        file_ext = file_name.rsplit(".", 1)[-1].lower()
        signal_name = file_name.rsplit(".", 1)[0]

        is_reupload = file_name in st.session_state.uploaded_files

        with st.status(f"{'🔄 重新上传' if is_reupload else '📄 处理'} {file_name}...") as status:
            try:
                if file_ext == "wav":
                    from scipy.io import wavfile
                    sr, data = wavfile.read(uploaded_file)
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    data = data.astype(np.float64)
                    buffer.store(signal_name, data, int(sr))
                    t = np.linspace(0, len(data) / sr, min(len(data), 1000))
                    fig, ax = plt.subplots(figsize=(8, 2))
                    ax.plot(t, data[:len(t)], color='blue')
                    ax.set_title(f"{file_name} — {sr}Hz, {len(data)} 点")
                    ax.set_xlabel("Time (s)"); ax.grid(True, linestyle='--', alpha=0.7)
                    st.pyplot(fig); plt.close(fig)

                elif file_ext == "m4a":
                    audio = AudioSegment.from_file(uploaded_file, format="m4a")
                    sr = audio.frame_rate
                    data = np.array(audio.get_array_of_samples()).astype(np.float64)
                    if audio.channels > 1:
                        data = data.reshape(-1, audio.channels).mean(axis=1)
                    buffer.store(signal_name, data, int(sr))
                    t = np.linspace(0, len(data) / sr, min(len(data), 1000))
                    fig, ax = plt.subplots(figsize=(8, 2))
                    ax.plot(t, data[:len(t)], color='blue')
                    ax.set_title(f"{file_name} — {sr}Hz, {len(data)} 点 (m4a)")
                    ax.set_xlabel("Time (s)"); ax.grid(True, linestyle='--', alpha=0.7)
                    st.pyplot(fig); plt.close(fig)

                elif file_ext in ["png", "jpg", "jpeg"]:
                    from PIL import Image
                    image = Image.open(uploaded_file).convert("RGB")
                    arr = np.array(image)
                    buffer.store(signal_name, arr, sample_rate=0)
                    st.image(image, caption=f"{file_name} ({arr.shape[1]}x{arr.shape[0]})", use_container_width=True)

                elif file_ext in ["txt", "csv"]:
                    content = uploaded_file.read().decode("utf-8")
                    values = []
                    for line in content.strip().splitlines():
                        for token in line.strip().split(","):
                            token = token.strip()
                            try:
                                values.append(float(token))
                            except ValueError:
                                pass
                    if values:
                        arr = np.array(values)
                        buffer.store(signal_name, arr, sample_rate=100)
                        fig, ax = plt.subplots(figsize=(8, 2))
                        ax.plot(arr, color='blue')
                        ax.set_title(f"{file_name} — {len(arr)} 点")
                        ax.set_xlabel("Sample"); ax.grid(True, linestyle='--', alpha=0.7)
                        st.pyplot(fig); plt.close(fig)

                st.session_state.uploaded_files.add(file_name)
                msg = f"🔄 已重新加载 **{file_name}**，缓冲区已覆盖。" if is_reupload else f"📎 已加载 **{file_name}**，存入缓冲区名称: **{signal_name}**。"
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg
                })
                status.update(label=f"✅ {file_name} 已存入缓冲区 (名称: {signal_name})" if not is_reupload else f"🔄 {file_name} 已覆盖缓冲区", state="complete")

            except Exception as e:
                status.update(label=f"❌ 处理失败: {str(e)}", state="error")

    st.divider()
    names = list(buffer._storage.keys())
    st.caption(f"缓冲区信号: {len(names)} 个")

    for name in names:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.code(f"  {name}")
        with col2:
            meta = buffer._storage[name]
            data = meta["data"]
            sr = meta.get("sample_rate", 0)
            is_audio = sr > 0 and data.ndim == 1
            is_image = data.ndim in (2, 3) and sr == 0

            # 下载按钮: CSV (通用)
            buf_csv = io.BytesIO()
            if data.ndim == 1:
                np.savetxt(buf_csv, data, delimiter=",", fmt="%.6f")
            else:
                np.savetxt(buf_csv, data.reshape(-1, data.shape[-1]), delimiter=",", fmt="%.6f")
            st.download_button("CSV", buf_csv.getvalue(), f"{name}.csv", "text/csv", key=f"csv_{name}")

            # 下载按钮: WAV (仅音频)
            if is_audio:
                from scipy.io import wavfile
                buf_wav = io.BytesIO()
                int_data = np.int16(data / np.max(np.abs(data)) * 32767)
                wavfile.write(buf_wav, int(sr), int_data)
                st.download_button("WAV", buf_wav.getvalue(), f"{name}.wav", "audio/wav", key=f"wav_{name}")

            # 下载按钮: PNG (仅图像)
            if is_image:
                from PIL import Image
                buf_png = io.BytesIO()
                if data.ndim == 2:
                    img = Image.fromarray(data.astype(np.uint8) if data.dtype != np.uint8 else data)
                else:
                    img = Image.fromarray((data if data.dtype == np.uint8 else data.astype(np.uint8)))
                img.save(buf_png, format="PNG")
                st.download_button("PNG", buf_png.getvalue(), f"{name}.png", "image/png", key=f"png_{name}")


# --- UI组件 ---
st.title("📡 随机信号分析智能体")  # 设置页面标题
st.markdown("""欢迎来到随机信号分析智能体！在下方输入您的需求，即可进行波形生成、滤波、频谱分析、图像处理等操作。
""")  # 显示Markdown格式的欢迎信息

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 【关键修复】历史记录渲染：只在这里渲染一次
# 页面加载时，把之前的历史消息画出来
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        
        # 如果 content 是列表（图文混排）
        if isinstance(content, list):
            for item in content:
                if item["type"] == "text":
                    st.markdown(item["content"])
                elif item["type"] == "html":
                    st.components.v1.html(item["content"], height=400)
        # 如果 content 是普通字符串（纯文本对话）
        else:
            st.markdown(content, unsafe_allow_html=True)

# 响应用户输入
if prompt := st.chat_input("我能为您做些什么？"):
    # 1. 显示用户输入
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. 获取并显示助手回复
    with st.spinner('思考中...'):
        response = agent.get_completion(prompt)  # 获取Agent的响应
        
    with st.chat_message("assistant"):
        # 判断返回的是不是列表（图文混排）
        if isinstance(response, list):
            for item in response:
                if item["type"] == "text":
                    st.markdown(item["content"])
                elif item["type"] == "html":
                    st.components.v1.html(item["content"], height=400)
        # 兼容返回普通字符串的情况
        else:
            st.markdown(response)

    # 3. 将助手响应添加到聊天记录中
    st.session_state.messages.append({"role": "assistant", "content": response})

    # 【注意】这里不再需要额外的渲染循环了，因为 Streamlit 会自动重新运行脚本
    # 页面重新运行时，上面的 for 循环会自动包含这条新消息