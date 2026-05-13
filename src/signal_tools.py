import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as scipy_signal
from typing import List, Optional
from src.signal_buffer import buffer
import pywt
from scipy import ndimage as ndi
from skimage import feature as skif

# ================= 基础信号生成器 (基于 numpy) =================

def generate_wave(wave_type: str = "sine", frequency: float = 1.0, amplitude: float = 1.0, phase: float = 0.0, duration: float = 2.0, sample_rate: int = 100, signal_name: str = "signal", duty: float = 0.5) -> plt.Figure:
    """
    统一的波形生成器 (正弦波、三角波、方波、白噪声、直流)，生成后自动存入信号缓冲区。

    :param wave_type: 波形类型，可选值: "sine", "triangle", "square", "noise", "dc"
    :param frequency: 信号频率 (Hz)
    :param amplitude: 信号振幅
    :param phase: 信号相位
    :param duration: 信号持续时间 (秒)
    :param sample_rate: 采样率 (Hz)
    :param signal_name: 存入缓冲区的信号名称，供后续工具引用
    :param duty: 占空比 (仅 square 有效，0~1，默认 0.5)
    :return: 返回 Matplotlib Figure 对象
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    if wave_type == "sine":
        y = amplitude * np.sin(2 * np.pi * frequency * t + phase)
        title = f'Sine Wave (f={frequency}Hz)'
    elif wave_type == "triangle":
        y = amplitude * scipy_signal.sawtooth(2 * np.pi * frequency * t + phase, width=0.5)
        title = f'Triangle Wave (f={frequency}Hz)'
    elif wave_type == "square":
        duty = max(0.0, min(1.0, duty))
        y = amplitude * scipy_signal.square(2 * np.pi * frequency * t + phase, duty=duty)
        title = f'Square Wave (f={frequency}Hz, duty={duty:.2f})'
    elif wave_type == "noise":
        y = amplitude * np.random.randn(len(t))
        title = f'White Noise (Amp={amplitude})'
    elif wave_type == "dc":
        y = np.full_like(t, amplitude)
        title = f'DC Signal (Amp={amplitude})'
    else:
        y = np.zeros_like(t)
        title = "Unknown Wave"

    buffer.store(signal_name, y, sample_rate)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, y, label=wave_type.capitalize(), color='blue')
    ax.set_title(title)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Amplitude'); ax.grid(True, linestyle='--', alpha=0.7); ax.legend()
    return fig

# ================= 信号运算器 (基于 numpy) =================

def list_signals() -> str:
    """
    列出信号缓冲区中所有已存储的信号名称。
    :return: 缓冲区内容字符串
    """
    return buffer.list_signals()


def signal_operator(op_type: str = "add", signal_a: str = "sig1", signal_b: str = "sig2", result_name: str = "result") -> plt.Figure:
    """
    从信号缓冲区取两段命名信号，进行加法或乘法运算，结果存入缓冲区并画图。

    :param op_type: 运算类型，可选值: "add" (加法), "multiply" (乘法)
    :param signal_a: 缓冲区中的信号 A 名称
    :param signal_b: 缓冲区中的信号 B 名称
    :param result_name: 运算结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    s1 = buffer.get(signal_a)
    s2 = buffer.get(signal_b)
    if s1 is None or s2 is None:
        raise ValueError(f"无法从缓冲区找到信号，请先通过 generate_wave 生成。当前信号列表：\n{buffer.list_signals()}")

    min_len = min(len(s1), len(s2))
    s1, s2 = s1[:min_len], s2[:min_len]

    t = np.linspace(0, min_len / 100, min_len, endpoint=False)

    if op_type == "add":
        y = s1 + s2
        title = f'Adder: {signal_a} + {signal_b}'
        color = 'cyan'
    else:
        y = s1 * s2
        title = f'Multiplier: {signal_a} * {signal_b}'
        color = 'purple'

    buffer.store(result_name, y, 100)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, y, label=op_type.capitalize(), color=color)
    ax.set_title(title)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Amplitude'); ax.grid(True, linestyle='--', alpha=0.7); ax.legend()
    return fig

# ================= 信号放大器 =================

def amplify_signal(signal_name: str = "signal", gain: float = 2.0, result_name: str = "amplified") -> plt.Figure:
    """
    从信号缓冲区取信号，乘以增益系数，结果存入缓冲区并画图（原始 vs 放大）。

    :param signal_name: 缓冲区中的信号名称
    :param gain: 放大倍数（默认 2.0）
    :param result_name: 放大结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    amplified = data * gain
    buffer.store(result_name, amplified, buffer.get_sample_rate(signal_name) or 100)

    fs = buffer.get_sample_rate(signal_name) or 100
    t = np.linspace(0, len(data) / fs, len(data), endpoint=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(t, data, label='Original', color='blue')
    ax1.set_title(f'Original Signal ({signal_name})')
    ax1.set_ylabel('Amplitude'); ax1.grid(True, linestyle='--', alpha=0.7); ax1.legend()

    ax2.plot(t, amplified, label=f'Amplified (x{gain})', color='red')
    ax2.set_title(f'Amplified Signal ({result_name})')
    ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Amplitude'); ax2.grid(True, linestyle='--', alpha=0.7); ax2.legend()

    fig.tight_layout()
    return fig


# ================= FFT 频谱分析 (1D) =================

def compute_fft(signal_name: str = "signal", show_phase: bool = False) -> plt.Figure:
    """
    对缓冲区中的 1D 信号进行 FFT，绘制频谱图（幅度谱 + 可选相位谱）。

    :param signal_name: 缓冲区中的信号名称
    :param show_phase: 是否同时绘制相位谱（默认只显示幅度谱）
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    fs = buffer.get_sample_rate(signal_name) or 100
    n = len(data)
    f = np.fft.fftfreq(n, d=1/fs)
    spectrum = np.fft.fft(data)
    mag = np.abs(spectrum) / n

    half = n // 2
    f = f[:half]
    mag = mag[:half]

    if show_phase:
        phase = np.angle(spectrum[:half])
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5))
        ax1.plot(f, mag, color='blue')
        ax1.set_title(f'Magnitude Spectrum -- {signal_name}')
        ax1.set_ylabel('Magnitude'); ax1.grid(True, linestyle='--', alpha=0.7)
        ax2.plot(f, phase, color='green')
        ax2.set_title('Phase Spectrum')
        ax2.set_xlabel('Frequency (Hz)'); ax2.set_ylabel('Phase (rad)'); ax2.grid(True, linestyle='--', alpha=0.7)
    else:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(f, mag, color='blue')
        ax.set_title(f'Magnitude Spectrum -- {signal_name}')
        ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Magnitude'); ax.grid(True, linestyle='--', alpha=0.7)

    fig.tight_layout()
    return fig


# ================= STFT 时频分析 (1D) =================

def compute_stft(signal_name: str = "signal", nperseg: int = 64, noverlap: int = None) -> plt.Figure:
    """
    对缓冲区中的 1D 信号进行 STFT（短时傅里叶变换），绘制时频谱图。

    :param signal_name: 缓冲区中的信号名称
    :param nperseg: 每段的长度（默认 64）
    :param noverlap: 每段重叠长度（默认 nperseg // 2）
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    fs = buffer.get_sample_rate(signal_name) or 100
    if noverlap is None:
        noverlap = nperseg // 2

    f, t, Zxx = scipy_signal.stft(data, fs=fs, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)

    fig, ax = plt.subplots(figsize=(10, 5))
    pcm = ax.pcolormesh(t, f, mag, shading='gouraud', cmap='viridis')
    ax.set_title(f'STFT Spectrogram -- {signal_name} (nperseg={nperseg})')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)')
    fig.colorbar(pcm, ax=ax, label='Magnitude')
    fig.tight_layout()
    return fig


# ================= 小波变换 (1D, 基于 PyWavelets) =================

def compute_wavelet(signal_name: str = "signal", wavelet: str = "cmor", scales: str = "auto") -> plt.Figure:
    """
    对缓冲区中的 1D 信号进行连续小波变换 (CWT)，绘制小波时频图（尺度图）。

    :param signal_name: 缓冲区中的信号名称
    :param wavelet: 小波基函数，默认 "cmor" (复Morlet)，可选 "mexh", "gaus1", "db4" 等
    :param scales: 尺度范围，"auto" 自动（默认），或 "1,128" 格式手动设置起止
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    fs = buffer.get_sample_rate(signal_name) or 100
    n = len(data)

    if scales == "auto":
        scales_arr = np.arange(1, min(n // 4, 128))
    else:
        try:
            start, end = map(int, scales.split(","))
            scales_arr = np.arange(start, end)
        except:
            scales_arr = np.arange(1, min(n // 4, 128))

    coeffs, freqs = pywt.cwt(data, scales_arr, wavelet, sampling_period=1/fs)
    mag = np.abs(coeffs)

    fig, ax = plt.subplots(figsize=(10, 5))
    pcm = ax.pcolormesh(np.linspace(0, n/fs, n), freqs, mag, shading='gouraud', cmap='magma')
    ax.set_title(f'Wavelet Scalogram -- {signal_name} ({wavelet})')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)')
    fig.colorbar(pcm, ax=ax, label='Magnitude')
    fig.tight_layout()
    return fig


# ================= 功率谱密度 (PSD) =================

def compute_psd(signal_name: str = "signal") -> plt.Figure:
    """
    对缓冲区中的信号进行功率谱密度估计 (Welch 法)，绘制 PSD 图。

    :param signal_name: 缓冲区中的信号名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    fs = buffer.get_sample_rate(signal_name) or 100
    f, psd = scipy_signal.welch(data, fs=fs)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.semilogy(f, psd, color='purple')
    ax.set_title(f'Power Spectral Density -- {signal_name} (Welch)')
    ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('PSD (dB)'); ax.grid(True, linestyle='--', alpha=0.7)
    fig.tight_layout()
    return fig


# ================= 滤波器设计 (基于 scipy.signal.butter) =================

def apply_scientific_filter(signal_name: str = "signal", filter_type: str = "low", cutoff_freq: List[float] = [5.0], order: int = 2, result_name: str = "filtered") -> plt.Figure:
    """
    从信号缓冲区取信号，使用 scipy 巴特沃斯滤波器进行滤波，结果存入缓冲区并画图（原始 vs 滤波）。

    :param signal_name: 缓冲区中的信号名称
    :param filter_type: 滤波器类型，可选值: "low", "high", "band", "stop"
    :param cutoff_freq: 截止频率。低通/高通传单个值[5.0]，带通/带阻传两个值[2.0, 8.0]
    :param order: 滤波器阶数
    :param result_name: 滤波结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")

    fs = buffer.get_sample_rate(signal_name) or 100
    nyquist = 0.5 * fs
    normal_cutoff = [f / nyquist for f in cutoff_freq]

    b, a = scipy_signal.butter(order, normal_cutoff, btype=filter_type, analog=False)
    filtered_signal = scipy_signal.filtfilt(b, a, data)

    buffer.store(result_name, filtered_signal, fs)

    t = np.linspace(0, len(data) / fs, len(data), endpoint=False)
    type_map = {"low": "Lowpass", "high": "Highpass", "band": "Bandpass", "stop": "Bandstop"}
    title = f'{type_map.get(filter_type, filter_type)} Filter (Butterworth order={order})'

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax1.plot(t, data, label='Original', color='lightgray', alpha=0.6)
    ax1.set_title(f'Original Signal ({signal_name})')
    ax1.set_ylabel('Amplitude'); ax1.grid(True, linestyle='--', alpha=0.7); ax1.legend()

    ax2.plot(t, filtered_signal, label='Filtered Output', color='red', linewidth=2)
    ax2.set_title(title)
    ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Amplitude'); ax2.grid(True, linestyle='--', alpha=0.7); ax2.legend()

    fig.tight_layout()
    return fig

# ================= 统计与相关性分析 (基于 buffer) =================

def calculate_statistics(signal_name: str = "signal") -> str:
    """
    从缓冲区读取 1D 信号，计算均值、方差、标准差等统计量。

    :param signal_name: 缓冲区中的信号名称
    :return: 返回包含统计结果的字符串
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")
    arr = np.array(data).ravel()
    mean_val = np.mean(arr)
    var_val = np.var(arr)
    std_val = np.std(arr)
    rms_val = np.sqrt(np.mean(arr ** 2))
    return (
        f"统计结果 -- {signal_name}：\n"
        f"  均值 (Mean): {mean_val:.4f}\n"
        f"  方差 (Variance): {var_val:.4f}\n"
        f"  标准差 (Std): {std_val:.4f}\n"
        f"  均方根 (RMS): {rms_val:.4f}"
    )


def calculate_correlation(signal_a: str = "sig1", signal_b: str = None, result_name: str = "correlation") -> plt.Figure:
    """
    从缓冲区读取信号，计算自相关或互相关（基于 numpy.correlate）。

    :param signal_a: 缓冲区中的信号 A 名称
    :param signal_b: 信号 B 名称（若为 None 则计算 signal_a 的自相关）
    :param result_name: 计算结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    arr1 = buffer.get(signal_a)
    if arr1 is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_a}'")
    arr1 = np.array(arr1).ravel()
    arr1 = arr1 - np.mean(arr1)

    if signal_b is None:
        corr = np.correlate(arr1, arr1, mode='full')
        lags = np.arange(-len(arr1) + 1, len(arr1))
        title = f'Autocorrelation -- {signal_a}'
        color = 'blue'
    else:
        arr2 = buffer.get(signal_b)
        if arr2 is None:
            raise ValueError(f"无法从缓冲区找到信号 '{signal_b}'")
        arr2 = np.array(arr2).ravel() - np.mean(np.array(arr2).ravel())
        corr = np.correlate(arr1, arr2, mode='full')
        lags = np.arange(-len(arr1) + 1, len(arr2))
        title = f'Cross-correlation -- {signal_a} vs {signal_b}'
        color = 'red'

    corr = corr / np.max(np.abs(corr))
    buffer.store(result_name, corr, 100)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(lags, corr, color=color)
    ax.set_title(title)
    ax.set_xlabel('Lag'); ax.set_ylabel('Coefficient'); ax.grid(True, linestyle='--', alpha=0.7)
    return fig


def check_ergodicity(signal_name: str = "signal") -> str:
    """
    各态历经性检验（时间平均 vs 统计平均的近似比对）。

    :param signal_name: 缓冲区中的信号名称
    :return: 返回包含检验结果的字符串
    """
    arr = buffer.get(signal_name)
    if arr is None:
        raise ValueError(f"无法从缓冲区找到信号 '{signal_name}'")
    arr = np.array(arr).ravel()
    time_avg = np.mean(arr)
    segments = np.array_split(arr, max(1, len(arr) // 20))
    ensemble_avg = np.mean([np.mean(seg) for seg in segments])

    is_ergodic = "近似满足" if abs(time_avg - ensemble_avg) < 0.1 else "不满足"
    return (
        f"各态历经性检验 -- {signal_name}：\n"
        f"  时间平均: {time_avg:.4f}\n"
        f"  集合平均(估算): {ensemble_avg:.4f}\n"
        f"  结论: {is_ergodic}"
    )


# ================= 图像处理工具 (2D) =================

def _check_is_image(signal_name: str, data):
    """检查信号是否为 2D 灰度或 3D 彩色图像，不是则抛错。"""
    if data.ndim not in (2, 3):
        raise ValueError(f"信号 '{signal_name}' 不是图像数据（当前维度: {data.ndim}），此工具仅适用于图像。")


def image_fft(signal_name: str = "image", result_name: str = "image_fft") -> plt.Figure:
    """
    对缓冲区中的图像进行 2D FFT，显示中心化后的幅度谱（对数刻度）。

    :param signal_name: 缓冲区中的图像信号名称
    :param result_name: 频谱结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    if data.ndim == 3:
        data = np.mean(data, axis=2)

    fft2 = np.fft.fft2(data)
    fft_shift = np.fft.fftshift(fft2)
    mag = np.abs(fft_shift)
    log_mag = np.log1p(mag)

    buffer.store(result_name, np.abs(fft_shift), 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(data, cmap='gray')
    ax1.set_title(f'Original Image ({signal_name})')
    ax1.axis('off')

    ax2.imshow(log_mag, cmap='inferno')
    ax2.set_title('2D FFT Magnitude Spectrum (log)')
    ax2.axis('off')

    fig.tight_layout()
    return fig


def compute_image_gradient(signal_name: str = "image", result_name: str = "gradient") -> plt.Figure:
    """
    对缓冲区中的图像计算梯度幅值图（Sobel 算子）。

    :param signal_name: 缓冲区中的图像信号名称
    :param result_name: 梯度结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    if data.ndim == 3:
        data = np.mean(data, axis=2).astype(data.dtype)

    grad_x = ndi.sobel(data, axis=1)
    grad_y = ndi.sobel(data, axis=0)
    grad_mag = np.hypot(grad_x, grad_y)
    grad_mag = (grad_mag / grad_mag.max() * 255).astype(np.uint8)

    buffer.store(result_name, grad_mag, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(data, cmap='gray')
    ax1.set_title(f'Original Image ({signal_name})')
    ax1.axis('off')

    ax2.imshow(grad_mag, cmap='gray')
    ax2.set_title('Gradient Magnitude (Sobel)')
    ax2.axis('off')

    fig.tight_layout()
    return fig


def image_blur(signal_name: str = "image", kernel_size: int = 5, sigma: float = 1.5, result_name: str = "blurred") -> plt.Figure:
    """
    对缓冲区中的图像进行高斯模糊。

    :param signal_name: 缓冲区中的图像信号名称
    :param kernel_size: 高斯核大小（实际取奇数，默认 5）
    :param sigma: 高斯标准差（默认 1.5）
    :param result_name: 模糊结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    ksize = int(kernel_size) if int(kernel_size) % 2 == 1 else int(kernel_size) + 1
    blurred = ndi.gaussian_filter(data.astype(np.float64), sigma=sigma, truncate=ksize / sigma / 2)

    blurred_clipped = np.clip(blurred, 0, 255).astype(np.uint8) if data.dtype == np.uint8 else blurred
    buffer.store(result_name, blurred_clipped, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(data, cmap='gray' if data.ndim == 2 else None)
    ax1.set_title(f'Original Image ({signal_name})')
    ax1.axis('off')

    ax2.imshow(blurred_clipped, cmap='gray' if data.ndim == 2 else None)
    ax2.set_title(f'Gaussian Blur (kernel={ksize}, sigma={sigma})')
    ax2.axis('off')

    fig.tight_layout()
    return fig


def image_sharpen(signal_name: str = "image", amount: float = 1.5, radius: float = 1.0, result_name: str = "sharpened") -> plt.Figure:
    """
    对缓冲区中的图像进行锐化处理（非锐化掩模 Unsharp Masking）。

    :param signal_name: 缓冲区中的图像信号名称
    :param amount: 锐化强度（默认 1.5）
    :param radius: 高斯模糊半径 sigma（默认 1.0）
    :param result_name: 锐化结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    blurred = ndi.gaussian_filter(data.astype(np.float64), sigma=radius)
    sharpened = data.astype(np.float64) + amount * (data.astype(np.float64) - blurred)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8) if data.dtype == np.uint8 else sharpened

    buffer.store(result_name, sharpened, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(data, cmap='gray' if data.ndim == 2 else None)
    ax1.set_title(f'Original Image ({signal_name})')
    ax1.axis('off')

    ax2.imshow(sharpened, cmap='gray' if data.ndim == 2 else None)
    ax2.set_title(f'Sharpened (amount={amount}, radius={radius})')
    ax2.axis('off')

    fig.tight_layout()
    return fig


def image_edge_detection(signal_name: str = "image", sigma: float = 1.0, low_threshold: float = None, high_threshold: float = None, result_name: str = "edges") -> plt.Figure:
    """
    对缓冲区中的图像进行 Canny 边缘检测。

    :param signal_name: 缓冲区中的图像信号名称
    :param sigma: 高斯平滑标准差（默认 1.0）
    :param low_threshold: 滞后阈值下限（自动估计若为 None）
    :param high_threshold: 滞后阈值上限（自动估计若为 None）
    :param result_name: 边缘检测结果存入缓冲区的名称
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    if data.ndim == 3:
        gray = np.mean(data, axis=2)
    else:
        gray = data.astype(np.float64)

    if low_threshold is None or high_threshold is None:
        vmin, vmax = np.percentile(gray, [10, 90])
        low_threshold = vmin + 0.1 * (vmax - vmin)
        high_threshold = vmin + 0.3 * (vmax - vmin)

    edges = skif.canny(gray, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold)
    edges_uint8 = (edges * 255).astype(np.uint8)
    buffer.store(result_name, edges_uint8, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(gray, cmap='gray')
    ax1.set_title(f'Original Image ({signal_name})')
    ax1.axis('off')

    ax2.imshow(edges, cmap='gray')
    ax2.set_title(f'Edge Detection (Canny, sigma={sigma})')
    ax2.axis('off')

    fig.tight_layout()
    return fig


def compute_image_wavelet(signal_name: str = "image", wavelet: str = "db2", level: int = 2, result_name: str = "wavelet_img", max_dim: int = 512) -> plt.Figure:
    """
    对缓冲区中的图像进行 2D 离散小波变换，显示各子带系数图。

    如果图像尺寸超过 max_dim，会自动缩放到该尺寸以防止内存溢出。

    :param signal_name: 缓冲区中的图像信号名称
    :param wavelet: 小波基函数，默认 "db2"，可选 "haar", "db4", "sym5" 等
    :param level: 分解层数（默认 2）
    :param result_name: 小波系数（近似分量）存入缓冲区的名称
    :param max_dim: 边长的最大像素值（超出自动缩放，默认 512，设为 0 禁用）
    :return: 返回 Matplotlib Figure 对象
    """
    data = buffer.get(signal_name)
    if data is None:
        raise ValueError(f"无法从缓冲区找到图像 '{signal_name}'")
    _check_is_image(signal_name, data)

    if data.ndim == 3:
        data_gray = np.mean(data, axis=2)
    else:
        data_gray = data.astype(np.float64)

    # 自动缩放大图以防 OOM
    orig_shape = data_gray.shape
    if max_dim > 0 and max(data_gray.shape) > max_dim:
        from skimage.transform import resize
        scale = max_dim / max(data_gray.shape)
        new_shape = (int(data_gray.shape[0] * scale), int(data_gray.shape[1] * scale))
        data_gray = resize(data_gray, new_shape, anti_aliasing=True)
        scaled_note = f" (已从 {orig_shape[0]}x{orig_shape[1]} 缩放至 {new_shape[0]}x{new_shape[1]})"
    else:
        scaled_note = ""

    coeffs = pywt.wavedec2(data_gray, wavelet, level=level)
    cA = coeffs[0]
    buffer.store(result_name, cA, 0)

    ncols = level + 1
    fig, axes = plt.subplots(3, ncols, figsize=(4 * ncols, 10))
    axes[0, 0].imshow(data_gray, cmap='gray')
    axes[0, 0].set_title(f'Original{scaled_note}'); axes[0, 0].axis('off')

    axes[1, 0].imshow(cA, cmap='gray')
    axes[1, 0].set_title(f'Approx (L{level})'); axes[1, 0].axis('off')
    axes[2, 0].axis('off')

    labels = ['Horizontal', 'Vertical', 'Diagonal']
    for i in range(1, ncols):
        ch = coeffs[i]
        for j in range(3):
            sub = np.abs(ch[j])
            if sub.max() > 0:
                sub = sub / sub.max()
            axes[j, i].imshow(sub, cmap='gray')
            axes[j, i].set_title(f'{labels[j]} (L{i})')
            axes[j, i].axis('off')

    fig.tight_layout()
    return fig
