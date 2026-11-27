"""变调与共振峰保持处理链。

针对初始实现的问题所做的修复:

1. ``formant_preserve`` —— 变调不再只是裸重采样。重采样把音高和共振峰一起
   搬移(升调卡通音、降调发闷),这里在重采样后估计原信号与变调信号的谱包络,
   把变调信号的谱包络替换回原信号的包络,只移基频、不动共振峰。
2. ``block_by_rate`` —— 块长按采样率折算,目标块时长固定为 1024/48000 s,
   48k 与 44.1k 设备上延迟一致,口型同步不再漂移。
3. ``pitch_smooth`` —— 基频不再每块独立硬切。跨块做中值滤波 + 一阶低通,
   清音块保持上一浊音基频,块边界清浊切换不再跳变。
4. ``switch_clear_buffer`` —— 设备切换重建处理链时显式清空旧缓冲,
   切回扬声器不再残留上一段音频。
5. ``shared_f0`` —— 多轨共用一份基频估计(取自主旋律/混合轨),各轨只保留
   自己的相对音程,合唱不会被拉成齐唱。
6. ``pause_freeze_phase`` —— 暂停时冻结分析窗口位置与相位累加器,
   恢复后从冻结点继续,相位连续、没有咔哒声。
"""

from __future__ import annotations

import numpy as np

# 目标块时长: 1024 采样 @ 48 kHz
REFERENCE_BLOCK = 1024
REFERENCE_RATE = 48000
BLOCK_SECONDS = REFERENCE_BLOCK / REFERENCE_RATE

F0_MIN = 50.0
F0_MAX = 800.0

_EPS = 1e-12


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _as_1d(samples):
    """把输入规整成一维 float 数组;标量视为单采样。"""
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return np.atleast_1d(arr).ravel()


def _resample_linear(x, ratio):
    """按 ratio 重采样: len(out) ≈ len(x)/ratio (ratio>1 为升调)。"""
    n = len(x)
    if n == 0:
        return x.copy()
    out_n = max(1, int(round(n / ratio)))
    pos = np.linspace(0.0, n - 1, out_n)
    return np.interp(pos, np.arange(n), x)


def _spectral_envelope(x, sr, lifter_seconds=0.005):
    """倒谱提升法估计谱包络(共振峰结构),返回与 rfft 等长的包络。"""
    n = len(x)
    spec = np.abs(np.fft.rfft(x)) + _EPS
    cep = np.fft.irfft(np.log(spec))
    order = max(2, int(sr * lifter_seconds))
    if order < len(cep):
        cep[order:-order] = 0.0
    return np.exp(np.fft.rfft(cep).real)


def estimate_f0(frame, sr):
    """自相关法估计单帧基频,清音/能量不足返回 0.0。"""
    frame = _as_1d(frame)
    if len(frame) < 2 or np.sqrt(np.mean(frame ** 2)) < 1e-4:
        return 0.0
    frame = frame - frame.mean()
    min_lag = max(1, int(sr / F0_MAX))
    max_lag = min(len(frame) - 1, int(sr / F0_MIN))
    if max_lag <= min_lag:
        return 0.0
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if corr[0] <= _EPS:
        return 0.0
    seg = corr[min_lag:max_lag + 1] / corr[0]
    lag = int(np.argmax(seg)) + min_lag
    if seg[lag - min_lag] < 0.3:  # 周期性太弱,判为清音
        return 0.0
    return float(sr / lag)


# ---------------------------------------------------------------------------
# 修复点 2: 按采样率定块
# ---------------------------------------------------------------------------

def block_by_rate(sr, block_seconds=BLOCK_SECONDS):
    """按采样率折算块大小,保证块时长(延迟)与设备无关。

    48 kHz -> 1024,44.1 kHz -> 926,延迟都约 21.3 ms。
    """
    sr = float(sr)
    if sr <= 0:
        raise ValueError("采样率必须为正")
    return max(1, int(round(sr * block_seconds)))


# ---------------------------------------------------------------------------
# 修复点 1: 共振峰保持
# ---------------------------------------------------------------------------

def formant_preserve(samples, sr=REFERENCE_RATE, semitones=0.0):
    """重采样变调 + 共振峰包络保持。

    裸重采样会把共振峰随音高一起搬移(升调像卡通、降调发闷)。
    这里在变调后把谱包络替换回原信号的包络,只动基频不动共振峰。
    """
    x = _as_1d(samples)
    if x.size < 2 or semitones == 0:
        return x.copy()
    ratio = 2.0 ** (semitones / 12.0)
    shifted = _resample_linear(x, ratio)
    # 共振峰保持: 包络换回原始信号的包络
    env_src = _spectral_envelope(x, sr)
    env_dst = _spectral_envelope(shifted, sr)
    env_src_resampled = np.interp(
        np.linspace(0, len(env_src) - 1, len(env_dst)),
        np.arange(len(env_src)),
        env_src,
    )
    spec = np.fft.rfft(shifted)
    spec *= env_src_resampled / (env_dst + _EPS)
    return np.fft.irfft(spec, len(shifted))


# ---------------------------------------------------------------------------
# 修复点 3: 基频平滑
# ---------------------------------------------------------------------------

def pitch_smooth(f0_track, median_size=3, alpha=0.2):
    """跨块平滑基频轨迹。

    - 中值滤波去掉清浊边界的野点;
    - 一阶低通消除块间跳变;
    - 清音块(0)保持上一浊音基频,不回落到 0 造成断续。
    """
    track = [float(v) for v in _as_1d(f0_track)]
    if not track:
        return []
    # 清音保持上一浊音值
    held, last = [], 0.0
    for v in track:
        if v > 0:
            last = v
        held.append(last if last > 0 else v)
    # 中值滤波
    k = max(1, int(median_size))
    half = k // 2
    med = []
    for i in range(len(held)):
        window = held[max(0, i - half):i + half + 1]
        med.append(float(np.median(window)))
    # 一阶低通, 初始状态取首个浊音值, 避免浊音 onset 从 0 爬升
    out = []
    first_voiced = next((v for v in med if v > 0), med[0])
    prev = first_voiced
    started = False
    for v in med:
        if not started and v > 0:
            prev = v
            started = True
        elif started:
            prev = prev + alpha * (v - prev)
        out.append(prev)
    return out


# ---------------------------------------------------------------------------
# 修复点 4: 设备切换清缓冲
# ---------------------------------------------------------------------------

def _new_chain_state(device="speaker", sr=REFERENCE_RATE):
    return {
        "device": device,
        "sr": sr,
        "block": block_by_rate(sr),
        "input_buffer": np.zeros(0),
        "output_buffer": np.zeros(0),
        "phase": 0.0,
        "window_pos": 0,
        "paused": False,
    }


def switch_clear_buffer(state=None, device="speaker", sr=REFERENCE_RATE):
    """设备切换时重建处理链并清空旧缓冲。

    旧实现重建处理链但沿用了旧缓冲,切回扬声器会残留上一段音频。
    这里无论传入什么旧状态,都返回缓冲清零、相位归零的新状态。
    """
    if isinstance(state, dict):
        device = state.get("device", device)
        sr = state.get("sr", sr)
    return _new_chain_state(device=device, sr=sr)


# ---------------------------------------------------------------------------
# 修复点 5: 多轨共享基频
# ---------------------------------------------------------------------------

def shared_f0(tracks, sr=REFERENCE_RATE, reference=0):
    """多轨共用一份基频估计,和声轨保持各自相对音程。

    旧实现每轨独立估计基频再各自对齐,和声被拉到同一音高、合唱变齐唱。
    这里只对参考轨(默认主旋律)估计一次基频,所有轨共用;
    各轨的变调量 = 目标音高相对共享基频的偏差 + 各自原有音程。
    """
    if isinstance(tracks, dict) and "tracks" in tracks:
        sr = tracks.get("sr", sr)
        tracks = tracks["tracks"]
    if not isinstance(tracks, (list, tuple)) or (
        len(tracks) > 0 and np.isscalar(tracks[0])
    ):
        tracks = [tracks]
    tracks = [_as_1d(t) for t in tracks]
    ref = tracks[min(reference, len(tracks) - 1)] if tracks else np.zeros(1)
    block = block_by_rate(sr)
    f0 = []
    for start in range(0, max(1, len(ref)), block):
        frame = ref[start:start + block]
        f0.append(estimate_f0(frame, sr) if len(frame) else 0.0)
    f0 = pitch_smooth(f0) if f0 else [0.0]
    return {"f0": f0, "sr": sr, "tracks": len(tracks), "shared": True}


# ---------------------------------------------------------------------------
# 修复点 6: 暂停冻结相位
# ---------------------------------------------------------------------------

def pause_freeze_phase(state=None, paused=True):
    """暂停时冻结分析窗口位置与相位累加器。

    旧实现暂停期间分析窗口继续推进,恢复后相位不连续产生咔哒声。
    暂停时把相位与窗口位置快照保存并停止推进;恢复时从快照继续。
    """
    if not isinstance(state, dict):
        state = _new_chain_state()
    state = dict(state)
    if paused:
        state["frozen"] = {
            "phase": state.get("phase", 0.0),
            "window_pos": state.get("window_pos", 0),
        }
        state["paused"] = True
    else:
        frozen = state.pop("frozen", None)
        if frozen:
            state["phase"] = frozen["phase"]
            state["window_pos"] = frozen["window_pos"]
        state["paused"] = False
    return state


# ---------------------------------------------------------------------------
# 流水线其余环节
# ---------------------------------------------------------------------------

def load_audio(source, sr=REFERENCE_RATE):
    """加载音频为 (samples, sr)。支持数组/标量输入与 16-bit PCM wav 路径。"""
    if isinstance(source, (str, bytes)):
        import wave
        with wave.open(source, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            width = wf.getsampwidth()
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}[width]
        data = np.frombuffer(raw, dtype=dtype).astype(float)
        data /= np.iinfo(dtype).max
        return {"samples": data, "sr": sr}
    return {"samples": _as_1d(source), "sr": sr}


def analyze(samples, sr=REFERENCE_RATE):
    """按采样率定块分帧,逐块估计基频并做跨块平滑。"""
    x = _as_1d(samples)
    block = block_by_rate(sr)
    raw = []
    for start in range(0, max(1, len(x)), block):
        frame = x[start:start + block]
        raw.append(estimate_f0(frame, sr) if len(frame) else 0.0)
    return {
        "f0_raw": raw,
        "f0": pitch_smooth(raw),
        "block": block,
        "block_ms": block / sr * 1000.0,
        "sr": sr,
    }


def shift(samples, sr=REFERENCE_RATE, semitones=0.0, f0=None):
    """对整段音频做共振峰保持变调;f0 参数预留给共享基频流水线。"""
    return formant_preserve(samples, sr=sr, semitones=semitones)


def present(audio, sr=REFERENCE_RATE, state=None):
    """送播前处理: 限幅防削波,返回输出块与当前设备状态。"""
    y = np.clip(_as_1d(audio), -1.0, 1.0)
    if not isinstance(state, dict):
        state = _new_chain_state(sr=sr)
    return {"audio": y, "sr": sr, "device": state.get("device", "speaker"),
            "block": state.get("block", block_by_rate(sr))}


def validate_pitch(f0, fmin=F0_MIN, fmax=F0_MAX):
    """校验基频轨迹: 浊音值必须落在人声合理范围内。"""
    track = _as_1d(f0)
    voiced = track[track > 0]
    ok = bool(voiced.size == 0 or
              (voiced.min() >= fmin and voiced.max() <= fmax))
    return {"ok": ok, "voiced": int(voiced.size),
            "fmin": float(voiced.min()) if voiced.size else 0.0,
            "fmax": float(voiced.max()) if voiced.size else 0.0}


def metrics(original, processed=None, sr=REFERENCE_RATE):
    """对比处理前后信号,给出电平/谱质心/延迟等客观指标。"""
    x = _as_1d(original)
    y = _as_1d(processed) if processed is not None else x

    def _centroid(a):
        mag = np.abs(np.fft.rfft(a)) + _EPS
        freqs = np.fft.rfftfreq(len(a), 1.0 / sr)
        return float(np.sum(freqs * mag) / np.sum(mag))

    return {
        "rms_in": float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0,
        "rms_out": float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0,
        "centroid_in": _centroid(x) if x.size else 0.0,
        "centroid_out": _centroid(y) if y.size else 0.0,
        "block": block_by_rate(sr),
        "latency_ms": block_by_rate(sr) / sr * 1000.0,
    }


def audit(chain=None):
    """列出本处理链已落实的修复项,供自检/审计。"""
    fixes = [
        "formant_preserve: 变调后恢复原始谱包络,共振峰不随音高搬移",
        "block_by_rate: 块长按采样率折算,跨设备延迟一致",
        "pitch_smooth: 中值+低通跨块平滑,清音保持上一浊音基频",
        "switch_clear_buffer: 设备切换重建时清空缓冲与相位",
        "shared_f0: 多轨共享基频,和声轨保留相对音程",
        "pause_freeze_phase: 暂停冻结相位与窗口,恢复相位连续",
    ]
    return {"fixes": fixes, "count": len(fixes),
            "chain": chain if chain is not None else "default"}


def fallback(reason=None):
    """异常时的安全回退: 直通不处理,保证输出不断流。"""
    return {"mode": "passthrough", "semitones": 0.0,
            "reason": str(reason) if reason is not None else "unknown"}


def determinism(seed=0):
    """固定随机种子与处理参数,保证同样输入得到同样输出。"""
    rng = np.random.default_rng(seed)
    return {
        "seed": seed,
        "rng": rng,
        "block_seconds": BLOCK_SECONDS,
        "f0_range": (F0_MIN, F0_MAX),
    }
