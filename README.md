# ti-adc-timing-skew[Uploading README.md…]()
# 双通道交织 ADC 的时偏补偿：什么时候加长 FIR 也没用？

这篇技术笔记考察双通道交织 ADC 在固定交替时偏下的重建误差。当信号带与镜像带刚好接触时，如果两路合并后只能用同一个稳定因果 LTI 滤波器，并且误差同时计入同频失真和带外镜像，那么加长 FIR 也无法突破误差下限。文中给出解析推导、允许奇偶切换时的对照，以及数值复核。

- [中文正文（PDF）](./adc-timing-skew-zh.pdf) · [GitHub 在线阅读（Markdown）](./adc_timing_skew_short.md)
- [完整推导与适用条件](./jittered_sampling_note.md) · [数值验证脚本](./jittered_sampling_verify.py)

用 Python 3 和 NumPy 运行 `python jittered_sampling_verify.py` 可复现数值检查。本文未经同行评审，不主张首创。

## English summary

**Timing-skew compensation in two-channel time-interleaved ADCs: when does a longer FIR not help?**

For fixed alternating timing offsets, this note studies the worst-case relative reconstruction error over finite-energy bandlimited inputs. At zero guard band between the signal and its timing image, a single stable causal LTI filter on the merged sample stream has minimum full-band error $\sin(\Omega\delta)$, where $\Omega$ is the input angular bandwidth and $\delta$ is the magnitude of each channel's timing offset. Allowing the filter to depend on the even or odd sample phase changes what is achievable. For a positive guard band, the note relates the FIR order required for quadratic error to classical polynomial approximation. The full text is in Chinese. This is a technical note, not a peer-reviewed publication or a claim of priority.
