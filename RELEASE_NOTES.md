[English below](#-which-file-should-i-download)

## 📦 下载哪个？

| 你的电脑 | 下载文件 | 大小 |
| :--- | :--- | :--- |
| 没有 NVIDIA 显卡，或不确定 | `FA-ASMR-v2.8.0-Windows-CPU.zip` | 约 1.5 GB |
| NVIDIA 显卡，显存 4 GB 以上（推荐） | `FA-ASMR-v2.8.0-Windows-GPU.zip.001` / `.002` / `.003` **三个分卷全部下载**，再加上 `merge_split_gpu_zip.bat` | 合计约 3.8 GB |

两个版本都已内置 MMS-FA 基础模型、yomikata dBert 注音权重和 ASMR LoRA，**解压即用，不需要安装 Python 或 PyTorch，全程离线**。

## 🚀 使用步骤

**CPU 版**
1. 解压 `FA-ASMR-v2.8.0-Windows-CPU.zip`
2. 双击 `运行FA-ASMR.bat`

**GPU 版**
1. 把三个分卷和 `merge_split_gpu_zip.bat` 放到**同一个文件夹**
2. 双击 `merge_split_gpu_zip.bat`，合并出 `FA-ASMR-v2.8.0-Windows-GPU.zip`
3. 解压后双击 `运行FA-ASMR.bat`

> 已安装 7-Zip 的话，也可以直接右键 `.001` 分卷解压，跳过合并这一步。

**开始打轴**：把音频（wav / mp3 / flac 等）和同名的日文台本 `.txt` 一起拖进窗口，程序会自动配对，点击开始即可。字幕（`.lrc` + `.srt`）输出在音频所在目录。台本格式可以点左下角的「?」查看说明。

## ✨ v2.8.0 更新内容

- **CTC 对齐引擎底层重构（精度全面跃升）**：
  - **双耳感知句尾拖音延续**：基于声学持续概率与能量包络延续句尾长音，根治 CTC 单帧尖峰偏短与拖音截断问题。
  - **声学分离壁垒 & 统一 Viterbi 内核**：统一 Mode 1/2 解码核心，新增同类拟声/双 `ん` 最小空白分离壁垒，杜绝连续拟声粘连堆叠。
  - **多读音音频择优 DAG 分支**：对高危多音字/口语变体在 Viterbi 解码内建并行读音分支，直接由真实音频择优。
  - **Mode 1 未录台词 & 易错拟声跳过弧**：允许 CTC 跳过台本残留的未录删戏句及纯水声区间内的无对应拟声，杜绝向右挤占实词起点。
- **Mode 2 / Mode 3 说话人归属框架升级**：
  - 修复多字符发音单元左右耳声道打分缺陷，全面恢复双耳空间证据覆盖率；
  - 引入 500ms 浅层声纹帧先验、局部竞争多候选解套与 Top-K 越序块救援，显著降低多人抢话/同词串人错误。
- **注音与音素转换修复**：
  - 修复注音覆写嵌套、助词 `は/へ`、数词促音、ASMR 高频词干与大规模实测台本异常；
  - 句尾拖音与汉字注音标准长音 `ー` 收拢为标准 2 拍，消除 5 连元音过冲与实词锚点塌陷。
- **拟声守门与短句合并精调**：
  - 阶段一新增 **CTC 声学低分**与**子句压扁**判据，放宽长拟声词扫描上限并收紧纯拟声连接点；
  - 混合行支持**行首连续坏拟声剥离**（保留行中/行尾完整度）；短句合并改为实词邻近小段合并，补齐单条字幕总时长上限，彻底消除十几秒巨型纯拟声块与拖尾拉扯。
- **对齐引擎全面提速（1.5×–1.7×，零精度损失）**：
  - 顶层磁盘缓存 Numba 内核（热启动 8.86s → 0.28s）、真 `frame_window` 切片与 8 线程并行 Mode 2/3 Viterbi，长音频与多人/双视角大幅加速。

免安装版同样支持命令行调用：`FA-ASMR.exe --cli ... --json-out summary.json`（免安装版没有控制台窗口，结构化结果请通过 `--json-out` 读取）。完整命令见 [README](https://github.com/zxz1994/FA-ASMR#readme) 和 [AGENTS.md](https://github.com/zxz1994/FA-ASMR/blob/main/AGENTS.md)。

## 🐞 遇到问题

- 程序异常退出时，会在 exe 同级目录生成 `FA-ASMR_crash.log`
- 怀疑安装不完整时，可以在命令行运行 `FA-ASMR.exe --self-test`，结果会写入 `FA-ASMR_selftest.log`

提 Issue 时附上这两个文件，能更快定位问题。

---

## 📦 Which file should I download?

| Your PC | Download | Size |
| :--- | :--- | :--- |
| No NVIDIA GPU, or not sure | `FA-ASMR-v2.8.0-Windows-CPU.zip` | ~1.5 GB |
| NVIDIA GPU with 4 GB+ VRAM (recommended) | **All three parts** `FA-ASMR-v2.8.0-Windows-GPU.zip.001` / `.002` / `.003`, plus `merge_split_gpu_zip.bat` | ~3.8 GB total |

Both builds ship with the MMS-FA base model, yomikata dBert reading weights and the ASMR LoRA built in. **Just extract and run: no Python or PyTorch install, fully offline.**

## 🚀 Getting started

**CPU build**
1. Extract `FA-ASMR-v2.8.0-Windows-CPU.zip`
2. Double-click `运行FA-ASMR.bat` (the "Run FA-ASMR" launcher)

**GPU build**
1. Put all three parts and `merge_split_gpu_zip.bat` in the **same folder**
2. Double-click `merge_split_gpu_zip.bat` to produce `FA-ASMR-v2.8.0-Windows-GPU.zip` (its console messages are in Chinese; just wait for it to finish)
3. Extract it, then double-click `运行FA-ASMR.bat`

> If you have 7-Zip, you can skip the merge step and extract directly from the `.001` part.

**To start aligning:** Drag your audio (wav / mp3 / flac, etc.) and the Japanese script `.txt` with the same name into the window. Files pair automatically; then press Start. Subtitles (`.lrc` + `.srt`) are written next to the audio. Click the "?" button at the bottom-left for the script format guide. The UI language can be switched to English in the app.

## ✨ What's New in v2.8.0

- **CTC Alignment Engine Overhaul**:
  - **Ear-Aware Tail Continuation**: Extends held vowels and clause endings using acoustic continuation probabilities and energy envelopes, eliminating 1-frame CTC clipping.
  - **Unified Mode 1/2 Viterbi Core & Acoustic Separation Barrier**: Prevents adjacent onomatopoeia and repeated `ん` clauses from collapsing onto a single burst.
  - **Audio-Driven Multi-Pronunciation DAG Branches**: Evaluates polyphone and colloquial reading alternatives directly inside Viterbi decoding.
  - **Mode 1 Skip Arcs (Unrecorded Dialogue & Water-Sound Onomatopoeia)**: Allows CTC to skip unrecorded script lines and non-vocalized licking/kissing onomatopoeia so they no longer push real dialogue timestamps late.
- **Speaker Ownership Framework Upgrade (Mode 2 / Mode 3)**:
  - Fixed multi-character phoneme L/R ear scoring, added a gated 500ms shallow voiceprint frame prior, local solo-contest escape candidates, and Top-K multi-clause turn-block jump rescue.
- **Furigana & Phoneme Conversion Fixes**:
  - Fixed ruby override nesting, particle `は/へ`, counter sandhi, and ASMR stem edge cases; capped clause-final drawls and standard kanji long vowels (`ー`) to 2-mora to eliminate 5-vowel overshoot.
- **Onomatopoeia Gate & Short-Line Merge Refinement**:
  - Added acoustic low-score and clause-squeeze detection in Stage 1, consecutive leading bad-ono peeling on mixed lines (preserving mid/tail completeness), local mixed-ono merge limits, and per-cue duration caps.
- **1.5×–1.7× End-to-End Speedup (Zero Accuracy Loss)**:
  - Disk-cached top-level Numba kernels (`8.86s → 0.28s` warm load), true `frame_window` slicing, and 8-thread parallel Mode 2/3 Viterbi decoding.

The portable build also supports headless CLI execution: `FA-ASMR.exe --cli ... --json-out summary.json` (the GUI executable has no console attached, so use `--json-out` for structured output). See [README_EN.md](https://github.com/zxz1994/FA-ASMR/blob/main/README_EN.md) for details.

## 🐞 Troubleshooting

- On an unexpected exit, `FA-ASMR_crash.log` is written next to the exe.
- To verify the install, run `FA-ASMR.exe --self-test` from a command prompt; results go to `FA-ASMR_selftest.log`.

Attach those files if you open an issue.
