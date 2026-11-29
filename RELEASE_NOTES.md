[English below](#-which-file-should-i-download)

## 📦 下载哪个？

| 你的电脑 | 下载文件 | 大小 |
| :--- | :--- | :--- |
| 没有 NVIDIA 显卡，或不确定 | `FA-ASMR-v2.7.0-Windows-CPU.zip` | 约 1.5 GB |
| NVIDIA 显卡，显存 4 GB 以上（推荐） | `FA-ASMR-v2.7.0-Windows-GPU.zip.001` / `.002` / `.003` **三个分卷全部下载**，再加上 `merge_split_gpu_zip.bat` | 合计约 3.8 GB |

两个版本都已内置 MMS-FA 基础模型、yomikata dBert 注音权重和 ASMR LoRA，**解压即用，不需要安装 Python 或 PyTorch，全程离线**。

## 🚀 使用步骤

**CPU 版**
1. 解压 `FA-ASMR-v2.7.0-Windows-CPU.zip`
2. 双击 `运行FA-ASMR.bat`

**GPU 版**
1. 把三个分卷和 `merge_split_gpu_zip.bat` 放到**同一个文件夹**
2. 双击 `merge_split_gpu_zip.bat`，合并出 `FA-ASMR-v2.7.0-Windows-GPU.zip`
3. 解压后双击 `运行FA-ASMR.bat`

> 已安装 7-Zip 的话，也可以直接右键 `.001` 分卷解压，跳过合并这一步。

**开始打轴**：把音频（wav / mp3 / flac 等）和同名的日文台本 `.txt` 一起拖进窗口，程序会自动配对，点击开始即可。字幕（`.lrc` + `.srt`）输出在音频所在目录。台本格式可以点左下角的「?」查看说明。

## ✨ v2.7.0 更新内容

- **UniDic 语法 × 声学联合全局 DP 断行（彻底优化长句切分与字幕观感）**：
  - 新增纯离线日语形态素/文节边界分析（`fa_asmr/text/syntax_break.py`），复用内置 `fugashi` + `UniDic`（零新增依赖与显存开销），联合 CTC 真实停顿执行逐行动态规划断行。
  - **超长无标点/少标点行自动优雅拆分**：可在接续助词（`から/けど/て/ても/ずに`）、条件形（`たら/なら`）与无标点句界处均衡拆行，绝不劈词或破坏 `{漢字|かな}` 注音块。
  - **保护动宾/补谓结构与杜绝跨句末粘连**：对格助词（`に/を/が/へ/と`）紧接直接谓语的弱黏着逗号提供保护，避免慢语速换气把完整句劈成孤立残尾；同步禁止已以强终结标点（`。！？`）收束的实词句跨原台本行吞并下一句。
- **新增「保留台本原断句 / 语法智能断句」开关（GUI + CLI + 多人模式）**：
  - GUI 左侧参数栏新增 **「语法智能断句与合并」** 开关（默认开启；关闭即严格按原台本换行出轴，适配已手工精排换行的台本）。
  - CLI 新增 `--keep-script-lines` 快捷参数，单人/多人/双视角模式均严格生效。
- **双视角零串音 Δt、整句 HMM 投影与客场灰区体检升级（`multi_persp`）**：
  - 双视角支持按角色零串音估算 Δt、准确率优先的整句 HMM 投影、锚点窗口保序与高分投影边界采纳，进一步提升异构剪辑双视角同步精度。
  - 声学体检新增 `away_borderline_audible` 客场灰区上报与双视角审听切片公平配额封顶。
- **拟声守门与内联振假名修复**：
  - 全面修复拟声与拖长实词黑名单、内联振假名防吃字与双视角体检映射细节。

免安装版同样支持命令行调用：`FA-ASMR.exe --cli ... --json-out summary.json`（免安装版没有控制台窗口，结构化结果请通过 `--json-out` 读取）。完整命令见 [README](https://github.com/zxz1994/FA-ASMR#readme) 和 [AGENTS.md](https://github.com/zxz1994/FA-ASMR/blob/main/AGENTS.md)。

## 🐞 遇到问题

- 程序异常退出时，会在 exe 同级目录生成 `FA-ASMR_crash.log`
- 怀疑安装不完整时，可以在命令行运行 `FA-ASMR.exe --self-test`，结果会写入 `FA-ASMR_selftest.log`

提 Issue 时附上这两个文件，能更快定位问题。

---

## 📦 Which file should I download?

| Your PC | Download | Size |
| :--- | :--- | :--- |
| No NVIDIA GPU, or not sure | `FA-ASMR-v2.7.0-Windows-CPU.zip` | ~1.5 GB |
| NVIDIA GPU with 4 GB+ VRAM (recommended) | **All three parts** `FA-ASMR-v2.7.0-Windows-GPU.zip.001` / `.002` / `.003`, plus `merge_split_gpu_zip.bat` | ~3.8 GB total |

Both builds ship with the MMS-FA base model, yomikata dBert reading weights and the ASMR LoRA built in. **Just extract and run: no Python or PyTorch install, fully offline.**

## 🚀 Getting started

**CPU build**
1. Extract `FA-ASMR-v2.7.0-Windows-CPU.zip`
2. Double-click `运行FA-ASMR.bat` (the "Run FA-ASMR" launcher)

**GPU build**
1. Put all three parts and `merge_split_gpu_zip.bat` in the **same folder**
2. Double-click `merge_split_gpu_zip.bat` to produce `FA-ASMR-v2.7.0-Windows-GPU.zip` (its console messages are in Chinese; just wait for it to finish)
3. Extract it, then double-click `运行FA-ASMR.bat`

> If you have 7-Zip, you can skip the merge step and extract directly from the `.001` part.

**To start aligning:** Drag your audio (wav / mp3 / flac, etc.) and the Japanese script `.txt` with the same name into the window. Files pair automatically; then press Start. Subtitles (`.lrc` + `.srt`) are written next to the audio. Click the "?" button at the bottom-left for the script format guide. The UI language can be switched to English in the app.

## ✨ What's New in v2.7.0

- **UniDic Syntax + Acoustic Joint DP Line-Breaking**:
  - Added offline Japanese bunsetsu/POS boundary scoring (`fa_asmr/text/syntax_break.py`) reusing the bundled `fugashi` + `UniDic` tagger (zero extra dependencies or VRAM) combined with CTC pauses via per-line dynamic programming.
  - Long unpunctuated or sparsely punctuated script lines now split cleanly at natural clause boundaries (`から/けど/て/ても/ずに/たら/なら` and bare sentence endings) without breaking words or `{漢字|かな}` ruby spans.
  - Protects tight case-particle + predicate pairs (e.g. `沈黙に、包まれていたい`) against slow-breath orphan splits, and prevents finished sentences (`。！？`) from gluing onto the next line.
- **Smart Line-Break / Keep Script Lines Toggle (GUI + CLI + Multi-Speaker)**:
  - Added a **"Smart Syntax Line-Break & Merge"** toggle in the GUI sidebar (enabled by default; disable to strictly preserve original script line breaks).
  - Added `--keep-script-lines` in CLI, honored consistently across single, multi-speaker, and dual-perspective modes.
- **Dual-POV Per-Speaker Zero-Cross-Talk Δt, Utterance HMM Projection & Away Borderline Audit**:
  - Upgraded `multi_persp` with per-speaker Δt estimation, accuracy-first utterance HMM projection, ordered anchor windows, and high-score projected span adoption.
  - Added `away_borderline_audible` audit reporting and fair per-perspective clip quotas.
- **Onomatopoeia Gate & Inline Ruby Fixes**:
  - Fixed stretched real-word blocklist edge cases, inline furigana leak preservation, and dual-POV audit mapping.

The portable build also supports headless CLI execution: `FA-ASMR.exe --cli ... --json-out summary.json` (the GUI executable has no console attached, so use `--json-out` for structured output). See [README_EN.md](https://github.com/zxz1994/FA-ASMR/blob/main/README_EN.md) for details.

## 🐞 Troubleshooting

- On an unexpected exit, `FA-ASMR_crash.log` is written next to the exe.
- To verify the install, run `FA-ASMR.exe --self-test` from a command prompt; results go to `FA-ASMR_selftest.log`.

Attach those files if you open an issue.
