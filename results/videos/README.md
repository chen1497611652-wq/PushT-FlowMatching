# Archived PushT Replays

三个源 MP4 为原始归档拷贝。`matched_initial_state_18240.mp4` 由同一环境种子 `18240`、噪声种子 `1718240` 的两个源逐帧左右拼接。左侧 Official-MLP-8L，右侧 OutputOrth-G2。拼接以 H.264 保存，无新增仿真轨迹。 [回合与来源索引](cases.json) · [原始源文件 SHA-256](../source_manifest.json)

从此目录使用 FFmpeg 可复现拼接。

```bash
ffmpeg -n -i official_matched_failure_18240.mp4 -i g2_terminal_failure_18240.mp4 \
  -filter_complex '[0:v][1:v]hstack=inputs=2' -an -c:v libx264 -crf 25 \
  -pix_fmt yuv420p -movflags +faststart matched_initial_state_18240.mp4
```
