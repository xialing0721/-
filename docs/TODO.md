# 待办

## 实机验证（2026-11-28 自检时跳过）

- [ ] **截屏识别：有真实玩家时验证。** 让 1–3 个朋友站在不同方向、不同距离（1 m / 3 m / 6 m），运行
      `python -m vrc_ai.vision.calibrate`，确认：名字识别正确、方向误差 < 10°、距离误差 < 30%；
      海报 / 字幕 / 世界里的文字不被当成玩家（目前短文字仍可能误识别，见 `vision/nameplates.py` 的过滤规则）。
      顺便按 README「视觉校准」填 `VRC_NAMEPLATE_PX_1M`、`VRC_HFOV`、`VRC_TURN_RATE`。
- [ ] **语音识别：真人在 VRChat 里说话时验证。** 运行 `selftest.bat --only audio`，让朋友在 VRChat 里说一句中文，
      确认识别结果正确；再在嘈杂环境（音乐、多人同时说话）下各试一次，记录识别率。
      目前只用"往耳机放 TTS 语音"代替测过（识别正确，CPU 约 2.8 s/句）。
