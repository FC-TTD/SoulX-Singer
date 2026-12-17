# Hub provider build and admission

User authorized this provider adoption and machine credentials on2026-10-27. Build component explicitly through ./deploy.sh build --component <name> --work-dir <evidence> --launcher <registered TTD scripts/ttd-ansible-playbook>. Source is a committed read-only archive; native base and shared SDK0.3.0 artifacts are pinned. Thin COPY--link overlay has no package install or base unpack step. Shared cache family: registry.ttd/music-native/shared-cache:buildcache. Never rebuild Core/node/SDK implicitly.

Before first registration, prepare stopped candidates with fresh actor/private token and persistent journal; preserve native weights/precision/queue. Close ordinary admission, drain the old independent provider and keep native input/output state. Only real scoped native output, activity/queue completion, process-group exit and NVML release evidence allow opening. Unknown work stays fenced and is never automatically killed/replayed. CPU fixtures do not prove GPU admission or native model acceptance. The source stamp and immutable image are deployment identities; current state lives in the release receipts, not this file.

The Gradio candidate exposes the three Edge RTX 3090 UUIDs in `placement.json`. The managed rollout must use the same devices in the Docker request, Hub runtime binding and versioned `song-soulx` GPU policy. Keep the 21 GiB budget. The SDK exposes the leased UUID as native `cuda:0` only in the worker. Keep GPU1 as the rollback binding for the previous single-GPU image. Capacity pressure may reclaim only actually idle managed models through the existing Hub protocol.

During candidate validation, shared historical task state remains intact. Recovery is scoped to the current actor; legacy jobs are not reclassified or replayed by candidate startup. Ordinary traffic stays on the original provider until native acceptance passes and the original ingress is fenced/drained.

原生生命周期：这些接口原来即按任务启动CLI、加载模型并在CLI结束后释放权重。适配保留该行为；SDK引擎负责分配UUID、准入、执行和真实进程组完成屏障，保留热引擎，不添加独立TTL或改变模型驻留方式。在途/原生等待/未知执行保护租约；空闲引擎只由Hub压力回收或显式排空。

构建禁止新增RUN/WORKDIR文件系统步骤，避免为了薄适配解包多GB基础层。模型基础镜像和SDK通过只读COPY--link叠加，保留原CWD和环境。Native CLI不接收Hub机器凭据。

## 原版 SoulX-Singer 网页

同一 `song-soulx` Hub 服务承接原版 SVC、SVS、转写和 MIDI 编辑，以及已有工作台和歌曲适配 API。原 Gradio 控件、样例及默认参数使用本仓库源文件。网页回调和旧 API 通过同一 Hub Runtime 执行，每次调用在 Hub 分配的 GPU 上启动原生子进程，退出后释放模型占用。旧 API 的 trim、EQ 和响度处理沿用 Stage 固定镜像中的实现。

网页共用原有的单任务 Gradio 队列。队首收到 Hub 明确拒绝准入的 `resource_busy` 或 `model_preparing` 时，显示「等待 GPU 算力」并在当前请求中重试准入。Hub 授予租约后显示「正在处理音频」。等待期间会响应 Gradio 的会话断开标记。已开始的推理由 SDK 跟踪结束，失败或未知执行不会重跑。旧同步 API 沿用原来的请求协议。

先在 Edge 通过受管发布流程升级 `song-soulx`，做既有工作台转调及原版网页 SVC、SVS GPU 验收。成功后在 Stage 以 `deploy/webui/compose.yml` 更新原 `soulx-singer` 项目。入口容器沿用 30931 和原 Caddy 域名，只转发到 Edge 既有 Hub entry。用用户访问的原域名核对网页队列、下载和同一 Hub 租约连续处理两次 SVC 的证据。

新网页任务落入受管输出卷下的 `original-webui/`。原 Stage 输出 NFS 目录不迁移或删除。回退时先恢复 Stage 原 Compose 和固定镜像，Hub 运行时按已验收的前一发布执行受控回退。
