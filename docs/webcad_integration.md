# WebCAD HTTP 对接

## 当前范围

独立模块位于 `src/integrations/webcad`，只负责最终结构模型到平台实体构件的转换与 HTTP 调用，不修改优化、有限元或 Streamlit 现有逻辑。

### 腹板接入统一规则（2026-12-08，A 整舱几何验证通过）

新增 `assembly.py`，由 `ProductionConfig(joint_policy="web")` 选择，复用原 `webcad_production.py` 创建入口；Python API 的旧外包框模式仍保留，CLI 默认选择新腹板模式。A 已完成平台整舱几何核对；B 曾完成原 367 构件版本核对，最新省略近边梁版本及 C 的最新试建均按用户要求跳过详细检查。这些检查均不等同于加工或连接承载力验收。

- 框架角柱全高贯通，水平框架缩至柱外壁；各侧面竖向构件优先于正交水平梁。
- H 型钢、槽钢的接入端伸至宿主腹板表面；按标准截面的翼缘、腹板、根部圆角和槽钢斜度确定平直腹板区。矩形管按外壁接触，不把接入构件伸入空心管。
- 用隐藏的矩形拉伸切削体，仅切接入构件；退让口向端头敞开，不采用两根钢构件互相整体相减。切削体保留关联，不计入钢材清单或质量。
- 门不再随主梁间距自动改变：源模型默认门宽参数为 0.91 m，门柱专用坐标不生成额外顶、底面梁。实体端再单独移动门柱，使钢框净宽为 910 mm；五金、饰面和安装尺寸另行设计。
- 近边非框架构件统一按各面实际截面净距筛选，默认阈值 150 mm；框架及门窗立柱保留，不再使用 C 的专用省略开关。

导出核对增加单一实体、实际钢材无交集、腹板面五点接触、钢框净宽及隐藏切削体检查。`assembly_geometry.py` 可用 OpenCASCADE 对相同草案离线构造与切削；`--local-audit` 启用整舱预检，`--replace-model --confirm-create --document-id ...` 才允许在指定编辑页替换实体，保留立面和剖切辅助节点。创建与清理均记录独占日志，不自动重试。

初轮仅运行离线布置测试和少量精确实体回归；A、B、C 的完整离线实体预检在用户按 Esc 停止计算机操作后取消，当时未替换平台模型。随后用户自行清空 A 并要求按当前代码试建，已确认文档 `7341552054505472` 为空，用同一个 CLI 创建 A：428 个钢构件、168 个隐藏切削体，524 处腹板接入。批量调用约 36.18 秒，含实际 BREP 与接触核对总计约 126.55 秒。428 个钢构件均为单一实体、实际钢材交集为零；874 对邻接均接触，整舱为一个连通分量、无孤立构件。5240 个腹板双体取样检查的最大距离约 `4.55e-12 mm`；实际钢框净门宽约 910 mm。

创建计划、请求、钢材清单及核对记录位于 `results/webcad/assembly_20261208/A_create_current/`，不跟踪。切削体仅作为隐藏的加工操作依赖，不能在保留关联构件时任意删除。`cad.document.save` 仍返回 `hasBackendSave=false`，只确认实际前端文档，不保证刷新后的后台持久化，需网页保存并由平台确认。B、C 本轮未重建。

门柱坐标及侧柱分类改变了工程版源模型；既有有限元对比结果不能直接沿用。矩形退让口的加工圆角、焊缝、局部强度和吊装承载力尚未设计，几何核对不等同于结构或加工验收。

#### 跨面端部回归修正

首次 A 的同面腹板节点正确，但顶、底面纵向槽钢仍被端面竖梁的外包框提前截短：右端从应有的 `y=8350 mm` 退到 `8300 mm`。整舱连通和同面腹板取样不能证明每根梁直接抵住自己的边框，原先的验收覆盖不足。

统一补充折面端头规则：按原始梁端与框架的几何归属恢复端长，再识别相邻正交面之间的端部重叠；贯通竖梁保留，接入梁用通向端头的矩形退让口避让。规则不使用固定构件 ID 或只判断右端坐标，A 共恢复 35 处，覆盖顶、底面、侧面和突出仓端部。原有同面腹板切口、全高角柱及 910 mm 钢框净门宽不变。

新增 A 右端顶、底面 12 根槽钢必须到达 `y=8350 mm` 的回归断言；A/B/C 的全部 87 处折面端头均做局部精确实体测试，检查单实体、无穿插及接触取样。平台验收另外直接检查恢复梁端与指定框架的实体距离，不再只依赖整体连通图。B 的 160 mm 槽钢与 150 mm 框架之间仅有 10 mm 外伸区，现有截面在这些折面节点不能形成平直腹板对接，计划以 `corner_flange_contacts` 明确记录，不能冒充腹板对接已解决；A、C 该计数为零，B、C 本轮不重建。

已通过原 CLI 在 A 中完成替换：428 个钢构件、203 个隐藏切削体；批量创建约 42.58 秒，含实际几何核对约 134.95 秒，不含旧节点清理。428 个钢构件均为单一实体、钢材无交集，35 处恢复端点与各自框架直接接触，5590 个双体接触取样通过，钢框净门宽仍为 910 mm。结果保存在 `results/webcad/assembly_20261208/A_corner_fix/rebuild/`；118 项回归测试通过。接口仍不保证后台持久化，页面保存须由平台确认。

#### 实体边梁净距过滤与 B 更新

`ProductionConfig.edge_clearance_mm` / CLI `--edge-clearance-mm` 控制腹板模式下非框架构件与外侧平行边框的最小净距。初版仅覆盖顶、底面纵梁且默认 100 mm；目前已推广至所有面、默认 150 mm，0 关闭，负数拒绝，等于阈值保留。这是可调整的建模筛选值，不是规范限值。比较发生在截面放置和共享坐标校正之后，使用双方截面的实际外包边缘及轴向重叠区，不按轴线距离筛选；框架和门窗立柱不移除，内部框架不作为省略判据。角柱可能只标记为某一个面，是否属于另一个相邻面由其实际外边界判断，不能只比较面标签。整排聚合构件在切削之前省略，原始杆段归属完整记录在 `omitted_stocks`；有限元源模型不因此删梁，生产方案需要单独复核。

B 原近边梁的实体净距分别为 22.5/10 mm，因此省略顶、底面四排、30 段实体（包含右侧同排的突出仓延续段），钢构件由 367 减为 337。用户已删除可见钢构件，页面实际仅剩 133 个隐藏切削体；先清理这些残留，再用统一 CLI 创建省略版本，保留 5 个立面、剖切辅助节点。最新记录位于 `results/webcad/assembly_20261208/B_edge_clearance_100/rebuild/`；按用户要求不运行整舱 BREP 和接触检查，状态明确为 `created_unverified`，不声明几何或加工验收通过。B 的 29 处折面节点翼缘接触限制仍保留。

同轮修复辅助节点的缓存编号误报：平台保存时会重写 `shapeReuseKey`、`$shapeRef` 及注册表 `shapeId`，但辅助几何的 BREP 和节点属性不变。现在解析引用后比较实际 BREP 与其余属性，真实几何、可见性或节点增删仍拒绝通过。支持 `--audit-only --plan ...` 仅复查已有导出，不重复创建；旧 B 的 367 构件版本通过该入口完成核对。用户明确不需详细检查时可用 `--skip-geometry-audit`，只核对返回数量、节点身份及隐藏状态，并标为未验收。存在 `corner_flange_contacts` 时，即使几何检查通过也记录 `connection_review_required=true`、`manufacturing_accepted=false`。

#### C 最新规则试建

在 `C_L12_MultiWindows`（`7351532481654784`）确认无旧钢构件后，用同一 CLI 按 `--case C --joint-policy web --edge-clearance-mm 100 --skip-geometry-audit` 创建 461 个钢构件和 187 个隐藏切削体，保留 5 个立面、剖切辅助节点。此前手动约定省略的 C 顶、底面靠边支撑排仍省略；采用固定门宽和最新跨面切削，草案记录 23 处恢复框架端点，`corner_flange_contacts=0`。这里只记录草案节点信息，不把它当作实际 BREP 检查结果。

全部 648 个节点返回创建成功，保存后的身份、隐藏状态及辅助节点保持核对通过。批量调用约 62.78 秒，连同保存约 94.23 秒；按用户要求不运行详细几何检查，状态为 `created_unverified`。记录位于 `results/webcad/assembly_20261208/C_create_current/`，不跟踪。`hasBackendSave=false`，仍需网页保存并由平台确认后台持久化。

用户随后要求省略右端两根靠近角柱的竖向槽钢，实际净距均为 135.5 mm：原规则既未覆盖端面，又未达到 100 mm 的省略条件。现统一所有面并将默认值改为 150 mm，移除 C 专用 `omit_edge_supports` 案例设置；C 计划按同一规则省略四排顶、底面支撑及三根端面近边竖梁（右端两根、左端一根）。剩余 440 个钢构件、175 个隐藏切削体，部分水平梁因不再被近边竖梁截断而合并，因此总数并非简单减少三根。门窗立柱、角柱及中部梁保留，计划原始杆段归属完整。新建 B 也会应用各面规则，而网页中先前的 337 构件 B 本轮不改动。

已在 C 清理旧模型删除后留下的 187 个隐藏切削体，保留 5 个辅助节点，再以 150 mm 全面净距规则创建新模型。批量请求返回 HTTP 504 后未重提创建，只调用保存读取实际文档，确认全部 615 个新节点存在（440 个钢构件、175 个隐藏切削体），辅助节点保持不变。记录保留原始超时错误并标记 `recovered_from_timeout=true`、`created_unverified`，不宣称详细几何验收。最新计划及回读结果位于 `results/webcad/assembly_20261208/C_all_face_clearance_150/`；43 项布置与导出相关单元测试通过，未运行整舱几何检查。接口仍为 `hasBackendSave=false`。

依据：`docs/WebCAD对接` 下的两份 PDF、任务说明和登录示例。实时 `cad.node.describe_type` 的 `createSchema` 优先于静态文档。只使用 HTTP，不引入 MCP 客户端。

## 登录与连接

浏览器先登录平台并打开目标模型编辑页，保持打开。根目录 `.env.local` 已由 Git 忽略，可设置如下内容（替换占位值）：

```dotenv
WEBCAD_BASE_URL=https://124.223.165.124:4006
WEBCAD_USERNAME=你的账号
WEBCAD_PASSWORD=你的密码
# 或直接设置 WEBCAD_ACCESS_TOKEN，优先于账号密码
# 多个编辑页面时必须指定目标会话
# WEBCAD_SESSION_ID=实际会话id
# 推荐配置受信任证书链
# WEBCAD_CA_BUNDLE=证书文件路径
# 仅联调环境在明确接受风险时使用，默认开启证书验证
# WEBCAD_VERIFY_TLS=false
```

密码加密严格参照所附 JS：随机 32 字符 AES 密钥、AES-ECB/PKCS7 加密密码、RSA PKCS1v15 加密 Base64 密钥，二者以 `|` 连接。根据平台技术人员 2026-10-22 的调整，登录路径改为 `/local-api/auth/login`（原 `/dev-api/auth/login`）；会话与工具调用仍使用 `/api/cad-agent/...`。Bearer token 只保留在内存中，不输出或写入导出记录。公钥、clientId、tenantId 来自示例，部署环境是否相同仍需用实际登录验证；后两者支持环境变量覆盖。登录不自动刷新或重试。

CLI 也兼容 `.env.local` 中的 `username`、`password` 简写；规范的 `WEBCAD_*` 环境变量优先。CLI 默认地址取所附 JS 的示例地址，可用 `--base-url` 或 `WEBCAD_BASE_URL` 指定实际环境；Python API 则要求显式配置地址。

```powershell
.\.venv\Scripts\python.exe scripts\webcad.py probe
# 使用已提供的 CA，不修改系统证书库
.\.venv\Scripts\python.exe scripts\webcad.py probe --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt"
```

该命令只读：获取会话、构件类型及方管、H 型钢、工字钢、槽钢共八种梁柱的实时 Schema，输出到 `results/webcad`。没有会话、多个未指定会话、认证失败或 Schema 不符合文档时中止，不任意选择最后一个页面。

## 第一根测试构件

```powershell
.\.venv\Scripts\python.exe scripts\webcad.py trial --confirm-create
```

创建任务说明中的一根示例方钢管梁：100×100×5 mm、外圆角 8 mm，从 `(0,0,3000)` 到 `(4000,0,3000)` mm，旋转 0°。这是文档联调样例，不是优化方案；在目标试验模型中执行。创建前用实时 Schema 校验，成功后调用 `cad.document.save`。在浏览器检查尺寸、位置、朝向和刷新后持久化。试建记录为 `results/webcad/trial_manifest.json`。

## 完整钢结构试建

完整模型优先使用下文的批量接口。下面的串行命令保留用于单构件诊断，不建议用于完整舱体：

```powershell
.\.venv\Scripts\python.exe -u scripts\webcad.py cabin --confirm-create --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt" --cleared-manifest results/webcad/trial_manifest.json
```

`cabin` 读取当前 `export_geometry.py` 的默认工程模型，创建钢结构骨架，不包括舱壁板、玻璃、连接节点和机电构件，也不冒充优化后的最终方案。当前默认参数为长 8.5 m、宽 3.7 m、高 3.3 m、主梁间距 1.05 m、支撑梁最大间距 0.5 m，右侧第 1、2 跨窗洞。原始模型共有 906 个实际杆段：102 个方管梁段、84 个方管柱段、413 个 H 型钢梁段、307 个槽钢梁段；杆段数量不等于完整工程构件数量。

这是显式的视觉试建模式：`MappingConfig.trial_mode=True`，同时开启方管理论参考圆角。缺少用户旋转映射的杆段先用平台 0°；世界坐标、工作面行为、水平 FRAME 杆件分类和局部轴对应仍记录为 `warnings`，不会标为已经验证。未知截面尺寸仍然阻止创建，不通过试建模式绕过。已给定的 `rotations` 优先于临时 0°。正式导出默认关闭试建模式，仍需要解决 `pending`。

创建前统一校验全部类型的实时 Schema；之后串行发送创建请求，只检查每次响应并写记录，不逐根调用读取工具。每 25 根显示一次进度，全部成功后保存。计划与记录分别为 `results/webcad/cabin_plan.json`、`results/webcad/export_manifest.json`。

如果旧的单根测试构件已由用户删除，`--cleared-manifest` 会在同一目标文档中用一次 `cad.node.list` 确认旧记录内全部 nodeId 已不存在，再把旧记录标为 `cleared`。它不删除任何远程构件；未删除、目标文档不符或旧记录包含不确定创建结果时拒绝自动清理。没有旧记录需要处理时省略该参数。

编辑页尚未建立 CAD Agent 会话时，可添加 `--wait-for-editor 120` 有限等待；期间只查询会话，不重复登录或发送创建请求。超时仍无会话则停止，不绕过连接条件。

后续整舱重试状态（2026-10-22）：用户已授权清理旧测试梁后继续，但新请求在 TLS 握手阶段失败，未登录、删除或新增构件。直连诊断排除了仅由环境代理导致的可能：服务器叶证书 Authority Key Identifier 为 `93f2b2891b5dc212e7e55ba25f71a0b23dc45ce4`，所提供 CA 的 Subject Key Identifier 为 `3167d62a46a0d9a7eb4b135855468946263f181b`，使用所提供 CA 公钥验证叶证书签名失败。颁发者名称相同不能证明密钥相同；本机信任库也只有当前这份 CA。需平台提供可验证当前服务器证书链的 CA/中间证书，或恢复匹配原 CA 的服务器证书。保持 TLS 验证，不使用 `verify=False` 绕过。

补充证据：单构件成功记录的本地保存时间为 2026-10-22 10:32:16（北京时间），当前叶证书 NotBefore 为同日 15:41:04（北京时间），不能视作上午成功时同一份有效证书。连续三次直连取得相同 SHA-256 指纹 `a24fe49de5ff1a01372251fde23e83a0697931a28ad856c9d196bea820b3eefb`，服务端当前只发送一张叶证书；SAN 仅含 `10.1.1.110/111/112/113/115`，未含访问入口 `124.223.165.124`。即使补齐 CA，公网 IP 的名称校验也需要处理。由部署、证书重载还是网关切换导致，客户端无法确定；应由平台恢复原入口证书，或提供匹配当前证书的可信链及覆盖实际访问地址的证书/正式域名。

平台随后确认重新生成证书并提供 `2.证书安装/ca.crt`。已按用户授权安装至 `Cert:\CurrentUser\Root`，指纹（SHA-1）为 `1D0A1C5A3F4AF68CC3FF76F09BC1CD6F764DCF48`，SHA-256 为 `17278cf1f38a66f5a87c9e0206634c8a4f8061d604f018cdc1ccda75c739d800`。新 CA 的 SKI 与服务器 AKI 一致，签名验证通过；使用新 CA 的公网请求报错已变为 `IP address mismatch`，原因仍是服务器 SAN 没有公网 IP。文档内网示例 `https://10.1.1.112:3001` 从本机直连超时，不能作为当前替代入口。尚未删除旧测试梁或创建整舱；需平台为实际公网地址签发匹配 SAN 的服务器证书，或提供可达且证书匹配的正式入口。客户端现保留具体 TLS 错误，区分 CA 链和地址不匹配，不统一建议更换 CA。

2026-10-22 平台再次替换服务器证书后，公网入口的 CA 链和 IP 地址校验均已通过，账号登录成功。当前叶证书 SHA-256 为 `aac340d58184c02687ff2beeeecb8847cf858fe74b0b709c4178ef469fefc656`，SAN 已包含 `124.223.165.124`。前述 TLS 阻塞已解除，无需关闭证书校验。刷新编辑页后恢复了 `mcp-demo` 会话；一次列表查询确认旧测试梁已不存在，原 `trial_manifest.json` 已保留并标为 `cleared`，未删除其他构件。

随后整舱请求通过实时 Schema 校验并开始创建。前 380 个杆段返回成功及 nodeId，第 381 个请求返回 HTTP 404，重新查询编辑会话列表为空。导出记录 `results/webcad/export_manifest.json` 状态为 `interrupted`，包含 380 个 `created` 和 1 个 `failed`；尚未调用整舱保存，其余 525 个杆段尚未发送。会话消失的具体原因待平台或浏览器侧核实，不能将已返回成功视为已持久化。恢复连接后须先核对已创建构件，再决定清理或续建，不能直接重跑整舱命令。此次相关 37 项单元测试通过，未修改分析或优化逻辑。

### Python 批量创建

2026-10-23 技术人员提供 `docs/WebCAD对接/mcp批量创建` 中的转换脚本和调用格式后，新增独立模块 `src/integrations/webcad/batch.py`。HTTP 地址和调用信封保持原样，工具名改为 `cad.node.create_batch`，其参数为：

```json
{
  "nodeList": [{"type": "structure.squareTubeSteelGirder", "params": {}}],
  "components": [],
  "batchSize": 100,
  "skipCutRelations": true
}
```

以上 `params` 仅作结构占位，实际必须包含原计划中的完整截面、端点和业务参数。一次提交全部杆段，由平台按 `batchSize` 分片保存，不是 Python 并发调用或循环发送单根创建。`skipCutRelations=true` 沿用技术人员示例，跳过切割关系，不代表已验证连接节点的加工几何。

```powershell
.\.venv\Scripts\python.exe -u scripts\webcad.py cabin --batch --batch-size 100 --confirm-create --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt" --wait-for-editor 120
# 最终优化方案：使用实际 final_model 生成并审阅的计划，不使用 cabin 默认试建模型
.\.venv\Scripts\python.exe -u scripts\webcad.py export --plan 最终导出计划.json --batch --confirm-create --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt"
```

同一目标已有未清理的导出记录时仍拒绝重复创建。此次仅在列表确认上次的 380 个 ID 均不存在后，使用 `--cleared-manifest results/webcad/export_manifest.json` 保留并核销旧中断记录；不会远程删除其他构件。已标记 `cleared` 的记录不要再次传给该参数。

转换保留 m→mm 后的原坐标与截面，新增稳定的 `params.id=cabin-{source_id}`、`compentName`、`detailName` 和 `userData.originId` 等字段。906 条 `nodeList` 与所附 JS 生成文件逐项一致。按技术人员说明，这几种钢构件使用世界坐标几何，不能只凭截面和长度跨位置共享 `shapeReuseKey`，本实现不设置该键。文档指出 BeamNode 路径可能忽略截面旋转，因此批量入口暂拒绝非 0°，不宣称已解决朝向映射；材质仍使用平台默认值。

批量函数 `export_batch_plan(plan, client, manifest_path, batch_size=100, on_progress=None)` 可直接从 Streamlit 调用，`plan` 使用 `build_export_plan(final_model, mapping)` 生成。`on_progress` 仅在整体完成时回调，不模拟服务端实时进度。CLI 批量请求超时默认 600 秒，可通过 `--request-timeout` 调整；超时或中断不自动重试。分片可能已经保存，即使最终失败也不能假设全部回滚。

本次实测目标仍为 `mcp-demo`：创建前节点数为 0；批量响应为 `total=906`、`successCount=906`、`failureCount=0`、`failures=[]`。返回的 `nodeIds` 与请求中的 `params.id` 完全一致；一次整体列表核对确认新增 ID 集合一致，包含 102 个方管梁段、84 个方管柱段、413 个 H 型钢梁段和 307 个槽钢梁段，随后 `cad.document.save` 成功返回。未逐根读取，也未重现此前 380 根时会话中断的问题；长期内存占用及刷新后持久化仍待人工验收。

静态文件未描述批量返回值 Schema；上述返回字段及保留 `params.id` 的行为来自本次实时响应。Python 在后续调用中校验成功/失败数量及 ID 集合，返回结构变化或部分成功时保留原始结果并停止，不擅自假定创建全部成功。请求文件为 `results/webcad/cabin_plan.batch.json`（含 `name` 和 `arguments`），执行记录为 `results/webcad/batch_manifest.json`，包含原请求、响应、整体核对节点及保存响应，均不纳入 Git。45 项相关单元测试通过，未修改结构分析和优化流程。

### 切割与定位实测（2026-10-23）

更新后的《WebCAD MCP 建模指南》共 46 页：第 5 页明确 `cutIdsA` 为本构件被谁切、`cutIdsB` 为本构件切谁；第 32–33 页给出 `engine.cutFace`，目标构件用 `faceIds` 引用切割面，面上用 `cutIds` 引用目标。它提供的是显式切割关系，未说明如何自动识别主次构件和选择连接方案。

新增诊断脚本 `scripts/check_webcad_cutting.py`，不修改正式导出映射、分析或优化。第一轮要求保存文档为空，第二轮只允许第一轮测试节点存在；固定 ID、显式目标文档、运行记录防重，不自动删除或重发写请求。先校验实时 Schema，再以 `skipCutRelations=false` 批量创建，总计 17 根测试梁和 2 个切割面。读取保存文档中的 BREP，通过现有 Gmsh 4.15.0 的 OpenCASCADE 接口测量体积、相交体积和包围盒，不只检查请求参数。

```powershell
# 省略 --confirm-create 仅输出请求预览，不连接平台
.\.venv\Scripts\python.exe scripts\check_webcad_cutting.py --confirm-create --document-id 实际目标文档ID --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt"
# 第一轮结束后，追加双向引用、切割面和定位补充实验
.\.venv\Scripts\python.exe scripts\check_webcad_cutting.py --confirm-create --follow-up --document-id 实际目标文档ID --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt"
```

实测引擎版本为 engine 0.1.590 / CAD 0.1.329：

| 测试 | 保存 BREP 的几何结果 | 判定范围 |
| --- | --- | --- |
| 无关系，仅 `skipCutRelations=false` | 正交 H 型梁仍相交 175190.208 mm³（175.190 cm³） | 不会仅凭相交自动消除重叠 |
| 被切梁填写 `cutIdsA=[主梁ID]` | 相交体积为 0，主梁体积不变，被切梁减少对应体积 | 已验证单向 A 引用可执行布尔差 |
| 仅切割梁填写 `cutIdsB=[次梁ID]` | 相交体积未变 | 当前批量路径下不能依赖 B 单向引用 |
| 双方分别填写 `cutIdsA/cutIdsB` | 相交体积为 0 | 双向引用可用 |
| 按指南样例构造切割面，面和梁双向引用 | 梁由 2000 mm 截为 1000 mm，体积减半，保持一个实体 | 已验证这一组切割面方向与保留侧 |
| `baseType=5` | 沿 X 梁的截面定位向 Y 偏移，而非 Z 向贴顶 | 中上是截面局部定位，不能直接等同世界顶面 |
| `crosssectionRotationAngle=90` | 保存的角度仍为 0，截面包围盒未改变 | 当前 BeamNode 批量路径旋转未生效 |
| 显式工作面及通用 `transform` 补充测试 | 未得到预期的截面转向；非单位 transform 的 BREP/显示约定未完全确认 | 不作为生产定位方案 |

H150×100 沿 X 梁的实测外包范围为 Y 向 150 mm、Z 向 100 mm；因此不能直接用名义截面高度推定世界 Z 向尺寸。两种截面在同一标高传 `baseType=5` 后，顶面仍分别为 3050 和 3100 mm。第一轮切割面的输入法向与保存平面法向不一致且未截断；第二轮采用指南中同类起终点/normal 的样例写法后成功。只确认这一组样例，不能把法向语义或双向引用必要性单独归因于本实验，其他方向、保留侧、间隙及一般化接口仍待确认。

特别注意：H 梁实体布尔差后被切梁含 6 个实体，虽然消除了重叠，但不是一根连续加工件。生产阶段应优先按连接面截断或计算端点，必要时按明确的节点设计开缺口；不把“零相交体积”当成可加工验收。按外轮廓反算定位、主次关系选择和加工间隙仍由本地规则决定。

本次用户在页面删除并保存后，`cad.node.list` 仍返回 906 个旧 ID，`get_by_id` 也可返回旧参数；对其中一个已授权的旧 ID 调用删除成功，列表数量仍未变，但 `cad.node.list_faces` 报找不到宿主。保存文档却仅含文件夹，故判断存在列表/参数登记与实际文档不同步的现象，具体缓存机制待平台确认。未继续循环删除旧记录。正式批量导出的列表核对目前只能作为登记一致性检查，不能代替实际几何验收或删除确认。

两轮请求均全部成功，保存文档核对存在 19 个测试节点；其 `hasBackendSave=false`，该字段及保存接口是否真正触发后台落库仍须平台确认，不能仅凭返回序列化文档就承诺刷新后持久化。测试件保留供浏览器查看，后台保存需人工确认。请求、原始文档及测量结果位于 `results/webcad/cut_tests/experiment.json`、`followup.json`，简报为 `report.md`，均不跟踪。相关单元测试共 50 项通过。

## 本地精确定位与端部截断

2026-10-23 新增 `production.py`（布局转换）、`profiles.py`（解析截面）与 `production_export.py`（创建和 BREP 验收），不再依赖平台钢梁旋转和自动切割。原 `cabin/export` 命令保留为原生钢构件的视觉试建；需要外尺寸、面平齐和无贯穿的几何模型时使用独立的 `scripts/webcad_production.py`。

### 几何约定

- 输入必须为未网格化的轴线模型，单位 m；输出统一为 mm，X 为宽度、Y 为长度、Z 为高度。
- 尺寸基准为钢骨架外包面，尚不包含壁板、玻璃、保温层和连接件。主舱长度不包含原模型单独定义的扩展段。
- 同直线、同分组、同截面、同类型及同所属面的连续杆段先合并；不跨优化分组或截面变化合并。各加工件的 `stock_id/source_ids` 可追溯至这一组原始杆段。
- 截面高度沿所属面法向，宽度在面内且与杆轴垂直，两个截面轴与正向杆轴构成右手系。槽钢开口按面中心方向统一；H 型钢及方管保留内外圆角，槽钢保留 1:10 翼缘斜度和圆角。当前 H150×100、方管 150×150×6 和槽钢 20b 的解析面积均与实测原生截面 BREP 一致，方管理论参考圆角的供货确认要求不变。
- 按各自实际截面尺寸向舱内偏移，使顶、底和各侧面的外表面平齐；主舱在与扩展段共享的边界优先定位。不是给所有构件统一减去同一个尺寸。
- 柱优先于同类水平杆，随后按边框、主梁、次梁、支撑排序；同级采用固定的轴向和坐标顺序。低优先构件在高优先构件的外包接触面处计算平直端部，不做空心型钢相减，不生成缺口碎片。
- `gap_mm=0` 表示几何接触，可显式设置正装配间隙；不擅自填入焊缝或加工余量。若整个连续杆会被吃掉、外尺寸/所属面平齐不符或仍有包围盒体积重叠，拒绝导出。
- 最后一圈内部主梁按名义轴网位置判断：距主舱右端（正 Y 端）小于 `end_ring_threshold_mm=500` 时，整圈省略，保留端部边框、其他主梁圈和纵向构件，重新计算剩余构件截断。恰好 500 mm 时保留；设为 0 可关闭省略规则。当前 Y=8400 mm 距端部 8500 mm 仅 100 mm，故省略，不再偏移至 8250 mm。有意省略的来源杆段及原因列入 `omitted_stocks`，不当作丢失杆件。
- 其他靠边构件若因边框内移而放不下，仍按原有约束整排联动调整；若会吞掉整条未被明确省略的连续杆，继续拒绝导出。全部调整仅作用于生产几何，原轴线分析模型不变。

### 平台表示与核对

平台创建类型为 `engine.prism`，草图中显式给出世界坐标、圆弧、内孔及工作面法向，沿杆轴按本地净长拉伸。H 型钢和空心方管试样已实测核对朝向、圆角、内孔和体积。批量接口仅传 `id/sketch/lengthStart/lengthEnd`：本次发现 `engine.prism` 拒绝 `name/userData` 等额外参数，因此不能假称它仍是平台原生钢梁业务节点，截面、分组、源杆和加工长度保存在外部清单中。正式请求设置 `skipCutRelations=true`，平台无需再剪切实体。

导出前使用实际保存文档而不是可能过期的 `cad.node.list` 检查空模型；只允许通过显式记录列表清理本次试样，不按通配符删除。每次请求保留日志，不自动重试。已存在导出记录的目录禁止覆盖原计划和清单；新一轮方案使用新的输出目录。

返回后逐件读取保存文档内的 BREP（不是逐件远程查询），使用现有 Gmsh/OpenCASCADE 验证单实体、体积与解析截面面积×净长一致、包围盒与计划一致，并复核包围盒无重叠；随后对可能接触的实体测量真实最短距离，零间隙模式下要求整个构架连通，不只检查包围盒相接。通用 `transform` 固定为单位阵，不重复变换几何。

### 实测结果

首次精确定位试建的主舱参数为 8.5×3.7×3.3 m，扩展段沿负 Y 方向为 1.1 m，整体外包范围为 X=[0,3700]、Y=[-1100,8500]、Z=[0,3300] mm。启用末圈省略规则之前，906 个原始杆段合并为 126 条连续参考杆，截断后为 442 个实体件：边框 40、主梁 33、次梁 111、支撑 258。该版全部连续杆均保留，末圈向内偏移到 8250 mm；最短加工件 50 mm。

已清理记录中的 19 个切割测试节点和 2 个截面试样，完成全部 442 件的创建。BREP 核对全部通过：每件为一个实体，最大包围盒误差约 1e-7 mm，无包围盒体积重叠；926 对实际接触检查全部通过，构架为一个包含 442 件的连通整体，无孤立件。批量创建 11.95 秒，创建/保存响应及逐件几何核对共 38.11 秒，追加接触核对为 18.70 秒。钢件几何理论质量约 11157.98 kg，不含板、玻璃、连接件或损耗，不能与轴线分析中的名义截面质量混为一谈。

保存接口仍返回 `hasBackendSave=false`，所以仅确认前端文档和保存返回的几何，不承诺后台落库或刷新后持久化；需在页面手动保存并由平台确认。结果位于 `results/webcad/production/plan.json`、`request.json`、`cut_list.csv`、`export_manifest.json` 和 `report.md`，不纳入 Git。相关测试共 64 项通过。

随后按用户要求增加末圈 500 mm 阈值并重新建模：原 8400 mm 主梁圈的 4 条连续参考杆（34 个来源杆段）明确省略；其余 872 个来源杆段合并为 122 条参考杆，净长重算后生成 420 个实体件（边框 40、主梁 29、次梁 101、支撑 250），没有其他整条杆被吞掉，不再出现该圈的偏移记录。420 件 BREP 验收全部通过，866 对真实接触检查全部通过，构架连通且无孤立件；外包尺寸不变。批量创建约 13.10 秒，连同保存响应、几何和接触核对约 56.28 秒。最新结果位于 `results/webcad/production_end_ring_050`，上一版结果保留。相关测试现为 66 项，覆盖阈值以下、恰好阈值、阈值以上和关闭规则；原分析模型未改动。

### 使用方法

```powershell
# 离线计算，不接触平台；输出目录不能已有导出记录
.\.venv\Scripts\python.exe scripts\webcad_production.py --output-dir results/webcad/new_production
# 向空白目标文档导入；页面必须保持打开
.\.venv\Scripts\python.exe -u scripts\webcad_production.py --confirm-create --document-id 实际文档ID --ca-bundle "docs\WebCAD对接\2.证书安装\ca.crt" --output-dir results/webcad/new_production
# 可选：--gap-mm 1；或 --plan 来自最终优化模型的生产计划.json
# 末圈阈值默认 500 mm；--end-ring-threshold-mm 0 可恢复不省略的旧规则
# 重新建模时可加 --clear-record 旧版export_manifest.json，仅清理记录中的旧构件
```

默认 CLI 仍使用 `export_geometry.py` 的当前示例模型，不冒充最优解。最终优化和 Streamlit 直接调用：

```python
from src.integrations.webcad import (
    ProductionConfig, build_production_plan, export_production_plan,
)

plan = build_production_plan(final_model, ProductionConfig(gap_mm=0))
# 展示 plan["grid_adjustments"]、加工清单与约定，确认后调用
record = export_production_plan(
    plan, client, "results/webcad/final_production/export_manifest.json",
    document_id=target_document_id,
    on_progress=lambda done, total: progress.progress(done / total),
)
```

这仍是几何深化，不代表连接设计和生产图纸已经完成：焊缝、螺栓、节点板、供货圆角及公差需另行确认；门窗参数仍是原轴网名义尺寸，不保证最终净空。原 OpenSees/RFEM 模型未修改，因偏心、实际跨度和末跨排架位置已变化，投入生产前须回传进行结构一致性复核。

## 原生钢构件与 Streamlit 入口

直接读取原始 `StructuralModel` 中每根实际杆件的 `section`、`beam_type`、`on_face` 和 `section_assignment.beam_groups`，不再按四大类别硬编码截面值，因而保留构件分组优化后的真实截面差异。跳过虚拟杆，拒绝带 `parent_id` 的有限元网格模型。当前逐条导出原始几何杆段，不自动合并成四根整柱。

分组优化入口是 `AppSession().grouping.optimization_result.model`（即 `GroupedOptimizationResult.model`）；普通优化应用最优参数并重新生成后使用 `AppSession().model`。不要使用 `analysis.meshed_model`。调用方应只把最终校核通过的方案交给正式导出。

```python
from src.integrations.webcad import (
    MappingConfig, WebCADClient, WebCADConfig,
    build_export_plan, export_to_webcad,
)

# mapping_data 来自人工核实后保存的 JSON，不能凭空补圆角或角度。
mapping = MappingConfig(**mapping_data)
plan = build_export_plan(final_model, mapping)
# Streamlit 可先显示 plan["pending"] 和构件表，提供确认按钮。
client = WebCADClient(WebCADConfig.from_env())
try:
    result = export_to_webcad(
        final_model, client, mapping,
        "results/webcad/final/export_manifest.json",
        on_progress=lambda done, total: progress.progress(done / total),
    )
finally:
    client.close()
```

API 不依赖 Streamlit，也不自行读取 `.env.local`；应用按既有配置机制创建 `WebCADConfig`，CLI 才加载该文件。`on_progress` 可直接用于 UI 进度。优化器和现有界面尚未自动触发导出，避免未核实配置就修改远程模型。

### 离线预览

```powershell
.\.venv\Scripts\python.exe scripts\webcad.py preview
.\.venv\Scripts\python.exe scripts\webcad.py preview --mapping 已核实映射.json
```

CLI 预览使用现有 `scripts/export_geometry.py` 的默认工程模型，只用于适配检查，不冒充最终优化结果。真实方案调用 `build_export_plan(final_model, mapping)`。所有预览坐标统一由 m 换算为 mm，不调用平台。

`MappingConfig` 字段：

- `section_rules`：以真实截面名称为键；`sectionParams` 提供经确认的圆角或尺寸修正，单位 mm。标准补充库未匹配到的开口截面还需 `dimensions_confirmed: true`，表示已确认本地尺寸含义与平台一致。
- `rotations`：按预览生成的 `rotation_key` 填角度，键格式为 `构件类型:面:轴:正负方向`。不默认把所有截面设为 0°。
- `horizontal_frames_confirmed`：确认水平 FRAME 杆件按普通钢梁创建。
- `world_placement_confirmed`：实测确认世界坐标、工作面和截面定位行为后开启。
- `use_box_reference_radius`：显式启用 GB/T 3094—2012 表 A.1 注中的理论计算参考圆角，默认关闭；开启不表示已确认厂家实测圆角或供货工艺。
- `trial_mode`：仅用于视觉试建，允许把未核实的放置约定与临时 0° 朝向记录为警告；不放宽截面尺寸和 Schema 校验，不用于宣称实体与有限元完全一致。

预览保留所有 `pending`，正式导出拒绝任何未确认项；不补猜测的半径、旋转角、材质或工作面 ID。方管映射 `squareTubeSteel*`；根据新提供的 GB/T 11263—2024，HShape 对应 `hShapedSteel*`，不能按普通工字钢 `gongShapedSteel*` 的字段传入；槽钢映射 `channelSteel*`。钢柱业务编码按实时 Schema 的 `businessQuery` 使用 `15-002`，不沿用静态文档的 `02-003`。

### 标准几何补充库

`src/data/steel_section_geometry.json` 独立保存三本标准的尺寸及出处，覆盖两套分析库所用的 21 种 H 型钢、20 种槽钢和 23 种方管尺寸/参考记录。按完整数值尺寸匹配，不按排序索引或截面显示名称猜测型号。H 型钢的 t1、t2、r 及槽钢的 t、r、r1 已核对原表；圆角的参考属性仍遵从标准条文。

槽钢 BIM 几何采用标准翼缘厚度，分析库现有的 `tf=tw` 回退保持原样；例如 20b 的标准 t=11 mm，而旧分析 t=9 mm。导出每根构件的 `section_geometry.analysis_differences` 会记录这项区别。方管的参考圆角、允许上限、表中是否列出，以及原库面积/参考面积也会分别记录，不把参考几何宣称为实测产品。

GB/T 3094—2012 表 A.1 注用于理论重量计算：S≤6 时 R=1.5S，S>6 时 R=2S；5.4 条表 3 另给允许上限。150×150×4/5/6 未直接列入尺寸表，原库面积也与参考计算不完全一致，供货规格及采用参考圆角须明确确认。默认不自动开启 `use_box_reference_radius`。

再生数据与参数核对报告：

```powershell
.\.venv\Scripts\python.exe scripts\sync_section_geometry.py
```

提取脚本需要 `.venv` 中的 PyMuPDF，运行导出则只读取已生成的 JSON，不依赖 PDF 解析。核对报告位于 `results/webcad/section_standards/section_parameters_report.md`，不纳入 Git。原始 `steel_sections*.json` 和分析流程没有改动。

正式命令行导出需提供由最终模型生成并审阅的计划：

```powershell
.\.venv\Scripts\python.exe scripts\webcad.py export --plan 最终导出计划.json --confirm-create
```

## 记录与重复导出

每个构件发送前记录 `in_flight`，成功后记录 `node_id`、源杆件、分组、截面、实际返回属性。超时或响应不完整标为 `uncertain`，不自动重试，也不在部分失败后保存。全部成功才调用保存，保存失败保留已创建构件记录。

已有同路径或同目录同目标模型的记录时拒绝再次导出；CLI 与 UI 应保持目标模型对应的记录目录固定。这不是服务端幂等保证：移动/删除记录或使用其他目录不能防重。首版不提供自动删除或断点续传，须先人工核对并清理本次记录中的构件，不能误删用户原有构件。没有事务或自动回滚承诺。以上逐构件状态适用于串行接口；批量接口保存整包请求/响应和整体节点核对结果，平台本身可能已经分片保存，不能套用“部分失败后未保存”的串行假设。

## 实测状态与待确认

2026-10-16 的联调中，使用提供的 CA 后 TLS 校验通过，但旧 `/dev-api/auth/login` 返回“用户不存在/密码错误”。Windows 系统 `USERNAME` 与本地 `username` 的同名冲突已修正：简写先转换为 `WEBCAD_*`，不读取或覆盖系统登录名。

2026-10-22，平台技术人员调整后，按要求把登录前缀改为 `/local-api`，已实测完成：

- 使用 `2.证书安装/ca_all.crt`，全程开启 TLS 证书校验；原加密算法、公钥、clientId 和 tenantId 可用，账号密码登录成功。
- 获取到唯一编辑会话，目标文档为 `mcp-demo`。
- `cad.node.list_types` 和六种钢梁、钢柱的 `cad.node.describe_type` 均成功，Schema 已保存到 `results/webcad`。方管外圆角、工字钢/槽钢两个圆角均为必填项，不能省略或臆造。
- 实时 Schema 校验后成功创建一根 `structure.squareTubeSteelGirder`。截面为 100×100×5 mm、外圆角 8 mm，起点 `(0,0,3000)`、终点 `(4000,0,3000)` mm，定位 0、旋转 0°；创建响应中的实际参数与请求一致。
- 创建的 `nodeId` 为 `7341552054505472_M09_YH-s`；`cad.document.save` 返回成功；随后独立调用 `cad.node.list` 再次查询到该构件。

会话、类型、Schema、创建记录与只读复核分别位于 `results/webcad/sessions.json`、`types.json`、`structure.*.json`、`trial_manifest.json` 和 `node_list_after_trial.json`，不纳入 Git。以上为首次单构件联调记录；后续整舱中断情况见“完整钢结构试建”，尚未完成完整增压舱的保存和持久化验收。

离线默认模型预览读取到 906 根实际杆件，生成待确认列表。单构件联调时 21 项 WebCAD 测试通过；标准参数补充后共 30 项测试通过，覆盖原两套库全部 H/槽钢匹配、方管参考圆角显式选择、出处保留及分析数据不变。现有分组优化、RFEM 导出与工程布局测试在前次开发时已通过。

仍须联调确认：

1. 在浏览器检查试建实体的可视几何、坐标与截面朝向，并通过刷新检查保存后的持久化；API 成功不等同于这些人工验收已完成。
2. 已验证 `cad.node.get_by_id({"nodeId": "..."})` 可用，但删除后的旧参数仍可能被返回；列表及参数缓存与保存文档不一致的问题仍待平台确认。详见切割与定位实测，不以参数回显代替几何验收。
3. HShape 的 `l` 对应标准 t2 已核对；槽钢 BIM 标准厚度与原分析回退值不完全相同，尚未统一两者，不应宣称实体与分析截面完全相同。
4. 方管圆角采用理论计算参考值还是厂家值、GB/T 3094 冷拔工艺是否为实际供货标准、未列尺寸供货约定尚待确认；默认不启用参考圆角。
5. 本地 `FRAME` 同时包含竖向与水平杆件。暂按竖向 FRAME 为柱、水平为梁生成候选计划，需确认与四角柱业务定义一致；原始杆段也不等同四根完整柱。
6. OpenSees 按轴线方向和所属面定义局部轴；平台零旋转、正角方向、槽钢开口方向及形心定位是否与之对应，必须用样例实测。没有证据前不自动计算平台旋转角。

### 多尺寸回归算例 B（2026-11-16）

`scripts/webcad_cases.py` 保存 A/B/C 三组约定参数，固定宽 3.7 m、高 3.3 m、突出仓长 1.1 m/宽 1.85 m、窗台 0.9 m、窗高 1.5 m。B 长 6.4 m，主梁间距 0.85 m，支撑梁最大间距 0.5 m；前窗索引 `[1,3]`、后窗 `[2]`，右端无窗。按截面库排序后的类别内索引 `[1,5,2,9]` 分别采用方管 150×150×5、主梁 H150×75×5×7、次梁 H100×50×5×7、槽钢 16a。C 仅保存约定参数，尚未验证或导入。

离线复用：`.venv\Scripts\python.exe scripts/webcad_production.py --case B --boolean-cuts --output-dir results/webcad/B_L6.4_Light_20261116`。该入口为本轮方案生成独立 ID，并同步更新布尔引用、加工清单及连接记录，完整布局参数保存在 `plan.json`。导入时使用 `--plan` 复用已审核方案，不能同时传 `--case`；仍须显式提供目标文档 ID、CA 和 `--confirm-create`，不会覆盖已有导出记录。

本次目标为 `B_L6.4_SideWindows`（页面沿用旧名称），文档 ID `7351532434292736`，未改动 A。382 个构件已创建且延迟 20 秒读取仍全部存在。平台另有 4 个立面辅助节点和 1 个剖切辅助节点，未删除。29 处恢复的端点经实际 BREP 距离检查均接触目标框架，29 对包围盒重叠节点的实际实体交集均为零。

制造验收未通过：328 根为单一实体，50 根为两个实体，4 根为三个实体，分离翼缘碎片问题仍待平台处理。严格导出记录保留为 `interrupted`，模型保留供稳定性检查，不自动重发创建。详细方案、请求、实际文档及 `diagnostic.json` 位于上述 results 目录，均不纳入 Git。

### B 模型移除窗间额外构件（2026-11-16）

定位到 Y=2.125 m 的额外主梁来自窗间辅助网格：辅助 Y 线进入全局网格后被识别为整圈主梁。现区分常规主梁网格与按前/后侧归属的窗间辅助网格；辅助网格不再生成顶、底主梁及另一侧面的竖梁。前后窗跨索引始终引用常规主梁网格，避免前侧插点改变后侧窗跨索引。

按用户随后要求，B 连前侧窗间辅助竖梁也取消：新增 `EngineeringLayoutParameters.add_window_gap_supports`，默认 true 保持其他方案的窗间支撑；B 显式 false。`add_support_beam`、主梁间距、窗跨和所有固定尺寸不变。取消窗间支撑后，该间距不再受这一辅助补点规则保证，属于用户指定布置调整，不是承载力验算结论。

最新 B 方案为 349 个加工构件、29 对布尔节点，计划和本轮创建记录位于 `results/webcad/B_L6.4_Light_clean_gap_20261116/`。原始 382 个构件和中间 356 个构件的方案只作历史记录，不自动重复导入。孤立翼缘问题继续保留待平台确认。

### 多尺寸回归算例 C（2026-11-16）

已在 `C_L12_MultiWindows`（文档 ID `7351532481654784`）创建 C，未改动 A、B。长 12 m，固定宽高、突出仓和窗尺寸不变；主梁间距 1.2 m，支撑梁最大间距 0.6 m，前窗 `[1,4,7]`、后窗 `[2,5,8]`、右端窗 `[1,2]`。采用方管 150×150×8、主梁 H150×150×7×10、次梁 H125×125×6.5×9、槽钢 22b。C 保留按侧面归属的窗间辅助支撑，不生成额外整圈主梁。

创建 463 个构件、29 对端部布尔节点，立即及延迟 10/20 秒读取全部存在。最后一次保存文档另有 1 个平台立面辅助节点，未删除。实际 BREP 均未超过计划包络，29 处修正端点的构件主体与框架距离均为零，检查到的实体交集均为零。实际 BREP 总钢材质量约 16497.234 kg，仅为几何统计，不是承载力验算。

405 个构件为单一实体，56 个为两个实体，2 个为三个实体，仍有已知的分离翼缘碎片，未通过加工验收。结果保存在 `results/webcad/C_L12_Heavy_20261116/`：`plan.json`、`request.json`、`creation_record.json`、`saved_document.json`、`diagnostic.json`。C 的参数、截面、窗口数量及主梁仅位于 1.2 m 常规网格等规则已加入回归测试。

用户随后要求仅对 C 移除顶、底面两侧靠边的纵向槽钢：横向位置 x=325/3375 mm，共四排、42 段（含同排伸入设备仓的两段）。原模型由用户删除，本轮按原计划过滤这些构件并清理双向切削引用，使用全新 ID 重建 421 个构件、23 对布尔节点；尺寸、窗口、截面和其余构件位置不变。保留平台立面与剖切辅助节点，不修改 A、B。专用修订计划、请求、执行脚本和核对记录位于 `results/webcad/C_L12_Heavy_NoEdgeBraces_20261116/`，均不跟踪；原始 C 计划不覆盖。

本轮批量创建耗时约 16.48 秒，立即及延迟 10/20 秒读取均为 421 个构件且无缺失。29 处既有修正梁端的主体与框架接触，实体交集检查为零。375 个构件为单一实体、44 个为两个实体、2 个为三个实体；仍有 46 个构件存在已知碎片，未通过加工验收。实际几何钢材质量约 15270.735 kg。保存接口仍为 `hasBackendSave=false`，这些核对不等同于后台持久化保证。

这是本次 C 的 BIM 布置修订，不更改通用排梁算法、`build_case("C")` 或源有限元模型。源布置仍按 0.6 m 轴线最大间距补梁，后续直接用 `--case C` 会生成原始方案；复现本次几何应使用该修订目录中的 `plan.json`。减梁后的承载力需另行重新验算，既有布尔碎片问题仍未解决。

### 端部槽钢双向布尔整舱验证（2026-11-12）

`scripts/webcad_production.py --boolean-cuts` 是显式启用的实验模式，不改变默认平端截断方案。仅恢复端面竖向槽钢至框架连接面，并与顶、底面纵向槽钢互设 `cutIdsA`；其他构件仍按原来的净长定位。布尔模式必须使用 `skipCutRelations=false`，不允许非零加工间隙。草案中的质量为未布尔毛坯质量，不能作为成品质量。

一次对全部 122 根完整合并构件、608 对交叉节点执行双向布尔的尝试，在保存文档时返回 HTTP 504；不能仅凭该错误确定服务端原因。该批节点已清理。后改为 408 个构件中仅 18 对端部槽钢节点互切，平台保存文档成功返回，实际钢材相交体积均为零。

但是完整 BREP 验收发现：372 个节点为单一实体，参与互切的 36 个槽钢节点均为两个不连通实体（主体和约 28244.733 mm³ 的孤立翼缘碎片）。因此制造验收失败，导出记录保留为 `interrupted`，不自动删除主体或忽略碎片。当前实验模型保留供检查，结果位于 `results/webcad/production_boolean_edges/boolean_diagnostic.json`。先前简单实体及单节点测试不能证明整舱实际节点合格。

布尔模式验收检查实际实体交集，而不是把包围盒重叠当作钢材重叠；仍坚持每根构件必须为一个连续实体。平台是否提供保留主体、删除切削碎片的选项，或可表达不产生孤立碎片的端部缺口切削，尚待文档、Schema 或实测确认。几何接触也不等同于焊接与节点强度验算通过。
