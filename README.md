# Search 插件(qq:3103908461)

为麦麦提供网页搜索与答案总结，另支持图片搜索和网络缩写翻译。

支持 Google、Bing、搜狗、DuckDuckGo / DDGS、Tavily、Webz.io News Search、AnySearch、Exa、Keenable、You 和 DeepSeek；搜索失败时自动尝试其他已启用的引擎。

## 安装依赖

在**麦麦的 Python 运行环境**中进入插件目录，安装或更新依赖。

```bash
uv pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

未使用 uv 时，将命令中的 `uv pip` 改为 `pip` 即可。
一键包用户可在启动菜单的“交互式安装 pip 模块”中安装本插件的 `requirements.txt`。

只有 Google Lens 需要 Chrome、Edge 或 Chromium。可在同一环境运行 `python -m playwright install chromium` 安装，也可以关闭 Google Lens，继续使用免浏览器的 Yandex 和必应识图。升级后重载插件一次，后续调整搜索顺序、超时和工具开关可直接保存生效。

## 快速上手

启动麦麦后，在 WebUI 中打开本插件配置。**默认先用 Bing，无需 API 密钥**。AnySearch 也默认开启，按顺序轮到它时会向该服务发送搜索词，未填密钥时使用匿名公共额度。可在“搜索引擎”页关闭。

按以下步骤切换搜索引擎。

1. 在“搜索引擎”页启用需要的引擎。
2. 需要密钥的引擎每项填一把，多把密钥会随机轮换。AnySearch 和 Keenable 可留空。
3. 在“常用设置 → 搜索引擎顺序”逐行选择引擎，拖动左侧手柄调整上下顺序；越靠上越优先，失败或无结果时尝试下一行。需要代理时，按需填写代理地址。

列表只会尝试已启用的引擎，清空列表则停止关键词搜索。网页关键词结果最多缓存 3 分钟，同一时刻的重复请求会合并。多把密钥共用单个引擎的超时，普通引擎合计最多等待 45 秒。DeepSeek 联网生成单独计时，取模型超时和 45 秒中的较大值。

AnySearch、Exa、Webz.io 和 Keenable 的结果直接交给麦麦。默认按排名保留完整条目，总计最多 24,000 字符，首条本身超限时会截短。AnySearch 和 Exa 还受单页正文上限限制。要保留全部片段，可将对应上限设为 0。Tavily 可选直接使用引擎提供的答案。

默认按顺序搜索。在高级设置开启“同时尝试备用免费引擎”后，免费搜索超过 2 秒未完成时可并行请求相邻的免费引擎。该选项可能将同一个搜索词发送给多家服务。

网页和图片仅支持公网 HTTP/HTTPS 链接。默认在本机校验地址。使用模拟 IP 的代理时，仅在你信任该代理且它会阻止访问内网的情况下，才可关闭“使用代理时在本机校验公网地址”。

密钥申请：[Tavily](https://app.tavily.com)、[Webz.io](https://webz.io)、[You](https://you.com/platform)、[AnySearch](https://anysearch.com)、[Exa](https://exa.ai)、[Keenable](https://app.keenable.ai)。

Webz.io 新闻搜索默认关闭，提供近 30 天的新闻摘录和发布日期，条数可在「常用设置」调整。密钥填在搜索引擎页；留空时使用 `WEBZ_API_TOKEN`。

Keenable 默认关闭，返回条数可在「常用设置」调整。无论是否填写密钥，服务商[默认记录搜索词、结果和 IP 地址](https://docs.keenable.ai/data-privacy)。

作者提供的临时邮箱：[邮箱 1](https://xiaowan258.me)、[邮箱 2](https://mail.xiaowan.me)。

## 配置入口

| WebUI 标签页 | 用途 |
| --- | --- |
| 常用设置 | 引擎顺序、结果数量、代理、总结模型和功能开关 |
| 搜索引擎 | 各引擎的开关、API 密钥列表和基本参数 |
| 高级设置 | 超时、正文抓取和引擎高级参数，默认折叠 |

具体选项查看字段旁的提示即可，不确定时保持默认。
如需手动编辑，配置文件位于 `plugins/google_search_plugin/config.toml`，首次启动后生成。

## 在对话中使用

直接向麦麦提问，例如“能搜一下《Ave Mujica》吗？”，麦麦会在需要联网时搜索并总结结果。

### 图片搜索

在“常用设置”开启图片搜索后，可以提出“找一张千早爱音的图片”之类的请求。
支持 Bing、搜狗、DuckDuckGo 和 You Images，不受默认网页搜索引擎影响；You Images 需账号开通 early access 权限。

<img src="0d116086-0df6-4694-97d3-28d521184223.png" alt="千早爱音示例" width="400">

### 以图搜图

发一张图片并问麦麦“这张图出自哪里？”，也可以提供一个公网图片链接。识图会把图片或链接交给启用的搜索服务，请勿发送私人图片。默认依次使用 Google Lens、Yandex 和必应，已有足够结果时就会停止。

必应识图通过 HTTP 直接查询已校验的公网图片链接。聊天图片和带查询参数或片段的链接会改为上传图片，避免转发链接中的临时凭据。未取得来源网页时，必应推测的检索词只作为线索。

Google Lens 优先返回 AI 概览。网页先出现时默认最多再等 6 秒，结果稳定且没有概览正在生成时会提前返回。等待时间可在“高级设置 → 以图搜图引擎参数”中调整，设为 0 表示不额外等待。Lens 只有链接时首次最多缓存 60 秒，必应只有检索词时首次最多缓存 15 秒，反复缺少完整结果时逐步延长到 10 分钟。

“允许多家服务同时识图”默认关闭。开启后，符合条件的公网链接可同时交给 Yandex 和必应。Lens 超过 7 秒未完成时可提前请求 Yandex，可能向多家服务发送同一张图片。

Google Lens 首次使用时需要启动浏览器，连续空闲 5 分钟后会关闭。已有登录目录会继续使用，新资料保存在麦麦分配的插件数据目录。可在麦麦项目根目录用公开的 Python 标志测试，不读取账号登录资料。

```bash
uv run --no-sync python plugins/google_search_plugin/tools/probe_reverse_image.py --config plugins/google_search_plugin/config.toml
```

输出包括各阶段耗时、来源数量和缓存命中情况。加上 `--engine bing --warm-runs 0` 可单测必应识图与缓存。

### 缩写翻译

默认启用，基于神奇海螺 nbnhhsh 查询网络缩写和黑话，例如“yyds 是什么意思？”。
可在“常用设置”关闭。

## 查看运行状态

在群聊或私聊发送 `/google_search_status`，可查看当前搜索顺序、启用引擎、模型任务和功能开关，排查配置是否生效。

## 开发验证

在插件目录运行 `uv pip install -r requirements-dev.txt` 和 `python -m pytest -q`。单独检出时会跳过依赖宿主的测试，在麦麦仓库内还会启动隔离的 Runner 验证注册和热更新。测试不读取用户密钥。

真实联网可运行 `python tools/probe_search_apis.py --provider exa --config config.toml --num-results 2 --check-cache`。支持 `exa`、`anysearch`、`webz`、`keenable`，会使用对应服务额度。加上 `--check-pool` 会清空结果缓存，再请求一次以验证连接复用。

离线性能对照、故障注入和浏览器资源检查见[基准测试说明](tools/benchmarks/README.md)。

## 鸣谢

[MaiBot](https://github.com/MaiM-with-u/MaiBot)

感谢 [heitiehu-beep](https://github.com/heitiehu-beep)、[wanshangovo](https://github.com/wanshangovo)、[KGKallasmaa](https://github.com/KGKallasmaa)、[webz-Integrations](https://github.com/webz-Integrations) 对插件的贡献。

## Star History

[![Star History Chart](https://api.star-history.com/image?repos=YukiSakiko/google_search_plugin&type=timeline&legend=top-left)](https://www.star-history.com/?repos=YukiSakiko%2Fgoogle_search_plugin&type=timeline&legend=top-left)
