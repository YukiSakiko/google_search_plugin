# 搜索性能基准

[4.4.0 性能对照](results-4.4.0.md)记录了三个版本的耗时、分配峰值、故障注入和长稳测试结果，以及仍未达到的指标。

在插件根目录用同一个 Python 环境测量每个版本。脚本只加载本地指定的代码，使用合成输入和临时目录。不要指向不可信的检出。跨版本对照时要安装旧版所需的 BeautifulSoup 和 readability，并在所有测试中使用同版本的 Pillow 和 lxml。

```powershell
uv pip install -r requirements-dev.txt
$bench = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
git archive --format=zip --output="$bench/baseline.zip" 9ec2234
Expand-Archive -LiteralPath "$bench/baseline.zip" -DestinationPath "$bench/base"
python tools/benchmark_search.py cpu --checkout "$bench/base" --output "$bench/cpu-before.json"
python tools/benchmark_search.py cpu --output "$bench/cpu-after.json"
```

每次只加载一个版本。替换命令里的 `cpu` 可分别运行下列测试。除故障与长稳测试外，默认预热 5 次、计时 100 次，按升序取第 50、95、99 个样本，单位毫秒。峰值为计时结束后独立再跑一次的 Python 分配字节数，不包括准备好的输入和原生库的全部内存。输出包含当前平台和 Python 版本。

| 套件 | 工作量与核对方式 |
| --- | --- |
| `cpu` | 严格核对链接和排序，测四个解析器、网页和知乎提取、提示、配置副本、Exa 2400 个域名、Webz 1200 个域名和满载翻译缓存 |
| `batch` | 同一事件循环中发出 15 个约 150 KiB 的候选网页。审查基线取 15 页，新版取前 5 页，满足提取条件时允许提前结束 |
| `batch-server` | 相同输入，响应端改在单独的本机进程，分离服务端写入开销。保留上一个套件的结果对照 |
| `media` | 15 MiB BMP 经宿主模拟返回 Base64，调用真实工具入口。分别计时命中、未命中和 1 毫秒心跳。在远端识图边界替换为固定应答 |
| `transfers` | 本机 HTTP 每批延迟 100 毫秒，25 个地址交给 You Contents。另测高噪声 PNG 的实际上传字节和处理时间，不发送图片 |
| `lens` | 需要已安装的 Chrome、Edge 或 Chromium。真实浏览器在独立目录加载受控 HTML，只返回来源链接，计入标签页管理和偶发的进程轮换。无 Google 上传或登录 |
| `faults` | 本机故障注入，含多密钥限流、熔断、压缩超限、10 个相同请求、250 毫秒代理、30 秒挂起链接和 15 MiB 伪图。另测 100 次模型缓存失效通知及四个 DDGS 阻塞调用 |
| `soak` | 需要本机 Chromium 及 psutil。预热 15 次，随后 200 次混合调用和 10 次真实配置快照替换。用 `--cycles 3` 观察连续卸载后资源数是否增长 |

`faults` 和 `soak` 使用 4.3.1 具备的运行时接口。网页回环测试只将测试请求送往自建的本机端口，插件的公网校验另有独立回归。Windows 仅在基准进程临时请求 1 毫秒计时粒度，结束时恢复。心跳指标为实际间隔减去 1 毫秒，必须连同空载结果阅读。判断缓存命中耗时看 `wall`，判断卡顿看 `heartbeat_extra`。

## 验收口径

- 用审查版与候选版的 P50 相除衡量提速，另列上一发布版本的数值。未提供同等功能的基线标为不可比。
- 网页心跳最大额外延迟低于 5 毫秒，15 MiB 反搜命中低于 0.2 毫秒，未命中心跳最大额外延迟低于 2 毫秒。单页应用提取至少快 15 倍且峰值下降 5 倍，四个引擎解析至少快 10 倍，提示至少快 30 倍，翻译缓存、Webz 和 Exa 微基准至少快 50 倍。
- 10 个相同请求只产生 1 次真实回环请求，重复命中低于 0.5 毫秒。伪图读取不超过 64 KiB，含坏链的搜图低于 1 秒，失效密钥和熔断服务不得再次请求。
- 记录程序空载、启动并预热、工作完成和卸载后的文件、连接、线程、进程和常驻内存。Windows 用句柄计数和打开文件数，不将后者等同于全部句柄。
- 联网验证另见[插件说明](../../README.md)。仅当跟踪器确认复用连接时，才将本次新建连接的耗时记为零。首次 HTTPS 建连只报告可观测的总耗时，无法拆分的项留空。
