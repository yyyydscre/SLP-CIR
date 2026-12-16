# SLP-CIR | Multi-AUV coverage recovery

[Open the interactive 3D replay · 在线三维回放](https://yyyydscre.github.io/SLP-CIR/) · [Download the simulator · v1.0.0](https://github.com/yyyydscre/SLP-CIR/archive/refs/tags/v1.0.0.zip)

This repository accompanies the M3 case study with five autonomous underwater vehicles and random seed 114. The interactive 3D viewer shows a planar coverage mission at a fixed operating depth. Follow the acoustic exchange, task handover and subsequent coverage of the residual area, or run a new single-vehicle fault locally.

## Explore the recorded run

To view the recording locally, start a static server from the repository root and open [the replay](http://127.0.0.1:8000/) in a WebGL browser. The `docs` directory includes the viewer, its Three.js dependencies and the recorded data. The simulation dependencies are only needed for new trials.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Click **播放** to play, **下一事件** to advance to the next event, or select an event directly. Drag to rotate, scroll to zoom, or select **俯视** for a plan view. Times are simulation seconds.

| Time (s) | Recorded event |
| ---: | --- |
| 1285.00 | AUV-03 stops surveying. |
| 1290.65 | AUV-04 receives a Probe from AUV-03. |
| 1294.44 | AUV-04 receives the residual task page. |
| 4640.00 | AUV-01 commits the first takeover route revision for 128 cells. |
| 9143.50 | Coverage reaches 100% with zero residual cells. |

## Run a custom fault

The tested environment uses Python 3.9.12, the package versions in `requirements.txt` and Node.js 24.16.0. The server uses built-in Node.js modules. Run the following commands from the repository root with Python 3.9 selected.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:SLP_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
node server.js
```

**Linux or macOS**

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
SLP_PYTHON="$PWD/.venv/bin/python" node server.js
```

Open [the local simulator](http://127.0.0.1:4178/). Set `PORT` before launching if 4178 is in use. Choose **故障艇** (AUV-01 to AUV-05) and **故障时刻** (0 to 23129.5 s in 0.5 s steps). Select **运行试验** to simulate from mission start. For a short check, choose AUV-02 at 25.5 s. Look for the fault marker at 25.50 s, then use **载入已算轨迹** to view the computed trajectory. **复位试验** stops the trial and resets all vehicles. **原始回放** restores the recorded case.

The server runs one trial at a time. Late faults require computing the preceding mission and may fall after mission termination. The display updates as superframes finish. Use **停止计算** to stop early.

## Data and interpretation

- `docs/artifacts/slp-cir-m3-114-replay.json` contains the sampled trajectories, grid coverage times and recorded milestones. The source trace SHA-256 is `00094d078fbc93f369e5072fdba395ed6ca155eb5c3fab81c38d067553955749`.
- `data/m3-114.json` contains the scenario extracted from that trace. `data/initial-routes.json` stores the initial partition and routes. The worker checks both files and validates the route key against nominal launch energies in `scenarios/coverage_m3_corridors.yaml`. The simulation uses the archived launch energies.
- `coverage_sim` runs the superframe simulation. The portable package uses online adjacency generation. Runtime-dependent planning budgets can affect new trajectories. Use the recorded run for the event times above. This release covers one case from the study.
- The bundled Three.js files and OrbitControls retain their [MIT license](docs/vendor/three/LICENSE).

## 中文操作说明

在项目根目录按上方命令启动。静态网页可查看 M3 五艇原始回放，点击事件可跳转到故障发生、水声通信、接管航线提交和覆盖恢复。运行 `node server.js` 后可自行指定故障艇和故障时刻，或选择“取当前时刻”从时间轴取值。自定义试验从任务起点重新计算，页面显示已完成的仿真进度。
