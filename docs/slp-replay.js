(function () {
  "use strict";
  const byId = id => document.getElementById(id);
  const loadMessage = byId("slpReplayLoad");
  const retry = byId("slpReplayRetry");
  const content = byId("slpReplayContent");
  const seek = byId("slpReplaySeek");
  const play = byId("slpReplayPlay");
  const next = byId("slpReplayNext");
  const trialControls = byId("slpTrialControls");
  const trialForm = byId("slpTrialForm");
  const trialBoat = byId("slpTrialBoat");
  const trialTime = byId("slpTrialTime");
  const trialUseCurrent = byId("slpTrialUseCurrent");
  const trialInputError = byId("slpTrialInputError");
  const trialSubmit = byId("slpTrialSubmit");
  const trialReset = byId("slpTrialReset");
  const trialFeedback = byId("slpTrialStatus");
  const trialRefresh = byId("slpTrialRefresh");
  const trialArchive = byId("slpTrialArchive");
  const trialCancel = byId("slpTrialCancel");
  const boatName = id => id.toUpperCase();
  const seconds = value => value.toFixed(2) + " s";
  let replay;
  let loading = false;
  let playing = false;
  let animationId = 0;
  let lastFrame;
  let lastDraw = 0;
  let time;
  let stages = [];
  let stageIndex = -2;
  let stageButtons = [];
  let coverTimes;
  let faultTimes;
  let holdUntil = 0;
  let archive;
  let job;
  let timer;
  let loadedVersion = 0;
  let loadedMilestones = 0;
  let loadingTrial = false;
  let trialFormEdited = false;
  let trialEpoch = 0;
  let resetting = false;
  let submitting = false;
  const trialStorageKey = "slp-trial-id";
  const trialFromUrl = () => new URLSearchParams(location.search).get("trial");
  const running = status => ["preparing", "running"].includes(status?.phase);

  function setup(data, at = data.start) {
    pause();
    replay = data;
    byId("source").textContent = data.source.mode === "trial"
      ? `自定义试验 · ${boatName(data.faultBoat)} · ${data.source.faultTime} s`
      : data.source.mode === "ready" ? "等待试验" : "归档回放 · AUV-03 · 1285 s";
    time = Math.max(data.start, Math.min(at, data.end));
    seek.min = data.start;
    seek.max = data.end;
    trialUseCurrent.disabled = false;
    coverTimes = data.grid.firstCover.filter(value => value !== null).sort((a, b) => a - b);
    faultTimes = data.grid.faultCells.map(index => data.grid.firstCover[index]).sort((a, b) => a - b);
    const { fault, frame, probe, ack, page, commit, complete } = data.events;
    const protocol = data.protocol;
    stages = [
      fault && { id: "fault", time: fault.time, name: "扫测故障", detail: boatName(fault.boat) + " 停止扫测，故障区待接管。" },
      frame && { id: "frame", time: frame.time, name: "水声超帧 #" + frame.number,
        detail: "此帧调度 " + frame.probes + " 个 Probe、" + frame.longs + " 个长包。长包预约由有效 ACK 和链路条件门控。" },
      probe && { id: "probe", time: probe.time, name: "故障艇短包到达",
        detail: boatName(probe.receiver) + " 收到 " + boatName(probe.sender) + " 的 Probe，短包记录了通信探测。" },
      ack && { id: "ack", time: ack.time, name: "ACK 到达",
        detail: boatName(ack.receiver) + " 收到 " + boatName(ack.sender) + " 的 ACK，SNR " + ack.snrDb.toFixed(1) + " dB。" },
      page && { id: "page", time: page.time, name: "残余任务页送达",
        detail: boatName(page.receiver) + " 收到 " + boatName(page.sender) + " 的任务页 #" + page.sequence +
          "，合并 " + page.tasks + " 个任务块。接管航线尚待提交。" },
      commit && { id: "commit", time: commit.time, name: "租约与航线提交",
        detail: boatName(commit.boat) + " 获得任务 " + commit.taskKey + " 的租约" +
          (commit.assignedCells == null ? "" : "，分配 " + commit.assignedCells + " 格") +
          "，提交第 " + commit.revision + " 版航线。" +
          (page && page.time <= commit.time ? "首次收页后 " + ((commit.time - page.time) / 60).toFixed(2) + " min 提交。" : "") +
          "此次局部规划耗时 " + seconds(commit.planningS) + "。" },
      complete && { id: "complete", time: complete.time, name: "覆盖恢复",
        detail: "已达到本次仿真的全图覆盖目标，故障区域残余为 0 格。" }
    ].filter(Boolean).sort((a, b) => a.time - b.time);
    stageIndex = -2;
    stageButtons = stages.map(stage => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      const stamp = document.createElement("time");
      stamp.textContent = seconds(stage.time);
      const label = document.createElement("span");
      label.textContent = stage.name;
      button.append(stamp, label);
      item.append(button);
      button.addEventListener("click", () => jump(stage.time));
      return button;
    });
    byId("slpReplayEvents").replaceChildren(...stageButtons.map(button => button.parentElement));
    byId("slpReplayProtocol").textContent = "水下水声链路 · 超帧 " + protocol.superframe_s + " s · Probe " + protocol.probe_bytes +
      " B · ACK " + protocol.ack_bytes + " B · 任务页 " + protocol.long_page_bytes + " B · SNR 参考值 " +
      protocol.snr_threshold_db + " dB · 每帧最多 " + protocol.max_long_slots + " 个长包槽";
    content.hidden = false;
    render();
  }

  function countAt(times) {
    let low = 0;
    let high = times.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (times[middle] <= time) low = middle + 1;
      else high = middle;
    }
    return low;
  }

  function render() {
    if (!replay) return;
    const currentStage = stages.findLastIndex(stage => stage.time <= time);
    if (currentStage !== stageIndex) {
      stageIndex = currentStage;
      stageButtons.forEach((button, index) => {
        if (index === currentStage) button.setAttribute("aria-current", "step");
        else button.removeAttribute("aria-current");
      });
      byId("slpReplayEventDetail").textContent = stages[currentStage]?.detail ??
        (replay.source.mode === "ready" ? "五艇已回到出发位置，等待运行试验。" : "M3 五艇正在按原分区执行扫测。");
    }
    seek.value = time;
    byId("slpReplayTime").textContent = seconds(time);
    play.textContent = playing ? "暂停" : time >= replay.end ? "重新播放" : "播放";
    play.disabled = replay.source.mode === "ready";
    if (play.disabled) play.textContent = "播放";
    next.disabled = time >= replay.end;
    byId("slpReplayCoverage").textContent = (countAt(coverTimes) * 100 / coverTimes.length).toFixed(2) + "%";
    byId("slpReplayResidual").textContent = replay.source.mode === "ready" ? "未设置故障" : !replay.events.fault || time < replay.events.fault.time
      ? "故障尚未发生"
      : (faultTimes.length - countAt(faultTimes)) + " 格";
    window.dispatchEvent(new Event("slp-replay-frame"));
  }

  function pause() {
    playing = false;
    holdUntil = 0;
    if (animationId) cancelAnimationFrame(animationId);
    animationId = 0;
  }

  function jump(at) {
    pause();
    time = Math.max(replay.start, Math.min(at, replay.end));
    render();
  }

  function advance(now) {
    if (document.hidden) {
      pause();
      render();
      return;
    }
    if (now >= holdUntil) {
      const target = Math.min(replay.end, time + Math.min(now - lastFrame, 100) / 1000 * Number(byId("slpReplaySpeed").value));
      const upcoming = stages.find(stage => stage.time > time);
      if (upcoming && upcoming.time <= target) {
        time = upcoming.time;
        holdUntil = now + 950;
        render();
      } else {
        time = target;
      }
    }
    lastFrame = now;
    if (time === replay.end) pause();
    if (now - lastDraw >= 42 || !playing) {
      lastDraw = now;
      render();
    }
    if (playing) animationId = requestAnimationFrame(advance);
  }

  async function load() {
    if (loading || replay) return;
    loading = true;
    loadMessage.textContent = "正在读取 M3 仿真记录…";
    retry.hidden = true;
    try {
      const response = await fetch("artifacts/slp-cir-m3-114-replay.json?v=2");
      if (!response.ok) throw new Error("Replay HTTP " + response.status);
      archive = await response.json();
      if (!replay) setup(archive);
      showJob();
      loadMessage.textContent = "";
    } catch (error) {
      replay = null;
      content.hidden = true;
      loadMessage.textContent = "仿真记录加载失败。";
      retry.hidden = false;
      console.error(error);
    } finally {
      loading = false;
    }
  }

  async function trialRequest(url, options) {
    const response = await fetch(url, options);
    const type = response.headers.get("content-type");
    const payload = type?.includes("application/json") ? await response.json() : null;
    if (!response.ok || !payload) {
      const error = new Error(payload?.error?.message || "故障试验服务暂不可用。");
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  function showJob() {
    trialSubmit.disabled = resetting || submitting || running(job);
    trialReset.disabled = resetting || submitting || !archive;
    trialCancel.hidden = !running(job);
    trialCancel.disabled = resetting || submitting;
    trialArchive.hidden = !["trial", "ready"].includes(replay?.source.mode);
    trialArchive.disabled = resetting || submitting;
    trialRefresh.hidden = !job?.available || (replay?.source.mode === "trial" && loadedVersion >= job.version);
    if (!job) return;
    const label = boatName(job.fault.boatId) + " · " + job.fault.time + " s";
    const through = "已算至 " + Math.round(job.time) + " s";
    if (job.phase === "preparing") trialFeedback.textContent = label + " · 正在加载原版模型";
    else if (job.phase === "running") {
      let phase = "正在推进至故障时刻";
      if (job.assigned) phase = "已提交接管航线";
      else if (job.pageReceived) phase = "已收任务页，等待接管";
      else if (job.faultApplied) phase = "已发生故障，等待任务页";
      trialFeedback.textContent = label + " · " + through + " · " + phase;
    }
    else if (job.phase === "failed") trialFeedback.textContent = job.reason;
    else if (job.phase === "cancelled") {
      trialFeedback.textContent = label + " · " + through +
        (job.assigned ? " · 已保留接管轨迹" : " · 已停止计算");
    }
    else {
      const result = job.assigned ? "已提交接管航线" : job.faultApplied ? "未产生接管航线" : "任务结束前未触发故障";
      trialFeedback.textContent = label + " · " + through + " · " + result;
    }
  }

  async function loadTrial() {
    if (!job?.available || loadingTrial || resetting) return;
    const request = job;
    const epoch = trialEpoch;
    loadingTrial = true;
    trialRefresh.disabled = true;
    try {
      const data = await trialRequest("/api/slp-trials/" + request.id + "/replay");
      if (job?.id !== request.id || epoch !== trialEpoch || resetting) return;
      const saved = replay?.source.mode === "trial" && loadedVersion > 0;
      setup(data, saved ? time : data.events.fault?.time ?? data.start);
      loadedVersion = request.version;
      loadedMilestones = Object.keys(data.events).length;
    } finally {
      if (epoch === trialEpoch) {
        loadingTrial = false;
        trialRefresh.disabled = false;
        showJob();
      }
    }
  }

  async function pollTrial() {
    if (!job || resetting) return;
    const id = job.id;
    const epoch = trialEpoch;
    try {
      const status = await trialRequest("/api/slp-trials/" + id);
      if (epoch !== trialEpoch || job?.id !== id || job.phase === "cancelled" || resetting) return;
      job = status;
      showJob();
      if (status.available && (
        (!loadedVersion && (status.faultApplied || !running(status))) ||
        (replay?.source.mode === "trial" && !playing && status.milestones > loadedMilestones)
      )) await loadTrial();
      if (epoch === trialEpoch && running(job)) timer = setTimeout(pollTrial, 1300);
    } catch (error) {
      if (epoch !== trialEpoch || resetting) return;
      trialFeedback.textContent = error.message;
      if (running(job)) timer = setTimeout(pollTrial, 3000);
    }
  }

  trialForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (running(job) || trialSubmit.disabled) return;
    trialEpoch++;
    submitting = true;
    loadingTrial = false;
    pause();
    render();
    showJob();
    trialFeedback.textContent = "正在提交故障试验…";
    try {
      const status = await trialRequest("/api/slp-trials", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ boatId: trialBoat.value, time: trialTime.valueAsNumber })
      });
      clearTimeout(timer);
      job = status;
      sessionStorage.setItem(trialStorageKey, status.id);
      const url = new URL(location.href);
      if (url.searchParams.has("trial")) {
        url.searchParams.set("trial", status.id);
        history.replaceState(null, "", url);
      }
      loadedVersion = 0;
      loadedMilestones = 0;
      submitting = false;
      showJob();
      pollTrial();
    } catch (error) {
      submitting = false;
      showJob();
      trialFeedback.textContent = error.message;
    }
  });
  trialForm.addEventListener("input", () => { trialFormEdited = true; });
  function clearTimeError() {
    trialTime.removeAttribute("aria-invalid");
    trialInputError.hidden = true;
  }
  trialTime.addEventListener("input", clearTimeError);
  trialTime.addEventListener("invalid", () => {
    trialTime.setAttribute("aria-invalid", "true");
    trialInputError.textContent = "请输入 0 至 23129.5 秒之间的时刻，步长为 0.5 秒。";
    trialInputError.hidden = false;
  });
  trialUseCurrent.addEventListener("click", () => {
    if (!Number.isFinite(time)) return;
    trialFormEdited = true;
    trialTime.value = Math.min(Number(trialTime.max), Math.round(time * 2) / 2);
    clearTimeError();
  });
  trialRefresh.addEventListener("click", () => {
    const epoch = trialEpoch;
    loadTrial().catch(error => {
      if (epoch === trialEpoch && !resetting) trialFeedback.textContent = error.message;
    });
  });
  trialArchive.addEventListener("click", () => {
    if (archive) setup(archive);
    showJob();
    trialRefresh.hidden = !job?.available;
  });
  trialReset.addEventListener("click", async () => {
    if (resetting || submitting || !archive) return;
    resetting = true;
    trialEpoch++;
    loadingTrial = false;
    clearTimeout(timer);
    pause();
    render();
    showJob();
    trialFeedback.textContent = "正在复位试验…";
    let failure;
    try {
      const id = job?.id || trialFromUrl() || sessionStorage.getItem(trialStorageKey);
      if (id) {
        try {
          await trialRequest("/api/slp-trials/" + encodeURIComponent(id), { method: "DELETE" });
        } catch (error) {
          if (error.status !== 404) throw error;
        }
      }
      job = null;
      loadingTrial = false;
      loadedVersion = loadedMilestones = 0;
      sessionStorage.removeItem(trialStorageKey);
      const url = new URL(location.href);
      url.searchParams.delete("trial");
      history.replaceState(null, "", url);
      trialForm.reset();
      trialFormEdited = true;
      clearTimeError();
      setup({
        ...archive, source: { ...archive.source, mode: "ready" },
        start: 0, end: 0, faultBoat: null, events: {},
        grid: { ...archive.grid, firstCover: archive.grid.firstCover.map(at => at === null ? null : 1), faultCells: [] },
        tracks: Object.fromEntries(Object.entries(archive.initialState).map(([boat, row]) => [boat, [[...row]]])),
        takeoverRevisions: Object.fromEntries(Object.keys(archive.initialState).map(boat => [boat, []]))
      });
      trialFeedback.textContent = "已复位 · 重新设置艇号和时刻后可运行试验。";
    } catch (error) {
      failure = error.message;
    } finally {
      resetting = false;
      showJob();
      if (failure) {
        trialFeedback.textContent = failure;
        if (running(job)) timer = setTimeout(pollTrial, 1300);
      }
    }
  });
  trialCancel.addEventListener("click", async () => {
    const epoch = trialEpoch;
    const request = job;
    if (!request || resetting) return;
    try {
      const status = await trialRequest("/api/slp-trials/" + request.id, { method: "DELETE" });
      if (epoch !== trialEpoch || job?.id !== request.id || resetting) return;
      job = status;
      clearTimeout(timer);
      showJob();
    } catch (error) {
      if (epoch === trialEpoch && !resetting) trialFeedback.textContent = error.message;
    }
  });

  async function restoreTrial() {
    const id = trialFromUrl() || sessionStorage.getItem(trialStorageKey);
    if (!id) return;
    const epoch = trialEpoch;
    try {
      const status = await trialRequest("/api/slp-trials/" + encodeURIComponent(id));
      if (job || epoch !== trialEpoch || resetting) return;
      job = status;
      if (!trialFormEdited) {
        trialBoat.value = job.fault.boatId;
        trialTime.value = job.fault.time;
      }
      showJob();
      if (job.available && job.faultApplied) await loadTrial();
      if (running(job)) pollTrial();
    } catch {
      if (sessionStorage.getItem(trialStorageKey) === id) sessionStorage.removeItem(trialStorageKey);
    }
  }

  window.SlpReplay = {
    frame: () => replay ? { data: replay, time, stage: stages[stageIndex]?.id } : null
  };
  retry.addEventListener("click", load);
  seek.addEventListener("input", () => jump(Number(seek.value)));
  next.addEventListener("click", () => jump(stages.find(stage => stage.time > time)?.time ?? replay.end));
  byId("slpReplayReset").addEventListener("click", () => jump(replay.start));
  play.addEventListener("click", () => {
    if (playing) pause();
    else {
      if (time >= replay.end) time = replay.start;
      playing = true;
      lastFrame = performance.now();
      animationId = requestAnimationFrame(advance);
    }
    render();
  });
  load();
  if (document.querySelector('meta[name="slp-local"]')) {
    trialControls.hidden = false;
    byId("localHint").hidden = true;
    restoreTrial();
  }
}());
